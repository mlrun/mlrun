# Copyright 2026 Iguazio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Artifact store and tagging against a real MySQL / PostgreSQL (selected by MLRUN_TEST_DB).

SQLite ignores row locks and serializes writers on its own, so the locking and the single-transaction behavior of
storing an artifact can only be verified against a real database server.
"""

import concurrent.futures
import pathlib
import unittest.mock

import pytest
import sqlalchemy
import sqlalchemy.orm

import mlrun.common.constants
import mlrun.common.db.dialects
import mlrun.common.schemas
import mlrun.config
import mlrun.errors

import framework.db.session
import framework.db.sqldb.sql_session
import framework.tests.integration.conftest as conftest
import framework.utils.singletons.db
import services.api.crud  # noqa: F401 - imported before initial_data to avoid a circular import
import services.api.initial_data
import services.api.utils.db.alembic
from framework.db.sqldb.models import ArtifactV2

KEY = "shared-key"


@pytest.fixture(params=["fresh_install", "alembic_migrations"])
def artifact_db(request, db_engine):
    if request.param == "fresh_install":
        services.api.initial_data.init_data()
    else:
        if db_engine.dialect.name == mlrun.common.db.dialects.Dialects.POSTGRESQL:
            pytest.skip(
                "The migration chain starts from a MySQL-only schema (MEDIUMBLOB), "
                "so a PostgreSQL schema is only created by a fresh install"
            )
        # the schema as upgraded customers have it: every alembic migration applied on an empty database
        alembic_config_path = (
            pathlib.Path(services.api.initial_data.__file__).parent / "alembic.ini"
        )
        services.api.utils.db.alembic.AlembicUtil(alembic_config_path).init_alembic()
    return framework.utils.singletons.db.get_db()


def test_concurrent_store_with_small_connection_pool(
    artifact_db, db_engine, monkeypatch
):
    projects = [f"project-{i}" for i in range(3)]
    trees = [f"tree-{i}" for i in range(3)]
    keys = [f"{KEY}-{i}" for i in range(2)]
    for project in projects:
        _create_project(artifact_db, project)

    # a pool smaller than the number of concurrent stores
    dsn = mlrun.config.config.httpdb.dsn
    small_pool_engine = sqlalchemy.create_engine(
        dsn, pool_size=2, max_overflow=0, pool_timeout=60
    )
    monkeypatch.setitem(framework.db.sqldb.sql_session._engines, dsn, small_pool_engine)
    monkeypatch.setitem(
        framework.db.sqldb.sql_session._session_makers,
        dsn,
        sqlalchemy.orm.sessionmaker(bind=small_pool_engine),
    )

    def store(job):
        project, tree, key = job
        session = framework.db.session.create_session()
        try:
            artifact_db.store_artifact(
                session,
                key,
                _artifact(key, tree, project, f"{project}-{tree}"),
                project=project,
                producer_id=tree,
            )
        finally:
            framework.db.session.close_session(session)

    jobs = [
        (project, tree, key) for project in projects for tree in trees for key in keys
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        # consuming the results re-raises any failure
        list(executor.map(store, jobs))

    session = framework.db.session.create_session()
    try:
        assert session.query(ArtifactV2).count() == len(jobs)
        tags = session.query(ArtifactV2.Tag).all()
        for project in projects:
            for key in keys:
                latest_tags = [
                    tag
                    for tag in tags
                    if (tag.project, tag.obj_name) == (project, key)
                    and tag.name == mlrun.common.constants.RESERVED_TAG_NAME_LATEST
                ]
                assert len(latest_tags) == 1, (project, key)
                # would raise MultipleResultsFound if more than one artifact were tagged "latest"
                artifact_db.read_artifact(session, key, project, tag="latest")
        for tag in tags:
            artifact = session.get(ArtifactV2, tag.obj_id)
            assert artifact.project == tag.project
            assert artifact.key == tag.obj_name
    finally:
        framework.db.session.close_session(session)
        small_pool_engine.dispose()


@pytest.mark.parametrize("existing_artifact", [False, True])
def test_failure_while_tagging_is_rolled_back(artifact_db, existing_artifact):
    project, tree = "project-a", "tree-a"
    _create_project(artifact_db, project)
    session = framework.db.session.create_session()
    try:
        if existing_artifact:
            artifact_db.store_artifact(
                session,
                KEY,
                _artifact(KEY, tree, project, "same"),
                project=project,
                producer_id=tree,
            )

        original_tag_artifacts = artifact_db.tag_artifacts

        def tag_and_fail(*args, **kwargs):
            # fail after the tagging statements were already executed
            original_tag_artifacts(*args, **kwargs)
            raise RuntimeError("tagging failed")

        body = _artifact(KEY, tree, project, "same")
        # labels are not part of the uid, so with an existing artifact this takes the update path
        body["metadata"]["labels"] = {"changed": "true"}
        with unittest.mock.patch.object(
            artifact_db, "tag_artifacts", side_effect=tag_and_fail
        ):
            with pytest.raises(RuntimeError, match="tagging failed"):
                artifact_db.store_artifact(
                    session,
                    KEY,
                    body,
                    project=project,
                    producer_id=tree,
                    tag="v1",
                )
    finally:
        framework.db.session.close_session(session)

    session = framework.db.session.create_session()
    try:
        assert session.query(ArtifactV2).count() == int(existing_artifact)
        assert [tag.name for tag in session.query(ArtifactV2.Tag).all()] == (
            [mlrun.common.constants.RESERVED_TAG_NAME_LATEST]
            if existing_artifact
            else []
        )
        if existing_artifact:
            artifact = artifact_db.read_artifact(session, KEY, project, tag="latest")
            assert not artifact["metadata"].get("labels")
    finally:
        framework.db.session.close_session(session)


def test_store_uses_a_single_connection_and_locks_the_project_only_for_new_keys(
    artifact_db, db_engine
):
    project, tree = "project-a", "tree-a"
    _create_project(artifact_db, project)
    engine = framework.db.sqldb.sql_session.get_engine()

    checked_out_connections = set()
    max_concurrent_connections = 0
    project_lock_statements = []

    def on_checkout(dbapi_connection, connection_record, connection_proxy):
        nonlocal max_concurrent_connections
        checked_out_connections.add(id(connection_record))
        max_concurrent_connections = max(
            max_concurrent_connections, len(checked_out_connections)
        )

    def on_checkin(dbapi_connection, connection_record):
        checked_out_connections.discard(id(connection_record))

    def on_execute(conn, cursor, statement, parameters, context, executemany):
        if "FROM projects" in statement and "FOR " in statement:
            project_lock_statements.append(statement)

    # a new session, so it does not hold a connection from before the listeners were registered
    session = framework.db.session.create_session()
    sqlalchemy.event.listen(engine, "checkout", on_checkout)
    sqlalchemy.event.listen(engine, "checkin", on_checkin)
    sqlalchemy.event.listen(engine, "before_cursor_execute", on_execute)
    try:
        # create with a user tag (which also adds "latest"), update the same artifact, then store a new version
        for labels, something in [({}, "first"), ({"a": "b"}, "first"), ({}, "second")]:
            body = _artifact(KEY, tree, project, something)
            body["metadata"]["labels"] = labels
            artifact_db.store_artifact(
                session, KEY, body, project=project, producer_id=tree, tag="v1"
            )
    finally:
        sqlalchemy.event.remove(engine, "checkout", on_checkout)
        sqlalchemy.event.remove(engine, "checkin", on_checkin)
        sqlalchemy.event.remove(engine, "before_cursor_execute", on_execute)
        framework.db.session.close_session(session)

    assert max_concurrent_connections == 1
    # only the first store, which creates the key, takes the project lock
    assert len(project_lock_statements) == 1
    expected_lock = (
        "FOR NO KEY UPDATE NOWAIT"
        if engine.dialect.name == mlrun.common.db.dialects.Dialects.POSTGRESQL
        else "FOR UPDATE NOWAIT"
    )
    assert expected_lock in project_lock_statements[0]


def test_concurrent_tag_overwrites_leave_a_single_tagged_artifact(artifact_db):
    project = "project-a"
    trees = [f"tree-{i}" for i in range(4)]
    _create_project(artifact_db, project)
    session = framework.db.session.create_session()
    try:
        for tree in trees:
            artifact_db.store_artifact(
                session,
                KEY,
                _artifact(KEY, tree, project, tree),
                project=project,
                producer_id=tree,
            )
    finally:
        framework.db.session.close_session(session)

    def overwrite_tag(tree):
        session = framework.db.session.create_session()
        try:
            artifact_db.overwrite_artifacts_with_tag(
                session,
                project,
                "prod",
                [mlrun.common.schemas.ArtifactIdentifier(key=KEY, producer_id=tree)],
            )
        finally:
            framework.db.session.close_session(session)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(trees) * 2) as executor:
        # consuming the results re-raises any failure
        list(executor.map(overwrite_tag, trees * 2))

    session = framework.db.session.create_session()
    try:
        tags = session.query(ArtifactV2.Tag).filter_by(name="prod").all()
        assert len(tags) == 1
        # the single "latest" is untouched by the overwrites
        artifact_db.read_artifact(session, KEY, project, tag="latest")
    finally:
        framework.db.session.close_session(session)


def test_store_of_a_new_key_gives_up_while_the_project_is_locked(
    artifact_db, db_engine, monkeypatch
):
    project, tree = "project-a", "tree-a"
    _create_project(artifact_db, project)
    existing_key, new_key = "existing-key", "new-key"
    session = framework.db.session.create_session()
    try:
        artifact_db.store_artifact(
            session,
            existing_key,
            _artifact(existing_key, tree, project, "first"),
            project=project,
            producer_id=tree,
        )
    finally:
        framework.db.session.close_session(session)

    monkeypatch.setattr(
        mlrun.config.config.httpdb.db, "artifact_project_lock_timeout_seconds", 0.5
    )

    def store(key, something):
        store_session = framework.db.session.create_session()
        try:
            artifact_db.store_artifact(
                store_session,
                key,
                _artifact(key, tree, project, something),
                project=project,
                producer_id=tree,
            )
        finally:
            framework.db.session.close_session(store_session)

    # hold the project row from another connection
    holder = db_engine.connect()
    transaction = holder.begin()
    try:
        holder.execute(
            sqlalchemy.text("SELECT id FROM projects WHERE name = :name FOR UPDATE"),
            {"name": project},
        )

        # the first store of a key waits for the lock, with the connection released, and then gives up
        with pytest.raises(mlrun.errors.MLRunServiceUnavailableError):
            store(new_key, "first")

        # a store of a key that already exists does not need the project lock
        store(existing_key, "second")
    finally:
        transaction.rollback()
        holder.close()

    # nothing was left behind by the failed store, and it succeeds once the lock is free
    session = framework.db.session.create_session()
    try:
        assert session.query(ArtifactV2).filter_by(key=new_key).count() == 0
    finally:
        framework.db.session.close_session(session)
    store(new_key, "first")
    session = framework.db.session.create_session()
    try:
        artifact_db.read_artifact(session, new_key, project, tag="latest")
    finally:
        framework.db.session.close_session(session)


def test_concurrent_stores_of_new_and_existing_keys_across_projects(
    artifact_db, db_engine
):
    projects = [f"project-{i}" for i in range(3)]
    trees = [f"tree-{i}" for i in range(4)]
    keys = [f"{KEY}-{i}" for i in range(6)]
    for project in projects:
        _create_project(artifact_db, project)

    def store(job):
        project, tree, key = job
        session = framework.db.session.create_session()
        try:
            artifact_db.store_artifact(
                session,
                key,
                _artifact(key, tree, project, f"{project}-{tree}"),
                project=project,
                producer_id=tree,
            )
        finally:
            framework.db.session.close_session(session)

    jobs = [
        (project, tree, key) for key in keys for tree in trees for project in projects
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as executor:
        # consuming the results re-raises any failure
        list(executor.map(store, jobs))

    session = framework.db.session.create_session()
    try:
        assert session.query(ArtifactV2).count() == len(jobs)
        for project in projects:
            for key in keys:
                latest_tags = (
                    session.query(ArtifactV2.Tag)
                    .filter_by(
                        project=project,
                        obj_name=key,
                        name=mlrun.common.constants.RESERVED_TAG_NAME_LATEST,
                    )
                    .all()
                )
                assert len(latest_tags) == 1, (project, key)
    finally:
        framework.db.session.close_session(session)


def _create_project(db, project_name: str):
    session = framework.db.session.create_session()
    try:
        db.create_project(
            session,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
                spec=mlrun.common.schemas.ProjectSpec(description="some-description"),
                kind=mlrun.common.schemas.ObjectKind.project,
            ),
        )
    finally:
        framework.db.session.close_session(session)


def _artifact(key: str, tree: str, project: str, something: str) -> dict:
    return {
        "metadata": {"key": key, "tree": tree, "project": project},
        "spec": {"src_path": "/some/path", "something": something},
        "kind": "artifact",
        "status": {"bla": "blabla"},
    }


def test_alembic_schema_matches_fresh_install_for_artifact_tables(db_engine):
    if db_engine.dialect.name != mlrun.common.db.dialects.Dialects.MYSQL:
        pytest.skip("The migration chain can only be applied on MySQL")

    def artifact_tables_schema() -> dict:
        inspector = sqlalchemy.inspect(db_engine)
        schema = {}
        for table in ("artifacts_v2", "artifacts_v2_tags"):
            schema[table] = {
                "unique": sorted(
                    (constraint["name"], tuple(constraint["column_names"]))
                    for constraint in inspector.get_unique_constraints(table)
                ),
                # index names are ignored, as MySQL names the index it creates for a foreign key after the
                # constraint, which differs from the name the migrations gave the same index
                "indexes": sorted(
                    (tuple(index["column_names"]), bool(index["unique"]))
                    for index in inspector.get_indexes(table)
                ),
                "foreign_keys": sorted(
                    (
                        tuple(fk["constrained_columns"]),
                        fk["referred_table"],
                        tuple(fk["referred_columns"]),
                        (fk.get("options") or {}).get("ondelete"),
                    )
                    for fk in inspector.get_foreign_keys(table)
                ),
            }
        return schema

    services.api.initial_data.init_data()
    fresh_install_schema = artifact_tables_schema()

    conftest._wipe_database(db_engine)
    alembic_config_path = (
        pathlib.Path(services.api.initial_data.__file__).parent / "alembic.ini"
    )
    services.api.utils.db.alembic.AlembicUtil(alembic_config_path).init_alembic()

    assert artifact_tables_schema() == fresh_install_schema

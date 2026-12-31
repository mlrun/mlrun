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
Re-linking of model endpoints on a function tag move against a real MySQL / PostgreSQL (selected by MLRUN_TEST_DB).

SQLite ignores row locks and serializes writers on its own, so the behavior of overlapping stores of the same
function tag can only be verified against a real database server.
"""

import concurrent.futures
import threading

import pytest

import mlrun.common.schemas

import framework.db.session
import framework.db.sqldb.db
import framework.db.sqldb.models
import framework.utils.singletons.db
from framework.db.sqldb.models import Function, ModelEndpoint

PROJECT = "project-1"
FUNCTION = "function-1"
OVERLAP_TIMEOUT_SECONDS = 30


@pytest.fixture
def db(db_engine):
    framework.db.sqldb.models.Base.metadata.create_all(db_engine)
    return framework.utils.singletons.db.get_db()


@pytest.mark.parametrize(
    "pause_point", ["before_tag_holder_read", "after_tag_holder_read"]
)
def test_overlapping_stores_of_the_same_function_tag_keep_the_endpoint_linked(
    db, pause_point
):
    """
    A store is paused in the middle of the re-link while another store of the same function tag runs, and the
    endpoint must stay linked to the function record that holds the tag when both are done.
    Before the tag holder is read, this requires reads that see what the other store committed (on MySQL, READ
    COMMITTED). After it was read, this requires the other store to wait for the paused one (the lock on the holder).
    """
    session = framework.db.session.create_session()
    try:
        _create_project(db, session)
        db.store_function(
            session, _function("initial"), FUNCTION, PROJECT, "latest", versioned=True
        )
        _store_endpoint(db, session)
    finally:
        framework.db.session.close_session(session)

    slow_store_paused = threading.Event()
    fast_store_done = threading.Event()
    # a store that waits for the paused one can't finish before it, so it is not waited for long
    pause_timeout_seconds = (
        OVERLAP_TIMEOUT_SECONDS if pause_point == "before_tag_holder_read" else 3
    )

    def pause_if_slow_store():
        if threading.current_thread().name == "slow-store":
            slow_store_paused.set()
            fast_store_done.wait(pause_timeout_seconds)

    sqldb_class = framework.db.sqldb.db.SQLDB
    original_move = sqldb_class._move_model_endpoints_with_function_tag
    original_suffix = sqldb_class._get_mep_tag_obj_name_suffix

    def move(self, *args, **kwargs):
        pause_if_slow_store()
        return original_move(self, *args, **kwargs)

    def suffix(function_name, function_tag):
        # called right after the tag holder was read (and locked)
        pause_if_slow_store()
        return original_suffix(function_name=function_name, function_tag=function_tag)

    def store(description: str):
        session = framework.db.session.create_session()
        try:
            db.store_function(
                session,
                _function(description),
                FUNCTION,
                PROJECT,
                "latest",
                versioned=True,
                relink_model_endpoints=True,
            )
        finally:
            framework.db.session.close_session(session)

    with pytest.MonkeyPatch.context() as monkeypatch:
        if pause_point == "before_tag_holder_read":
            monkeypatch.setattr(
                sqldb_class, "_move_model_endpoints_with_function_tag", move
            )
        else:
            monkeypatch.setattr(
                sqldb_class, "_get_mep_tag_obj_name_suffix", staticmethod(suffix)
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            slow = executor.submit(_run_named, "slow-store", store, "slow")
            assert slow_store_paused.wait(OVERLAP_TIMEOUT_SECONDS)
            fast = executor.submit(_run_named, "fast-store", store, "fast")
            try:
                fast.result(timeout=pause_timeout_seconds)
            except concurrent.futures.TimeoutError:
                pass
            finally:
                fast_store_done.set()
            slow.result(timeout=OVERLAP_TIMEOUT_SECONDS * 2)
            fast.result(timeout=OVERLAP_TIMEOUT_SECONDS * 2)

    session = framework.db.session.create_session()
    try:
        endpoint = db.get_model_endpoint(
            session,
            name="ep",
            project=PROJECT,
            function_name=FUNCTION,
            function_tag="latest",
        )
        tag_holder = (
            session.query(Function)
            .join(Function.Tag, Function.Tag.obj_id == Function.id)
            .filter(
                Function.Tag.project == PROJECT,
                Function.Tag.obj_name == FUNCTION,
                Function.Tag.name == "latest",
            )
            .one()
        )
        assert endpoint.spec.function_uri.endswith(f"@{tag_holder.uid}"), (
            "the endpoint must be linked to the function record that holds the tag"
        )
    finally:
        framework.db.session.close_session(session)


@pytest.mark.parametrize("overlapping", ["model_endpoint", "deployed_function"])
def test_overlapping_store_while_archiving_a_model_endpoint(db, overlapping):
    """
    A store of an endpoint is paused before it takes the "latest" endpoint tag, while another endpoint with the same
    name is stored, or a deployment of the same function tag becomes ready. All endpoints must keep an endpoint tag,
    and the newest one must be linked to the function record that holds the function tag.
    """
    session = framework.db.session.create_session()
    try:
        _create_project(db, session)
        db.store_function(session, _function("initial"), FUNCTION, PROJECT, "latest")
        _store_endpoint(db, session)
    finally:
        framework.db.session.close_session(session)

    slow_store_paused = threading.Event()
    fast_store_done = threading.Event()
    sqldb_class = framework.db.sqldb.db.SQLDB
    original_tag_objects = sqldb_class.tag_objects_v2

    def tag_objects(self, *args, **kwargs):
        if threading.current_thread().name == "slow-store":
            slow_store_paused.set()
            fast_store_done.wait(3)
        return original_tag_objects(self, *args, **kwargs)

    def store(kind: str):
        session = framework.db.session.create_session()
        try:
            if kind == "model_endpoint":
                _store_endpoint(db, session)
            else:
                db.store_function(
                    session,
                    _function("deployed"),
                    FUNCTION,
                    PROJECT,
                    "latest",
                    versioned=True,
                    relink_model_endpoints=True,
                )
        finally:
            framework.db.session.close_session(session)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(sqldb_class, "tag_objects_v2", tag_objects)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            slow = executor.submit(_run_named, "slow-store", store, "model_endpoint")
            assert slow_store_paused.wait(OVERLAP_TIMEOUT_SECONDS)
            fast = executor.submit(_run_named, "fast-store", store, overlapping)
            fast.add_done_callback(lambda _: fast_store_done.set())
            errors = [
                future.exception(timeout=OVERLAP_TIMEOUT_SECONDS * 2)
                for future in (slow, fast)
            ]

    session = framework.db.session.create_session()
    try:
        endpoints = session.query(ModelEndpoint).all()
        assert errors == [None, None]
        assert len(endpoints) == (3 if overlapping == "model_endpoint" else 2)
        tag_names = [[tag.name for tag in endpoint.tags] for endpoint in endpoints]
        assert all(len(names) == 1 for names in tag_names), tag_names
        newest = [
            endpoint for endpoint in endpoints if endpoint.tags[0].name == "latest"
        ]
        assert len(newest) == 1
        assert [tag.name for tag in newest[0].function.tags] == ["latest"]
    finally:
        framework.db.session.close_session(session)


def test_deployment_is_ready_while_linking_a_reused_model_endpoint(db):
    """
    The link of a reused endpoint is paused after it read the function version that holds the function tag, while a
    deployment of the same function tag becomes ready. The endpoint must end up on the newly deployed version.
    """
    session = framework.db.session.create_session()
    try:
        _create_project(db, session)
        db.store_function(
            session, _function("initial"), FUNCTION, PROJECT, "latest", versioned=True
        )
        _store_endpoint(db, session)
        uid = session.query(ModelEndpoint).one().uid
        # the function tag moves to a saved version, so there is a version to link the endpoint to
        db.store_function(
            session, _function("saved"), FUNCTION, PROJECT, "latest", versioned=True
        )
    finally:
        framework.db.session.close_session(session)

    link_paused = threading.Event()
    deployed = threading.Event()
    sqldb_class = framework.db.sqldb.db.SQLDB
    original_get_function = sqldb_class._get_mep_function

    def get_function(self, *args, **kwargs):
        function = original_get_function(self, *args, **kwargs)
        link_paused.set()
        deployed.wait(3)
        return function

    def link():
        session = framework.db.session.create_session()
        try:
            db.link_model_endpoints_to_function_version(
                session, PROJECT, [uid], FUNCTION, "latest"
            )
        finally:
            framework.db.session.close_session(session)

    def deploy():
        session = framework.db.session.create_session()
        try:
            db.store_function(
                session,
                _function("deployed"),
                FUNCTION,
                PROJECT,
                "latest",
                versioned=True,
                relink_model_endpoints=True,
            )
        finally:
            framework.db.session.close_session(session)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(sqldb_class, "_get_mep_function", get_function)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            link_future = executor.submit(link)
            assert link_paused.wait(OVERLAP_TIMEOUT_SECONDS)
            deploy_future = executor.submit(deploy)
            deploy_future.add_done_callback(lambda _: deployed.set())
            link_future.result(timeout=OVERLAP_TIMEOUT_SECONDS * 2)
            deploy_future.result(timeout=OVERLAP_TIMEOUT_SECONDS * 2)

    session = framework.db.session.create_session()
    try:
        function = session.query(ModelEndpoint).one().function
        assert [tag.name for tag in function.tags] == ["latest"]
        assert function.struct["spec"]["description"] == "deployed"
    finally:
        framework.db.session.close_session(session)


def _create_project(db, session):
    db.create_project(
        session,
        mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name=PROJECT),
            spec=mlrun.common.schemas.ProjectSpec(),
            kind=mlrun.common.schemas.ObjectKind.project,
        ),
    )


def _store_endpoint(db, session):
    db.store_model_endpoint(
        session,
        mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "ep", "project": PROJECT},
            spec={"function_name": FUNCTION, "function_tag": "latest"},
            status={"monitoring_mode": "enabled"},
        ),
    )


def _run_named(thread_name: str, func, *args):
    threading.current_thread().name = thread_name
    return func(*args)


def _function(description: str) -> dict:
    return {
        "kind": "job",
        "metadata": {"name": FUNCTION, "project": PROJECT, "tag": "latest"},
        "spec": {"description": description},
    }

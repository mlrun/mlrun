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
import contextlib
import inspect
import threading

import pytest

import mlrun.common.schemas

import framework.db.session
import framework.db.sqldb.db
import framework.db.sqldb.models
import framework.utils.singletons.db
from framework.db.sqldb.models import ModelEndpoint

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
    with _session() as session:
        _create_project(db, session)
        _store_function(db, session, "initial", versioned=True)
        _store_endpoint(db, session)

    if pause_point == "before_tag_holder_read":
        pause = {
            "method": "_move_model_endpoints_with_function_tag",
            "timeout_seconds": OVERLAP_TIMEOUT_SECONDS,
        }
    else:
        # called right after the tag holder was read (and locked)
        pause = {"method": "_get_mep_tag_obj_name_suffix"}
    errors = _run_overlapping(
        lambda session: _deploy(db, session, "slow"),
        lambda session: _deploy(db, session, "fast"),
        **pause,
    )

    assert errors == [None, None]
    with _session() as session:
        _assert_linked_to_function_tag_holder(session.query(ModelEndpoint).one())


@pytest.mark.parametrize("overlapping", ["model_endpoint", "deployed_function"])
def test_overlapping_store_while_archiving_a_model_endpoint(db, overlapping):
    """
    A store of an endpoint is paused before it takes the "latest" endpoint tag, while another endpoint with the same
    name is stored, or a deployment of the same function tag becomes ready. All endpoints must keep an endpoint tag,
    and the newest one must be linked to the function record that holds the function tag.
    """
    with _session() as session:
        _create_project(db, session)
        _store_function(db, session, "initial")
        _store_endpoint(db, session)

    errors = _run_overlapping(
        lambda session: _store_endpoint(db, session),
        lambda session: (
            _store_endpoint(db, session)
            if overlapping == "model_endpoint"
            else _deploy(db, session, "deployed")
        ),
        method="tag_objects_v2",
    )

    assert errors == [None, None]
    with _session() as session:
        endpoints = session.query(ModelEndpoint).all()
        assert len(endpoints) == (3 if overlapping == "model_endpoint" else 2)
        tag_names = [[tag.name for tag in endpoint.tags] for endpoint in endpoints]
        assert all(len(names) == 1 for names in tag_names), tag_names
        assert tag_names.count(["latest"]) == 1
        _assert_linked_to_function_tag_holder(endpoints[tag_names.index(["latest"])])


def test_deployment_is_ready_while_linking_a_reused_model_endpoint(db):
    """
    The link of a reused endpoint is paused after it read the function version that holds the function tag, while a
    deployment of the same function tag becomes ready. The endpoint must end up on the newly deployed version.
    """
    with _session() as session:
        _create_project(db, session)
        _store_function(db, session, "initial", versioned=True)
        _store_endpoint(db, session)
        uid = session.query(ModelEndpoint).one().uid
        # the function tag moves to a saved version, so there is a version to link the endpoint to
        _store_function(db, session, "saved", versioned=True)

    errors = _run_overlapping(
        lambda session: db.link_model_endpoints_to_function_version(
            session, PROJECT, [uid], FUNCTION, "latest"
        ),
        lambda session: _deploy(db, session, "deployed"),
        method="_get_mep_function",
        pause_after=True,
    )

    assert errors == [None, None]
    with _session() as session:
        endpoint = session.query(ModelEndpoint).one()
        _assert_linked_to_function_tag_holder(endpoint)
        assert endpoint.function.struct["spec"]["description"] == "deployed"


def _run_overlapping(
    slow, fast, method: str, pause_after: bool = False, timeout_seconds: int = 3
) -> list[BaseException | None]:
    """
    Run "slow" and pause it before (or after) it calls the DB method, until "fast" is done. If "fast" waits for a lock
    that "slow" holds, it can't finish before it, so the pause is limited by the timeout.

    :return: The exceptions of "slow" and "fast".
    """
    slow_paused = threading.Event()
    fast_done = threading.Event()
    sqldb_class = framework.db.sqldb.db.SQLDB
    original = getattr(sqldb_class, method)
    is_static = isinstance(inspect.getattr_static(sqldb_class, method), staticmethod)

    def pause():
        if threading.current_thread().name == "slow":
            slow_paused.set()
            fast_done.wait(timeout_seconds)

    def pausing_method(*args, **kwargs):
        if not pause_after:
            pause()
        result = original(*args, **kwargs)
        if pause_after:
            pause()
        return result

    def run(thread_name: str, func):
        threading.current_thread().name = thread_name
        with _session() as session:
            func(session)

    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor,
    ):
        monkeypatch.setattr(
            sqldb_class,
            method,
            staticmethod(pausing_method) if is_static else pausing_method,
        )
        slow_future = executor.submit(run, "slow", slow)
        assert slow_paused.wait(OVERLAP_TIMEOUT_SECONDS)
        fast_future = executor.submit(run, "fast", fast)
        fast_future.add_done_callback(lambda _: fast_done.set())
        return [
            future.exception(timeout=OVERLAP_TIMEOUT_SECONDS * 2)
            for future in (slow_future, fast_future)
        ]


def _assert_linked_to_function_tag_holder(endpoint: ModelEndpoint):
    assert [tag.name for tag in endpoint.function.tags] == ["latest"]


@contextlib.contextmanager
def _session():
    session = framework.db.session.create_session()
    try:
        yield session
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


def _deploy(db, session, description: str):
    _store_function(
        db, session, description, versioned=True, relink_model_endpoints=True
    )


def _store_function(db, session, description: str, **kwargs):
    function = {
        "kind": "job",
        "metadata": {"name": FUNCTION, "project": PROJECT, "tag": "latest"},
        "spec": {"description": description},
    }
    db.store_function(session, function, FUNCTION, PROJECT, "latest", **kwargs)

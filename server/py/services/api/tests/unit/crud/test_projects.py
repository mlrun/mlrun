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

import collections
import collections.abc
import datetime
import functools
import types
import unittest.mock
import uuid

import pytest
import requests.exceptions
import sqlalchemy.orm

import mlrun
import mlrun.common.formatters
import mlrun.common.schemas
import mlrun.errors
import mlrun.utils.singleton

import framework.tests.unit.common_fixtures
import framework.utils.projects.member
import framework.utils.singletons.db
import services.api.crud.projects as projects_crud


def _make_projects_output(project_names: list[str]) -> types.SimpleNamespace:
    """Build a list_projects() return stub for name_and_creation_time format."""
    now = datetime.datetime.now(tz=datetime.UTC)
    return types.SimpleNamespace(projects=[(name, now) for name in project_names])


def _make_project_counters(project_names: list[str]) -> tuple[dict, ...]:
    """23-tuple matching get_project_resources_counters.

    Slots 0–19 + 21–22: {project: count}. Slot 20 maps project to a list of
    ``(kind, count)`` pairs for the per-kind function counter; we seed one
    pair per project to keep the emission path's iteration non-empty.
    """
    simple_dicts = tuple({name: 0 for name in project_names} for _ in range(20))
    project_to_function_kind_counts = {name: [("job", 0)] for name in project_names}
    project_to_alert_config_count = {name: 0 for name in project_names}
    project_to_workflow_count = {name: 0 for name in project_names}
    return (
        *simple_dicts,
        project_to_function_kind_counts,
        project_to_alert_config_count,
        project_to_workflow_count,
    )


def _make_pipeline_counters() -> tuple[collections.defaultdict, ...]:
    """3-tuple of defaultdicts matching _calculate_pipelines_counters."""
    return tuple(collections.defaultdict(lambda: 0) for _ in range(3))


@pytest.fixture
def reset_projects_singleton() -> collections.abc.Iterator[None]:
    """Drop the Projects singleton so __init__ re-runs with the current mlconf."""
    mlrun.utils.singleton.Singleton._instances.pop(projects_crud.Projects, None)
    yield
    mlrun.utils.singleton.Singleton._instances.pop(projects_crud.Projects, None)


@pytest.fixture
def patched_refresh_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> unittest.mock.MagicMock:
    """Stub out everything refresh_project_resources_counters_cache touches.

    Returns the mock for ``telemetry_inventory.set_count`` so the caller can
    assert on its invocation count.
    """
    project_names = ["proj-a", "proj-b"]
    projects_output = _make_projects_output(project_names)
    project_counters = _make_project_counters(project_names)
    pipeline_counters = _make_pipeline_counters()

    # list_projects is wrapped in run_function_with_new_db_session — patch the
    # session helper to call its target directly with the supplied kwargs.
    def _run_sync(func, *args, **kwargs):
        return func(unittest.mock.MagicMock(), *args, **kwargs)

    monkeypatch.setattr(
        "framework.db.session.run_function_with_new_db_session", _run_sync
    )

    db_mock = unittest.mock.MagicMock()
    db_mock.get_project_resources_counters = unittest.mock.AsyncMock(
        return_value=project_counters
    )
    db_mock.refresh_project_summaries = unittest.mock.MagicMock()
    monkeypatch.setattr("framework.utils.singletons.db.get_db", lambda: db_mock)

    # list_projects is a sync method on Projects — patch the class-level method
    # so it returns our stub regardless of arguments.
    monkeypatch.setattr(
        projects_crud.Projects,
        "list_projects",
        lambda self, *args, **kwargs: projects_output,
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "_calculate_pipelines_counters",
        unittest.mock.AsyncMock(return_value=pipeline_counters),
    )

    set_count_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.telemetry_inventory, "set_count", set_count_mock)
    # The real SDK isn't initialized in tests, so force the enabled flag on.
    monkeypatch.setattr(projects_crud.telemetry_inventory, "is_enabled", lambda: True)
    return set_count_mock


@pytest.mark.asyncio
async def test_inventory_telemetry_emits_every_cycle_when_multiplier_is_one(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
) -> None:
    """multiplier=1 → emission fires on every cache refresh."""
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 1
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    assert crud._inventory_emit_multiplier == 1

    for _ in range(5):
        await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    # mlrun_projects is emitted exactly once per refresh, so call count for it
    # is a clean proxy for "how many refreshes emitted".
    projects_calls = [
        c for c in set_count_mock.call_args_list if c.args[0] == "mlrun_projects"
    ]
    assert len(projects_calls) == 5


@pytest.mark.asyncio
async def test_inventory_telemetry_emits_every_nth_cycle(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
) -> None:
    """multiplier=3 → emission fires on refreshes 0, 3, 6 (1-in-3 cycles)."""
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 3
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    assert crud._inventory_emit_multiplier == 3

    for _ in range(7):
        await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    projects_calls = [
        c for c in set_count_mock.call_args_list if c.args[0] == "mlrun_projects"
    ]
    # iterations 0, 3, 6 → 3 emissions
    assert len(projects_calls) == 3


@pytest.mark.asyncio
async def test_inventory_emit_multiplier_clamps_invalid_config(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
) -> None:
    """multiplier=0 (invalid) must clamp to 1, so emission still fires every cycle."""
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 0
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    assert crud._inventory_emit_multiplier == 1

    for _ in range(3):
        await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    projects_calls = [
        c for c in set_count_mock.call_args_list if c.args[0] == "mlrun_projects"
    ]
    assert len(projects_calls) == 3


@pytest.mark.asyncio
async def test_inventory_telemetry_caches_multiplier_at_init(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
) -> None:
    """Live edits to mlconf after singleton init must not change the cadence."""
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 2
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    assert crud._inventory_emit_multiplier == 2

    # Change config after construction — should be ignored until restart.
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 1

    for _ in range(4):
        await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    projects_calls = [
        c for c in set_count_mock.call_args_list if c.args[0] == "mlrun_projects"
    ]
    # iterations 0, 2 → 2 emissions (still cadence-2, ignoring the new config)
    assert len(projects_calls) == 2


@pytest.mark.asyncio
async def test_inventory_emits_every_registered_metric(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
) -> None:
    """Every metric in inventory._METRIC_NAMES must be emitted at least once.

    Regression guard: adding a name to ``_METRIC_NAMES`` without wiring a
    corresponding ``set_count`` call (or vice versa) silently produces an
    empty Prometheus series. This test catches both drift directions.
    """
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 1
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    emitted = {call.args[0] for call in set_count_mock.call_args_list}
    expected = set(projects_crud.telemetry_inventory._METRIC_NAMES)
    assert emitted == expected, (
        f"missing from emission: {expected - emitted}; "
        f"emitted but not registered: {emitted - expected}"
    )


@pytest.mark.asyncio
async def test_inventory_emission_tags_every_call_with_project(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
) -> None:
    """Every per-project metric must carry a ``project`` attribute.

    Only ``mlrun_projects`` is a system-level total; all others must be
    scoped per project so Prometheus can aggregate by project.
    """
    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 1
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    for call in set_count_mock.call_args_list:
        metric_name = call.args[0]
        if metric_name == "mlrun_projects":
            continue
        assert "project" in call.kwargs, (
            f"{metric_name} emitted without project attribute: {call.kwargs}"
        )


@pytest.mark.asyncio
async def test_inventory_emission_skipped_when_telemetry_disabled(
    reset_projects_singleton: None,
    patched_refresh_dependencies: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """is_enabled()=False at __init__ → no emission, even on a refresh cycle."""
    monkeypatch.setattr(projects_crud.telemetry_inventory, "is_enabled", lambda: False)
    set_count_mock = patched_refresh_dependencies

    crud = projects_crud.Projects()
    assert crud._inventory_telemetry_enabled is False

    await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    set_count_mock.assert_not_called()


@pytest.mark.asyncio
async def test_inventory_functions_alerts_workflows_use_cached_counts(
    reset_projects_singleton: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Function/alert/workflow counters must flow from the cache into emissions.

    Regression guard: an earlier version emitted hardcoded zeros for these
    three metrics. Verifies emission values track the cache, including the
    ``(project, kind)`` shape for ``mlrun_functions``.
    """
    project_names = ["proj-a", "proj-b"]
    projects_output = _make_projects_output(project_names)
    pipeline_counters = _make_pipeline_counters()

    # Build a counters tuple with non-zero values in the new slots.
    base = tuple({name: 0 for name in project_names} for _ in range(20))
    project_to_function_kind_counts = {
        "proj-a": [("job", 3), ("serving", 1)],
        "proj-b": [("nuclio", 2)],
    }
    project_to_alert_config_count = {"proj-a": 5, "proj-b": 7}
    project_to_workflow_count = {"proj-a": 2, "proj-b": 4}
    project_counters = (
        *base,
        project_to_function_kind_counts,
        project_to_alert_config_count,
        project_to_workflow_count,
    )

    def _run_sync(func, *args, **kwargs):
        return func(unittest.mock.MagicMock(), *args, **kwargs)

    monkeypatch.setattr(
        "framework.db.session.run_function_with_new_db_session", _run_sync
    )
    db_mock = unittest.mock.MagicMock()
    db_mock.get_project_resources_counters = unittest.mock.AsyncMock(
        return_value=project_counters
    )
    db_mock.refresh_project_summaries = unittest.mock.MagicMock()
    monkeypatch.setattr("framework.utils.singletons.db.get_db", lambda: db_mock)
    monkeypatch.setattr(
        projects_crud.Projects,
        "list_projects",
        lambda self, *args, **kwargs: projects_output,
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "_calculate_pipelines_counters",
        unittest.mock.AsyncMock(return_value=pipeline_counters),
    )
    set_count_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.telemetry_inventory, "set_count", set_count_mock)
    monkeypatch.setattr(projects_crud.telemetry_inventory, "is_enabled", lambda: True)

    mlrun.mlconf.telemetry.system_counters.export_interval_multiplier = 1
    crud = projects_crud.Projects()
    await crud.refresh_project_resources_counters_cache(unittest.mock.MagicMock())

    fn_calls = {
        (call.kwargs["project"], call.kwargs["kind"]): call.args[1]
        for call in set_count_mock.call_args_list
        if call.args[0] == "mlrun_functions"
    }
    # mlrun_functions zero-fills every known kind for every project so an
    # empty project/kind reports 0 rather than vanishing — mirroring the other
    # per-kind metrics. Cached counts override the 0 default for present kinds.
    expected_fn = {
        (project, kind): 0
        for project in project_names
        for kind in projects_crud._FUNCTION_INVENTORY_KINDS
    }
    expected_fn[("proj-a", "job")] = 3
    expected_fn[("proj-a", "serving")] = 1
    expected_fn[("proj-b", "nuclio")] = 2
    assert fn_calls == expected_fn
    # The zero-filled kind set is exactly RuntimeKinds.all() — the persistable
    # kinds (e.g. local), excluding the ephemeral, never-stored "handler".
    assert ("proj-a", "local") in fn_calls
    assert ("proj-a", "handler") not in fn_calls

    alert_calls = {
        call.kwargs["project"]: call.args[1]
        for call in set_count_mock.call_args_list
        if call.args[0] == "mlrun_alerts"
    }
    assert alert_calls == {"proj-a": 5, "proj-b": 7}

    workflow_calls = {
        call.kwargs["project"]: call.args[1]
        for call in set_count_mock.call_args_list
        if call.args[0] == "mlrun_workflows"
    }
    assert workflow_calls == {"proj-a": 2, "proj-b": 4}


@pytest.fixture
def patched_nuclio_deletion_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> unittest.mock.MagicMock:
    """Stub the externals ``_wait_for_nuclio_project_deletion`` touches: Nuclio
    reports the project already gone, no function pods remain, and the service
    account client returns sentinel headers. Returns the Nuclio client mock."""
    mlrun.mlconf.nuclio_dashboard_url = "http://nuclio-dashboard:8070"

    nuclio_client_mock = unittest.mock.MagicMock()
    nuclio_client_mock.get_project.side_effect = mlrun.errors.MLRunNotFoundError(
        "not found"
    )
    monkeypatch.setattr(
        "framework.utils.clients.nuclio.Client", lambda: nuclio_client_mock
    )

    k8s_helper_mock = unittest.mock.MagicMock()
    k8s_helper_mock.list_pods.return_value = []
    monkeypatch.setattr(
        "framework.utils.singletons.k8s.get_k8s_helper", lambda: k8s_helper_mock
    )

    monkeypatch.setattr(
        projects_crud.service_account_token.Client,
        "escalate_request_headers",
        lambda self, headers: {"Authorization": "Bearer sa-token"},
    )
    return nuclio_client_mock


def test_wait_for_nuclio_project_deletion_polls_with_service_account_in_iguazio_v4(
    reset_projects_singleton: None,
    patched_nuclio_deletion_dependencies: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """In IG4 the deletion poll uses the service account token, not the user's
    expiring one."""
    monkeypatch.setattr(type(mlrun.mlconf), "is_orca_mode", lambda self: True)
    nuclio_client_mock = patched_nuclio_deletion_dependencies
    user_auth_info = mlrun.common.schemas.AuthInfo(
        request_headers={"Authorization": "Bearer user-token-that-will-expire"},
    )

    projects_crud.Projects()._wait_for_nuclio_project_deletion(
        project_name="some-project",
        session=unittest.mock.MagicMock(),
        auth_info=user_auth_info,
    )

    polled_auth_info = nuclio_client_mock.get_project.call_args.kwargs["auth_info"]
    assert polled_auth_info.request_headers == {"Authorization": "Bearer sa-token"}
    # the caller's auth_info must remain untouched for downstream use
    assert user_auth_info.request_headers == {
        "Authorization": "Bearer user-token-that-will-expire"
    }


def test_wait_for_nuclio_project_deletion_keeps_user_auth_when_not_iguazio_v4(
    reset_projects_singleton: None,
    patched_nuclio_deletion_dependencies: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Outside IG4 there is no service account escalation; the poll keeps using
    the supplied auth_info unchanged."""
    monkeypatch.setattr(type(mlrun.mlconf), "is_orca_mode", lambda self: False)
    nuclio_client_mock = patched_nuclio_deletion_dependencies
    user_auth_info = mlrun.common.schemas.AuthInfo(session="user-session")

    projects_crud.Projects()._wait_for_nuclio_project_deletion(
        project_name="some-project",
        session=unittest.mock.MagicMock(),
        auth_info=user_auth_info,
    )

    polled_auth_info = nuclio_client_mock.get_project.call_args.kwargs["auth_info"]
    assert polled_auth_info is user_auth_info


@pytest.fixture
def nuclio_check_client_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> unittest.mock.MagicMock:
    """Stub the Nuclio client used by the delete pre-check, with no project secrets."""
    monkeypatch.setattr(
        mlrun.mlconf, "nuclio_dashboard_url", "http://nuclio-dashboard:8070"
    )
    monkeypatch.setattr(type(mlrun.mlconf), "is_api_running_on_k8s", lambda self: False)

    nuclio_client_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(
        "framework.utils.clients.nuclio.Client", lambda: nuclio_client_mock
    )
    return nuclio_client_mock


@pytest.mark.parametrize(
    "exception",
    [
        requests.exceptions.ConnectionError("Connection refused"),
        requests.exceptions.ConnectTimeout("Connect timed out"),
    ],
)
def test_verify_no_external_resources_nuclio_connection_error(
    reset_projects_singleton: None,
    nuclio_check_client_mock: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    exception: requests.exceptions.RequestException,
):
    nuclio_check_client_mock.delete_project.side_effect = exception
    warning_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.logger, "warning", warning_mock)

    projects_crud.Projects()._verify_project_has_no_external_resources(
        unittest.mock.MagicMock(), "some-project"
    )

    nuclio_check_client_mock.delete_project.assert_called_once()
    warning_mock.assert_called_once()
    assert warning_mock.call_args.kwargs["project"] == "some-project"


@pytest.mark.parametrize(
    "exception",
    [
        mlrun.errors.MLRunPreconditionFailedError("project has functions"),
        requests.exceptions.ReadTimeout("Read timed out"),
    ],
)
def test_verify_no_external_resources_nuclio_other_errors(
    reset_projects_singleton: None,
    nuclio_check_client_mock: unittest.mock.MagicMock,
    exception: Exception,
):
    nuclio_check_client_mock.delete_project.side_effect = exception

    with pytest.raises(type(exception)):
        projects_crud.Projects()._verify_project_has_no_external_resources(
            unittest.mock.MagicMock(), "some-project"
        )


# ----- 2PC follower hooks ---------------------------------------------------


def _make_follower_snapshot(
    op_id: uuid.UUID, state: mlrun.common.schemas.ProjectState
) -> mlrun.common.schemas.Project:
    return mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj"),
        status=mlrun.common.schemas.ProjectStatus(op_id=op_id, state=state),
    )


@pytest.fixture
def patched_db_session(monkeypatch: pytest.MonkeyPatch) -> unittest.mock.MagicMock:
    """The 2PC hooks open/close their own DB session internally; stub both so
    tests don't need a real database."""
    session_mock = unittest.mock.MagicMock()
    monkeypatch.setattr("framework.db.session.create_session", lambda: session_mock)
    monkeypatch.setattr("framework.db.session.close_session", lambda session: None)
    return session_mock


def _patch_stored_project(
    monkeypatch: pytest.MonkeyPatch, stored: mlrun.common.schemas.Project
) -> unittest.mock.MagicMock:
    """Serve `stored` as the full stored project and capture what gets stored back."""
    monkeypatch.setattr(projects_crud.Projects, "get_project", lambda *a, **k: stored)
    store_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "store_project", store_mock)
    return store_mock


def test_get_follower_project_snapshot_for_update_reaches_the_db_layer(
    reset_projects_singleton: None,
    monkeypatch: pytest.MonkeyPatch,
):
    """The CAS pre-check's `for_update=True` must actually reach
    SQLDB.list_projects() as a `SELECT ... FOR UPDATE` — a race between two
    concurrent read-decide-write calls for the same project is exactly what this
    guards against, so a silently-dropped kwarg here would be a real regression."""
    db_mock = unittest.mock.MagicMock()
    db_mock.list_projects.return_value = mlrun.common.schemas.ProjectsOutput(
        projects=[]
    )
    monkeypatch.setattr("framework.utils.singletons.db.get_db", lambda: db_mock)

    projects_crud.Projects().get_follower_project_snapshot(
        unittest.mock.MagicMock(), "proj", for_update=True
    )

    assert db_mock.list_projects.call_args.kwargs["for_update"] is True


def test_get_follower_project_snapshot_defaults_to_no_lock(
    reset_projects_singleton: None,
    monkeypatch: pytest.MonkeyPatch,
):
    """A plain read with no write of its own to protect must not take a lock it
    doesn't need."""
    db_mock = unittest.mock.MagicMock()
    db_mock.list_projects.return_value = mlrun.common.schemas.ProjectsOutput(
        projects=[]
    )
    monkeypatch.setattr("framework.utils.singletons.db.get_db", lambda: db_mock)

    projects_crud.Projects().get_follower_project_snapshot(
        unittest.mock.MagicMock(), "proj"
    )

    assert db_mock.list_projects.call_args.kwargs["for_update"] is False


def test_prepare_create_project_creates_new_row(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        projects_crud.Projects, "get_follower_project_snapshot", lambda *a, **k: None
    )
    create_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "create_project", create_mock)
    store_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "store_project", store_mock)

    op_id = uuid.UUID(int=1)
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )

    before = datetime.datetime.now(tz=datetime.UTC)
    result = projects_crud.Projects().prepare_create_project(project, op_id)
    after = datetime.datetime.now(tz=datetime.UTC)

    store_mock.assert_not_called()
    created_project = create_mock.call_args.args[1]
    assert created_project.status.state == mlrun.common.schemas.ProjectState.creating
    assert created_project.status.op_id == op_id
    # updated_at isn't on the wire for this op: MLRun stamps its own local time.
    assert before <= created_project.status.updated_at <= after
    # The endpoint builds its response from this return value directly, with no
    # follow-up query — it must reflect exactly what was just persisted.
    assert result is created_project


def test_prepare_create_project_does_not_emit_lifecycle_event(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Orca decides the create's outcome and publishes it; an MLRun "creation
    succeeded" event at prepare time contradicts a later failure on another follower."""
    events_client = unittest.mock.MagicMock()
    monkeypatch.setattr(
        "services.api.utils.events.events_factory.EventsFactory.get_events_client",
        lambda *args, **kwargs: events_client,
    )
    monkeypatch.setattr(
        projects_crud.Projects, "get_follower_project_snapshot", lambda *a, **k: None
    )
    fake_db = unittest.mock.MagicMock()
    monkeypatch.setattr("framework.utils.singletons.db.get_db", lambda: fake_db)
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )

    projects_crud.Projects().prepare_create_project(project, uuid.UUID(int=1))

    fake_db.create_project.assert_called_once()
    events_client.generate_project_lifecycle_event.assert_not_called()
    events_client.emit.assert_not_called()


def test_prepare_create_project_idempotent_replay_does_not_mutate(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        op_id, mlrun.common.schemas.ProjectState.creating
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    create_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "create_project", create_mock)
    store_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "store_project", store_mock)

    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )
    result = projects_crud.Projects().prepare_create_project(project, op_id)

    create_mock.assert_not_called()
    store_mock.assert_not_called()
    # A replay still needs to return the current state — the endpoint has no other
    # way to build its response, since it no longer re-queries.
    assert result is existing


def test_prepare_create_project_stale_op_is_rejected(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    newer_op_id = uuid.UUID(int=2)
    existing = _make_follower_snapshot(
        newer_op_id, mlrun.common.schemas.ProjectState.creating
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    store_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "store_project", store_mock)

    stale_op_id = uuid.UUID(int=1)
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )

    with pytest.raises(mlrun.errors.MLRunConflictError):
        projects_crud.Projects().prepare_create_project(project, stale_op_id)

    store_mock.assert_not_called()


def test_commit_create_project_requires_provisioned_project(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        projects_crud.Projects, "get_follower_project_snapshot", lambda *a, **k: None
    )

    with pytest.raises(mlrun.errors.MLRunPreconditionFailedError):
        projects_crud.Projects().commit_create_project("proj", uuid.UUID(int=1))


def test_commit_create_project_flips_to_online(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        op_id, mlrun.common.schemas.ProjectState.creating
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    patch_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "patch_project", patch_mock)

    before = datetime.datetime.now(tz=datetime.UTC)
    result = projects_crud.Projects().commit_create_project("proj", op_id)
    after = datetime.datetime.now(tz=datetime.UTC)

    patched_dict = patch_mock.call_args.args[2]
    assert patched_dict["status"]["state"] == mlrun.common.schemas.ProjectState.online
    # No project payload on this call: MLRun stamps its own local time.
    assert before <= patched_dict["status"]["updated_at"] <= after
    # The endpoint builds its response from this return value with no follow-up
    # query, so it must already reflect the new state.
    assert result.status.state == mlrun.common.schemas.ProjectState.online
    assert result.status.op_id == op_id
    assert before <= result.status.updated_at <= after


def test_update_project_follower_absent_project_is_not_found(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        projects_crud.Projects, "get_follower_project_snapshot", lambda *a, **k: None
    )
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )

    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        projects_crud.Projects().update_project_follower(
            "proj",
            project,
            uuid.UUID(int=2),
            prev_op_id=uuid.UUID(int=1),
        )


def test_update_project_follower_cas_mismatch_is_rejected(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    stored_op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        stored_op_id, mlrun.common.schemas.ProjectState.online
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    store_mock = _patch_stored_project(monkeypatch, existing)

    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )
    wrong_prev_op_id = uuid.UUID(int=99)

    with pytest.raises(mlrun.errors.MLRunConflictError):
        projects_crud.Projects().update_project_follower(
            "proj",
            project,
            uuid.UUID(int=2),
            prev_op_id=wrong_prev_op_id,
        )

    store_mock.assert_not_called()


def test_update_project_follower_replay_does_not_write(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    op_id = uuid.UUID(int=2)
    existing = _make_follower_snapshot(op_id, mlrun.common.schemas.ProjectState.online)
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    store_mock = _patch_stored_project(monkeypatch, existing)

    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj", labels={"a": "b"})
    )
    result = projects_crud.Projects().update_project_follower(
        "proj", project, op_id, prev_op_id=uuid.UUID(int=1)
    )

    store_mock.assert_not_called()
    assert result is existing


def test_update_project_follower_first_touch_with_no_prior_op_id_applies(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Migration scenario: a project that predates this follower interface has
    op_id=None on its row. The leader observes that (e.g. via list-states) and sends
    prev_op_id=None to match it — this must apply, not be rejected as a missing
    witness (see follower_contract.check_cas)."""
    existing = _make_follower_snapshot(None, mlrun.common.schemas.ProjectState.online)
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    store_mock = _patch_stored_project(monkeypatch, existing)

    new_op_id = uuid.UUID(int=1)
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj", labels={"a": "b"}),
        spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
    )

    before = datetime.datetime.now(tz=datetime.UTC)
    projects_crud.Projects().update_project_follower(
        "proj", project, new_op_id, prev_op_id=None
    )
    after = datetime.datetime.now(tz=datetime.UTC)

    stored_project = store_mock.call_args.args[2]
    assert stored_project.status.op_id == new_op_id
    # No updated_at on the wire for this op: MLRun stamps its own local time.
    assert before <= stored_project.status.updated_at <= after


def test_update_project_follower_applies_common_set_only(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    stored_op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        stored_op_id, mlrun.common.schemas.ProjectState.online
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    stored = existing.copy(deep=True)
    stored.spec.params = {"p": "v"}
    store_mock = _patch_stored_project(monkeypatch, stored)

    new_op_id = uuid.UUID(int=2)
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(
            name="proj", labels={"team": "ml"}, annotations={"a": "b"}
        ),
        spec=mlrun.common.schemas.ProjectSpec(owner="jsmith", description="desc"),
    )

    before = datetime.datetime.now(tz=datetime.UTC)
    result = projects_crud.Projects().update_project_follower(
        "proj", project, new_op_id, prev_op_id=stored_op_id
    )
    after = datetime.datetime.now(tz=datetime.UTC)

    stored_project = store_mock.call_args.args[2]
    assert stored_project.metadata.labels == {"team": "ml"}
    assert stored_project.metadata.annotations == {"a": "b"}
    assert stored_project.spec.owner == "jsmith"
    assert stored_project.spec.description == "desc"
    # MLRun-specific spec and state are never on the wire and must be kept.
    assert stored_project.spec.params == {"p": "v"}
    assert stored_project.status.state == mlrun.common.schemas.ProjectState.online
    assert stored_project.status.op_id == new_op_id
    # No updated_at on the wire for this op: MLRun stamps its own local time.
    assert before <= stored_project.status.updated_at <= after
    # The endpoint builds its response from this return value with no follow-up
    # query — state doesn't change on update, but op_id must reflect the new one.
    assert result.status.op_id == new_op_id
    assert before <= result.status.updated_at <= after
    assert result.status.state == mlrun.common.schemas.ProjectState.online


class TestUpdateProjectFollowerPersistence(
    framework.tests.unit.common_fixtures.TestServiceBase
):
    """Runs the follower update against a real DB, so the stored labels and
    annotations reflect the actual merge/store path."""

    _seed_labels = {"suite": "qx", "color": "blue"}
    _seed_annotations = {"a": "1", "b": "2"}

    @pytest.mark.parametrize(
        "sent_metadata, expected_labels, expected_annotations",
        [
            ({"labels": {"suite": "qx"}}, {"suite": "qx"}, _seed_annotations),
            ({"annotations": {"a": "1"}}, _seed_labels, {"a": "1"}),
            (
                {"labels": {"suite": "qx-p5", "color": "blue"}},
                {"suite": "qx-p5", "color": "blue"},
                _seed_annotations,
            ),
            ({"labels": {}, "annotations": {}}, {}, {}),
            ({}, _seed_labels, _seed_annotations),
            ({"labels": None, "annotations": None}, _seed_labels, _seed_annotations),
        ],
        ids=[
            "removes-dropped-label",
            "removes-dropped-annotation",
            "changes-label-value",
            "empty-clears",
            "absent-unchanged",
            "null-unchanged",
        ],
    )
    def test_update_replaces_labels_and_annotations(
        self,
        db: sqlalchemy.orm.Session,
        reset_projects_singleton: None,
        monkeypatch: pytest.MonkeyPatch,
        sent_metadata: dict,
        expected_labels: dict,
        expected_annotations: dict,
    ):
        monkeypatch.setattr("framework.db.session.create_session", lambda: db)
        monkeypatch.setattr("framework.db.session.close_session", lambda session: None)
        stored_op_id = uuid.UUID(int=1)
        framework.utils.singletons.db.get_db().create_project(
            db,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(
                    name="proj",
                    labels=self._seed_labels,
                    annotations=self._seed_annotations,
                ),
                spec=mlrun.common.schemas.ProjectSpec(params={"p": "v"}),
                status=mlrun.common.schemas.ProjectStatus(
                    state=mlrun.common.schemas.ProjectState.online, op_id=stored_op_id
                ),
            ),
        )

        new_op_id = uuid.UUID(int=2)
        projects_crud.Projects().update_project_follower(
            "proj",
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(
                    name="proj", **sent_metadata
                ),
                spec=mlrun.common.schemas.ProjectSpec(
                    owner="jsmith", description="remove color"
                ),
            ),
            new_op_id,
            prev_op_id=stored_op_id,
        )

        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.metadata.labels == expected_labels
        assert stored.metadata.annotations == expected_annotations
        assert stored.spec.description == "remove color"
        assert stored.spec.params == {"p": "v"}
        assert stored.status.state == mlrun.common.schemas.ProjectState.online
        assert stored.status.op_id == new_op_id
        # Label filtering reads the label rows, not the stored object.
        for label, value in self._seed_labels.items():
            matching = framework.utils.singletons.db.get_db().list_projects(
                db,
                format_=mlrun.common.formatters.ProjectFormat.name_only,
                labels=[f"{label}={value}"],
            )
            expected_matches = ["proj"] if expected_labels.get(label) == value else []
            assert matching.projects == expected_matches


class TestStoreProjectMLRunFields(framework.tests.unit.common_fixtures.TestServiceBase):
    """The local write used when Orca is the leader: MLRun-only fields from the request,
    common fields and status from the stored row."""

    _stored_op_id = uuid.UUID(int=1)

    @pytest.fixture(autouse=True)
    def _use_test_session(
        self, db: sqlalchemy.orm.Session, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("framework.db.session.create_session", lambda: db)
        monkeypatch.setattr("framework.db.session.close_session", lambda session: None)

    def _create_stored_project(
        self,
        db: sqlalchemy.orm.Session,
        state: mlrun.common.schemas.ProjectState = mlrun.common.schemas.ProjectState.online,
    ):
        framework.utils.singletons.db.get_db().create_project(
            db,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(
                    name="proj", labels={"team": "ds"}, annotations={"a": "1"}
                ),
                spec=mlrun.common.schemas.ProjectSpec(
                    owner="jsmith",
                    description="stored",
                    params={"keep": "1", "drop": "2"},
                    source="git://stored",
                    default_function_node_selector={"zone": "a"},
                ),
                status=mlrun.common.schemas.ProjectStatus(
                    state=state, op_id=self._stored_op_id
                ),
            ),
        )

    def test_keeps_stored_common_fields_and_replaces_mlrun_fields(
        self, db: sqlalchemy.orm.Session, reset_projects_singleton: None
    ):
        self._create_stored_project(db)

        projects_crud.Projects().store_project_mlrun_fields(
            "proj",
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(
                    name="proj", labels={"team": "other"}
                ),
                spec=mlrun.common.schemas.ProjectSpec(
                    owner="someone-else",
                    description="request",
                    params={"keep": "1"},
                    source="git://new",
                    default_function_node_selector={"zone": "b"},
                ),
                # a stale op_id and state on the request must not reach the row
                status=mlrun.common.schemas.ProjectStatus(
                    state=mlrun.common.schemas.ProjectState.creating,
                    op_id=uuid.UUID(int=9),
                ),
            ),
        )

        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.metadata.labels == {"team": "ds"}
        assert stored.metadata.annotations == {"a": "1"}
        assert stored.spec.owner == "jsmith"
        assert stored.spec.description == "stored"
        assert stored.status.op_id == self._stored_op_id
        assert stored.status.state == mlrun.common.schemas.ProjectState.online
        assert stored.spec.params == {"keep": "1"}
        assert stored.spec.source == "git://new"
        assert stored.spec.default_function_node_selector == {"zone": "b"}
        record = framework.utils.singletons.db.get_db()._get_project_record(db, "proj")
        assert record.source == "git://new"
        assert record.default_function_node_selector == {"zone": "b"}
        assert record.owner == "jsmith"

    @pytest.mark.parametrize(
        "state",
        [
            mlrun.common.schemas.ProjectState.creating,
            mlrun.common.schemas.ProjectState.deleting,
        ],
    )
    def test_rejects_project_that_is_not_settled(
        self,
        db: sqlalchemy.orm.Session,
        reset_projects_singleton: None,
        state: mlrun.common.schemas.ProjectState,
    ):
        self._create_stored_project(db, state=state)

        with pytest.raises(mlrun.errors.MLRunPreconditionFailedError):
            projects_crud.Projects().store_project_mlrun_fields(
                "proj",
                mlrun.common.schemas.Project(
                    metadata=mlrun.common.schemas.ProjectMetadata(name="proj"),
                    spec=mlrun.common.schemas.ProjectSpec(params={"new": "1"}),
                ),
            )

        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.spec.params == {"keep": "1", "drop": "2"}

    def test_allow_creating_stores_while_project_is_creating(
        self, db: sqlalchemy.orm.Session, reset_projects_singleton: None
    ):
        self._create_stored_project(
            db, state=mlrun.common.schemas.ProjectState.creating
        )

        projects_crud.Projects().store_project_mlrun_fields(
            "proj",
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(name="proj"),
                spec=mlrun.common.schemas.ProjectSpec(params={"new": "1"}),
            ),
            allow_creating=True,
        )

        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.spec.params == {"new": "1"}
        assert stored.spec.description == "stored"
        assert stored.status.state == mlrun.common.schemas.ProjectState.creating
        assert stored.status.op_id == self._stored_op_id

    def test_allow_creating_still_rejects_deleting_project(
        self, db: sqlalchemy.orm.Session, reset_projects_singleton: None
    ):
        self._create_stored_project(
            db, state=mlrun.common.schemas.ProjectState.deleting
        )

        with pytest.raises(mlrun.errors.MLRunPreconditionFailedError):
            projects_crud.Projects().store_project_mlrun_fields(
                "proj",
                mlrun.common.schemas.Project(
                    metadata=mlrun.common.schemas.ProjectMetadata(name="proj"),
                    spec=mlrun.common.schemas.ProjectSpec(params={"new": "1"}),
                ),
                allow_creating=True,
            )

        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.spec.params == {"keep": "1", "drop": "2"}

    def test_missing_project_is_not_found(
        self, db: sqlalchemy.orm.Session, reset_projects_singleton: None
    ):
        with pytest.raises(mlrun.errors.MLRunNotFoundError):
            projects_crud.Projects().store_project_mlrun_fields(
                "proj",
                mlrun.common.schemas.Project(
                    metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
                ),
            )

    def test_follower_update_keeps_mlrun_fields(
        self, db: sqlalchemy.orm.Session, reset_projects_singleton: None
    ):
        self._create_stored_project(db)

        projects_crud.Projects().update_project_follower(
            "proj",
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(
                    name="proj", labels={"team": "ml"}
                ),
                spec=mlrun.common.schemas.ProjectSpec(
                    owner="jsmith", description="from orca"
                ),
            ),
            uuid.UUID(int=2),
            prev_op_id=self._stored_op_id,
        )

        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.metadata.labels == {"team": "ml"}
        assert stored.spec.description == "from orca"
        assert stored.spec.params == {"keep": "1", "drop": "2"}
        assert stored.spec.source == "git://stored"
        assert stored.spec.default_function_node_selector == {"zone": "a"}


class TestStoreNewProjectMLRunFields(
    framework.tests.unit.common_fixtures.TestServiceBase
):
    """The background task for creates that didn't wait for Orca."""

    @pytest.fixture(autouse=True)
    def _use_test_session(
        self, db: sqlalchemy.orm.Session, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("framework.db.session.create_session", lambda: db)
        monkeypatch.setattr("framework.db.session.close_session", lambda session: None)
        monkeypatch.setattr(
            mlrun.mlconf.httpdb.projects,
            "iguazio_project_states_poll_interval",
            "0 seconds",
        )

    @staticmethod
    def _requested_project() -> mlrun.common.schemas.Project:
        return mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="proj"),
            spec=mlrun.common.schemas.ProjectSpec(
                params={"lr": "0.1"}, source="git://repo"
            ),
        )

    @staticmethod
    def _create_local_project(
        db: sqlalchemy.orm.Session, state: mlrun.common.schemas.ProjectState
    ):
        framework.utils.singletons.db.get_db().create_project(
            db,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(name="proj"),
                status=mlrun.common.schemas.ProjectStatus(state=state),
            ),
        )

    def test_stores_while_creating_once_mlrun_holds_project(
        self,
        db: sqlalchemy.orm.Session,
        reset_projects_singleton: None,
        monkeypatch: pytest.MonkeyPatch,
    ):
        store_mlrun_fields = projects_crud.Projects.store_project_mlrun_fields
        attempts = []

        def prepare_create_after_first_attempt(self, name, project, allow_creating):
            attempts.append(allow_creating)
            if len(attempts) == 2:
                TestStoreNewProjectMLRunFields._create_local_project(
                    db, mlrun.common.schemas.ProjectState.creating
                )
            return store_mlrun_fields(
                self, name, project, allow_creating=allow_creating
            )

        monkeypatch.setattr(
            projects_crud.Projects,
            "store_project_mlrun_fields",
            prepare_create_after_first_attempt,
        )
        info = unittest.mock.Mock()
        monkeypatch.setattr(projects_crud.logger, "info", info)

        projects_crud.Projects().store_new_project_mlrun_fields(
            "proj", self._requested_project()
        )

        assert attempts == [True, True]
        stored = framework.utils.singletons.db.get_db().get_project(db, "proj")
        assert stored.spec.params == {"lr": "0.1"}
        assert stored.spec.source == "git://repo"
        assert stored.status.state == mlrun.common.schemas.ProjectState.creating
        info.assert_called_once_with(
            "Stored the MLRun-specific fields of a created project", project="proj"
        )

    def test_stops_at_once_when_project_is_deleting(
        self,
        db: sqlalchemy.orm.Session,
        reset_projects_singleton: None,
        monkeypatch: pytest.MonkeyPatch,
    ):
        self._create_local_project(db, mlrun.common.schemas.ProjectState.deleting)
        store_mlrun_fields = unittest.mock.Mock(
            __name__="store_project_mlrun_fields",
            side_effect=mlrun.errors.MLRunPreconditionFailedError("deleting"),
        )
        monkeypatch.setattr(
            projects_crud.Projects, "store_project_mlrun_fields", store_mlrun_fields
        )
        warning = unittest.mock.Mock()
        monkeypatch.setattr(projects_crud.logger, "warning", warning)

        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError):
            projects_crud.Projects().store_new_project_mlrun_fields(
                "proj", self._requested_project()
            )

        assert store_mlrun_fields.call_count == 1
        assert "deleting" in warning.call_args.kwargs["exc"]

    def test_gives_up_when_mlrun_does_not_hold_project(
        self,
        reset_projects_singleton: None,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(
            mlrun.mlconf.httpdb.projects,
            "iguazio_project_states_poll_timeout",
            "0.1 seconds",
        )

        warning = unittest.mock.Mock()
        monkeypatch.setattr(projects_crud.logger, "warning", warning)

        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError):
            projects_crud.Projects().store_new_project_mlrun_fields(
                "proj", self._requested_project()
            )

        # the retry helper logs its own timeout warning first
        assert warning.call_args.args == (
            "Failed to store the MLRun-specific fields of a created project, they were NOT "
            "saved. If the project comes online, run project.save() to save them",
        )
        assert warning.call_args.kwargs["project"] == "proj"
        assert warning.call_args.kwargs["not_saved_fields"] == ["params", "source"]
        assert "not found" in warning.call_args.kwargs["exc"]


def test_prepare_delete_project_absent_project_is_noop(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        projects_crud.Projects, "get_follower_project_snapshot", lambda *a, **k: None
    )
    patch_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "patch_project", patch_mock)

    result = projects_crud.Projects().prepare_delete_project(
        "proj", uuid.UUID(int=1), prev_op_id=uuid.UUID(int=1)
    )

    patch_mock.assert_not_called()
    assert result is None


def test_prepare_delete_project_marks_deleting(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    stored_op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        stored_op_id, mlrun.common.schemas.ProjectState.online
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    patch_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "patch_project", patch_mock)

    new_op_id = uuid.UUID(int=2)
    before = datetime.datetime.now(tz=datetime.UTC)
    result = projects_crud.Projects().prepare_delete_project(
        "proj", new_op_id, prev_op_id=stored_op_id
    )
    after = datetime.datetime.now(tz=datetime.UTC)

    patched_dict = patch_mock.call_args.args[2]
    # No project payload on this call: MLRun stamps its own local time.
    assert patched_dict["status"]["state"] == mlrun.common.schemas.ProjectState.deleting
    assert patched_dict["status"]["op_id"] == new_op_id
    assert before <= patched_dict["status"]["updated_at"] <= after
    # The endpoint builds its response from this return value with no follow-up
    # query, so it must already reflect the new state.
    assert result.status.state == mlrun.common.schemas.ProjectState.deleting
    assert result.status.op_id == new_op_id
    assert before <= result.status.updated_at <= after


def _patch_background_task_handler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    active_task_name: str | None = None,
    created_task_name: str = "new-task",
) -> unittest.mock.MagicMock:
    """Stub `InternalBackgroundTasksHandler` so `commit_delete_project` doesn't touch
    the real (process-global singleton) task registry. `active_task_name` set means
    an active task already exists for this project's kind (dedup path); `None` means
    none exists, so a new one gets created."""
    handler_mock = unittest.mock.MagicMock()
    if active_task_name is not None:
        active_task = unittest.mock.MagicMock()
        active_task.metadata.name = active_task_name
        handler_mock.get_active_background_task_by_kind.return_value = active_task
    else:
        handler_mock.get_active_background_task_by_kind.side_effect = (
            mlrun.errors.MLRunNotFoundError("no active task")
        )
    handler_mock.create_background_task.return_value = (
        unittest.mock.MagicMock(),
        created_task_name,
    )
    monkeypatch.setattr(
        "framework.utils.background_tasks.InternalBackgroundTasksHandler",
        lambda: handler_mock,
    )
    return handler_mock


def test_commit_delete_project_absent_project_is_noop(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        projects_crud.Projects, "get_follower_project_snapshot", lambda *a, **k: None
    )
    handler_mock = _patch_background_task_handler(monkeypatch)

    result = projects_crud.Projects().commit_delete_project("proj", uuid.UUID(int=1))

    handler_mock.create_background_task.assert_not_called()
    assert result is None


def test_commit_delete_project_schedules_new_background_task(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        op_id, mlrun.common.schemas.ProjectState.deleting
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    handler_mock = _patch_background_task_handler(
        monkeypatch, created_task_name="new-task"
    )

    task, task_name = projects_crud.Projects().commit_delete_project("proj", op_id)

    assert task_name == "new-task"
    assert task is not None
    handler_mock.create_background_task.assert_called_once()
    kind_arg = handler_mock.create_background_task.call_args.args[0]
    assert kind_arg == "project.deletion.proj"


@pytest.fixture
def patched_project_member(
    monkeypatch: pytest.MonkeyPatch,
) -> unittest.mock.MagicMock:
    member = unittest.mock.MagicMock()
    member.post_delete_project = unittest.mock.AsyncMock()
    monkeypatch.setattr(
        "framework.utils.singletons.project_member.get_project_member",
        lambda: member,
    )
    return member


async def test_purge_follower_project_resources_uses_cascading_strategy(
    patched_db_session: unittest.mock.MagicMock,
    patched_project_member: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """The scheduled task's body — invoked directly here, simulating FastAPI's
    BackgroundTasks actually running it after the response is sent — must purge with
    the cascading strategy, same as the pre-background-task synchronous call did, and
    on its own (fresh) DB session since the request-scoped one is already closed by
    the time it runs."""
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )
    delete_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "delete_project", delete_mock)

    await projects_crud.Projects()._purge_follower_project_resources(project)

    delete_mock.assert_called_once()
    assert delete_mock.call_args.args[1] == "proj"
    assert (
        delete_mock.call_args.kwargs["deletion_strategy"]
        == mlrun.common.schemas.DeletionStrategy.cascading
    )


async def test_purge_follower_project_resources_stops_and_deletes_logs(
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Logs are cleaned up only after the project itself was deleted."""
    monkeypatch.setattr(
        mlrun.mlconf.log_collector,
        "mode",
        mlrun.common.schemas.LogsCollectorMode.sidecar,
    )
    calls = []
    monkeypatch.setattr(
        projects_crud.Projects,
        "delete_project",
        lambda *args, **kwargs: calls.append("delete_project"),
    )
    logs_mock = unittest.mock.MagicMock()
    logs_mock.stop_logs_for_project = unittest.mock.AsyncMock(
        side_effect=lambda *args: calls.append("stop_logs_for_project")
    )
    logs_mock.delete_project_logs = unittest.mock.AsyncMock(
        side_effect=lambda *args: calls.append("delete_project_logs")
    )
    monkeypatch.setattr("services.api.crud.Logs", lambda: logs_mock)
    member = unittest.mock.MagicMock()
    member.post_delete_project = functools.partial(
        framework.utils.projects.member.Member.post_delete_project, member
    )
    monkeypatch.setattr(
        "framework.utils.singletons.project_member.get_project_member",
        lambda: member,
    )
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )

    await projects_crud.Projects()._purge_follower_project_resources(project)

    assert calls == [
        "delete_project",
        "stop_logs_for_project",
        "delete_project_logs",
    ]
    logs_mock.stop_logs_for_project.assert_awaited_once_with("proj")
    logs_mock.delete_project_logs.assert_awaited_once_with("proj")


async def test_purge_follower_project_resources_does_not_emit_lifecycle_event(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    patched_project_member: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Orca already decided the delete and publishes its outcome; MLRun's own
    deletion event would duplicate it."""
    events_client = unittest.mock.MagicMock()
    monkeypatch.setattr(
        "services.api.utils.events.events_factory.EventsFactory.get_events_client",
        lambda *args, **kwargs: events_client,
    )
    monkeypatch.setattr(
        projects_crud.Projects, "delete_project_resources", unittest.mock.MagicMock()
    )
    monkeypatch.setattr(
        "framework.utils.singletons.db.get_db", lambda: unittest.mock.MagicMock()
    )
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="proj")
    )

    await projects_crud.Projects()._purge_follower_project_resources(project)

    events_client.generate_project_lifecycle_event.assert_not_called()
    events_client.emit.assert_not_called()


def test_commit_delete_project_retry_with_same_op_id_reuses_active_task(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Dedup guard: when an active task already exists for this project's kind (e.g.
    because a same-op_id retry landed while the first call's task is still running),
    commit_delete_project must reuse it rather than scheduling a second concurrent
    purge — the old synchronous code got this for free by re-running inline each
    time; the background-task version needs the dedup to be explicit."""
    op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        op_id, mlrun.common.schemas.ProjectState.deleting
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    handler_mock = _patch_background_task_handler(
        monkeypatch, active_task_name="already-running-task"
    )

    task, task_name = projects_crud.Projects().commit_delete_project("proj", op_id)

    assert task is None
    assert task_name == "already-running-task"
    handler_mock.create_background_task.assert_not_called()


def test_commit_delete_project_mismatched_op_is_rejected(
    reset_projects_singleton: None,
    patched_db_session: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    stored_op_id = uuid.UUID(int=1)
    existing = _make_follower_snapshot(
        stored_op_id, mlrun.common.schemas.ProjectState.deleting
    )
    monkeypatch.setattr(
        projects_crud.Projects,
        "get_follower_project_snapshot",
        lambda *a, **k: existing,
    )
    delete_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(projects_crud.Projects, "delete_project", delete_mock)

    with pytest.raises(mlrun.errors.MLRunConflictError):
        projects_crud.Projects().commit_delete_project("proj", uuid.UUID(int=99))

    delete_mock.assert_not_called()


def _patch_db_list_projects(
    monkeypatch: pytest.MonkeyPatch, projects: list[mlrun.common.schemas.Project]
) -> None:
    """
    list_project_states() pushes updated_after/keyset pagination down to
    framework.utils.singletons.db.get_db().list_projects() rather than
    filtering/paginating in memory — this fakes that DB-layer behavior faithfully
    enough to exercise the crud method's own cursor encode/decode and
    "fetch page_size+1 to detect a next page" logic for real.
    """

    def _fake_list_projects(
        session, format_=None, updated_after=None, keyset_after=None, limit=None, **_
    ):
        result = list(projects)
        if updated_after is not None:
            result = [p for p in result if p.status.updated_at >= updated_after]
        result.sort(key=lambda p: (p.status.updated_at, p.metadata.name))
        if keyset_after is not None:
            after_updated_at, after_name = keyset_after
            result = [
                p
                for p in result
                if (p.status.updated_at, p.metadata.name)
                > (after_updated_at, after_name)
            ]
        if limit is not None:
            result = result[:limit]
        return mlrun.common.schemas.ProjectsOutput(projects=result)

    db_mock = unittest.mock.MagicMock()
    db_mock.list_projects = _fake_list_projects
    monkeypatch.setattr("framework.utils.singletons.db.get_db", lambda: db_mock)


def test_list_project_states_filters_by_updated_after(
    reset_projects_singleton: None,
    monkeypatch: pytest.MonkeyPatch,
):
    now = datetime.datetime.now(tz=datetime.UTC)
    old_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="old"),
        status=mlrun.common.schemas.ProjectStatus(
            updated_at=now - datetime.timedelta(days=1)
        ),
    )
    fresh_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="fresh"),
        status=mlrun.common.schemas.ProjectStatus(updated_at=now),
    )
    _patch_db_list_projects(monkeypatch, [old_project, fresh_project])

    page, next_cursor = projects_crud.Projects().list_project_states(
        unittest.mock.MagicMock(), updated_after=now - datetime.timedelta(hours=1)
    )

    assert [p.metadata.name for p in page] == ["fresh"]
    assert next_cursor is None


def test_list_project_states_paginates_with_keyset_cursor(
    reset_projects_singleton: None,
    monkeypatch: pytest.MonkeyPatch,
):
    now = datetime.datetime.now(tz=datetime.UTC)
    projects = [
        mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name=name),
            status=mlrun.common.schemas.ProjectStatus(
                updated_at=now + datetime.timedelta(seconds=i)
            ),
        )
        for i, name in enumerate(["a", "b", "c"])
    ]
    _patch_db_list_projects(monkeypatch, projects)

    crud = projects_crud.Projects()
    first_page, cursor = crud.list_project_states(
        unittest.mock.MagicMock(), page_size=2
    )
    assert [p.metadata.name for p in first_page] == ["a", "b"]
    assert cursor is not None

    second_page, next_cursor = crud.list_project_states(
        unittest.mock.MagicMock(), cursor=cursor, page_size=2
    )
    assert [p.metadata.name for p in second_page] == ["c"]
    assert next_cursor is None

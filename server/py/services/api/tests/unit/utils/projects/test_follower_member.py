# Copyright 2023 Iguazio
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

import asyncio
import datetime
import threading
import typing
import unittest.mock
from typing import get_args, get_type_hints

import deepdiff
import pytest
import sqlalchemy.orm

import mlrun.common.formatters
import mlrun.common.schemas
import mlrun.config
import mlrun.errors
import mlrun.utils

import framework.db.sqldb.models
import framework.utils.background_tasks
import framework.utils.clients.chief
import framework.utils.clients.orca.v1
import framework.utils.periodic
import framework.utils.projects.follower
import framework.utils.projects.remotes.leader
import framework.utils.singletons.db
import framework.utils.singletons.project_member
import services.api.crud
import services.api.tests.unit.conftest


@pytest.fixture()
def projects_follower() -> typing.Iterator[framework.utils.projects.follower.Member]:
    mlrun.utils.logger.info("Creating projects follower")
    mlrun.mlconf.httpdb.projects.leader = "nop"
    mlrun.mlconf.httpdb.projects.periodic_sync_interval = "0 seconds"
    framework.utils.singletons.project_member.initialize_project_member()
    projects_follower = framework.utils.singletons.project_member.get_project_member()
    yield projects_follower
    mlrun.utils.logger.info("Stopping projects follower")
    projects_follower.shutdown()


@pytest.fixture()
def nop_leader(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
) -> framework.utils.projects.remotes.leader.Member:
    projects_follower._leader_client.db_session = db
    return projects_follower._leader_client


def test_sync_projects(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
    monkeypatch,
):
    project_nothing_changed = _generate_project(name="project-nothing-changed")
    project_in_creation = _generate_project(
        name="project-in-creation", state=mlrun.common.schemas.ProjectState.creating
    )
    project_in_deletion = _generate_project(
        name="project-in-deletion", state=mlrun.common.schemas.ProjectState.deleting
    )
    project_will_be_in_deleting = _generate_project(
        name="project-will-be-in-deleting",
        state=mlrun.common.schemas.ProjectState.creating,
    )
    project_moved_to_deletion = _generate_project(
        name=project_will_be_in_deleting.metadata.name,
        state=mlrun.common.schemas.ProjectState.deleting,
    )
    project_will_be_offline = _generate_project(
        name="project-will-be-offline", state=mlrun.common.schemas.ProjectState.online
    )
    project_offline = _generate_project(
        name=project_will_be_offline.metadata.name,
        state=mlrun.common.schemas.ProjectState.offline,
    )
    project_only_in_db = _generate_project(name="only-in-db")
    project_will_be_unarchived = _generate_project(
        name="project-will-be-unarchived",
        state=mlrun.common.schemas.ProjectState.archived,
    )

    # check race condition with background task where sync might want to create a project that is just deleted
    project_just_deleted = _generate_project(name="project-just-deleted")
    monkeypatch.setattr(
        framework.utils.background_tasks.InternalBackgroundTasksHandler,
        "get_active_background_task_by_kind",
        lambda _, kind, raise_on_not_found: project_just_deleted.metadata.name in kind,
    )

    for _project in [
        project_nothing_changed,
        project_in_creation,
        project_will_be_offline,
        project_only_in_db,
        project_will_be_in_deleting,
        project_will_be_unarchived,
    ]:
        projects_follower.create_project(db, _project)

    project_will_be_unarchived.status.state = mlrun.common.schemas.ProjectState.online
    nop_leader_list_projects_mock = unittest.mock.Mock(
        return_value=(
            [
                project_nothing_changed,
                project_in_creation,
                project_in_deletion,
                project_offline,
                project_moved_to_deletion,
                project_will_be_unarchived,
                project_just_deleted,
            ],
            None,
        )
    )
    nop_leader.list_projects = nop_leader_list_projects_mock
    projects_follower._sync_projects()
    _assert_list_projects(
        db,
        projects_follower,
        [
            project_nothing_changed,
            project_in_creation,
            project_offline,
            project_only_in_db,
            project_moved_to_deletion,
            project_will_be_unarchived,
        ],
    )

    # ensure after full sync project that is not in leader is archived
    project_only_in_db.status.state = mlrun.common.schemas.ProjectState.archived
    projects_follower._sync_projects(full_sync=True)
    _assert_list_projects(
        db,
        projects_follower,
        [
            project_nothing_changed,
            project_in_creation,
            project_offline,
            project_only_in_db,
            project_moved_to_deletion,
            project_will_be_unarchived,
        ],
    )


def test_create_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project()
    created_project, _ = projects_follower.create_project(
        db,
        project,
    )
    _assert_projects_equal(project, created_project)
    _assert_project_in_follower(db, projects_follower, project)


def test_store_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project()

    # project doesn't exist - store will create
    created_project, _ = projects_follower.store_project(
        db,
        project.metadata.name,
        project,
    )
    _assert_projects_equal(project, created_project)
    _assert_project_in_follower(db, projects_follower, project)

    project_update = _generate_project(description="new description")
    # project exists - store will update
    updated_project, _ = projects_follower.store_project(
        db,
        project.metadata.name,
        project_update,
    )
    _assert_projects_equal(project_update, updated_project)
    _assert_project_in_follower(db, projects_follower, project_update)


def test_patch_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project()

    # project doesn't exist - store will create
    created_project, _ = projects_follower.store_project(
        db,
        project.metadata.name,
        project,
    )
    _assert_projects_equal(project, created_project)
    _assert_project_in_follower(db, projects_follower, project)

    patched_description = "new description"
    patched_project, _ = projects_follower.patch_project(
        db, project.metadata.name, {"spec": {"description": patched_description}}
    )
    expected_patched_project = _generate_project(description=patched_description)
    expected_patched_project.status.state = mlrun.common.schemas.ProjectState.online
    _assert_projects_equal(expected_patched_project, patched_project)
    _assert_project_in_follower(db, projects_follower, expected_patched_project)


def test_nop_leader_does_not_mutate_caller_auth_info(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    # The follower's auth_info defaults are shared instances, so marking the caller's
    # auth_info as coming from the leader would leak into every later default call
    auth_info = mlrun.common.schemas.AuthInfo()
    project = _generate_project()

    projects_follower.create_project(db, project, auth_info=auth_info)
    projects_follower.store_project(
        db, project.metadata.name, project, auth_info=auth_info
    )
    projects_follower.patch_project(
        db,
        project.metadata.name,
        {"spec": {"description": "new description"}},
        auth_info=auth_info,
    )
    nop_leader.get_project_owner(None, project.metadata.name, auth_info=auth_info)

    assert auth_info.projects_role is None


@pytest.mark.parametrize("is_running_in_background", [True, False])
def test_store_project_orca_leader_delegates_to_leader_store(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    monkeypatch: pytest.MonkeyPatch,
    is_running_in_background: bool,
):
    # MLRun's own prepare-create already wrote the project locally while Orca still holds it
    # creating - the local row must not turn the store into an update
    project = _generate_project(state=mlrun.common.schemas.ProjectState.creating)
    services.api.crud.Projects().create_project(db, project)
    leader_client = _mock_orca_leader(projects_follower)
    leader_client.store_project.return_value = is_running_in_background
    local_write = unittest.mock.Mock()
    monkeypatch.setattr(
        services.api.crud.Projects, "store_project_mlrun_fields", local_write
    )

    # a create the caller waited for that didn't complete raises, see
    # test_orca_leader_create_waited_for_but_not_completed_raises
    stored_project, running_in_background = projects_follower.store_project(
        db,
        project.metadata.name,
        project,
        wait_for_completion=not is_running_in_background,
    )

    assert running_in_background is is_running_in_background
    if is_running_in_background:
        assert stored_project is None
    else:
        _assert_projects_equal(project, stored_project)
    leader_client.store_project.assert_called_once()
    leader_client.update_project.assert_not_called()
    leader_client.create_project.assert_not_called()
    # a backgrounded create gets its MLRun fields from the endpoint's background task
    assert local_write.called is not is_running_in_background


def test_patch_project_orca_leader_only_updates(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    project = _generate_project()
    services.api.crud.Projects().create_project(db, project)
    leader_client = _mock_orca_leader(projects_follower)

    projects_follower.patch_project(
        db, project.metadata.name, {"spec": {"description": "new description"}}
    )

    leader_client.update_project.assert_called_once()
    patched_project = leader_client.update_project.call_args.args[2]
    assert patched_project.spec.description == "new description"
    leader_client.store_project.assert_not_called()


@pytest.fixture()
def orca_follower_session(
    db: sqlalchemy.orm.Session, monkeypatch: pytest.MonkeyPatch
) -> sqlalchemy.orm.Session:
    # The locked local write opens its own session
    monkeypatch.setattr("framework.db.session.create_session", lambda: db)
    monkeypatch.setattr("framework.db.session.close_session", lambda session: None)
    return db


def test_store_project_orca_leader_without_owner_keeps_stored_owner(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(db, _generate_project())
    leader_client = _mock_orca_leader(projects_follower)
    project = _generate_project(description="from git", owner=None)

    projects_follower.store_project(db, project.metadata.name, project)

    sent = leader_client.update_project.call_args.args[2]
    assert sent.spec.owner == "some-owner"
    assert sent.spec.description == "from git"
    # the caller's object isn't changed
    assert project.spec.owner is None


@pytest.mark.parametrize(
    "description, params, expect_leader_call",
    [
        ("some description", {"lr": "0.1"}, False),
        ("new description", None, True),
        ("new description", {"lr": "0.1"}, True),
    ],
    ids=["mlrun-fields-only", "orca-fields-only", "mixed"],
)
def test_store_project_orca_leader_updates_orca_only_when_common_fields_change(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    description: str,
    params: dict | None,
    expect_leader_call: bool,
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(db, _generate_project())
    leader_client = _mock_orca_leader(projects_follower)
    project = _generate_project(description=description)
    project.spec.params = params

    stored_project, running_in_background = projects_follower.store_project(
        db, project.metadata.name, project
    )

    assert running_in_background is False
    assert leader_client.update_project.called is expect_leader_call
    leader_client.store_project.assert_not_called()
    # the leader is mocked, so the common fields stay as stored until Orca's own update
    assert stored_project.spec.description == "some description"
    assert stored_project.spec.params == params


def test_store_project_orca_leader_mlrun_fields_only_flag(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    # The caller already updated Orca, and MLRun's row is behind (e.g. a failed fan-out)
    db = orca_follower_session
    services.api.crud.Projects().create_project(db, _generate_project())
    leader_client = _mock_orca_leader(projects_follower)
    project = _generate_project(description="new description", labels={"team": "ml"})
    project.spec.params = {"lr": "0.1"}

    stored_project, running_in_background = projects_follower.store_project(
        db, project.metadata.name, project, mlrun_fields_only=True
    )

    assert running_in_background is False
    leader_client.update_project.assert_not_called()
    leader_client.store_project.assert_not_called()
    assert stored_project.spec.params == {"lr": "0.1"}
    # the common fields stay as stored, Orca's fan-out or reconciliation updates them
    assert stored_project.spec.description == "some description"
    assert not stored_project.metadata.labels


@pytest.mark.parametrize(
    "stored_state, expected_error",
    [
        (None, mlrun.errors.MLRunNotFoundError),
        (
            mlrun.common.schemas.ProjectState.creating,
            mlrun.errors.MLRunPreconditionFailedError,
        ),
    ],
    ids=["missing", "creating"],
)
def test_store_project_orca_leader_mlrun_fields_only_flag_never_creates(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    stored_state: mlrun.common.schemas.ProjectState | None,
    expected_error: type[Exception],
):
    db = orca_follower_session
    if stored_state is not None:
        services.api.crud.Projects().create_project(
            db, _generate_project(state=stored_state)
        )
    leader_client = _mock_orca_leader(projects_follower)

    with pytest.raises(expected_error):
        projects_follower.store_project(
            db, "project-name", _generate_project(), mlrun_fields_only=True
        )

    leader_client.update_project.assert_not_called()
    leader_client.store_project.assert_not_called()


def test_patch_project_orca_leader_mlrun_fields_only_skips_leader(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(db, _generate_project())
    leader_client = _mock_orca_leader(projects_follower)

    patched_project, _ = projects_follower.patch_project(
        db, "project-name", {"spec": {"params": {"lr": "0.1"}}}
    )

    leader_client.update_project.assert_not_called()
    assert patched_project.spec.params == {"lr": "0.1"}


@pytest.mark.parametrize(
    "description, expected_error",
    [
        # nothing reached Orca, so the local error is raised as is
        ("some description", mlrun.errors.MLRunPreconditionFailedError),
        ("new description", mlrun.errors.MLRunProjectPartialSaveError),
    ],
)
def test_store_project_orca_leader_local_write_failure(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    monkeypatch: pytest.MonkeyPatch,
    description: str,
    expected_error: type[Exception],
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(db, _generate_project())
    _mock_orca_leader(projects_follower)
    monkeypatch.setattr(
        services.api.crud.Projects,
        "store_project_mlrun_fields",
        unittest.mock.Mock(
            side_effect=mlrun.errors.MLRunPreconditionFailedError("busy")
        ),
    )
    project = _generate_project(description=description)
    project.spec.params = {"lr": "0.1"}

    with pytest.raises(expected_error) as exc:
        projects_follower.store_project(db, project.metadata.name, project)

    if expected_error is mlrun.errors.MLRunProjectPartialSaveError:
        assert str(exc.value) == (
            "Project 'project-name': description was saved. MLRun settings (params) "
            "were not saved: busy. Run project.save() again to apply them."
        )


def _stored_project_with_common_fields() -> mlrun.common.schemas.Project:
    project = _generate_project(labels={"team": "ds"})
    project.metadata.annotations = {"note": "x"}
    return project


@pytest.mark.parametrize(
    "cleared_field, set_empty",
    [
        ("description", lambda project: setattr(project.spec, "description", "")),
        ("labels", lambda project: setattr(project.metadata, "labels", {})),
        ("annotations", lambda project: setattr(project.metadata, "annotations", {})),
    ],
)
def test_store_project_orca_leader_clears_common_field(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    cleared_field: str,
    set_empty,
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(
        db, _stored_project_with_common_fields()
    )
    leader_client = _mock_orca_leader(projects_follower)
    project = _stored_project_with_common_fields()
    set_empty(project)

    projects_follower.store_project(db, project.metadata.name, project)

    assert leader_client.update_project.call_args.kwargs["cleared_fields"] == [
        cleared_field
    ]


def test_store_project_orca_leader_omitted_common_fields_are_not_cleared(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(
        db, _stored_project_with_common_fields()
    )
    leader_client = _mock_orca_leader(projects_follower)
    # the request leaves out labels and annotations; the schema defaults them to {}
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="project-name"),
        spec=mlrun.common.schemas.ProjectSpec(
            description="some description", owner="some-owner"
        ),
    )

    projects_follower.store_project(db, project.metadata.name, project)

    assert leader_client.update_project.call_args.kwargs["cleared_fields"] == []


@pytest.mark.parametrize(
    "patch, expected_cleared",
    [
        ({"metadata": {"labels": {}}}, ["labels"]),
        ({"metadata": {"annotations": {}}}, ["annotations"]),
        ({"spec": {"description": ""}}, ["description"]),
        ({"spec": {"description": None}}, ["description"]),
    ],
)
def test_patch_project_orca_leader_clears_common_field(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    patch: dict,
    expected_cleared: list[str],
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(
        db, _stored_project_with_common_fields()
    )
    leader_client = _mock_orca_leader(projects_follower)

    projects_follower.patch_project(db, "project-name", patch)

    assert (
        leader_client.update_project.call_args.kwargs["cleared_fields"]
        == expected_cleared
    )


def test_patch_project_orca_leader_omitted_common_fields_keep_values(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    db = orca_follower_session
    services.api.crud.Projects().create_project(
        db, _stored_project_with_common_fields()
    )
    leader_client = _mock_orca_leader(projects_follower)

    patched_project, _ = projects_follower.patch_project(
        db, "project-name", {"spec": {"params": {"lr": "0.1"}}}
    )

    leader_client.update_project.assert_not_called()
    assert patched_project.metadata.labels == {"team": "ds"}
    assert patched_project.metadata.annotations == {"note": "x"}
    assert patched_project.spec.description == "some description"


def test_create_project_orca_leader_stores_mlrun_fields_after_create(
    orca_follower_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
):
    db = orca_follower_session
    leader_client = _mock_orca_leader(projects_follower)

    def create_in_orca(*args, **kwargs) -> bool:
        # Orca's create reaches MLRun with the common fields only
        services.api.crud.Projects().create_project(db, _generate_project())
        return False

    leader_client.create_project.side_effect = create_in_orca
    project = _generate_project()
    project.spec.params = {"lr": "0.1"}
    project.spec.source = "git://repo"

    created_project, running_in_background = projects_follower.create_project(
        db, project
    )

    assert running_in_background is False
    assert created_project.spec.params == {"lr": "0.1"}
    assert created_project.spec.source == "git://repo"


def test_create_project_orca_leader_in_background_skips_local_write(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    monkeypatch: pytest.MonkeyPatch,
):
    leader_client = _mock_orca_leader(projects_follower)
    leader_client.create_project.return_value = True
    local_write = unittest.mock.Mock()
    monkeypatch.setattr(
        services.api.crud.Projects, "store_project_mlrun_fields", local_write
    )

    created_project, running_in_background = projects_follower.create_project(
        db, _generate_project(), wait_for_completion=False
    )

    assert (created_project, running_in_background) == (None, True)
    local_write.assert_not_called()


def test_create_project_orca_leader_local_write_failure(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    monkeypatch: pytest.MonkeyPatch,
):
    leader_client = _mock_orca_leader(projects_follower)
    leader_client.create_project.return_value = False
    monkeypatch.setattr(
        services.api.crud.Projects,
        "store_project_mlrun_fields",
        unittest.mock.Mock(
            side_effect=mlrun.errors.MLRunPreconditionFailedError("busy")
        ),
    )
    project = _generate_project()
    project.spec.params = {"lr": "0.1"}

    with pytest.raises(mlrun.errors.MLRunProjectPartialSaveError) as exc:
        projects_follower.create_project(db, project)

    assert str(exc.value) == (
        "Project 'project-name' was accepted by Orca, but its MLRun-specific fields "
        "(params) were NOT saved: busy. If the project isn't online yet, "
        "Orca's reconciliation may still create it. To save these fields, wait until "
        "mlrun.get_run_db().get_project('project-name').status.state == 'online', then run "
        "project.save()."
    )


@pytest.mark.parametrize("method", ["create_project", "store_project"])
@pytest.mark.parametrize(
    "leader_result",
    [
        # the create action failed, Orca keeps the project creating
        True,
        # waiting for the create timed out
        mlrun.errors.MLRunRetryExhaustedError("deadline exceeded"),
    ],
    ids=["action-failed", "timeout"],
)
@pytest.mark.parametrize(
    "store_error",
    [None, mlrun.errors.MLRunNotFoundError("Project project-name not found")],
    ids=["fields-saved", "fields-not-saved"],
)
def test_orca_leader_create_waited_for_but_not_completed_raises(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    leader_result: bool | Exception,
    store_error: Exception | None,
):
    leader_client = _mock_orca_leader(projects_follower)
    leader_call = getattr(leader_client, method)
    if isinstance(leader_result, Exception):
        leader_call.side_effect = leader_result
    else:
        leader_call.return_value = leader_result
    local_write = unittest.mock.Mock(side_effect=store_error)
    monkeypatch.setattr(
        services.api.crud.Projects, "store_project_mlrun_fields", local_write
    )
    project = _generate_project()
    project.spec.params = {"lr": "0.1"}
    args = (
        (db, project) if method == "create_project" else (db, "project-name", project)
    )

    with pytest.raises(mlrun.errors.MLRunProjectPartialSaveError) as exc:
        getattr(projects_follower, method)(*args, wait_for_completion=True)

    # the fields are stored on MLRun's creating row, and the caller still gets the error
    local_write.assert_called_once_with("project-name", project, allow_creating=True)
    message = str(exc.value)
    if store_error is None:
        assert (
            "MLRun-specific fields (params) were saved, but the project "
            "isn't online yet" in message
        )
        assert (
            "mlrun.get_run_db().get_project('project-name').status.state == 'online' "
            "before using the project" in message
        )
    else:
        assert "MLRun-specific fields (params) were NOT saved" in message
        assert (
            "mlrun.get_run_db().get_project('project-name').status.state == 'online', "
            "then run project.save()" in message
        )
    if isinstance(leader_result, Exception):
        assert exc.value.__cause__ is leader_result


@pytest.mark.parametrize("method", ["create_project", "store_project"])
def test_orca_leader_create_not_waited_for_runs_in_background(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    method: str,
):
    leader_client = _mock_orca_leader(projects_follower)
    getattr(leader_client, method).return_value = True
    project = _generate_project()
    args = (
        (db, project) if method == "create_project" else (db, "project-name", project)
    )

    result = getattr(projects_follower, method)(*args, wait_for_completion=False)

    assert result == (None, True)


@pytest.mark.parametrize("field", ["source", "description", "owner"])
def test_store_project_field_at_max_length(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
    field: str,
):
    max_length = getattr(framework.db.sqldb.models.Project, field).type.max_length
    max_value = "a" * max_length
    project = _generate_project()
    setattr(project.spec, field, max_value)
    stored_project, _ = projects_follower.store_project(
        db, project.metadata.name, project
    )
    assert getattr(stored_project.spec, field) == max_value


@pytest.mark.parametrize("field", ["source", "description", "owner"])
def test_store_project_field_too_long_is_rejected(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
    field: str,
):
    # A project text field longer than its VARCHAR(255) column used to reach the DB and fail with a 500.
    # Each such field must be rejected with a 400 (MLRunInvalidArgumentError) before the write.
    max_length = getattr(framework.db.sqldb.models.Project, field).type.max_length
    too_long_value = "a" * (max_length + 1)
    project = _generate_project()
    setattr(project.spec, field, too_long_value)
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        projects_follower.store_project(db, project.metadata.name, project)


@pytest.mark.parametrize("write_path", ["create", "store", "patch"])
def test_project_over_long_field_rejected_on_all_write_paths(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
    write_path: str,
):
    # Every API write path must reject an over-long field before the write.
    max_length = framework.db.sqldb.models.Project.source.type.max_length
    too_long_source = "a" * (max_length + 1)

    if write_path == "create":
        project = _generate_project()
        project.spec.source = too_long_source
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
            projects_follower.create_project(db, project)
    elif write_path == "store":
        project = _generate_project()
        project.spec.source = too_long_source
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
            projects_follower.store_project(db, project.metadata.name, project)
    else:
        # patch an existing, valid project with an over-long source
        project = _generate_project()
        projects_follower.store_project(db, project.metadata.name, project)
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
            projects_follower.patch_project(
                db, project.metadata.name, {"spec": {"source": too_long_source}}
            )


def test_delete_project(
    db: sqlalchemy.orm.Session,
    # k8s_secrets_mock fixture uses the client fixture which intializes the project member so must be declared
    # before the projects follower
    k8s_secrets_mock: services.api.tests.unit.conftest.APIK8sSecretsMock,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project()
    projects_follower.create_project(db, project)
    _assert_project_in_follower(db, projects_follower, project)
    framework.utils.singletons.db.get_db().verify_project_has_no_related_resources = (
        unittest.mock.Mock(return_value=None)
    )
    projects_follower.delete_project(
        db,
        project.metadata.name,
    )
    _assert_project_not_in_follower(db, projects_follower, project.metadata.name)

    # make sure another delete doesn't fail
    projects_follower.delete_project(
        db,
        project.metadata.name,
    )


def test_get_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project()
    projects_follower.create_project(
        db,
        project,
    )
    # this functions uses get_project to assert, second assert will verify we're raising not found error
    _assert_project_in_follower(db, projects_follower, project)
    _assert_project_not_in_follower(db, projects_follower, "name-doesnt-exist")


def test_get_project_owner(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    owner = "some-username"
    owner_access_key = "some-access-key"
    nop_leader.project_owner_access_key = owner_access_key
    project = _generate_project(owner=owner)
    projects_follower.create_project(
        db,
        project,
    )
    project_owner = projects_follower.get_project_owner(db, project.metadata.name)
    assert project_owner.username == owner
    assert project_owner.access_key == owner_access_key


def test_list_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    owner = "project-owner"
    project = _generate_project(name="name-1", owner=owner)
    archived_project = _generate_project(
        name="name-2",
        desired_state=mlrun.common.schemas.ProjectDesiredState.archived,
        state=mlrun.common.schemas.ProjectState.archived,
        owner=owner,
    )
    label_key = "key"
    label_value = "value"
    labeled_project = _generate_project(name="name-3", labels={label_key: label_value})
    archived_and_labeled_project = _generate_project(
        name="name-4",
        desired_state=mlrun.common.schemas.ProjectDesiredState.archived,
        state=mlrun.common.schemas.ProjectState.archived,
        labels={label_key: label_value},
    )
    all_projects = {
        _project.metadata.name: _project
        for _project in [
            project,
            archived_project,
            labeled_project,
            archived_and_labeled_project,
        ]
    }
    for _project in all_projects.values():
        projects_follower.create_project(
            db,
            _project,
        )
    # list all
    _assert_list_projects(db, projects_follower, list(all_projects.values()))

    # list archived
    _assert_list_projects(
        db,
        projects_follower,
        [archived_project, archived_and_labeled_project],
        state=mlrun.common.schemas.ProjectState.archived,
    )

    # list by owner
    _assert_list_projects(
        db,
        projects_follower,
        [project, archived_project],
        owner=owner,
    )

    # list specific names only
    _assert_list_projects(
        db,
        projects_follower,
        [archived_project, labeled_project],
        names=[archived_project.metadata.name, labeled_project.metadata.name],
    )

    # list no valid names
    _assert_list_projects(
        db,
        projects_follower,
        [],
        names=[],
    )

    # list labeled - key existence
    _assert_list_projects(
        db,
        projects_follower,
        [labeled_project, archived_and_labeled_project],
        labels=[label_key],
    )

    # list labeled - key value match
    _assert_list_projects(
        db,
        projects_follower,
        [labeled_project, archived_and_labeled_project],
        labels=[f"{label_key}={label_value}"],
    )

    # list labeled - key value match and key existence
    _assert_list_projects(
        db,
        projects_follower,
        [labeled_project, archived_and_labeled_project],
        labels=[f"{label_key}={label_value}", label_key],
    )

    # list labeled - key value match and key existence
    _assert_list_projects(
        db,
        projects_follower,
        [labeled_project, archived_and_labeled_project],
        labels=[f"{label_key}={label_value}", label_key],
    )

    # list labeled and archived - key value match and key existence
    _assert_list_projects(
        db,
        projects_follower,
        [archived_and_labeled_project],
        state=mlrun.common.schemas.ProjectState.archived,
        labels=[f"{label_key}={label_value}", label_key],
    )


@pytest.mark.asyncio
async def test_list_project_summaries(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project(name="name-1")
    project_summary = mlrun.common.schemas.ProjectSummary(
        name=project.metadata.name,
        files_count=4,
        feature_sets_count=5,
        models_count=6,
        runs_failed_recent_count=7,
        runs_running_count=8,
        distinct_schedules_count=1,
        runs_completed_recent_count=9,
        pipelines_running_count=2,
        distinct_scheduled_jobs_pending_count=3,
        distinct_scheduled_pipelines_pending_count=4,
    )
    created_project, _ = projects_follower.store_project(
        db,
        project.metadata.name,
        project,
    )
    framework.utils.singletons.db.get_db().refresh_project_summaries(
        db, [project_summary]
    )
    project_summaries = await projects_follower.list_project_summaries(db)
    assert len(project_summaries.project_summaries) == 1

    db_project_summary = project_summaries.project_summaries[0].dict()

    # cannot compare exact datetime objects, so assert that the difference from now is less than 10 seconds
    # and then remove the updated field for comparison.
    assert datetime.datetime.now(tz=datetime.UTC) - db_project_summary[
        "updated"
    ] < datetime.timedelta(seconds=10)
    db_project_summary["updated"] = None
    assert (
        deepdiff.DeepDiff(
            db_project_summary,
            project_summary.dict(),
            ignore_order=True,
        )
        == {}
    )


@pytest.mark.asyncio
async def test_list_project_summaries_fails_to_list_pipeline_runs(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project_name = "project-name"
    project_creation_time = mlrun.utils.datetime_now()
    project = _generate_project(name=project_name)
    framework.utils.singletons.db.get_db().list_projects = unittest.mock.Mock(
        return_value=mlrun.common.schemas.ProjectsOutput(
            projects=[(project_name, project_creation_time)]
        )
    )
    services.api.crud.projects.Projects()._list_pipelines = unittest.mock.Mock(
        side_effect=mlrun.errors.MLRunNotFoundError("not found")
    )
    created_project, _ = projects_follower.store_project(
        db,
        project_name,
        project,
    )

    # Resolve the function's return type hints to discover how many counter dicts are expected.
    hints = get_type_hints(
        framework.utils.singletons.db.get_db().get_project_resources_counters
    )
    # Retrieve the resolved return type (a fixed-length Tuple of dict[str,int] entries),
    # defaulting to an empty tuple if the annotation is missing
    ret_ann = hints.get("return", tuple())

    # Mock get_project_resources_counters to return a tuple with one dict per annotated slot,
    # where each dict maps the project_name to its sequential index (0..N-1)
    framework.utils.singletons.db.get_db().get_project_resources_counters = (
        unittest.mock.AsyncMock(
            return_value=tuple({project_name: i} for i in range(len(get_args(ret_ann))))
        )
    )
    await services.api.crud.Projects().refresh_project_resources_counters_cache(db)
    project_summaries = await projects_follower.list_project_summaries(db)
    assert len(project_summaries.project_summaries) == 1
    assert project_summaries.project_summaries[0].name == project_name
    assert project_summaries.project_summaries[0].pipelines_running_count == 0
    assert project_summaries.project_summaries[0].files_count == 0


def test_list_project_leader_format(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project(name="name-1")
    framework.utils.singletons.db.get_db().list_projects = unittest.mock.Mock(
        return_value=mlrun.common.schemas.ProjectsOutput(projects=[project])
    )
    projects = projects_follower.list_projects(
        db,
        format_=mlrun.common.formatters.ProjectFormat.leader,
        auth_info=mlrun.common.schemas.AuthInfo(
            projects_role=mlrun.common.schemas.ProjectsRole.nop
        ),
    )
    assert (
        deepdiff.DeepDiff(
            projects.projects[0].data,
            project.dict(),
            ignore_order=True,
        )
        == {}
    )


def _assert_list_projects(
    db_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    expected_projects: list[mlrun.common.schemas.Project],
    **kwargs,
):
    projects = projects_follower.list_projects(db_session, **kwargs)
    assert len(projects.projects) == len(expected_projects)
    expected_projects_map = {
        _project.metadata.name: _project for _project in expected_projects
    }
    for project in projects.projects:
        _assert_projects_equal(project, expected_projects_map[project.metadata.name])

    # assert again - with name only format
    projects = projects_follower.list_projects(
        db_session, format_=mlrun.common.formatters.ProjectFormat.name_only, **kwargs
    )
    assert len(projects.projects) == len(expected_projects)
    assert (
        deepdiff.DeepDiff(
            projects.projects,
            list(expected_projects_map.keys()),
            ignore_order=True,
        )
        == {}
    )


@pytest.mark.asyncio
async def test_initialize_with_orca_leader(monkeypatch):
    # start() registers the followers-sync trigger as a periodic function (see
    # _start_periodic_followers_sync_trigger). This test runs as chief (the default role), so
    # it exercises the direct-trigger path.
    monkeypatch.setattr(
        framework.utils.clients.orca.v1.Client,
        "trigger_followers_sync",
        lambda self: None,
    )
    monkeypatch.setattr(mlrun.mlconf.httpdb.projects, "leader", "orca")
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.projects, "periodic_sync_interval", "0 seconds"
    )
    monkeypatch.setattr(mlrun.mlconf, "orca_api_url", "http://orca-api-url:8080")
    projects_follower = framework.utils.projects.follower.Member()
    projects_follower.initialize()
    assert isinstance(
        projects_follower._leader_client, framework.utils.clients.orca.v1.Client
    )
    assert not projects_follower._followers_sync_ready.is_set()
    projects_follower.start()
    # the mocked trigger_followers_sync succeeds immediately, so the periodic function's first
    # (immediate) run should flip this ready.
    for _ in range(50):
        if projects_follower._followers_sync_ready.is_set():
            break
        await asyncio.sleep(0.01)
    assert projects_follower._followers_sync_ready.is_set()
    projects_follower.shutdown()


@pytest.mark.asyncio
async def test_initialize_with_orca_leader_worker_delegates_to_chief(monkeypatch):
    # A worker must never trigger its own sweep against Orca - only ask the chief.
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.clusterization,
        "role",
        mlrun.common.schemas.ClusterizationRole.worker,
    )
    monkeypatch.setattr(mlrun.mlconf.httpdb.projects, "leader", "orca")
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.projects, "periodic_sync_interval", "0 seconds"
    )
    monkeypatch.setattr(mlrun.mlconf, "orca_api_url", "http://orca-api-url:8080")
    trigger_calls = {"n": 0}
    monkeypatch.setattr(
        framework.utils.clients.orca.v1.Client,
        "trigger_followers_sync",
        lambda self: trigger_calls.__setitem__("n", trigger_calls["n"] + 1),
    )
    monkeypatch.setattr(
        framework.utils.clients.chief.Client,
        "is_followers_sync_ready",
        unittest.mock.AsyncMock(return_value=True),
    )
    projects_follower = framework.utils.projects.follower.Member()
    projects_follower.initialize()
    projects_follower.start()
    for _ in range(50):
        if projects_follower._followers_sync_ready.is_set():
            break
        await asyncio.sleep(0.01)
    assert projects_follower._followers_sync_ready.is_set()
    assert trigger_calls["n"] == 0, (
        "a worker must never trigger its own sweep against Orca"
    )
    projects_follower.shutdown()


def test_initialize_with_orca_leader_requires_api_url(monkeypatch):
    monkeypatch.setattr(mlrun.mlconf.httpdb.projects, "leader", "orca")
    monkeypatch.setattr(mlrun.mlconf, "orca_api_url", "")
    projects_follower = framework.utils.projects.follower.Member()
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        projects_follower.initialize()


def test_followers_sync_ready_set_immediately_for_non_orca_leader(
    projects_follower: framework.utils.projects.follower.Member,
):
    # the `projects_follower` fixture uses leader="nop" - there is no leader-driven startup
    # sweep for this leader kind, so nothing should ever block on it.
    assert projects_follower._followers_sync_ready.is_set()


def test_trigger_followers_sync_sets_ready_and_cancels_on_success(monkeypatch):
    calls = {"n": 0}

    class SucceedingLeaderClient:
        def trigger_followers_sync(self):
            calls["n"] += 1

    cancel_calls = []
    monkeypatch.setattr(
        framework.utils.periodic,
        "cancel_periodic_function",
        lambda name: cancel_calls.append(name),
    )
    member = object.__new__(framework.utils.projects.follower.Member)
    member._followers_sync_ready = threading.Event()
    member._leader_client = SucceedingLeaderClient()

    member._trigger_followers_sync()

    assert calls["n"] == 1
    assert member._followers_sync_ready.is_set()
    assert cancel_calls == ["_trigger_followers_sync"]


def test_trigger_followers_sync_leaves_pending_on_failure(monkeypatch):
    # Backoff-with-logging on failure is delegated entirely to
    # framework.utils.periodic.run_function_periodically's wrapper: this function must simply
    # let the exception propagate (not swallow/retry it itself) and must not flip readiness.
    class FlakyLeaderClient:
        def trigger_followers_sync(self):
            raise RuntimeError("transient failure")

    member = object.__new__(framework.utils.projects.follower.Member)
    member._followers_sync_ready = threading.Event()
    member._leader_client = FlakyLeaderClient()

    with pytest.raises(RuntimeError, match="transient failure"):
        member._trigger_followers_sync()

    assert not member._followers_sync_ready.is_set()


@pytest.mark.asyncio
async def test_wait_for_chief_followers_sync_sets_ready_and_cancels_when_ready(
    monkeypatch,
):
    class ReadyChiefClient:
        async def is_followers_sync_ready(self):
            return True

    monkeypatch.setattr(
        framework.utils.clients.chief.Client, "__new__", lambda cls: ReadyChiefClient()
    )
    cancel_calls = []
    monkeypatch.setattr(
        framework.utils.periodic,
        "cancel_periodic_function",
        lambda name: cancel_calls.append(name),
    )
    member = object.__new__(framework.utils.projects.follower.Member)
    member._followers_sync_ready = threading.Event()

    await member._wait_for_chief_followers_sync()

    assert member._followers_sync_ready.is_set()
    assert cancel_calls == ["_wait_for_chief_followers_sync"]


@pytest.mark.asyncio
async def test_wait_for_chief_followers_sync_stays_pending_when_chief_not_ready(
    monkeypatch,
):
    class NotReadyChiefClient:
        async def is_followers_sync_ready(self):
            return False

    monkeypatch.setattr(
        framework.utils.clients.chief.Client,
        "__new__",
        lambda cls: NotReadyChiefClient(),
    )
    member = object.__new__(framework.utils.projects.follower.Member)
    member._followers_sync_ready = threading.Event()

    await member._wait_for_chief_followers_sync()

    assert not member._followers_sync_ready.is_set()


def test_is_followers_sync_ready_reflects_event(
    projects_follower: framework.utils.projects.follower.Member,
):
    assert projects_follower.is_followers_sync_ready() is True
    projects_follower._followers_sync_ready.clear()
    assert projects_follower.is_followers_sync_ready() is False
    projects_follower._followers_sync_ready.set()


def test_ensure_project_open_for_resource_creation_blocks_while_startup_sync_pending(
    projects_follower: framework.utils.projects.follower.Member,
):
    projects_follower._followers_sync_ready.clear()
    try:
        with pytest.raises(mlrun.errors.MLRunPreconditionFailedError):
            projects_follower.ensure_project_open_for_resource_creation(
                None, "some-project"
            )
    finally:
        projects_follower._followers_sync_ready.set()


@pytest.mark.parametrize(
    "state",
    [
        mlrun.common.schemas.ProjectState.creating,
        mlrun.common.schemas.ProjectState.deleting,
    ],
)
def test_ensure_project_open_for_resource_creation_blocks_non_online_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
    state,
):
    project = _generate_project(state=state)
    projects_follower.create_project(db, project)
    with pytest.raises(mlrun.errors.MLRunPreconditionFailedError):
        projects_follower.ensure_project_open_for_resource_creation(
            db, project.metadata.name
        )


def test_ensure_project_open_for_resource_creation_allows_online_project(
    db: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    nop_leader: framework.utils.projects.remotes.leader.Member,
):
    project = _generate_project(state=mlrun.common.schemas.ProjectState.online)
    projects_follower.create_project(db, project)
    projects_follower.ensure_project_open_for_resource_creation(
        db, project.metadata.name
    )  # must not raise


def test_ensure_project_open_for_resource_creation_allows_unset_state(
    projects_follower: framework.utils.projects.follower.Member,
    monkeypatch,
):
    # a project with no recorded state (pre-dates the 2PC follower interface) is treated as
    # online, not blocked.
    legacy_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="legacy-project"),
        spec=mlrun.common.schemas.ProjectSpec(),
        status=mlrun.common.schemas.ProjectStatus(state=None),
    )
    monkeypatch.setattr(
        projects_follower, "get_project", lambda *args, **kwargs: legacy_project
    )
    projects_follower.ensure_project_open_for_resource_creation(
        None, "legacy-project"
    )  # must not raise


def _generate_project(
    name="project-name",
    description="some description",
    desired_state=mlrun.common.schemas.ProjectDesiredState.online,
    state=mlrun.common.schemas.ProjectState.online,
    labels: dict | None = None,
    owner="some-owner",
):
    return mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=name, labels=labels),
        spec=mlrun.common.schemas.ProjectSpec(
            description=description,
            desired_state=desired_state,
            owner=owner,
        ),
        status=mlrun.common.schemas.ProjectStatus(
            state=state,
        ),
    )


def _mock_orca_leader(
    projects_follower: framework.utils.projects.follower.Member,
) -> unittest.mock.MagicMock:
    projects_follower._leader_name = "orca"
    projects_follower._leader_client = unittest.mock.MagicMock(
        spec=framework.utils.clients.orca.v1.Client
    )
    return projects_follower._leader_client


def _assert_projects_equal(project_1, project_2):
    exclude = {"metadata": {"created"}, "status": {"state"}}
    assert (
        deepdiff.DeepDiff(
            project_1.dict(exclude=exclude),
            project_2.dict(exclude=exclude),
            ignore_order=True,
        )
        == {}
    )
    assert mlrun.common.schemas.ProjectState(
        project_1.status.state
    ) == mlrun.common.schemas.ProjectState(project_2.status.state)


def _assert_project_not_in_follower(
    db_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    project_name: str,
):
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        projects_follower.get_project(db_session, project_name)


def _assert_project_in_follower(
    db_session: sqlalchemy.orm.Session,
    projects_follower: framework.utils.projects.follower.Member,
    project: mlrun.common.schemas.Project,
):
    follower_project = projects_follower.get_project(db_session, project.metadata.name)
    _assert_projects_equal(project, follower_project)

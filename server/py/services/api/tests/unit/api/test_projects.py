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

import collections.abc
import copy
import datetime
import http
import json.decoder
import os
import unittest.mock
from http import HTTPStatus
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import deepdiff
import fastapi.testclient
import kubernetes.client
import mergedeep
import pytest
import sqlalchemy.orm
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import mlrun.artifacts.dataset
import mlrun.artifacts.model
import mlrun.common.constants as mlrun_constants
import mlrun.common.formatters
import mlrun.common.runtimes.constants
import mlrun.common.schemas
import mlrun.common.types
import mlrun.errors
import mlrun_pipelines.common.models
from mlrun.artifacts import Artifact
from mlrun.common.schemas.background_task import BackGroundTaskLabel
from mlrun.common.schemas.model_monitoring import EndpointType, ModelMonitoringAppLabel

import framework.api.utils
import framework.utils.auth.verifier
import framework.utils.background_tasks
import framework.utils.clients.log_collector
import framework.utils.projects.follower
import framework.utils.singletons.db
import framework.utils.singletons.k8s
import framework.utils.singletons.project_member
import services.alerts.crud
import services.api.api.endpoints.projects as projects_endpoints
import services.api.api.endpoints.projects_v2 as projects_v2_endpoints
import services.api.crud
import services.api.tests.unit.conftest
import services.api.tests.unit.utils.clients.test_log_collector
import services.api.utils.singletons.scheduler
from framework.db.sqldb.models import (
    ArtifactV2,
    Entity,
    Feature,
    FeatureSet,
    FeatureVector,
    Function,
    ModelEndpoint,
    Project,
    Run,
    Schedule,
    _classes,
)
from services.api.daemon import daemon

ORIGINAL_VERSIONED_API_PREFIX = daemon.service.base_versioned_service_prefix
FUNCTIONS_API = "projects/{project}/functions/{name}"
LIST_FUNCTION_API = "projects/{project}/functions"
PERMISSIONS_PROJECT_NAME = "permissions-project"


@pytest.fixture(params=["leader", "follower"])
def project_member_mode(request, db: Session) -> str:
    if request.param == "follower":
        mlrun.mlconf.httpdb.projects.leader = "nop"
        framework.utils.singletons.project_member.initialize_project_member()
        framework.utils.singletons.project_member.get_project_member()._leader_client.db_session = db
    elif request.param == "leader":
        mlrun.mlconf.httpdb.projects.leader = "mlrun"
        framework.utils.singletons.project_member.initialize_project_member()
    else:
        raise NotImplementedError(
            f"Provided project member mode is not supported. mode={request.param}"
        )
    yield request.param


def test_redirection_from_worker_to_chief_delete_project(
    db: sqlalchemy.orm.Session, client: fastapi.testclient.TestClient, httpserver
):
    mlrun.mlconf.httpdb.clusterization.role = "worker"
    project_name = "test-project"
    _create_project(client, project_name)

    endpoint = f"projects/{project_name}"
    for strategy in mlrun.common.schemas.DeletionStrategy:
        headers = {"x-mlrun-deletion-strategy": strategy.value}
        for test_case in [
            # deleting schedule failed for unknown reason
            {
                "expected_status": http.HTTPStatus.INTERNAL_SERVER_ERROR.value,
                "expected_body": {"detail": {"reason": "Unknown error"}},
            },
            # deleting project accepted and is running in background (in follower mode, forwarding request to leader)
            {
                "expected_status": http.HTTPStatus.ACCEPTED.value,
                "expected_body": {},
            },
            # received request from leader and succeeded deleting
            {
                "expected_status": http.HTTPStatus.NO_CONTENT.value,
                "expected_body": "",
            },
            {
                "expected_status": http.HTTPStatus.PRECONDITION_FAILED.value,
                "expected_body": {
                    "detail": {
                        "reason": f"Project {project_name} can not be deleted since related resources found: x"
                    }
                },
            },
        ]:
            expected_status = test_case.get("expected_status")
            expected_response = test_case.get("expected_body")

            httpserver.expect_ordered_request(
                f"{ORIGINAL_VERSIONED_API_PREFIX}/{endpoint}", method="DELETE"
            ).respond_with_json(expected_response, status=expected_status)
            url = httpserver.url_for("")
            mlrun.mlconf.httpdb.clusterization.chief.url = url
            response = client.delete(endpoint, headers=headers)
            assert response.status_code == expected_status
            try:
                assert response.json() == expected_response
            except json.decoder.JSONDecodeError:
                # NO_CONTENT response doesn't return json serializable response
                assert response.text == expected_response


def test_create_project_failure_already_exists(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    name = f"prj-{uuid4().hex}"
    project = _create_project(client, name)

    # create again
    response = client.post("projects", json=project.dict())
    assert response.status_code == HTTPStatus.CONFLICT.value


def test_get_non_existing_project(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    """
    At first we were doing auth before get - which caused get on non existing project to return unauthorized instead of
    not found - which "ruined" the `mlrun.get_or_create_project` logic - so adding a specific test to verify it works
    """
    project = "does-not-exist"
    framework.utils.auth.verifier.AuthVerifier().query_project_permissions = (
        unittest.mock.AsyncMock(side_effect=mlrun.errors.MLRunUnauthorizedError("bla"))
    )
    response = client.get(f"projects/{project}")
    assert response.status_code == HTTPStatus.NOT_FOUND.value


@pytest.mark.asyncio
async def test_project_permissions_create_when_missing(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify create permissions are required for missing projects."""
    auth_info = mlrun.common.schemas.AuthInfo()
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    query_global = AsyncMock()
    resource_type = mlrun.common.schemas.AuthorizationResourceTypes.project_global
    action = mlrun.common.schemas.AuthorizationAction.create
    auth_mode = mlrun.common.types.AuthenticationMode.IGUAZIO_V4
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(
        auth_verifier, "query_global_resource_permissions", query_global
    )
    monkeypatch.setattr(mlrun.mlconf.httpdb.authentication, "mode", auth_mode)
    project_member = framework.utils.singletons.project_member.get_project_member()
    not_found_error = mlrun.errors.MLRunNotFoundError("Project missing")
    monkeypatch.setattr(
        project_member, "get_project", Mock(side_effect=not_found_error)
    )
    await projects_endpoints._ensure_project_create_or_update_permissions(
        db, PERMISSIONS_PROJECT_NAME, auth_info
    )
    query_project.assert_not_awaited()
    query_global.assert_awaited_once_with(resource_type, action, auth_info)


@pytest.mark.asyncio
async def test_project_permissions_update_when_exists(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify update permissions are required for existing projects."""
    auth_info = mlrun.common.schemas.AuthInfo()
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    query_global = AsyncMock()
    action = mlrun.common.schemas.AuthorizationAction.update
    project_name = PERMISSIONS_PROJECT_NAME
    auth_mode = mlrun.common.types.AuthenticationMode.IGUAZIO_V4
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(
        auth_verifier, "query_global_resource_permissions", query_global
    )
    monkeypatch.setattr(mlrun.mlconf.httpdb.authentication, "mode", auth_mode)
    project_member = framework.utils.singletons.project_member.get_project_member()
    existing_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=project_name)
    )
    monkeypatch.setattr(
        project_member, "get_project", Mock(return_value=existing_project)
    )

    await projects_endpoints._ensure_project_create_or_update_permissions(
        db, project_name, auth_info
    )
    query_project.assert_awaited_once_with(project_name, action, auth_info)
    query_global.assert_not_awaited()


@pytest.mark.asyncio
async def test_project_permissions_owner_short_circuits_opa_check(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the requester is the project owner, skip OPA and populate the owner cache."""
    project_name = PERMISSIONS_PROJECT_NAME
    owner_username = "project-owner"
    auth_info = mlrun.common.schemas.AuthInfo(username=owner_username)
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    add_allowed = Mock()
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(auth_verifier, "add_allowed_project_for_owner", add_allowed)
    existing_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
        spec=mlrun.common.schemas.ProjectSpec(owner=owner_username),
    )
    project_member = framework.utils.singletons.project_member.get_project_member()
    monkeypatch.setattr(
        project_member, "get_project", Mock(return_value=existing_project)
    )

    await projects_endpoints._ensure_project_create_or_update_permissions(
        db, project_name, auth_info
    )

    add_allowed.assert_called_once_with(project_name, auth_info)
    query_project.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_project_owner_short_circuits_opa_check(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the requester owns the project, GET /projects/{name} skips OPA and primes the owner cache."""
    project_name = PERMISSIONS_PROJECT_NAME
    owner_username = "project-owner"
    auth_info = mlrun.common.schemas.AuthInfo(username=owner_username)
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    add_allowed = Mock()
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(auth_verifier, "add_allowed_project_for_owner", add_allowed)
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.authentication,
        "mode",
        mlrun.common.types.AuthenticationMode.IGUAZIO_V4,
    )
    existing_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
        spec=mlrun.common.schemas.ProjectSpec(owner=owner_username),
    )
    project_member = framework.utils.singletons.project_member.get_project_member()
    monkeypatch.setattr(
        project_member, "get_project", Mock(return_value=existing_project)
    )

    returned = await projects_endpoints.get_project(
        name=project_name,
        format_=mlrun.common.formatters.ProjectFormat.full,
        db_session=db,
        auth_info=auth_info,
    )

    assert returned is existing_project
    add_allowed.assert_called_once_with(project_name, auth_info)
    query_project.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_project_non_owner_falls_back_to_opa(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the requester is not the project owner, GET /projects/{name} queries OPA as before."""
    project_name = PERMISSIONS_PROJECT_NAME
    auth_info = mlrun.common.schemas.AuthInfo(username="not-the-owner")
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    add_allowed = Mock()
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(auth_verifier, "add_allowed_project_for_owner", add_allowed)
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.authentication,
        "mode",
        mlrun.common.types.AuthenticationMode.IGUAZIO_V4,
    )
    existing_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
        spec=mlrun.common.schemas.ProjectSpec(owner="someone-else"),
    )
    project_member = framework.utils.singletons.project_member.get_project_member()
    monkeypatch.setattr(
        project_member, "get_project", Mock(return_value=existing_project)
    )

    returned = await projects_endpoints.get_project(
        name=project_name,
        format_=mlrun.common.formatters.ProjectFormat.full,
        db_session=db,
        auth_info=auth_info,
    )

    assert returned is existing_project
    add_allowed.assert_not_called()
    query_project.assert_awaited_once_with(
        project_name,
        mlrun.common.schemas.AuthorizationAction.read,
        auth_info,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch_body, expect_mgmt_check, expect_regular_check",
    [
        ({"spec": {"owner": "new_owner"}}, True, False),
        ({"spec": {"description": "updated"}}, False, True),
        ({"spec": {"owner": "new_owner", "description": "updated"}}, True, True),
        ({"metadata": {"labels": {"key": "val"}}}, False, True),
        ({}, False, True),
    ],
)
async def test_project_permissions_patch_owner_routing(
    monkeypatch: pytest.MonkeyPatch,
    patch_body: dict,
    expect_mgmt_check: bool,
    expect_regular_check: bool,
) -> None:
    """Verify the correct permission checks are invoked based on patch contents."""
    auth_info = mlrun.common.schemas.AuthInfo()
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    query_resource = AsyncMock()
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(
        auth_verifier, "query_project_resource_permissions", query_resource
    )

    await projects_endpoints._verify_patch_project_permissions(
        PERMISSIONS_PROJECT_NAME, patch_body, auth_info
    )

    if expect_mgmt_check:
        query_resource.assert_awaited_once_with(
            mlrun.common.schemas.AuthorizationResourceTypes.project_owner,
            PERMISSIONS_PROJECT_NAME,
            "",
            mlrun.common.schemas.AuthorizationAction.update,
            auth_info,
            resource_namespace=mlrun.common.schemas.AuthorizationResourceNamespace.mgmt,
        )
    else:
        query_resource.assert_not_awaited()

    if expect_regular_check:
        query_project.assert_awaited_once_with(
            PERMISSIONS_PROJECT_NAME,
            mlrun.common.schemas.AuthorizationAction.update,
            auth_info,
        )
    else:
        query_project.assert_not_awaited()


@pytest.mark.asyncio
async def test_project_permissions_patch_owner_denied(monkeypatch: pytest.MonkeyPatch):
    """When mgmt owner permission is denied, the endpoint should raise."""
    auth_info = mlrun.common.schemas.AuthInfo()
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    monkeypatch.setattr(
        auth_verifier,
        "query_project_resource_permissions",
        AsyncMock(
            side_effect=mlrun.errors.MLRunAccessDeniedError(
                "Not allowed to update owner"
            )
        ),
    )

    with pytest.raises(mlrun.errors.MLRunAccessDeniedError):
        await projects_endpoints._verify_patch_project_permissions(
            PERMISSIONS_PROJECT_NAME,
            {"spec": {"owner": "new_owner"}},
            auth_info,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_owner, expect_mgmt_check",
    [
        # Reassigning to a different user -> mgmt owner-update permission required.
        ("new-owner", True),
        # No owner in the body -> no owner change intended (stored owner preserved
        # downstream), so no mgmt check.
        (None, False),
        # Body echoes the current owner -> no-op, so no mgmt check.
        ("current-owner", False),
    ],
)
async def test_store_project_permissions_owner_reassignment_routing(
    db: Session,
    monkeypatch: pytest.MonkeyPatch,
    requested_owner: str | None,
    expect_mgmt_check: bool,
) -> None:
    """A PUT that reassigns the owner to a different user requires the mgmt owner-update permission."""
    project_name = PERMISSIONS_PROJECT_NAME
    stored_owner = "current-owner"
    # Requester is not the owner, so the regular update-permission path is taken
    # regardless of the owner routing.
    auth_info = mlrun.common.schemas.AuthInfo(username="requester")
    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project = AsyncMock()
    query_resource = AsyncMock()
    monkeypatch.setattr(auth_verifier, "query_project_permissions", query_project)
    monkeypatch.setattr(
        auth_verifier, "query_project_resource_permissions", query_resource
    )
    existing_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
        spec=mlrun.common.schemas.ProjectSpec(owner=stored_owner),
    )
    project_member = framework.utils.singletons.project_member.get_project_member()
    monkeypatch.setattr(
        project_member, "get_project", Mock(return_value=existing_project)
    )
    requested_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
        spec=mlrun.common.schemas.ProjectSpec(owner=requested_owner),
    )

    await projects_endpoints._ensure_project_create_or_update_permissions(
        db, project_name, auth_info, requested_project=requested_project
    )

    # Regular update permission is always required for a non-owner requester.
    query_project.assert_awaited_once_with(
        project_name,
        mlrun.common.schemas.AuthorizationAction.update,
        auth_info,
    )
    if expect_mgmt_check:
        query_resource.assert_awaited_once_with(
            mlrun.common.schemas.AuthorizationResourceTypes.project_owner,
            project_name,
            "",
            mlrun.common.schemas.AuthorizationAction.update,
            auth_info,
            resource_namespace=mlrun.common.schemas.AuthorizationResourceNamespace.mgmt,
        )
    else:
        query_resource.assert_not_awaited()


@pytest.fixture()
def mock_process_model_monitoring_secret() -> collections.abc.Iterator[None]:
    with unittest.mock.patch(
        "services.api.api.endpoints.nuclio.process_model_monitoring_secret",
        return_value="some_access_key",
    ):
        yield


@pytest.mark.usefixtures("mock_process_model_monitoring_secret")
@pytest.mark.parametrize(
    "api_version,successful_delete_response_code",
    [("v1", HTTPStatus.NO_CONTENT.value), ("v2", HTTPStatus.ACCEPTED.value)],
)
def test_delete_project_with_resources(
    db: Session,
    unversioned_client: TestClient,
    mocked_k8s_helper,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
    project_member_mode: str,
    api_version: str,
    successful_delete_response_code: int,
):
    def _send_delete_request_and_assert_response_code(
        deletion_strategy: mlrun.common.schemas.DeletionStrategy,
        expected_response_code: int,
    ):
        response = unversioned_client.delete(
            f"{api_version}/projects/{project_to_remove}",
            headers={
                mlrun.common.schemas.HeaderNames.deletion_strategy: deletion_strategy.value
            },
        )
        assert response.status_code == expected_response_code

    # need to set this to False, otherwise impl will try to delete k8s resources, and will need many more
    # mocks to overcome this.
    k8s_secrets_mock.set_is_running_in_k8s_cluster(False)
    mlrun.mlconf.namespace = "test-namespace"
    project_to_keep = "project-to-keep"
    project_to_remove = "project-to-remove"
    _create_resources_of_all_kinds(db, k8s_secrets_mock, project_to_keep)
    _create_resources_of_all_kinds(db, k8s_secrets_mock, project_to_remove)

    # populate alerts cache
    services.alerts.crud.alerts.Alerts().populate_caches(session=db)
    # list alerts and remember ids
    alert_ids_to_remove = [
        alert.id
        for alert in services.alerts.crud.Alerts().list_alerts(
            session=db,
            project=project_to_remove,
        )
    ]

    alert_ids_to_keep = [
        alert.id
        for alert in services.alerts.crud.Alerts().list_alerts(
            session=db,
            project=project_to_keep,
        )
    ]

    (
        project_to_keep_table_name_records_count_map_before_project_removal,
        project_to_keep_object_records_count_map_before_project_removal,
    ) = _assert_resources_in_project(
        db, k8s_secrets_mock, project_member_mode, project_to_keep
    )
    _assert_resources_in_project(
        db, k8s_secrets_mock, project_member_mode, project_to_remove
    )

    # deletion strategy - check - should fail because there are resources
    _send_delete_request_and_assert_response_code(
        mlrun.common.schemas.DeletionStrategy.check,
        HTTPStatus.PRECONDITION_FAILED.value,
    )

    # deletion strategy - restricted - should fail because there are resources
    _send_delete_request_and_assert_response_code(
        mlrun.common.schemas.DeletionStrategy.restricted,
        HTTPStatus.PRECONDITION_FAILED.value,
    )

    # deletion strategy - cascading - should succeed and remove all related resources
    # mock project configmaps
    k8s_helper = framework.utils.singletons.k8s.get_k8s_helper()

    def _list_configmaps(*args, **kwargs):
        label_selector = kwargs.get("label_selector")
        assert project_to_remove in label_selector
        return kubernetes.client.V1ConfigMapList(
            items=[
                kubernetes.client.V1ConfigMap(
                    metadata=kubernetes.client.V1ObjectMeta(
                        name=f"{project_to_remove}-configmap",
                    )
                )
            ]
        )

    k8s_helper.v1api.list_namespaced_config_map = unittest.mock.Mock(
        side_effect=_list_configmaps
    )
    k8s_helper.delete_configmap = unittest.mock.Mock()
    _send_delete_request_and_assert_response_code(
        mlrun.common.schemas.DeletionStrategy.cascading,
        successful_delete_response_code,
    )
    k8s_helper.delete_configmap.assert_called_once()

    (
        project_to_keep_table_name_records_count_map_after_project_removal,
        project_to_keep_object_records_count_map_after_project_removal,
    ) = _assert_resources_in_project(
        db, k8s_secrets_mock, project_member_mode, project_to_keep
    )
    _assert_resources_in_project(
        db,
        k8s_secrets_mock,
        project_member_mode,
        project_to_remove,
        assert_no_resources=True,
    )
    assert (
        deepdiff.DeepDiff(
            project_to_keep_object_records_count_map_before_project_removal,
            project_to_keep_object_records_count_map_after_project_removal,
            ignore_order=True,
        )
        == {}
    )
    assert (
        deepdiff.DeepDiff(
            project_to_keep_table_name_records_count_map_before_project_removal,
            project_to_keep_table_name_records_count_map_after_project_removal,
            ignore_order=True,
        )
        == {}
    )

    # check that alerts cache is cleaned up
    for alert_id in alert_ids_to_remove:
        assert (
            services.alerts.crud.Alerts()._get_alert_by_id_cached()(db, alert_id)
            is None
        )
        with pytest.raises(mlrun.errors.MLRunNotFoundError):
            assert services.alerts.crud.Alerts()._get_alert_state_cached()(db, alert_id)

    # check that alerts cache is not cleaned up
    for alert_id in alert_ids_to_keep:
        assert (
            services.alerts.crud.Alerts()._get_alert_by_id_cached()(db, alert_id)
            is not None
        )
        assert (
            services.alerts.crud.Alerts()._get_alert_state_cached()(db, alert_id)
            is not None
        )

    # check that event cache is removed for project_to_remove, and it isn't for project_to_keep
    project_to_keep_cached_events_count = 0
    for key, alert_ids in services.alerts.crud.events.Events()._cache.items():
        assert key[0] != project_to_remove
        if key[0] == project_to_keep:
            project_to_keep_cached_events_count += len(alert_ids)

    assert project_to_keep_cached_events_count == len(alert_ids_to_keep)

    # deletion strategy - check - should succeed cause no project
    _send_delete_request_and_assert_response_code(
        mlrun.common.schemas.DeletionStrategy.check,
        HTTPStatus.NO_CONTENT.value,
    )

    # deletion strategy - restricted - should succeed cause no project
    _send_delete_request_and_assert_response_code(
        mlrun.common.schemas.DeletionStrategy.restricted,
        HTTPStatus.NO_CONTENT.value,
    )


@pytest.mark.asyncio
async def test_only_iteration_zero_runs_are_counted(db: Session, client: TestClient):
    proj = "iter-filter-project"
    _create_project(client, proj)
    one_hour_ago = datetime.datetime.now() - datetime.timedelta(hours=1)

    # iter==0 (counted)
    _create_runs(client, proj, 2, mlrun.common.runtimes.constants.RunStates.running)
    _create_runs(
        client,
        proj,
        3,
        mlrun.common.runtimes.constants.RunStates.completed,
        one_hour_ago,
    )
    _create_runs(
        client, proj, 4, mlrun.common.runtimes.constants.RunStates.error, one_hour_ago
    )

    # iter>0 (ignored)
    _create_hyperparam_runs(
        client=client,
        project_name=proj,
        param_name="x",
        values=[1, 2, 3, 4, 5],
        state=mlrun.common.runtimes.constants.RunStates.running,
    )
    _create_hyperparam_runs(
        client=client,
        project_name=proj,
        param_name="x",
        values=[6, 7, 8, 9, 10, 11],
        state=mlrun.common.runtimes.constants.RunStates.completed,
        start_time=one_hour_ago,
    )
    _create_hyperparam_runs(
        client=client,
        project_name=proj,
        param_name="x",
        values=[12, 13, 14],
        state=mlrun.common.runtimes.constants.RunStates.aborted,
        start_time=one_hour_ago,
    )

    await services.api.crud.Projects().refresh_project_resources_counters_cache(db)
    summary = mlrun.common.schemas.ProjectSummary(
        **client.get(f"project-summaries/{proj}").json()
    )

    # each run created 3 instances
    assert summary.runs_running_count == 2 * 3
    assert summary.runs_completed_recent_count == 3 * 3
    assert summary.runs_failed_recent_count == 4 * 3


@pytest.mark.asyncio
async def test_list_and_get_project_summaries(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    # Create projects
    empty_project_name = "empty-project"
    _create_project(client, empty_project_name)
    _create_project(client, "project-with-resources")

    # Create resources for the second project
    project_name = "project-with-resources"

    # create files for the project
    files_count = 5
    _create_artifacts(
        client, project_name, files_count, mlrun.artifacts.PlotArtifact.kind
    )

    code_files_count = 3
    _create_artifacts(
        client, project_name, code_files_count, mlrun.artifacts.CodeArtifact.kind
    )
    files_count += code_files_count

    # create feature sets for the project
    feature_sets_count = 9
    _create_feature_sets(client, project_name, feature_sets_count)

    # create model endpoints for the project
    real_time_model_endpoint_count = 4
    batch_model_endpoints_count = 2
    _create_batch_and_real_time_model_endpoints(
        client,
        project_name,
        real_time_model_endpoint_count,
        batch_model_endpoints_count,
    )

    # create model monitoring functions for the project
    running_model_monitoring_functions = 6
    failed_model_monitoring_functions = 1
    _create_running_and_failed_model_monitoring_functions(
        client,
        project_name,
        running_model_monitoring_functions,
        failed_model_monitoring_functions,
    )

    # create model artifacts for the project
    models_count = 4
    _create_artifacts(
        client, project_name, models_count, mlrun.artifacts.model.ModelArtifact.kind
    )

    # create dataset artifacts for the project to make sure we're not mistakenly counting them
    _create_artifacts(
        client, project_name, 7, mlrun.artifacts.dataset.DatasetArtifact.kind
    )

    # create runs for the project
    running_runs_count = 5
    expected_running = running_runs_count * 3

    _create_runs(
        client,
        project_name,
        running_runs_count,
        mlrun.common.runtimes.constants.RunStates.running,
    )

    # create completed runs for the project to make sure we're not mistakenly counting them
    two_days_ago = datetime.datetime.now() - datetime.timedelta(hours=48)
    _create_runs(
        client,
        project_name,
        2,
        mlrun.common.runtimes.constants.RunStates.completed,
        two_days_ago,
    )

    # create completed runs for the project for less than 24 hours ago
    runs_completed_recent_count = 10
    expected_completed = runs_completed_recent_count * 3  # each run created 3 instances
    one_hour_ago = datetime.datetime.now() - datetime.timedelta(hours=1)
    _create_runs(
        client,
        project_name,
        runs_completed_recent_count,
        mlrun.common.runtimes.constants.RunStates.completed,
        one_hour_ago,
    )

    # create failed runs for the project for less than 24 hours ago
    recent_failed_runs_count = 6
    one_hour_ago = datetime.datetime.now() - datetime.timedelta(hours=1)
    _create_runs(
        client,
        project_name,
        recent_failed_runs_count,
        mlrun.common.runtimes.constants.RunStates.error,
        one_hour_ago,
    )

    # create aborted runs for the project for less than 24 hours ago - make sure we count them as well
    recent_aborted_runs_count = 6
    one_hour_ago = datetime.datetime.now() - datetime.timedelta(hours=1)
    _create_runs(
        client,
        project_name,
        recent_failed_runs_count,
        mlrun.common.runtimes.constants.RunStates.aborted,
        one_hour_ago,
    )
    expected_failed = (recent_failed_runs_count + recent_aborted_runs_count) * 3

    # create failed runs for the project for more than 24 hours ago to make sure we're not mistakenly counting them
    two_days_ago = datetime.datetime.now() - datetime.timedelta(hours=48)
    _create_runs(
        client,
        project_name,
        3,
        mlrun.common.runtimes.constants.RunStates.error,
        two_days_ago,
    )

    # mock pipelines for the project
    running_pipelines_count = _mock_pipelines(
        project_name,
    )

    # mock alert activations logic as it requires MySQL-specific logic not supported by SQLite.
    framework.utils.singletons.db.SQLDB._calculate_alert_activations_counters = (
        unittest.mock.Mock(
            return_value=(
                {},
                {},
                {},
                {},
            )
        )
    )
    await services.api.crud.Projects().refresh_project_resources_counters_cache(db)

    # list project summaries
    response = client.get("project-summaries")
    project_summaries_output = mlrun.common.schemas.ProjectSummariesOutput(
        **response.json()
    )
    for index, project_summary in enumerate(project_summaries_output.project_summaries):
        if project_summary.name == empty_project_name:
            _assert_project_summary(project_summary, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        elif project_summary.name == project_name:
            _assert_project_summary(
                project_summary,
                files_count,
                feature_sets_count,
                models_count,
                expected_completed,
                expected_failed,
                expected_running,
                running_pipelines_count,
                real_time_model_endpoint_count,
                batch_model_endpoints_count,
                running_model_monitoring_functions,
                failed_model_monitoring_functions,
            )
        else:
            pytest.fail(f"Unexpected project summary returned: {project_summary}")

    # get project summary
    response = client.get(f"project-summaries/{project_name}")
    project_summary = mlrun.common.schemas.ProjectSummary(**response.json())
    _assert_project_summary(
        project_summary,
        files_count,
        feature_sets_count,
        models_count,
        expected_completed,
        expected_failed,
        expected_running,
        running_pipelines_count,
        real_time_model_endpoint_count,
        batch_model_endpoints_count,
        running_model_monitoring_functions,
        failed_model_monitoring_functions,
    )


@pytest.mark.asyncio
async def test_list_project_summaries_different_installation_modes(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    """
    The list project summaries endpoint is used in our projects screen and tend to break in different installation modes
    """
    # create empty project
    empty_project_name = "empty-project"
    _create_project(client, empty_project_name)

    services.api.crud.Pipelines().list_pipelines = unittest.mock.Mock(
        return_value=(0, None, [])
    )

    # mock alert activations logic as it requires MySQL-specific logic not supported by SQLite.
    framework.utils.singletons.db.SQLDB._calculate_alert_activations_counters = (
        unittest.mock.Mock(
            return_value=(
                {},
                {},
                {},
                {},
            )
        )
    )
    # Enterprise installation configuration post 3.4.0
    mlrun.mlconf.igz_version = "3.6.0-b26.20210904121245"
    mlrun.mlconf.kfp_url = "https://somekfp-url.com"
    mlrun.mlconf.namespace = "default-tenant"

    await services.api.crud.Projects().refresh_project_resources_counters_cache(db)

    response = client.get("project-summaries")
    assert response.status_code == HTTPStatus.OK.value
    project_summaries_output = mlrun.common.schemas.ProjectSummariesOutput(
        **response.json()
    )
    _assert_project_summary(
        # accessing the zero index as there's only one project
        project_summaries_output.project_summaries[0],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )

    # Enterprise installation configuration pre 3.4.0
    mlrun.mlconf.igz_version = "3.2.0-b26.20210904121245"
    mlrun.mlconf.kfp_url = ""
    mlrun.mlconf.namespace = "default-tenant"

    response = client.get("project-summaries")
    assert response.status_code == HTTPStatus.OK.value
    project_summaries_output = mlrun.common.schemas.ProjectSummariesOutput(
        **response.json()
    )
    _assert_project_summary(
        # accessing the zero index as there's only one project
        project_summaries_output.project_summaries[0],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )

    # Kubernetes installation configuration (mlrun-kit)
    mlrun.mlconf.igz_version = ""
    mlrun.mlconf.kfp_url = ""
    mlrun.mlconf.namespace = "mlrun"

    response = client.get("project-summaries")
    assert response.status_code == HTTPStatus.OK.value
    project_summaries_output = mlrun.common.schemas.ProjectSummariesOutput(
        **response.json()
    )
    _assert_project_summary(
        # accessing the zero index as there's only one project
        project_summaries_output.project_summaries[0],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )

    # Docker installation configuration
    mlrun.mlconf.igz_version = ""
    mlrun.mlconf.kfp_url = ""
    mlrun.mlconf.namespace = ""

    response = client.get("project-summaries")
    assert response.status_code == HTTPStatus.OK.value
    project_summaries_output = mlrun.common.schemas.ProjectSummariesOutput(
        **response.json()
    )
    _assert_project_summary(
        # accessing the zero index as there's only one project
        project_summaries_output.project_summaries[0],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )


@pytest.mark.asyncio
async def test_list_project_summaries_filters_by_project_permissions(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    """Verify that project-summaries only returns summaries for projects the user
    has permission to see, consistent with GET /projects behaviour."""
    allowed_project = "allowed-project"
    forbidden_project = "forbidden-project"
    _create_project(client, allowed_project)
    _create_project(client, forbidden_project)

    services.api.crud.Pipelines().list_pipelines = unittest.mock.Mock(
        return_value=(0, None, [])
    )

    # mock alert activations logic as it requires MySQL-specific logic not supported by SQLite.
    framework.utils.singletons.db.SQLDB._calculate_alert_activations_counters = (
        unittest.mock.Mock(
            return_value=(
                {},
                {},
                {},
                {},
            )
        )
    )

    await services.api.crud.Projects().refresh_project_resources_counters_cache(db)

    # Mock filter_projects_by_permissions to only allow one project.
    # The filter branch is always entered when the request is not from the leader,
    # which is the case for regular user requests (projects_role is None).
    framework.utils.auth.verifier.AuthVerifier().filter_projects_by_permissions = (
        unittest.mock.AsyncMock(return_value=[allowed_project])
    )

    response = client.get("project-summaries")
    assert response.status_code == HTTPStatus.OK.value
    project_summaries_output = mlrun.common.schemas.ProjectSummariesOutput(
        **response.json()
    )
    returned_names = [s.name for s in project_summaries_output.project_summaries]
    assert returned_names == [allowed_project]
    assert forbidden_project not in returned_names


def test_delete_project_deletion_strategy_check(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
) -> None:
    project = _create_project(client, "project-name")

    # deletion strategy - check - should succeed because there are no resources
    response = client.delete(
        f"projects/{project.metadata.name}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.check.value
        },
    )
    assert response.status_code == HTTPStatus.NO_CONTENT.value

    # ensure project not deleted
    response = client.get(f"projects/{project.metadata.name}")
    assert response.status_code == HTTPStatus.OK.value
    _assert_project_response(project, response)

    # add function to project 1
    function_name = "function-name"
    function = {"metadata": {"name": function_name}}
    response = client.post(
        FUNCTIONS_API.format(project=project.metadata.name, name=function_name),
        json=function,
    )
    assert response.status_code == HTTPStatus.OK.value

    # deletion strategy - check - should fail because there are resources
    response = client.delete(
        f"projects/{project.metadata.name}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.check.value
        },
    )
    assert response.status_code == HTTPStatus.PRECONDITION_FAILED.value


def test_delete_project_not_deleting_versioned_objects_multiple_times(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
) -> None:
    # need to set this to False, otherwise impl will try to delete k8s resources, and will need many more
    # mocks to overcome this.
    k8s_secrets_mock.set_is_running_in_k8s_cluster(False)
    project_name = "project-name"
    _create_resources_of_all_kinds(db, k8s_secrets_mock, project_name)

    response = client.get(LIST_FUNCTION_API.format(project=project_name))
    assert response.status_code == HTTPStatus.OK.value
    distinct_function_names = {
        function["metadata"]["name"] for function in response.json()["funcs"]
    }
    # ensure there are indeed several versions of the same function name
    assert len(distinct_function_names) < len(response.json()["funcs"])

    response = client.get(f"projects/{project_name}/artifacts", params={"tag": "*"})
    assert response.status_code == HTTPStatus.OK.value
    # ensure there are indeed several versions of the same artifact key
    distinct_artifact_keys = {
        (artifact["spec"]["db_key"], artifact["metadata"]["iter"])
        for artifact in response.json()["artifacts"]
    }
    assert len(distinct_artifact_keys) < len(response.json()["artifacts"])

    response = client.get(
        f"projects/{project_name}/feature-sets",
    )
    assert response.status_code == HTTPStatus.OK.value
    distinct_feature_set_names = {
        feature_set["metadata"]["name"]
        for feature_set in response.json()["feature_sets"]
    }
    # ensure there are indeed several versions of the same feature_set name
    assert len(distinct_feature_set_names) < len(response.json()["feature_sets"])

    response = client.get(
        f"projects/{project_name}/feature-vectors",
    )
    assert response.status_code == HTTPStatus.OK.value
    distinct_feature_vector_names = {
        feature_vector["metadata"]["name"]
        for feature_vector in response.json()["feature_vectors"]
    }
    # ensure there are indeed several versions of the same feature_vector name
    assert len(distinct_feature_vector_names) < len(response.json()["feature_vectors"])

    framework.utils.singletons.db.get_db()._delete_project_functions = (
        unittest.mock.Mock()
    )
    framework.utils.singletons.db.get_db()._delete_project_feature_sets = (
        unittest.mock.Mock()
    )
    framework.utils.singletons.db.get_db()._delete_project_feature_vectors = (
        unittest.mock.Mock()
    )
    # deletion strategy - check - should fail because there are resources
    response = client.delete(
        f"projects/{project_name}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.cascading.value
        },
    )
    assert response.status_code == HTTPStatus.NO_CONTENT.value

    framework.utils.singletons.db.get_db()._delete_project_functions.assert_called_once()
    framework.utils.singletons.db.get_db()._delete_project_feature_sets.assert_called_once()
    framework.utils.singletons.db.get_db()._delete_project_feature_vectors.assert_called_once()


def test_delete_project_deletion_strategy_check_external_resource(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    mocked_k8s_helper,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
) -> None:
    mlrun.mlconf.namespace = "test-namespace"
    project = _create_project(client, "project-name")

    # Set a project secret
    k8s_secrets_mock.store_project_secrets("project-name", {"secret": "value"})

    # deletion strategy - check - should fail because there's a project secret
    response = client.delete(
        f"projects/{project.metadata.name}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.restricted.value
        },
    )
    assert response.status_code == HTTPStatus.PRECONDITION_FAILED.value
    assert "project secrets" in response.text

    k8s_secrets_mock.delete_project_secrets("project-name", None)
    response = client.delete(
        f"projects/{project.metadata.name}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.restricted.value
        },
    )
    assert response


def test_delete_project_with_stop_logs(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    mocked_k8s_helper,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
):
    mlrun.mlconf.log_collector.mode = mlrun.common.schemas.LogsCollectorMode.sidecar

    project_name = "project-name"

    mlrun.mlconf.namespace = "test-namespace"
    _create_project(client, project_name)

    log_collector = framework.utils.clients.log_collector.LogCollectorClient()
    with unittest.mock.patch.object(
        framework.utils.clients.log_collector.LogCollectorClient,
        "_call",
        return_value=services.api.tests.unit.utils.clients.test_log_collector.BaseLogCollectorResponse(
            True, ""
        ),
    ):
        # deletion strategy - cascading - should succeed and remove all related resources
        response = client.delete(
            f"projects/{project_name}",
        )
        assert response.status_code == HTTPStatus.NO_CONTENT.value

        # 2 calls - stop logs and delete logs
        assert log_collector._call.call_count == 2
        assert log_collector._call.call_args[0][0] == "DeleteLogs"


@pytest.fixture
def mocked_orca_deletion_member(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> unittest.mock.MagicMock:
    monkeypatch.setattr(mlrun.mlconf.httpdb.projects, "leader", "orca")
    member = unittest.mock.MagicMock()
    member.get_project.return_value = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="project-name"),
        status=mlrun.common.schemas.ProjectStatus(
            state=mlrun.common.schemas.ProjectState.archived
        ),
    )
    member.delete_project.return_value = False
    member.post_delete_project = AsyncMock()
    monkeypatch.setattr(projects_endpoints, "get_project_member", lambda: member)
    return member


@pytest.mark.parametrize(
    "wait_for_completion, expected_status_code",
    [(True, HTTPStatus.NO_CONTENT.value), (False, HTTPStatus.ACCEPTED.value)],
)
def test_delete_project_under_orca_leader_skips_log_cleanup(
    client: TestClient,
    mocked_orca_deletion_member: unittest.mock.MagicMock,
    wait_for_completion: bool,
    expected_status_code: int,
):
    """Under Orca the follower purge cleans up logs once the project is deleted."""
    mocked_orca_deletion_member.delete_project.return_value = not wait_for_completion

    response = client.delete(
        "projects/project-name",
        params={"wait-for-completion": wait_for_completion},
    )

    assert response.status_code == expected_status_code
    mocked_orca_deletion_member.delete_project.assert_called_once()
    mocked_orca_deletion_member.post_delete_project.assert_not_awaited()


@pytest.mark.parametrize(
    "params, expected_mlrun_fields_only",
    [({}, False), ({"mlrun-fields-only": "true"}, True)],
)
def test_store_project_passes_mlrun_fields_only(
    client: TestClient,
    mocked_orca_deletion_member: unittest.mock.MagicMock,
    params: dict,
    expected_mlrun_fields_only: bool,
):
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="project-name"),
    )
    mocked_orca_deletion_member.store_project.return_value = (project, False)

    response = client.put("projects/project-name", params=params, json=project.dict())

    assert response.status_code == HTTPStatus.OK.value
    assert (
        mocked_orca_deletion_member.store_project.call_args.kwargs["mlrun_fields_only"]
        is expected_mlrun_fields_only
    )


def test_delete_project_under_orca_leader_force_delete_cleans_logs(
    client: TestClient,
    mocked_orca_deletion_member: unittest.mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """When the project is gone from Orca, the request deletes it locally, so no
    follower purge will run - the request must clean up logs itself."""
    mocked_orca_deletion_member.delete_project.side_effect = (
        mlrun.errors.MLRunNotFoundError("not found")
    )
    local_delete_mock = unittest.mock.MagicMock()
    monkeypatch.setattr(services.api.crud.Projects, "delete_project", local_delete_mock)

    response = client.delete("projects/project-name")

    assert response.status_code == HTTPStatus.ACCEPTED.value
    local_delete_mock.assert_called_once()
    mocked_orca_deletion_member.post_delete_project.assert_awaited_once_with(
        "project-name"
    )


@pytest.mark.parametrize(
    "method, path",
    [("POST", "projects"), ("PUT", "projects/project-name")],
)
@pytest.mark.parametrize("leader", ["orca", "nop"])
def test_create_in_background_stores_mlrun_fields_when_online(
    db: Session,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    leader: str,
):
    monkeypatch.setattr(mlrun.mlconf.httpdb.projects, "leader", leader)
    member = unittest.mock.MagicMock()
    member.create_project.return_value = (None, True)
    member.store_project.return_value = (None, True)
    monkeypatch.setattr(projects_endpoints, "get_project_member", lambda: member)
    monkeypatch.setattr(
        projects_endpoints,
        "_ensure_project_create_or_update_permissions",
        AsyncMock(),
    )
    store_new_project_fields = unittest.mock.Mock(
        __name__="store_new_project_mlrun_fields"
    )
    monkeypatch.setattr(
        services.api.crud.Projects,
        "store_new_project_mlrun_fields",
        store_new_project_fields,
    )

    response = client.request(
        method,
        path,
        params={"wait-for-completion": False},
        json={
            "metadata": {"name": "project-name"},
            "spec": {"params": {"lr": "0.1"}, "source": "git://repo"},
        },
    )

    assert response.status_code == HTTPStatus.ACCEPTED.value
    if leader != "orca":
        store_new_project_fields.assert_not_called()
        return
    store_new_project_fields.assert_called_once()
    name, project = store_new_project_fields.call_args.args
    assert name == "project-name"
    assert project.spec.params == {"lr": "0.1"}
    assert project.spec.source == "git://repo"


@pytest.mark.parametrize(
    "method, path, params, leader_method",
    [
        ("POST", "projects", {}, "create_project"),
        ("PUT", "projects/project-name", {}, "store_project"),
        ("POST", "projects/project-name/load", {"url": "git://repo"}, "create_project"),
    ],
    ids=["create", "store", "load"],
)
@pytest.mark.parametrize("fields_saved", [False, True], ids=["not-saved", "saved"])
def test_orca_create_not_completed_while_waiting_returns_clear_error(
    db: Session,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    params: dict,
    leader_method: str,
    fields_saved: bool,
):
    # The create action failed and Orca keeps the project creating - the caller waited, so it
    # gets an error saying the MLRun fields weren't saved, not an empty 202 (or, for /load, an
    # AttributeError on the missing project)
    monkeypatch.setattr(mlrun.mlconf.httpdb.projects, "leader", "nop")
    member = framework.utils.projects.follower.Member()
    member.initialize()
    member._leader_name = "orca"
    member._leader_client = unittest.mock.MagicMock()
    getattr(member._leader_client, leader_method).return_value = True
    monkeypatch.setattr(projects_endpoints, "get_project_member", lambda: member)
    monkeypatch.setattr(
        projects_endpoints,
        "_ensure_project_create_or_update_permissions",
        AsyncMock(),
    )
    if fields_saved:
        # MLRun's own prepare-create already holds the project, creating
        monkeypatch.setattr(
            services.api.crud.Projects,
            "store_project_mlrun_fields",
            unittest.mock.Mock(),
        )
    create_runner = unittest.mock.Mock()
    monkeypatch.setattr(services.api.crud.LoadRunner, "create_runner", create_runner)

    response = client.request(
        method,
        path,
        params={"wait-for-completion": True, **params},
        json=None
        if leader_method == "create_project" and params
        else {"metadata": {"name": "project-name"}, "spec": {"params": {"lr": "0.1"}}},
    )

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR.value
    detail = response.json()["detail"]
    assert "MLRunProjectPartialSaveError" in detail
    assert "Project 'project-name' was accepted by Orca" in detail
    if fields_saved:
        assert "were saved, but the project isn't online yet" in detail
    else:
        assert "were NOT saved" in detail
        assert "Orca's reconciliation may still create it" in detail
    # /load doesn't go on to load the project
    create_runner.assert_not_called()


def test_project_with_invalid_node_selector(
    db: Session,
    client: TestClient,
):
    project_name = "project-name"
    project = _create_project(client, project_name)
    invalid_node_selector = {"invalid": "node=selector"}

    project.spec.default_function_node_selector = invalid_node_selector
    response = client.put(f"projects/{project_name}", json=project.dict())
    assert response.status_code == HTTPStatus.BAD_REQUEST.value

    valid_node_selector = {"label": "val"}
    project.spec.default_function_node_selector = valid_node_selector
    response = client.put(f"projects/{project_name}", json=project.dict())
    assert response.status_code == HTTPStatus.OK.value
    _assert_project_response(project, response)


def test_list_projects_leader_format(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    """
    See list_projects in follower.py for explanation on the rationality behind the leader format
    """
    # leader format is only relevant to follower mode
    if project_member_mode != "follower":
        pytest.skip("leader format is only relevant to follower mode")
    # create some projects in the db (mocking projects left there from before when leader format was used)
    project_names = []
    for _ in range(5):
        project_name = f"prj-{uuid4().hex}"
        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
        )
        framework.utils.singletons.db.get_db().create_project(db, project)
        project_names.append(project_name)

    # list in leader format
    response = client.get(
        "projects",
        params={"format": mlrun.common.formatters.ProjectFormat.leader},
        headers={
            mlrun.common.schemas.HeaderNames.projects_role: mlrun.mlconf.httpdb.projects.leader
        },
    )
    returned_project_names = [
        project["data"]["metadata"]["name"] for project in response.json()["projects"]
    ]
    assert (
        deepdiff.DeepDiff(
            project_names,
            returned_project_names,
            ignore_order=True,
        )
        == {}
    )


def test_get_project_returns_status_columns(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    # Verify state/op_id/phase/updated_at on the response are sourced from the model columns,
    # so a follower polling for sync state never sees a value drifted from the pickled full_object.
    name = f"prj-{uuid4().hex}"
    framework.utils.singletons.db.get_db().create_project(
        db,
        mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name=name),
        ),
    )
    op_id = uuid4()
    # SQLite drops tzinfo on DateTime round-trip — store naive UTC so equality holds without DB-specific shims.
    updated_at = datetime.datetime.utcnow().replace(microsecond=0)
    record = db.query(Project).filter(Project.name == name).one()
    record.state = "creating"
    record.op_id = op_id
    record.phase = 1
    record.updated_at = updated_at
    db.commit()

    response = client.get(f"projects/{name}")
    assert response.status_code == HTTPStatus.OK.value
    status = response.json()["status"]
    assert status["state"] == "creating"
    assert status["op_id"] == str(op_id)
    assert status["phase"] == 1
    assert datetime.datetime.fromisoformat(status["updated_at"]) == updated_at


def test_list_projects_filter_updated_after(
    db: Session, client: TestClient, project_member_mode: str
) -> None:
    old_at = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=2)
    recent_at = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=5)
    name_old = f"old-{uuid4().hex}"
    name_recent = f"recent-{uuid4().hex}"

    for name, ts in [(name_old, old_at), (name_recent, recent_at)]:
        framework.utils.singletons.db.get_db().create_project(
            db,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(name=name),
            ),
        )
        record = db.query(Project).filter(Project.name == name).one()
        record.updated_at = ts
        db.commit()

    cutoff = (
        datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=30)
    ).isoformat()
    response = client.get(
        "projects",
        params={
            "format": mlrun.common.formatters.ProjectFormat.name_only,
            "updated_after": cutoff,
        },
    )
    assert response.status_code == HTTPStatus.OK.value
    returned = set(response.json()["projects"])
    assert name_recent in returned
    assert name_old not in returned


def test_projects_crud(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
) -> None:
    # need to set this to False, otherwise impl will try to delete k8s resources, and will need many more
    # mocks to overcome this.
    k8s_secrets_mock.set_is_running_in_k8s_cluster(False)

    name1 = f"prj-{uuid4().hex}"
    project_1 = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=name1),
        spec=mlrun.common.schemas.ProjectSpec(
            description="banana", source="source", goals="some goals"
        ),
    )

    # create - fail invalid label
    invalid_project_create_request = project_1.dict()
    invalid_project_create_request["metadata"]["labels"] = {".a": "invalid-label"}
    response = client.post("projects", json=invalid_project_create_request)
    assert response.status_code == HTTPStatus.BAD_REQUEST.value

    # create
    response = client.post("projects", json=project_1.dict())
    assert response.status_code == HTTPStatus.CREATED.value
    _assert_project_response(project_1, response)

    # read
    response = client.get(f"projects/{name1}")
    _assert_project_response(project_1, response)

    # patch
    project_patch = {
        "spec": {
            "description": "lemon",
            "desired_state": mlrun.common.schemas.ProjectState.archived,
        }
    }
    response = client.patch(f"projects/{name1}", json=project_patch)
    assert response.status_code == HTTPStatus.OK.value
    _assert_project_response(
        project_1, response, extra_exclude={"spec": {"description", "desired_state"}}
    )
    assert (
        project_patch["spec"]["description"] == response.json()["spec"]["description"]
    )
    assert (
        project_patch["spec"]["desired_state"]
        == response.json()["spec"]["desired_state"]
    )
    assert project_patch["spec"]["desired_state"] == response.json()["status"]["state"]

    name2 = f"prj-{uuid4().hex}"
    labels_2 = {"key": "value"}
    project_2 = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=name2, labels=labels_2),
        spec=mlrun.common.schemas.ProjectSpec(description="banana2", source="source2"),
    )

    # store
    response = client.put(f"projects/{name2}", json=project_2.dict())
    assert response.status_code == HTTPStatus.OK.value
    _assert_project_response(project_2, response)

    # list - names only
    _list_project_names_and_assert(client, [name1, name2])

    # list - names only - filter by label existence
    _list_project_names_and_assert(
        client, [name2], params={"label": list(labels_2.keys())[0]}
    )

    # list - names only - filter by label match
    _list_project_names_and_assert(
        client,
        [name2],
        params={"label": f"{list(labels_2.keys())[0]}={list(labels_2.values())[0]}"},
    )

    # list - full
    response = client.get(
        "projects", params={"format": mlrun.common.formatters.ProjectFormat.full}
    )
    projects_output = mlrun.common.schemas.ProjectsOutput(**response.json())
    expected = [project_1, project_2]
    for project in projects_output.projects:
        for _project in expected:
            if _project.metadata.name == project.metadata.name:
                _assert_project(
                    _project,
                    project,
                    extra_exclude={"spec": {"description", "desired_state"}},
                )
            expected.remove(_project)
            break

    # patch project 1 to have the labels as well
    labels_1 = copy.deepcopy(labels_2)
    labels_1.update({"another-label": "another-label-value"})
    project_patch = {"metadata": {"labels": labels_1}}
    response = client.patch(f"projects/{name1}", json=project_patch)
    assert response.status_code == HTTPStatus.OK.value
    _assert_project_response(
        project_1,
        response,
        extra_exclude={
            "spec": {"description", "desired_state"},
            "metadata": {"labels"},
        },
    )
    assert (
        deepdiff.DeepDiff(
            response.json()["metadata"]["labels"],
            labels_1,
            ignore_order=True,
        )
        == {}
    )

    # list - names only - filter by label existence
    _list_project_names_and_assert(
        client, [name1, name2], params={"label": list(labels_2.keys())[0]}
    )

    # list - names only - filter by label existence
    _list_project_names_and_assert(
        client, [name1], params={"label": list(labels_1.keys())[1]}
    )

    # list - names only - filter by state
    _list_project_names_and_assert(
        client, [name1], params={"state": mlrun.common.schemas.ProjectState.archived}
    )

    # add function to project 1
    function_name = "function-name"
    function = {"metadata": {"name": function_name}}
    response = client.post(
        FUNCTIONS_API.format(project=name1, name=function_name), json=function
    )
    assert response.status_code == HTTPStatus.OK.value

    # delete - restricted strategy, will fail because function exists
    response = client.delete(
        f"projects/{name1}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.restricted.value
        },
    )
    assert response.status_code == HTTPStatus.PRECONDITION_FAILED.value

    # delete - cascading strategy, will succeed and delete function
    response = client.delete(
        f"projects/{name1}",
        headers={
            mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.cascading.value
        },
    )
    assert response.status_code == HTTPStatus.NO_CONTENT.value

    # ensure function is gone
    response = client.get(FUNCTIONS_API.format(project=name1, name=function_name))
    assert response.status_code == HTTPStatus.NOT_FOUND.value

    # list
    _list_project_names_and_assert(client, [name2])


def test_project_with_parameters(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
) -> None:
    # validate that leading/trailing whitespaces in the keys and values are removed

    project = _create_project(client, "project-name")

    project.spec.params = {"aa": "1", "aa ": "1", "aa   ": "1", " bb ": "   2"}
    expected_params = {"aa": "1", "bb": "2"}

    # store project request to save the parameters
    response = client.put(f"projects/{project.metadata.name}", json=project.dict())
    assert response.status_code == HTTPStatus.OK.value

    # get project request
    response = client.get(f"projects/{project.metadata.name}")
    assert response.status_code == HTTPStatus.OK.value
    response_body = response.json()

    # validate that the parameters are as expected
    assert response_body["spec"]["params"] == expected_params


@pytest.mark.parametrize(
    "delete_api_version",
    [
        "v1",
        "v2",
    ],
)
def test_delete_project_not_found_in_leader(
    unversioned_client: TestClient,
    mock_project_follower_iguazio_client,
    mocked_k8s_helper,
    delete_api_version: str,
) -> None:
    archived_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="archived-project"),
        spec=mlrun.common.schemas.ProjectSpec(),
        status=mlrun.common.schemas.ProjectStatus(
            state=mlrun.common.schemas.ProjectState.archived
        ),
    )

    online_project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="online-project"),
        spec=mlrun.common.schemas.ProjectSpec(),
    )

    response = unversioned_client.post("v1/projects", json=archived_project.dict())
    assert response.status_code == HTTPStatus.CREATED.value
    _assert_project_response(archived_project, response)

    response = unversioned_client.post("v1/projects", json=online_project.dict())
    assert response.status_code == HTTPStatus.CREATED.value
    _assert_project_response(online_project, response)

    with unittest.mock.patch.object(
        mock_project_follower_iguazio_client,
        "delete_project",
        side_effect=mlrun.errors.MLRunNotFoundError("Project not found"),
    ):
        response = unversioned_client.delete(
            f"{delete_api_version}/projects/{archived_project.metadata.name}",
        )
        assert response.status_code == HTTPStatus.ACCEPTED.value

        response = unversioned_client.get(
            f"v1/projects/{archived_project.metadata.name}",
        )
        assert response.status_code == HTTPStatus.NOT_FOUND.value

        response = unversioned_client.delete(
            f"{delete_api_version}/projects/{online_project.metadata.name}",
        )
        if response.status_code == HTTPStatus.ACCEPTED.value:
            assert delete_api_version == "v2"
            background_task = mlrun.common.schemas.BackgroundTask(**response.json())
            background_task = framework.utils.background_tasks.InternalBackgroundTasksHandler().get_background_task(
                background_task.metadata.name
            )
            assert (
                background_task.status.state
                == mlrun.common.schemas.BackgroundTaskState.failed
            )
            assert (
                "Failed to delete project online-project. Project not found in leader, but it is not in archived state."
                in background_task.status.error
            )

        else:
            assert response.status_code == HTTPStatus.PRECONDITION_FAILED.value

        response = unversioned_client.get(
            f"v1/projects/{online_project.metadata.name}",
        )
        assert response.status_code == HTTPStatus.OK.value


# Test should not run more than a few seconds because we test that if the background task fails,
# the wrapper task fails fast
@pytest.mark.usefixtures("mock_process_model_monitoring_secret")
@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "delete_api_version",
    [
        "v1",
        "v2",
    ],
)
def test_delete_project_fail_fast(
    unversioned_client: TestClient,
    mock_project_follower_iguazio_client,
    delete_api_version: str,
) -> None:
    # Set the igz version for the project leader mock
    # We only test igz version < 3.5.5 flow because from 3.5.5 iguazio waits for the inner background task to
    # finish so the wrapper task does not wait for the inner task
    mlrun.mlconf.igz_version = "3.5.4"
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="project-name"),
        spec=mlrun.common.schemas.ProjectSpec(),
    )

    response = unversioned_client.post("v1/projects", json=project.dict())
    assert response.status_code == HTTPStatus.CREATED.value
    _assert_project_response(project, response)

    with unittest.mock.patch(
        "services.api.crud.projects.Projects.delete_project_resources",
        side_effect=Exception("some error"),
    ):
        response = unversioned_client.delete(
            f"{delete_api_version}/projects/{project.metadata.name}",
            headers={
                mlrun.common.schemas.HeaderNames.deletion_strategy: mlrun.common.schemas.DeletionStrategy.cascading,
            },
        )
        if delete_api_version == "v1":
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR.value
            assert (
                "Failed to delete project project-name: some error"
                in response.json()["detail"]
            )
        else:
            assert response.status_code == HTTPStatus.ACCEPTED.value
            background_task = mlrun.common.schemas.BackgroundTask(**response.json())
            background_task = framework.utils.background_tasks.InternalBackgroundTasksHandler().get_background_task(
                background_task.metadata.name
            )
            assert (
                background_task.status.state
                == mlrun.common.schemas.BackgroundTaskState.failed
            )
            assert (
                "Failed to delete project project-name: some error"
                in background_task.status.error
            )


@pytest.mark.parametrize("delete_api_version", ["v1", "v2"])
@pytest.mark.parametrize(
    "requester_username, expect_permission_check",
    [
        ("project-owner", False),
        ("someone-else", True),
    ],
)
def test_delete_project_owner_short_circuits_opa_check(
    unversioned_client: TestClient,
    mock_project_follower_iguazio_client,
    mocked_k8s_helper,
    monkeypatch: pytest.MonkeyPatch,
    delete_api_version: str,
    requester_username: str,
    expect_permission_check: bool,
) -> None:
    """When the requester is the project owner, both delete endpoints must skip
    the OPA permission query and prime the owner cache. Non-owners still go
    through query_project_permissions and never prime the cache.
    """
    owner_username = "project-owner"
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="owned-project"),
        spec=mlrun.common.schemas.ProjectSpec(owner=owner_username),
    )
    response = unversioned_client.post("v1/projects", json=project.dict())
    assert response.status_code == HTTPStatus.CREATED.value

    auth_verifier = framework.utils.auth.verifier.AuthVerifier()
    query_project_permissions = AsyncMock()
    add_allowed_project_for_owner = Mock()
    monkeypatch.setattr(
        auth_verifier, "query_project_permissions", query_project_permissions
    )
    monkeypatch.setattr(
        auth_verifier, "add_allowed_project_for_owner", add_allowed_project_for_owner
    )

    response = unversioned_client.delete(
        f"{delete_api_version}/projects/{project.metadata.name}",
        headers={mlrun.common.schemas.HeaderNames.remote_user: requester_username},
    )
    assert response.status_code in (
        HTTPStatus.NO_CONTENT.value,
        HTTPStatus.ACCEPTED.value,
    )

    if expect_permission_check:
        query_project_permissions.assert_awaited_once_with(
            project.metadata.name,
            mlrun.common.schemas.AuthorizationAction.delete,
            unittest.mock.ANY,
        )
        add_allowed_project_for_owner.assert_not_called()
    else:
        query_project_permissions.assert_not_awaited()
        add_allowed_project_for_owner.assert_called_once_with(
            project.metadata.name, unittest.mock.ANY
        )


@pytest.mark.parametrize(
    "orca_mode, leader_state, expect_rejected",
    [
        (True, mlrun.common.schemas.ProjectState.creating, True),
        (True, mlrun.common.schemas.ProjectState.online, False),
        (True, mlrun.common.schemas.ProjectState.deleting, False),
        (True, None, False),
        (False, mlrun.common.schemas.ProjectState.creating, False),
    ],
)
def test_delete_project_v2_rejects_project_creating_in_orca(
    unversioned_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    orca_mode: bool,
    leader_state: mlrun.common.schemas.ProjectState | None,
    expect_rejected: bool,
) -> None:
    """Orca rejects deleting a project that is still creating, even when MLRun's own copy
    is already online (e.g. another follower failed the create). The v2 endpoint must
    surface that as a 412 instead of accepting the delete into a background task.
    A leader state of None means the project is already gone from Orca."""
    monkeypatch.setattr(
        type(mlrun.mlconf), "is_orca_mode", lambda self: orca_mode, raising=True
    )

    def get_project(db_session, name, auth_info, from_leader=False, **kwargs):
        if from_leader and leader_state is None:
            raise mlrun.errors.MLRunNotFoundError(f"Project {name} not found")
        return mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name=name),
            status=mlrun.common.schemas.ProjectStatus(
                state=leader_state
                if from_leader
                else mlrun.common.schemas.ProjectState.online
            ),
        )

    member = Mock()
    member.get_project.side_effect = get_project
    monkeypatch.setattr(projects_v2_endpoints, "get_project_member", lambda: member)
    verifier = framework.utils.auth.verifier.AuthVerifier()
    monkeypatch.setattr(
        verifier,
        "authenticate_request",
        AsyncMock(return_value=mlrun.common.schemas.AuthInfo(username="owner")),
    )
    monkeypatch.setattr(verifier, "is_project_owner", Mock(return_value=True))
    monkeypatch.setattr(verifier, "add_allowed_project_for_owner", Mock())
    deletion_background_task = Mock(return_value=(None, "deletion-task"))
    monkeypatch.setattr(
        framework.api.utils,
        "get_or_create_project_deletion_background_task",
        deletion_background_task,
    )

    response = unversioned_client.delete("v2/projects/creating-project")

    if expect_rejected:
        assert response.status_code == HTTPStatus.PRECONDITION_FAILED.value
        assert "while it is creating" in response.text
        deletion_background_task.assert_not_called()
    else:
        deletion_background_task.assert_called_once()


def test_project_image_builder_validation(
    db: Session,
    client: TestClient,
    project_member_mode: str,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
) -> None:
    # test image builder input is validated though output is not

    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name="project-name"),
        spec=mlrun.common.schemas.ProjectSpec(
            build=mlrun.common.schemas.ImageBuilder()
        ),
    )

    # create project
    response = client.post("projects", json=project.dict())
    assert response.status_code == HTTPStatus.CREATED.value

    project.spec.build.requirements = ["pandas", "numpy"]
    expected_requirements = ["pandas", "numpy"]

    # store project request to save the requirements
    response = client.put(f"projects/{project.metadata.name}", json=project.dict())
    assert response.status_code == HTTPStatus.OK.value

    # get project and validate the project
    response = client.get(f"projects/{project.metadata.name}")
    assert response.status_code == HTTPStatus.OK.value
    response_body = response.json()
    assert response_body["spec"]["build"]["requirements"] == expected_requirements

    project.spec.build.requirements = {"corrupted": "value"}

    # store project request to save the parameters
    response = client.put(f"projects/{project.metadata.name}", json=project.dict())
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY.value
    error_detail = response.json()["detail"][0]
    assert error_detail["loc"] == ["body", "spec", "build", "requirements"]
    assert error_detail["type"] == "list_type"

    # bypass the validation
    corrupted_project_name = "corrupted_project"
    full_object = {
        "metadata": {"name": corrupted_project_name},
        "spec": {"build": {"requirements": {"corrupted": "value"}}},
    }

    project_record = Project(name=corrupted_project_name, full_object=full_object)
    db.add(project_record)
    db.commit()

    # get the corrupted project
    response = client.get(f"projects/{corrupted_project_name}")
    assert response.status_code == HTTPStatus.OK.value
    response_body = response.json()

    # ensure corrupted requirements passed validation
    assert (
        response_body["spec"]["build"]["requirements"]
        == full_object["spec"]["build"]["requirements"]
    )

    # ensures list projects
    response = client.get("projects")
    assert response.status_code == HTTPStatus.OK.value
    response_body = response.json()
    projects = response_body["projects"]

    # ensure corrupted requirements passed validation
    assert len(projects) == 2
    for project in projects:
        if project["metadata"]["name"] == corrupted_project_name:
            assert (
                project["spec"]["build"]["requirements"]
                == full_object["spec"]["build"]["requirements"]
            )
            break
    else:
        pytest.fail(f"Project {corrupted_project_name} not found")


def _create_resources_of_all_kinds(
    db_session: Session,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
    project: str,
):
    db = framework.utils.singletons.db.get_db()
    # add labels to project
    project_schema = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(
            name=project, labels={"key": "value"}
        ),
        spec=mlrun.common.schemas.ProjectSpec(description="some desc"),
    )
    framework.utils.singletons.project_member.get_project_member().store_project(
        db_session, project, project_schema
    )

    # Create several functions with several tags
    labels = {
        "name": "value",
        "name2": "value2",
    }
    function = {
        "bla": "blabla",
        "metadata": {"labels": labels},
        "spec": {"asd": "asdasd"},
        "status": {"bla": "blabla"},
    }
    function_names = ["function_name_1", "function_name_2", "function_name_3"]
    function_tags = ["some_tag", "some_tag2", "some_tag3"]
    functions_hashes = []
    for function_name in function_names:
        for function_tag in function_tags:
            # change spec a bit so different (un-tagged) versions will be created
            for index in range(3):
                function["spec"]["index"] = index
                functions_hashes.append(
                    db.store_function(
                        session=db_session,
                        function=function,
                        name=function_name,
                        project=project,
                        tag=function_tag,
                        versioned=True,
                    )
                )

    # Create several artifacts with several tags
    artifact_template = {
        "metadata": {"labels": labels},
        "spec": {},
        "kind": "artifact",
        "status": {"bla": "blabla"},
    }
    artifact_keys = ["artifact_key_1", "artifact_key_2", "artifact_key_3"]
    artifact_trees = ["some_tree", "some_tree2", "some_tree3"]
    artifact_tags = ["some-tag", "some-tag2", "some-tag3"]
    artifact_uids = []
    for artifact_key in artifact_keys:
        for artifact_tree in artifact_trees:
            for artifact_tag in artifact_tags:
                for artifact_iter in range(3):
                    artifact = copy.deepcopy(artifact_template)
                    artifact["metadata"]["iter"] = artifact_iter
                    artifact["metadata"]["tag"] = artifact_tag
                    artifact["metadata"]["tree"] = artifact_tree

                    # pass a copy of the artifact to the store function, otherwise the store function will change the
                    # original artifact
                    artifact_uids.append(
                        db.store_artifact(
                            db_session,
                            key=artifact_key,
                            artifact=artifact,
                            iter=artifact_iter,
                            tag=artifact_tag,
                            project=project,
                            producer_id=artifact_tree,
                        )
                    )

    # Create child artifacts
    parent_artifact_db = Artifact.from_dict(
        db.read_artifact(
            db_session,
            key=artifact_keys[0],
            tag=artifact_tags[0],
            iter=0,
            project=project,
        )
    )
    artifact = copy.deepcopy(artifact_template)
    artifact["metadata"]["iter"] = 0
    artifact["metadata"]["tag"] = "child"
    artifact["metadata"]["tree"] = "some_tree_child"
    artifact["spec"]["parent_uri"] = parent_artifact_db.uri

    artifact_uids.append(
        db.store_artifact(
            db_session,
            key="child_artifact_key",
            artifact=artifact,
            iter=0,
            tag="some_tree_child",
            project=project,
            producer_id="some_tree_child",
        )
    )
    # Create several runs
    run = {
        "bla": "blabla",
        "metadata": {"name": "run-name", "labels": labels},
        "status": {"bla": "blabla"},
    }
    run_uids = ["some_uid", "some_uid2", "some_uid3"]
    for run_uid in run_uids:
        for run_iter in range(3):
            db.store_run(db_session, run, run_uid, project, run_iter)

    # Create several notifications
    for run_uid in run_uids:
        notification = mlrun.model.Notification(
            kind="slack",
            when=["completed", "error"],
            name=f"test-notification-{run_uid}",
            message="test-message",
            condition="",
            severity="info",
            params={"some-param": "some-value"},
        )
        db.store_run_notifications(db_session, [notification], run_uid, project)

    # Create alert notifications
    notification = mlrun.model.Notification(
        kind="slack",
        when=["completed", "error"],
        name="test-alert-notification",
        message="test-message",
        condition="",
        severity="info",
        params={"some-param": "some-value"},
    )

    alert = mlrun.common.schemas.AlertConfig(
        project=project,
        name="test-alert",
        summary="oops",
        severity=mlrun.common.schemas.alert.AlertSeverity.HIGH,
        entities={
            "kind": mlrun.common.schemas.alert.EventEntityKind.MODEL_ENDPOINT_RESULT,
            "project": project,
            "ids": ["1234"],
        },
        trigger={"events": [mlrun.common.schemas.alert.EventKind.DATA_DRIFT_DETECTED]},
        notifications=[{"notification": notification.to_dict()}],
        reset_policy=mlrun.common.schemas.alert.ResetPolicy.MANUAL,
    )
    alert = db.store_alert(db_session, alert)
    db.store_alert_notifications(db_session, [notification], alert.id, project)

    # Create several logs
    log = b"some random log"
    log_uids = ["some_uid", "some_uid2", "some_uid3"]
    for log_uid in log_uids:
        services.api.crud.Logs().store_log(log, project, log_uid)

    # Create several schedule
    schedule = {
        "bla": "blabla",
        "status": {"bla": "blabla"},
    }
    schedule_cron_trigger = mlrun.common.schemas.ScheduleCronTrigger(year=1999)
    schedule_names = ["schedule_name_1", "schedule_name_2", "schedule_name_3"]
    for schedule_name in schedule_names:
        services.api.utils.singletons.scheduler.get_scheduler().create_schedule(
            db_session,
            mlrun.common.schemas.AuthInfo(),
            project,
            schedule_name,
            mlrun.common.schemas.ScheduleKinds.job,
            schedule,
            schedule_cron_trigger,
            labels,
        )

    # Create several feature sets with several tags
    labels = {
        mlrun_constants.MLRunInternalLabels.owner: "nobody",
    }
    feature_set = mlrun.common.schemas.FeatureSet(
        metadata=mlrun.common.schemas.ObjectMetadata(
            name="dummy", tag="latest", labels=labels
        ),
        spec=mlrun.common.schemas.FeatureSetSpec(
            entities=[
                mlrun.common.schemas.Entity(
                    name="ent1", value_type="str", labels={"label": "1"}
                )
            ],
            features=[
                mlrun.common.schemas.Feature(
                    name="feat1", value_type="str", labels={"label": "1"}
                )
            ],
        ),
        status={},
    )
    feature_set_names = ["feature_set_1", "feature_set_2", "feature_set_3"]
    feature_set_tags = ["some_tag", "some_tag2", "some_tag3"]
    for feature_set_name in feature_set_names:
        for feature_set_tag in feature_set_tags:
            # change spec a bit so different (un-tagged) versions will be created
            for index in range(3):
                feature_set.metadata.name = feature_set_name
                feature_set.metadata.tag = feature_set_tag
                feature_set.spec.index = index
                db.store_feature_set(db_session, project, feature_set_name, feature_set)

    feature_vector = mlrun.common.schemas.FeatureVector(
        metadata=mlrun.common.schemas.ObjectMetadata(
            name="dummy", tag="latest", labels=labels
        ),
        spec=mlrun.common.schemas.ObjectSpec(),
        status=mlrun.common.schemas.ObjectStatus(state="created"),
    )
    feature_vector_names = ["feature_vector_1", "feature_vector_2", "feature_vector_3"]
    feature_vector_tags = ["some_tag", "some_tag2", "some_tag3"]
    for feature_vector_name in feature_vector_names:
        for feature_vector_tag in feature_vector_tags:
            # change spec a bit so different (un-tagged) versions will be created
            for index in range(3):
                feature_vector.metadata.name = feature_vector_name
                feature_vector.metadata.tag = feature_vector_tag
                feature_vector.spec.index = index
                db.store_feature_vector(
                    db_session, project, feature_vector_name, feature_vector
                )

    secrets = {f"secret_{i}": "a secret" for i in range(5)}
    k8s_secrets_mock.store_project_secrets(project, secrets)
    db.store_background_task(
        db_session,
        name="task",
        project=project,
        state=mlrun.common.schemas.BackgroundTaskState.running,
        labels={
            BackGroundTaskLabel.pipeline: "test_pipeline",
        },
    )

    ds_profile = mlrun.common.schemas.DatastoreProfile(
        name="datastore_test_profile_name",
        type="datastore_test_profile_type",
        object="datastore_test_profile_body",
        project=project,
    )
    # create a datasource profile
    db.store_datastore_profile(db_session, ds_profile)

    model_endpoint = mlrun.common.schemas.ModelEndpoint(
        metadata={
            "name": "model-endpoint-1",
            "project": project,
            "labels": {"key": "value"},
        },
        spec={
            "function_name": function_names[0],
            "function_uid": functions_hashes[0],
            "model_uid": artifact_uids[0],
            "model_name": artifact_keys[0],
        },
        status={"monitoring_mode": "enabled"},
    )

    db.store_model_endpoint(
        db_session,
        model_endpoint,
    )


def _assert_resources_in_project(
    db_session: Session,
    k8s_secrets_mock: services.api.tests.unit.conftest.K8sSecretsMock,
    project_member_mode: str,
    project: str,
    assert_no_resources: bool = False,
) -> tuple[dict, dict]:
    object_type_records_count_map = {
        "Logs": _assert_logs_in_project(project, assert_no_resources),
        "Schedules": _assert_schedules_in_project(project, assert_no_resources),
    }

    secrets = (
        {} if assert_no_resources else {f"secret_{i}": "a secret" for i in range(5)}
    )
    assert k8s_secrets_mock.get_project_secret_data(project) == secrets

    return (
        _assert_db_resources_in_project(
            db_session, project_member_mode, project, assert_no_resources
        ),
        object_type_records_count_map,
    )


def _assert_schedules_in_project(
    project: str,
    assert_no_resources: bool = False,
) -> int:
    number_of_schedules = len(
        services.api.utils.singletons.scheduler.get_scheduler()._list_schedules_from_scheduler(
            project
        )
    )
    if assert_no_resources:
        assert number_of_schedules == 0
    else:
        assert number_of_schedules > 0
    return number_of_schedules


def _assert_logs_in_project(
    project: str,
    assert_no_resources: bool = False,
) -> int:
    logs_path = framework.api.utils.project_logs_path(project)
    number_of_log_files = 0
    if logs_path.exists():
        number_of_log_files = len(
            [
                file
                for file in os.listdir(str(logs_path))
                if os.path.isfile(os.path.join(str(logs_path), file))
            ]
        )
    if assert_no_resources:
        assert number_of_log_files == 0
    else:
        assert number_of_log_files > 0
    return number_of_log_files


def _assert_db_resources_in_project(
    db_session: Session,
    project_member_mode: str,
    project: str,
    assert_no_resources: bool = False,
) -> dict:
    table_name_records_count_map = {}
    for cls in _classes:
        # User support is not really implemented or in use
        # Run tags support is not really implemented or in use
        # Hub sources is not a project-level table, and hence is not relevant here.
        # Version is not a project-level table, and hence is not relevant here.
        # Features and Entities are not directly linked to project since they are sub-entity of feature-sets
        # Logs are saved as files, the DB table is not really in use
        # in follower mode the DB project tables are irrelevant
        # alert_templates are not tied to project and are pre-populated anyway
        # background_task_labels are optional
        if (
            cls.__name__ == "User"
            or cls.__tablename__ == "runs_tags"
            or cls.__tablename__ == "hub_sources"
            or cls.__tablename__ == "data_versions"
            or cls.__name__ == "Feature"
            or cls.__name__ == "Entity"
            or cls.__name__ == "Artifact"
            or cls.__name__ == "Log"
            or (
                cls.__tablename__ == "projects_labels"
                and project_member_mode == "follower"
            )
            or (cls.__tablename__ == "projects" and project_member_mode == "follower")
            or cls.__tablename__ == "alert_states"
            or cls.__tablename__ == "alert_templates"
            or cls.__tablename__ == "alert_activations"
            or cls.__tablename__ == "system_metadata"
        ):
            continue
        number_of_cls_records = 0
        # Label doesn't have project attribute
        # Project (obviously) doesn't have project attribute
        if cls.__name__ != "Label" and cls.__name__ != "Project":
            if (
                (
                    # Artifact table is deprecated, we are using ArtifactV2 instead
                    cls.__name__ == "Tag" and cls.__tablename__ == "artifacts_tags"
                )
                or (
                    # PaginationCache is not a project-level table
                    cls.__name__ == "PaginationCache"
                )
                or (
                    # Although project summaries are related to projects, their lifecycle is related
                    # to the project summary calculation cycle and not to the creation/deletion of projects
                    # (In each cycle the table is wiped clean and re-populated with only the existing projects)
                    cls.__name__ == "ProjectSummary"
                )
                or (
                    # TimeWindowTracker is not a project-level table
                    cls.__name__ == "TimeWindowTracker"
                )
                or (
                    # TablePartitionInterval is not a project-level table
                    cls.__name__ == "TablePartitionInterval"
                )
            ):
                continue

            number_of_cls_records = (
                db_session.query(cls).filter_by(project=project).count()
            )
        elif cls.__name__ == "Label":
            if cls.__tablename__ == "functions_labels":
                number_of_cls_records = (
                    db_session.query(Function)
                    .join(cls)
                    .filter(Function.project == project)
                    .count()
                )
            if cls.__tablename__ == "runs_labels":
                number_of_cls_records = (
                    db_session.query(Run)
                    .join(cls)
                    .filter(Run.project == project)
                    .count()
                )
            if cls.__tablename__ == "artifacts_v2_labels":
                number_of_cls_records = (
                    db_session.query(ArtifactV2)
                    .join(cls)
                    .filter(ArtifactV2.project == project)
                    .count()
                )
            if cls.__tablename__ == "feature_sets_labels":
                number_of_cls_records = (
                    db_session.query(FeatureSet)
                    .join(cls)
                    .filter(FeatureSet.project == project)
                    .count()
                )
            if cls.__tablename__ == "features_labels":
                number_of_cls_records = (
                    db_session.query(FeatureSet)
                    .join(Feature)
                    .join(cls)
                    .filter(FeatureSet.project == project)
                    .count()
                )
            if cls.__tablename__ == "entities_labels":
                number_of_cls_records = (
                    db_session.query(FeatureSet)
                    .join(Entity)
                    .join(cls)
                    .filter(FeatureSet.project == project)
                    .count()
                )
            if cls.__tablename__ == "schedules_v2_labels":
                number_of_cls_records = (
                    db_session.query(Schedule)
                    .join(cls)
                    .filter(Schedule.project == project)
                    .count()
                )
            if cls.__tablename__ == "feature_vectors_labels":
                number_of_cls_records = (
                    db_session.query(FeatureVector)
                    .join(cls)
                    .filter(FeatureVector.project == project)
                    .count()
                )
            if cls.__tablename__ == "projects_labels":
                number_of_cls_records = (
                    db_session.query(Project)
                    .join(cls)
                    .filter(Project.name == project)
                    .count()
                )
            if cls.__tablename__ == "model_endpoints_labels":
                number_of_cls_records = (
                    db_session.query(ModelEndpoint)
                    .join(cls)
                    .filter(ModelEndpoint.project == project)
                    .count()
                )
            if cls.__tablename__ == "background_task_labels":
                number_of_cls_records = (
                    db_session.query(BackGroundTaskLabel)
                    .join(cls)
                    .filter(BackGroundTaskLabel.project == project)
                    .count()
                )
            if cls.__tablename__ == "artifacts_labels":
                # Artifact table is deprecated, we are using ArtifactV2 instead
                continue
        elif cls.__name__ == "Project":
            number_of_cls_records = (
                db_session.query(Project).filter(Project.name == project).count()
            )
        else:
            raise NotImplementedError(
                "You excluded an object from the regular handling but forgot to add special handling"
            )
        if assert_no_resources:
            assert number_of_cls_records == 0, (
                f"Table {cls.__tablename__} records were found"
            )
        else:
            assert number_of_cls_records > 0, (
                f"Table {cls.__tablename__} records were not found"
            )
        table_name_records_count_map[cls.__tablename__] = number_of_cls_records
    return table_name_records_count_map


def _list_project_names_and_assert(
    client: TestClient, expected_names: list[str], params: dict | None = None
):
    params = params or {}
    params["format"] = mlrun.common.formatters.ProjectFormat.name_only
    # list - names only - filter by state
    response = client.get(
        "projects",
        params=params,
    )
    assert (
        deepdiff.DeepDiff(
            expected_names,
            response.json()["projects"],
            ignore_order=True,
        )
        == {}
    )


def _assert_project_response(
    expected_project: mlrun.common.schemas.Project,
    response,
    extra_exclude: dict | None = None,
):
    project = mlrun.common.schemas.Project(**response.json())
    _assert_project(expected_project, project, extra_exclude)


def _assert_project_summary(
    project_summary: mlrun.common.schemas.ProjectSummary,
    files_count: int,
    feature_sets_count: int,
    models_count: int,
    runs_completed_recent_count,
    runs_failed_recent_count: int,
    runs_running_count: int,
    pipelines_running_count: int,
    real_time_model_endpoint_count: int,
    batch_model_endpoints_count: int,
    running_model_monitoring_functions: int,
    failed_model_monitoring_functions: int,
):
    assert project_summary.files_count == files_count
    assert project_summary.feature_sets_count == feature_sets_count
    assert project_summary.models_count == models_count
    assert project_summary.runs_completed_recent_count == runs_completed_recent_count
    assert project_summary.runs_failed_recent_count == runs_failed_recent_count
    assert project_summary.runs_running_count == runs_running_count
    assert project_summary.pipelines_running_count == pipelines_running_count
    assert (
        project_summary.real_time_model_endpoint_count == real_time_model_endpoint_count
    )
    assert project_summary.batch_model_endpoint_count == batch_model_endpoints_count
    assert (
        project_summary.running_model_monitoring_functions
        == running_model_monitoring_functions
    )
    assert (
        project_summary.failed_model_monitoring_functions
        == failed_model_monitoring_functions
    )


def _assert_project(
    expected_project: mlrun.common.schemas.Project,
    project: mlrun.common.schemas.Project,
    extra_exclude: dict | None = None,
):
    exclude = {"id": ..., "metadata": {"created"}, "status": {"state"}}
    if extra_exclude:
        mergedeep.merge(exclude, extra_exclude, strategy=mergedeep.Strategy.ADDITIVE)
    assert (
        deepdiff.DeepDiff(
            expected_project.dict(exclude=exclude),
            project.dict(exclude=exclude),
            ignore_order=True,
        )
        == {}
    )


def _create_artifacts(client: TestClient, project_name, artifacts_count, kind):
    for index in range(artifacts_count):
        key = f"{kind}-name-{index}"
        # create several versions of the same artifact to verify we're not counting all versions, just all artifacts
        # (unique key)
        for _ in range(3):
            uid = str(uuid4())
            artifact = {
                "kind": kind,
                "metadata": {"key": key, "project": project_name},
                "spec": {"src_path": "/some/local/path"},
            }
            response = client.post(
                f"projects/{project_name}/artifacts/{uid}/{key}", json=artifact
            )
            assert response.status_code == HTTPStatus.OK.value, response.json()


def _create_feature_sets(client: TestClient, project_name, feature_sets_count):
    for index in range(feature_sets_count):
        feature_set_name = f"feature-set-name-{index}"
        # create several versions of the same feature set to verify we're not counting all versions, just all feature
        # sets (unique name)
        for _ in range(3):
            feature_set = {
                "metadata": {"name": feature_set_name, "project": project_name},
                "spec": {"entities": [], "features": [], "some_field": str(uuid4())},
                "status": {},
            }
            response = client.post(
                f"projects/{project_name}/feature-sets", json=feature_set
            )
            assert response.status_code == HTTPStatus.OK.value, response.json()


def _create_model_endpoint(
    client: TestClient, project_name, model_endpoint_count, endpoint_type, suffix=""
):
    for index in range(model_endpoint_count):
        model_endpoint_name = f"model-endpoint-name-{suffix}-{index}"
        model_endpoint = {
            "metadata": {
                "name": model_endpoint_name,
                "project": project_name,
                "endpoint_type": endpoint_type,
            },
            "spec": {},
            "status": {},
        }
        response = client.post(
            f"projects/{project_name}/model-endpoints",
            json=model_endpoint,
            params={"creation-strategy": "inplace"},
        )
        assert response.status_code == HTTPStatus.CREATED.value, response.json()


def _create_batch_and_real_time_model_endpoints(
    client: TestClient,
    project_name,
    real_time_model_endpoint_count,
    batch_model_endpoints_count,
):
    _create_model_endpoint(
        client=client,
        project_name=project_name,
        model_endpoint_count=real_time_model_endpoint_count,
        endpoint_type=EndpointType.NODE_EP,
        suffix="real-time",
    )
    _create_model_endpoint(
        client=client,
        project_name=project_name,
        model_endpoint_count=batch_model_endpoints_count,
        endpoint_type=EndpointType.BATCH_EP,
        suffix="batch",
    )


def _generate_runtime(name) -> mlrun.runtimes.ServingRuntime:
    runtime = mlrun.runtimes.ServingRuntime()
    runtime.metadata.name = name
    return runtime


def _create_functions(
    client: TestClient,
    project_name,
    functions_count,
    suffix="",
    labels=None,
    state=None,
):
    for index in range(functions_count):
        function_name = f"function-name-{suffix}-{index}"
        func = _generate_runtime(function_name)
        if labels:
            func.metadata.labels = labels
        if state:
            func.status.state = state
        params = {"versioned": False}
        response = client.post(
            FUNCTIONS_API.format(project=project_name, name=function_name),
            json=func.to_dict(),
            params=params,
        )
        assert response.status_code == HTTPStatus.OK.value, response.json()


def _create_running_and_failed_model_monitoring_functions(
    client: TestClient,
    project_name,
    running_model_monitoring_functions,
    failed_model_monitoring_functions,
):
    labels = {ModelMonitoringAppLabel.KEY: ModelMonitoringAppLabel.VAL}
    _create_functions(
        client=client,
        project_name=project_name,
        functions_count=running_model_monitoring_functions,
        suffix="running",
        labels=labels,
        state=mlrun.common.schemas.FunctionState.ready,
    )
    _create_functions(
        client=client,
        project_name=project_name,
        functions_count=failed_model_monitoring_functions,
        suffix="failed",
        labels=labels,
        state=mlrun.common.schemas.FunctionState.error,
    )


def _create_run(
    client: TestClient,
    project_name: str,
    run_uid: str,
    run_name: str,
    kind: str,
    state: str | None = None,
    start_time: datetime.datetime | None = None,
    parameters: dict | None = None,
    iteration: int | None = None,
):
    """Helper function to create a single run."""
    run = {
        "kind": kind,
        "metadata": {
            "name": run_name,
            "uid": run_uid,
            "project": project_name,
        },
    }

    if parameters:
        run["spec"] = {"parameters": parameters}

    if state or start_time:
        run["status"] = {}
        if state:
            run["status"]["state"] = state
        if start_time:
            run["status"]["start_time"] = start_time.isoformat()

    url = f"projects/{project_name}/runs/{run_uid}"
    if iteration:
        url += f"?iter={iteration}"

    response = client.post(url, json=run)
    assert response.status_code == HTTPStatus.OK.value, response.json()


def _create_runs(
    client: TestClient, project_name, runs_count, state=None, start_time=None
):
    """Create multiple runs with the same name (3 instances each)."""
    for index in range(runs_count):
        run_name = f"run-name-{str(uuid4())}"
        # create several runs of the same name to verify we're counting all instances
        for _ in range(3):
            run_uid = str(uuid4())
            _create_run(
                client=client,
                project_name=project_name,
                run_uid=run_uid,
                run_name=run_name,
                kind=mlrun.artifacts.model.ModelArtifact.kind,
                state=state,
                start_time=start_time,
            )
    # Total runs created: runs_count * 3


def _create_hyperparam_runs(
    client: TestClient,
    project_name: str,
    param_name: str,
    values: list,
    state: str,
    start_time: datetime.datetime | None = None,
    iteration_start: int = 1,
):
    """Create hyperparameter runs with different parameter values."""
    for i, val in enumerate(values, start=iteration_start):
        run_uid = str(uuid4())
        run_name = f"hp-{param_name}-{val}"

        _create_run(
            client=client,
            project_name=project_name,
            run_uid=run_uid,
            run_name=run_name,
            kind="job",
            state=state,
            start_time=start_time,
            parameters={param_name: val},
            iteration=i,
        )


def _create_schedule(
    client: TestClient,
    project_name,
    cron_trigger: mlrun.common.schemas.ScheduleCronTrigger,
    labels: dict | None = None,
):
    if not labels:
        labels = {}

    schedule_name = f"schedule-name-{str(uuid4())}"
    schedule = mlrun.common.schemas.ScheduleInput(
        name=schedule_name,
        kind=mlrun.common.schemas.ScheduleKinds.job,
        scheduled_object={"metadata": {"name": "something"}},
        cron_trigger=cron_trigger,
        labels=labels,
    )
    response = client.post(f"projects/{project_name}/schedules", json=schedule.dict())
    assert response.status_code == HTTPStatus.CREATED.value, response.json()


def _create_schedules(client: TestClient, project_name):
    schedules_count = 3
    distinct_scheduled_jobs_pending_count = 5
    distinct_scheduled_pipelines_pending_count = 7

    for _ in range(schedules_count):
        _create_schedule(
            client, project_name, mlrun.common.schemas.ScheduleCronTrigger(year=1999)
        )

    for _ in range(distinct_scheduled_jobs_pending_count):
        _create_schedule(
            client,
            project_name,
            mlrun.common.schemas.ScheduleCronTrigger(minute=10),
            {"kind": "job"},
        )

    for _ in range(distinct_scheduled_pipelines_pending_count):
        _create_schedule(
            client,
            project_name,
            mlrun.common.schemas.ScheduleCronTrigger(minute=10),
            {mlrun_constants.MLRunInternalLabels.workflow: "workflow"},
        )
    return (
        schedules_count
        + distinct_scheduled_jobs_pending_count
        + distinct_scheduled_pipelines_pending_count,
        distinct_scheduled_jobs_pending_count,
        distinct_scheduled_pipelines_pending_count,
    )


def _mock_pipelines(project_name):
    mlrun.mlconf.kfp_url = "http://some-random-url:8888"
    status_count_map = {
        mlrun_pipelines.common.models.RunStatuses.running: 4,
        mlrun_pipelines.common.models.RunStatuses.succeeded: 3,
        mlrun_pipelines.common.models.RunStatuses.failed: 2,
    }
    pipelines = []
    for status, count in status_count_map.items():
        for index in range(count):
            pipelines.append({"status": status, "project": project_name})

    def list_pipelines_return_value(*args, **kwargs):
        next_page_token = "some-token"
        if kwargs["page_token"] == "":
            return None, next_page_token, pipelines[: len(pipelines) // 2]
        elif kwargs["page_token"] == next_page_token:
            return None, None, pipelines[len(pipelines) // 2 :]

    services.api.crud.Pipelines().list_pipelines = unittest.mock.Mock(
        side_effect=list_pipelines_return_value
    )
    return status_count_map[mlrun_pipelines.common.models.RunStatuses.running]


def _create_project(client: TestClient, name: str):
    """Helper to create a project."""
    project = mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(name=name),
        spec=mlrun.common.schemas.ProjectSpec(),
    )
    response = client.post("projects", json=project.dict())
    assert response.status_code == HTTPStatus.CREATED.value
    _assert_project_response(project, response)
    return project

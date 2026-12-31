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

import unittest
from http import HTTPStatus
from unittest.mock import MagicMock, patch

import fastapi
import fastapi.testclient
import pytest
import sqlalchemy.orm

import mlrun
import mlrun.common.schemas
import mlrun.errors
import mlrun.runtimes
import mlrun.runtimes.nuclio
from mlrun.common.constants import MLRUN_FUNCTIONS_ANNOTATION
from mlrun.common.types import AuthenticationMode

import framework.db.sqldb.models
import framework.utils.clients.async_nuclio
import framework.utils.clients.iguazio.v3
import framework.utils.singletons.db
import services.api.crud
import services.api.crud.runtimes.nuclio.function
import services.api.tests.unit.api.utils
from services.api.api.endpoints.nuclio import _deploy_function, _deploy_nuclio_runtime

PROJECT = "project-name"


async def test_deploy_function(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    # ensure the project exists
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = "test"

    # mock the actual function deployment as it is not relevant for this test
    with patch("services.api.api.endpoints.nuclio._deploy_function") as f:
        f.return_value = mlrun.runtimes.RemoteRuntime()
        response = client.post(
            f"projects/{PROJECT}/nuclio/{func_name}/deploy",
            json={
                "function": {},
            },
        )
        f.assert_called_once()
        assert response.status_code == 200


@patch.object(framework.utils.clients.async_nuclio.Client, "list_api_gateways")
def test_list_api_gateways(
    list_api_gateway_mocked, client: fastapi.testclient.TestClient
):
    mlrun.mlconf.httpdb.authentication.mode = AuthenticationMode.IGUAZIO
    framework.utils.clients.iguazio.v3.AsyncClient().verify_request_session = (
        unittest.mock.AsyncMock(
            return_value=(
                mlrun.common.schemas.AuthInfo(
                    username="admin",
                    session="some-session",
                    data_session="some-session",
                    user_id=None,
                    user_unix_id=0,
                    user_group_ids=[],
                )
            )
        )
    )
    nuclio_api_response_body = {
        "new-gw": mlrun.common.schemas.APIGateway(
            metadata=mlrun.common.schemas.APIGatewayMetadata(
                name="new-gw",
            ),
            spec=mlrun.common.schemas.APIGatewaySpec(
                name="new-gw",
                path="/",
                host="http://my-api-gateway.com",
                upstreams=[
                    mlrun.common.schemas.APIGatewayUpstream(
                        nucliofunction={"name": "test-func"}
                    )
                ],
            ),
        )
    }

    list_api_gateway_mocked.return_value = nuclio_api_response_body
    response = client.get(
        f"projects/{PROJECT}/api-gateways",
    )

    assert response.json() == {
        "api_gateways": {
            "new-gw": {
                "metadata": {"name": "new-gw", "labels": {}, "annotations": {}},
                "spec": {
                    "name": "new-gw",
                    "path": "/",
                    "authenticationMode": "none",
                    "upstreams": [
                        {
                            "kind": "nucliofunction",
                            "nucliofunction": {"name": "test-func"},
                            "percentage": 0,
                            "port": 0,
                        }
                    ],
                    "host": "http://my-api-gateway.com",
                },
            }
        }
    }


@patch.object(framework.utils.clients.async_nuclio.Client, "get_api_gateway")
@patch.object(framework.utils.clients.async_nuclio.Client, "api_gateway_exists")
@patch.object(framework.utils.clients.async_nuclio.Client, "store_api_gateway")
@patch.object(services.api.crud.Functions, "add_function_external_invocation_url")
def test_store_api_gateway(
    add_function_external_invocation_url_mocked,
    store_api_gateway_mocked,
    api_gateway_exists_mocked,
    get_api_gateway_mocked,
    client: fastapi.testclient.TestClient,
):
    mlrun.mlconf.httpdb.authentication.mode = AuthenticationMode.IGUAZIO
    framework.utils.clients.iguazio.v3.AsyncClient().verify_request_session = (
        unittest.mock.AsyncMock(
            return_value=(
                mlrun.common.schemas.AuthInfo(
                    username="admin",
                    session="some-session",
                    data_session="some-session",
                    user_id=None,
                    user_unix_id=0,
                    user_group_ids=[],
                )
            )
        )
    )
    add_function_external_invocation_url_mocked.return_value = True
    api_gateway_exists_mocked.return_value = False
    store_api_gateway_mocked.return_value = True
    get_api_gateway_mocked.return_value = mlrun.common.schemas.APIGateway(
        metadata=mlrun.common.schemas.APIGatewayMetadata(
            name="new-gw",
        ),
        spec=mlrun.common.schemas.APIGatewaySpec(
            name="new-gw",
            path="/",
            host="http://my-api-gateway.com",
            upstreams=[
                mlrun.common.schemas.APIGatewayUpstream(
                    nucliofunction={"name": "test-func"}
                )
            ],
        ),
    )

    api_gateway = mlrun.common.schemas.APIGateway(
        metadata=mlrun.common.schemas.APIGatewayMetadata(
            name="new-gw",
        ),
        spec=mlrun.common.schemas.APIGatewaySpec(
            name="new-gw",
            path="/",
            upstreams=[
                mlrun.common.schemas.APIGatewayUpstream(
                    nucliofunction={"name": "test-func"}
                )
            ],
        ),
    )

    response = client.put(
        f"projects/{PROJECT}/api-gateways/new-gw",
        json=api_gateway.dict(),
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "functions, expected_nuclio_function_names, expected_mlrun_functions_label",
    [
        (
            ["test-func"],
            ["test-project-test-func"],
            "test-project/test-func",
        ),
        (
            ["test-func1", "test-func2"],
            ["test-project-test-func1", "test-project-test-func2"],
            "test-project/test-func1&test-project/test-func2",
        ),
        (
            ["test-func1:latest", "test-func2:latest"],
            ["test-project-test-func1", "test-project-test-func2"],
            "test-project/test-func1:latest&test-project/test-func2:latest",
        ),
        (
            ["test-func1:tag1", "test-func2:tag2"],
            ["test-project-test-func1-tag1", "test-project-test-func2-tag2"],
            "test-project/test-func1:tag1&test-project/test-func2:tag2",
        ),
    ],
)
def test_mlrun_function_translation_to_nuclio(
    functions, expected_nuclio_function_names, expected_mlrun_functions_label
):
    project_name = "test-project"
    api_gateway_client_side = mlrun.runtimes.APIGateway(
        metadata=mlrun.runtimes.nuclio.api_gateway.APIGatewayMetadata(name="new-gw"),
        spec=mlrun.runtimes.nuclio.api_gateway.APIGatewaySpec(
            functions=functions, project=project_name
        ),
    )
    api_gateway_server_side = api_gateway_client_side.to_scheme().enrich_mlrun_names()
    assert (
        api_gateway_server_side.get_function_names() == expected_nuclio_function_names
    )

    assert (
        api_gateway_server_side.metadata.annotations[MLRUN_FUNCTIONS_ANNOTATION]
        == expected_mlrun_functions_label
    )
    api_gateway_with_replaced_nuclio_names_to_mlrun = (
        api_gateway_server_side.replace_nuclio_names_with_mlrun_names()
    )
    assert (
        api_gateway_with_replaced_nuclio_names_to_mlrun.get_function_names()
        == api_gateway_client_side.spec.functions
    )


@pytest.mark.parametrize(
    "async_spec, expected_mode, expected_async_struct, expected_workers",
    [
        # None case - sync mode with default workers
        (None, "sync", None, 8),
        # Async enabled with default max_connections
        (
            mlrun.runtimes.nuclio.function.AsyncSpec(enabled=True),
            "async",
            {"maxConnectionsNumber": None, "connectionAvailabilityTimeout": None},
            1,
        ),
        # Async enabled with custom settings
        (
            mlrun.runtimes.nuclio.function.AsyncSpec(
                enabled=True, max_connections=500, connection_availability_timeout=30
            ),
            "async",
            {"maxConnectionsNumber": 500, "connectionAvailabilityTimeout": 30},
            1,
        ),
        # Async explicitly disabled
        (
            mlrun.runtimes.nuclio.function.AsyncSpec(enabled=False),
            "sync",
            None,
            8,
        ),
    ],
)
@pytest.mark.parametrize("nuclio_support_async", [True, False])
def test_with_http_async_spec(
    async_spec,
    expected_mode,
    expected_async_struct,
    expected_workers,
    nuclio_support_async,
):
    """Test with_http method with various async_spec configurations."""
    func = mlrun.runtimes.nuclio.function.RemoteRuntime()

    with patch(
        "mlrun.runtimes.nuclio.function.validate_nuclio_version_compatibility",
        return_value=nuclio_support_async,
    ):
        if not nuclio_support_async and async_spec is not None:
            with pytest.raises(
                mlrun.errors.MLRunValueError,
                match="Async spec is only supported from Nuclio 1.15.3",
            ):
                func.with_http(async_spec=async_spec)
        else:
            func.with_http(async_spec=async_spec)
            trigger = func.spec.config.get("spec.triggers.http")
            assert trigger is not None
            if nuclio_support_async:
                # Check mode
                assert trigger.get("mode") == expected_mode

                # Check workers
                assert trigger.get("maxWorkers") == expected_workers
            else:
                assert trigger.get("mode") is None
                assert (
                    trigger.get("maxWorkers") == 8
                )  # Default workers when async is not supported

            # Check async struct
            if expected_async_struct is not None:
                assert trigger.get("async") == expected_async_struct
            else:
                assert "async" not in trigger


@pytest.mark.parametrize(
    ("nuclio_state", "expected_state"),
    [
        # live state kept verbatim (a serving version survives a failed redeploy)
        ("ready", "ready"),
        # no function / query fails -> error
        (None, mlrun.common.schemas.FunctionState.error),
    ],
)
def test_deploy_function_failure_persists_nuclio_state(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
    nuclio_state,
    expected_state,
):
    """A deploy failure persists Nuclio's live state, correcting the build phase's
    premature "ready"; no function / unreachable -> error."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = "test-app"

    fn = mlrun.new_function(name=func_name, kind="application", project=PROJECT)
    fn.status.state = mlrun.common.schemas.FunctionState.ready
    services.api.crud.Functions().store_function(
        db, fn.to_dict(), func_name, PROJECT, tag="latest", versioned=False
    )

    if nuclio_state is None:
        deploy_status_mock = patch(
            "services.api.crud.runtimes.nuclio.function.get_nuclio_deploy_status",
            side_effect=mlrun.errors.MLRunNotFoundError("function not found"),
        )
    else:
        deploy_status_mock = patch(
            "services.api.crud.runtimes.nuclio.function.get_nuclio_deploy_status",
            return_value=(nuclio_state, None, func_name, 0, "", None),
        )

    with (
        patch(
            "services.api.launcher.ServerSideLauncher.enrich_runtime",
            side_effect=mlrun.errors.MLRunNotFoundError("code artifact not found"),
        ),
        deploy_status_mock,
    ):
        with pytest.raises(fastapi.HTTPException) as exc_info:
            _deploy_function(
                db_session=db,
                auth_info=mlrun.common.schemas.AuthInfo(),
                project=PROJECT,
                name=func_name,
                function={
                    "kind": "application",
                    "metadata": {"name": func_name, "project": PROJECT},
                },
                builder_env=None,
                client_version=None,
                client_python_version=None,
            )

    assert exc_info.value.status_code == HTTPStatus.BAD_REQUEST.value
    stored = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    assert stored["status"]["state"] == expected_state


def test_deploy_function_failure_status_update_error_is_swallowed(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    """A failed status write must not mask the original deploy error."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = "test-app"
    fn = mlrun.new_function(name=func_name, kind="application", project=PROJECT)
    services.api.crud.Functions().store_function(
        db, fn.to_dict(), func_name, PROJECT, tag="latest", versioned=False
    )

    with (
        patch(
            "services.api.launcher.ServerSideLauncher.enrich_runtime",
            side_effect=mlrun.errors.MLRunNotFoundError("code artifact not found"),
        ),
        patch(
            "services.api.crud.runtimes.nuclio.function.get_nuclio_deploy_status",
            side_effect=mlrun.errors.MLRunNotFoundError("function not found"),
        ),
        patch(
            "services.api.crud.Functions.store_function",
            side_effect=Exception("db unavailable"),
        ),
    ):
        with pytest.raises(fastapi.HTTPException) as exc_info:
            _deploy_function(
                db_session=db,
                auth_info=mlrun.common.schemas.AuthInfo(),
                project=PROJECT,
                name=func_name,
                function={
                    "kind": "application",
                    "metadata": {"name": func_name, "project": PROJECT},
                },
                builder_env=None,
                client_version=None,
                client_python_version=None,
            )

    assert exc_info.value.status_code == HTTPStatus.BAD_REQUEST.value
    assert "code artifact not found" in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "kind",
    [mlrun.runtimes.RuntimeKinds.remote, mlrun.runtimes.RuntimeKinds.application],
)
def test_nuclio_app_track_models_raises_on_missing_credentials(kind):
    """_deploy_nuclio_runtime must reject remote/application functions with track_models when credentials are unset."""
    fn = mlrun.new_function(name="test-fn", kind=kind, project=PROJECT)
    fn.spec.track_models = True

    with (
        patch(
            "services.api.api.endpoints.nuclio.process_model_monitoring_secret",
            return_value=None,
        ),
        patch(
            "services.api.crud.model_monitoring.deployment.MonitoringDeployment.check_if_credentials_are_set",
            side_effect=mlrun.errors.MLRunBadRequestError("credentials not set"),
        ),
    ):
        with pytest.raises(fastapi.HTTPException) as exc_info:
            _deploy_nuclio_runtime(
                auth_info=mlrun.common.schemas.AuthInfo(),
                builder_env=None,
                client_python_version=None,
                client_version=None,
                db_session=MagicMock(),
                fn=fn,
            )
    assert exc_info.value.status_code == HTTPStatus.BAD_REQUEST.value


@pytest.mark.parametrize(
    "kind",
    [mlrun.runtimes.RuntimeKinds.remote, mlrun.runtimes.RuntimeKinds.application],
)
def test_nuclio_app_track_models_calls_credential_check(kind):
    """_deploy_nuclio_runtime must call check_if_credentials_are_set for remote/application with track_models."""
    fn = mlrun.new_function(name="test-fn", kind=kind, project=PROJECT)
    fn.spec.track_models = True

    with (
        patch(
            "services.api.api.endpoints.nuclio.process_model_monitoring_secret",
            return_value=None,
        ),
        patch(
            "services.api.crud.model_monitoring.deployment.MonitoringDeployment.check_if_credentials_are_set"
        ) as mock_check,
        patch("services.api.crud.runtimes.nuclio.function.deploy_nuclio_function"),
    ):
        _deploy_nuclio_runtime(
            auth_info=mlrun.common.schemas.AuthInfo(),
            builder_env=None,
            client_python_version=None,
            client_version=None,
            db_session=MagicMock(),
            fn=fn,
        )

    mock_check.assert_called_once()


def _store_nuclio_function(db, kind, status=None, command="", description=""):
    func_name = f"test-{kind}"
    fn = mlrun.new_function(name=func_name, kind=kind, project=PROJECT)
    fn.spec.command = command
    fn.spec.description = description
    fn.status = status or {"state": mlrun.common.schemas.FunctionState.deploying}
    services.api.crud.Functions().store_function(
        db, fn.to_dict(), func_name, PROJECT, tag="latest", versioned=False
    )
    return func_name


def _get_nuclio_deploy_status(
    client,
    func_name,
    nuclio_status,
    api_gateway_urls=None,
    state=mlrun.common.schemas.FunctionState.ready,
):
    with (
        patch(
            "services.api.crud.runtimes.nuclio.function.get_nuclio_deploy_status",
            return_value=(
                state,
                None,
                f"nuclio-{func_name}",
                1,
                "deploy logs",
                nuclio_status,
            ),
        ),
        patch(
            "services.api.api.endpoints.nuclio._get_api_gateways_urls_for_function",
            return_value=api_gateway_urls or [],
        ),
        services.api.tests.unit.api.utils.mock_function_read_only_permissions(),
    ):
        return client.get(
            f"projects/{PROJECT}/nuclio/{func_name}/deploy",
            params={"tag": "latest"},
        )


@pytest.mark.parametrize("kind", ["remote", "serving"])
def test_deploy_status_read_only_persists_invocation_command(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
    kind,
):
    """A function reader can poll deploy status (including its logs), and the server
    persists the ready function's invocation command on both the latest and versioned copies."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = _store_nuclio_function(db, kind)

    response = _get_nuclio_deploy_status(
        client,
        func_name,
        nuclio_status={
            "externalInvocationUrls": ["ext.example.com"],
            "internalInvocationUrls": ["int.svc:8080"],
            "containerImage": "some-image",
        },
    )

    assert response.status_code == HTTPStatus.OK.value
    assert response.text == "deploy logs"
    assert response.headers["x-mlrun-function-status"] == "ready"
    latest = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    versioned = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, hash_key=latest["metadata"]["hash"]
    )
    for stored in (latest, versioned):
        assert stored["spec"]["command"] == "http://ext.example.com"
        assert stored["status"]["state"] == "ready"

    # Storing the function directly is still forbidden for the reader
    with services.api.tests.unit.api.utils.mock_function_read_only_permissions():
        response = client.post(f"projects/{PROJECT}/functions/{func_name}", json=latest)
    assert response.status_code == HTTPStatus.FORBIDDEN.value


def test_deploy_status_redeploy_fixes_stale_invocation_command(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    """A ready redeploy with an unchanged status still stores the corrected command."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = _store_nuclio_function(
        db,
        "remote",
        status={
            "state": mlrun.common.schemas.FunctionState.ready,
            "nuclio_name": "nuclio-test-remote",
            "internal_invocation_urls": ["int.svc:8080"],
            "external_invocation_urls": [],
            "address": "",
            "container_image": "some-image",
        },
        command="http://stale.example.com",
    )

    with patch.object(
        services.api.crud.Functions,
        "store_function",
        wraps=services.api.crud.Functions().store_function,
    ) as store_function:
        response = _get_nuclio_deploy_status(
            client,
            func_name,
            nuclio_status={
                "internalInvocationUrls": ["int.svc:8080"],
                "containerImage": "some-image",
            },
        )
        assert response.status_code == HTTPStatus.OK.value
        store_function.assert_called_once()

        # Once the command is up to date, polling no longer stores the function
        store_function.reset_mock()
        response = _get_nuclio_deploy_status(
            client,
            func_name,
            nuclio_status={
                "internalInvocationUrls": ["int.svc:8080"],
                "containerImage": "some-image",
            },
        )
        assert response.status_code == HTTPStatus.OK.value
        store_function.assert_not_called()

    latest = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    assert latest["spec"]["command"] == "http://int.svc:8080"


def test_deploy_status_keeps_api_gateway_url_scheme(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    """An API gateway URL that already has a scheme is persisted without another prefix."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = _store_nuclio_function(db, "remote")

    response = _get_nuclio_deploy_status(
        client,
        func_name,
        nuclio_status={
            "internalInvocationUrls": ["int.svc:8080"],
            "containerImage": "some-image",
        },
        api_gateway_urls=["https://gateway.example.com/path"],
    )

    assert response.status_code == HTTPStatus.OK.value
    latest = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    assert latest["spec"]["command"] == "https://gateway.example.com/path"


def test_deploy_status_keeps_application_entrypoint_command(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    """An application's command is its entrypoint and must not become an invocation URL."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = _store_nuclio_function(db, "application", command="app.py")

    response = _get_nuclio_deploy_status(
        client,
        func_name,
        nuclio_status={
            "externalInvocationUrls": ["ext.example.com"],
            "containerImage": "some-image",
        },
    )

    assert response.status_code == HTTPStatus.OK.value
    latest = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    assert latest["status"]["state"] == "ready"
    assert latest["spec"]["command"] == "app.py"


def test_deploy_status_ready_links_model_endpoint_to_the_new_version(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    """An endpoint stays reachable by the function's "latest" tag during a deployment, and is linked to the new
    function version only when the deployment becomes ready."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = _store_nuclio_function(db, "serving")
    _store_model_endpoint(db, func_name)
    nuclio_status = {"internalInvocationUrls": ["int.svc:8080"]}

    response = _get_nuclio_deploy_status(client, func_name, nuclio_status)
    assert response.status_code == HTTPStatus.OK.value
    first_version = _get_version_of_latest_function(db, func_name)
    assert _get_linked_function_version(db, func_name) == first_version

    # redeploy with a different spec
    _store_nuclio_function(db, "serving", description="changed")
    for state in (
        mlrun.common.schemas.FunctionState.building,
        mlrun.common.schemas.FunctionState.error,
        mlrun.common.schemas.FunctionState.unhealthy,
    ):
        _get_nuclio_deploy_status(client, func_name, nuclio_status, state=state)
        assert _get_linked_function_version(db, func_name) == first_version

    _get_nuclio_deploy_status(client, func_name, nuclio_status)
    second_version = _get_version_of_latest_function(db, func_name)
    assert second_version != first_version
    assert _get_linked_function_version(db, func_name) == second_version


def test_redeploy_that_is_ready_at_the_first_poll_stores_a_version(
    db: sqlalchemy.orm.Session,
    client: fastapi.testclient.TestClient,
):
    """The redeployed function has the status of the previous deployment, which is the same as the new one."""
    services.api.tests.unit.api.utils.create_project(client, PROJECT)
    func_name = _store_nuclio_function(db, "serving")
    _store_model_endpoint(db, func_name)
    nuclio_status = {
        "internalInvocationUrls": ["int.svc:8080"],
        "containerImage": "some-image",
    }
    _get_nuclio_deploy_status(client, func_name, nuclio_status)
    first_version = _get_version_of_latest_function(db, func_name)

    function = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    function["metadata"]["tag"] = "latest"
    function["spec"]["description"] = "changed"
    with (
        patch.object(
            services.api.api.endpoints.nuclio,
            "_deploy_nuclio_runtime",
            side_effect=lambda *args: args[-1],
        ),
        patch(
            "framework.api.utils.apply_enrichment_and_validation_on_function",
        ),
        patch("services.api.launcher.ServerSideLauncher.enrich_runtime"),
        patch(
            "services.api.launcher.ServerSideLauncher.enrich_and_validate_auth_token_name"
        ),
    ):
        services.api.api.endpoints.nuclio._deploy_function(
            db_session=db,
            auth_info=mlrun.common.schemas.AuthInfo(),
            project=PROJECT,
            name=func_name,
            function=function,
            builder_env={},
            client_version="",
            client_python_version="",
        )
    deployed = services.api.crud.Functions().get_function(
        db, func_name, PROJECT, tag="latest"
    )
    assert deployed["status"]["state"] == mlrun.common.schemas.FunctionState.deploying

    _get_nuclio_deploy_status(client, func_name, nuclio_status)

    second_version = _get_version_of_latest_function(db, func_name)
    assert second_version != first_version
    assert _get_linked_function_version(db, func_name) == second_version


def _store_model_endpoint(db: sqlalchemy.orm.Session, func_name: str) -> None:
    framework.utils.singletons.db.get_db().store_model_endpoint(
        db,
        mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "endpoint", "project": PROJECT},
            spec={"function_name": func_name, "function_tag": "latest"},
            status={"monitoring_mode": "enabled"},
        ),
    )


def _get_function_uid(db: sqlalchemy.orm.Session, *criteria) -> str:
    db.expire_all()
    return (
        db.query(framework.db.sqldb.models.Function.uid)
        .filter(framework.db.sqldb.models.Function.project == PROJECT, *criteria)
        .one()
        .uid
    )


def _get_version_of_latest_function(db: sqlalchemy.orm.Session, func_name: str) -> str:
    function = framework.db.sqldb.models.Function
    uid = _get_function_uid(
        db, function.name == func_name, function.tags.any(function.Tag.name == "latest")
    )
    assert not uid.startswith("unversioned")
    return uid


def _get_linked_function_version(db: sqlalchemy.orm.Session, func_name: str) -> str:
    # the endpoint must also be found by the function tag
    endpoint = framework.utils.singletons.db.get_db().get_model_endpoint(
        db,
        project=PROJECT,
        name="endpoint",
        function_name=func_name,
        function_tag="latest",
    )
    model_endpoint = framework.db.sqldb.models.ModelEndpoint
    function_id = (
        db.query(model_endpoint.function_id)
        .filter(model_endpoint.uid == endpoint.metadata.uid)
        .scalar()
    )
    return _get_function_uid(db, framework.db.sqldb.models.Function.id == function_id)

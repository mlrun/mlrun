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

import unittest.mock
from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import mlrun.common.schemas
import mlrun.errors

import framework.utils.auth.verifier
import framework.utils.singletons.project_member
import services.api.crud

PROJECT = "my-project"
ISSUERS_PATH = f"projects/{PROJECT}/trusted-issuers"
ISSUER_BODY = {
    "name": "okta",
    "issuer_url": "https://example.okta.com",
    "audiences": ["my-audience"],
}


@pytest.fixture
def ensure_project_mock(monkeypatch) -> unittest.mock.Mock:
    ensure_project = unittest.mock.Mock()
    monkeypatch.setattr(
        framework.utils.singletons.project_member.get_project_member(),
        "ensure_project",
        ensure_project,
    )
    return ensure_project


@pytest.fixture
def query_resource_permissions_mock(monkeypatch) -> unittest.mock.AsyncMock:
    query = unittest.mock.AsyncMock(return_value=True)
    monkeypatch.setattr(
        framework.utils.auth.verifier.AuthVerifier(),
        "query_project_resource_permissions",
        query,
    )
    return query


@pytest.fixture
def query_project_permissions_mock(monkeypatch) -> unittest.mock.AsyncMock:
    query = unittest.mock.AsyncMock(return_value=True)
    monkeypatch.setattr(
        framework.utils.auth.verifier.AuthVerifier(),
        "query_project_permissions",
        query,
    )
    return query


def test_store_trusted_issuer(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
):
    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers, "store_trusted_issuer"
    ) as store_call:
        response = client.post(ISSUERS_PATH, json=ISSUER_BODY)
    assert response.status_code == HTTPStatus.CREATED.value
    ensure_project_mock.assert_called_once()
    query_resource_permissions_mock.assert_awaited_once()
    assert query_resource_permissions_mock.await_args.args[:4] == (
        mlrun.common.schemas.AuthorizationResourceTypes.trusted_issuer,
        PROJECT,
        "",
        mlrun.common.schemas.AuthorizationAction.store,
    )
    assert (
        query_resource_permissions_mock.await_args.kwargs["resource_namespace"]
        == mlrun.common.schemas.AuthorizationResourceNamespace.common
    )
    store_call.assert_called_once()


@pytest.mark.parametrize("has_full_access", [True, False])
def test_get_trusted_issuer_full_access_by_permission(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
    query_project_permissions_mock,
    has_full_access,
):
    query_resource_permissions_mock.return_value = has_full_access
    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers,
        "get_trusted_issuer",
        return_value=mlrun.common.schemas.TrustedIssuer(name="okta"),
    ) as get_call:
        response = client.get(f"{ISSUERS_PATH}/okta")
    assert response.status_code == HTTPStatus.OK.value
    assert response.json()["name"] == "okta"
    get_call.assert_called_once_with(PROJECT, "okta", full_access=has_full_access)
    query_project_permissions_mock.assert_awaited_once()
    assert query_resource_permissions_mock.await_args.args[2] == ""
    assert query_resource_permissions_mock.await_args.kwargs == {
        "raise_on_forbidden": False,
        "resource_namespace": mlrun.common.schemas.AuthorizationResourceNamespace.common,
    }


def test_get_missing_trusted_issuer(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
    query_project_permissions_mock,
):
    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers,
        "get_trusted_issuer",
        side_effect=mlrun.errors.MLRunNotFoundError("missing"),
    ):
        response = client.get(f"{ISSUERS_PATH}/okta")
    assert response.status_code == HTTPStatus.NOT_FOUND.value


def test_delete_trusted_issuer(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
):
    with (
        unittest.mock.patch.object(
            services.api.crud.TrustedIssuers, "verify_issuer_not_in_use"
        ) as verify_call,
        unittest.mock.patch.object(
            services.api.crud.TrustedIssuers, "delete_trusted_issuer"
        ) as delete_call,
    ):
        response = client.delete(f"{ISSUERS_PATH}/okta")
    assert response.status_code == HTTPStatus.NO_CONTENT.value
    verify_call.assert_awaited_once()
    assert verify_call.await_args.args[:2] == (PROJECT, "okta")
    delete_call.assert_called_once_with(PROJECT, "okta")
    assert (
        query_resource_permissions_mock.await_args.args[3]
        == mlrun.common.schemas.AuthorizationAction.delete
    )


def test_store_trusted_issuer_updates_an_existing_issuer(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
):
    updated_body = ISSUER_BODY | {"audiences": ["other-audience"]}
    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers, "store_trusted_issuer"
    ) as store_call:
        response = client.post(ISSUERS_PATH, json=ISSUER_BODY)
        assert response.status_code == HTTPStatus.CREATED.value
        response = client.post(ISSUERS_PATH, json=updated_body)
        assert response.status_code == HTTPStatus.CREATED.value
    assert store_call.call_count == 2
    assert store_call.call_args.args[1].audiences == ["other-audience"]


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("post", ISSUERS_PATH, ISSUER_BODY),
        ("get", ISSUERS_PATH, None),
        ("get", f"{ISSUERS_PATH}/okta", None),
        ("delete", f"{ISSUERS_PATH}/okta", None),
    ],
)
def test_missing_project_is_not_found(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
    query_project_permissions_mock,
    method,
    path,
    body,
):
    ensure_project_mock.side_effect = mlrun.errors.MLRunNotFoundError("no project")

    response = getattr(client, method)(path, **({"json": body} if body else {}))

    assert response.status_code == HTTPStatus.NOT_FOUND.value
    query_resource_permissions_mock.assert_not_awaited()


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("post", ISSUERS_PATH, ISSUER_BODY),
        ("delete", f"{ISSUERS_PATH}/okta", None),
    ],
)
def test_forbidden_caller_cannot_write(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
    method,
    path,
    body,
):
    query_resource_permissions_mock.side_effect = mlrun.errors.MLRunAccessDeniedError(
        "forbidden"
    )

    with (
        unittest.mock.patch.object(
            services.api.crud.TrustedIssuers, "store_trusted_issuer"
        ) as store_call,
        unittest.mock.patch.object(
            services.api.crud.TrustedIssuers, "delete_trusted_issuer"
        ) as delete_call,
    ):
        response = getattr(client, method)(path, **({"json": body} if body else {}))

    assert response.status_code == HTTPStatus.FORBIDDEN.value
    store_call.assert_not_called()
    delete_call.assert_not_called()


def test_forbidden_project_reader_cannot_list(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
    query_project_permissions_mock,
):
    query_project_permissions_mock.side_effect = mlrun.errors.MLRunAccessDeniedError(
        "forbidden"
    )

    response = client.get(ISSUERS_PATH)

    assert response.status_code == HTTPStatus.FORBIDDEN.value
    query_resource_permissions_mock.assert_not_awaited()


@pytest.mark.parametrize("has_full_access", [True, False])
def test_list_trusted_issuers_full_access_by_permission(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
    query_project_permissions_mock,
    has_full_access,
):
    query_resource_permissions_mock.return_value = has_full_access
    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers,
        "list_trusted_issuers",
        return_value=[mlrun.common.schemas.TrustedIssuer(name="okta")],
    ) as list_call:
        response = client.get(ISSUERS_PATH)
    assert response.status_code == HTTPStatus.OK.value
    assert response.json()[0]["name"] == "okta"
    list_call.assert_called_once_with(PROJECT, full_access=has_full_access)
    query_project_permissions_mock.assert_awaited_once()
    assert query_resource_permissions_mock.await_args.kwargs == {
        "raise_on_forbidden": False,
        "resource_namespace": mlrun.common.schemas.AuthorizationResourceNamespace.common,
    }

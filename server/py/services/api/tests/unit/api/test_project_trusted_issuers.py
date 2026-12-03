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
        "okta",
        mlrun.common.schemas.AuthorizationAction.create,
    )
    store_call.assert_called_once()


def test_get_and_delete_trusted_issuer(
    db: Session,
    client: TestClient,
    ensure_project_mock,
    query_resource_permissions_mock,
):
    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers,
        "get_trusted_issuer",
        return_value=mlrun.common.schemas.TrustedIssuer(**ISSUER_BODY),
    ):
        response = client.get(f"{ISSUERS_PATH}/okta")
    assert response.status_code == HTTPStatus.OK.value
    assert response.json()["name"] == "okta"
    assert (
        query_resource_permissions_mock.await_args.args[3]
        == mlrun.common.schemas.AuthorizationAction.read
    )

    with unittest.mock.patch.object(
        services.api.crud.TrustedIssuers, "delete_trusted_issuer"
    ) as delete_call:
        response = client.delete(f"{ISSUERS_PATH}/okta")
    assert response.status_code == HTTPStatus.NO_CONTENT.value
    delete_call.assert_called_once_with(PROJECT, "okta")
    assert (
        query_resource_permissions_mock.await_args.args[3]
        == mlrun.common.schemas.AuthorizationAction.delete
    )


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
        return_value=[mlrun.common.schemas.TrustedIssuerOut(name="okta")],
    ) as list_call:
        response = client.get(ISSUERS_PATH)
    assert response.status_code == HTTPStatus.OK.value
    assert response.json()[0]["name"] == "okta"
    list_call.assert_called_once_with(PROJECT, full_access=has_full_access)
    query_project_permissions_mock.assert_awaited_once()
    assert query_resource_permissions_mock.await_args.kwargs == {
        "raise_on_forbidden": False
    }

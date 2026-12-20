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

import json
import unittest.mock

import pytest

import mlrun.common.constants as mlrun_constants
import mlrun.common.schemas
import mlrun.errors

import services.api.crud

PROJECT = "my-project"
AUTH_INFO = mlrun.common.schemas.AuthInfo()


@pytest.fixture
def k8s_helper(monkeypatch: pytest.MonkeyPatch) -> unittest.mock.MagicMock:
    helper = unittest.mock.MagicMock()
    helper.read_configmap_data.return_value = None
    monkeypatch.setattr(
        "framework.utils.singletons.k8s.get_k8s_helper", lambda *a, **k: helper
    )
    return helper


@pytest.fixture(autouse=True)
def nuclio_client(monkeypatch: pytest.MonkeyPatch) -> unittest.mock.MagicMock:
    mlrun.mlconf.nuclio_version = "1.18.1"
    client = unittest.mock.MagicMock()
    client.count_functions_using_issuer = unittest.mock.AsyncMock(return_value=0)
    client_context = unittest.mock.MagicMock()
    client_context.__aenter__.return_value = client
    client.client_factory = unittest.mock.MagicMock(return_value=client_context)
    monkeypatch.setattr(
        "framework.utils.clients.async_nuclio.Client", client.client_factory
    )
    return client


def _issuer(name: str = "okta", **kwargs) -> mlrun.common.schemas.TrustedIssuer:
    kwargs.setdefault("issuer_url", f"https://{name}.example.com")
    return mlrun.common.schemas.TrustedIssuer(name=name, **kwargs)


def _stored_issuer(issuer: mlrun.common.schemas.TrustedIssuer) -> str:
    return services.api.crud.TrustedIssuers._serialize_issuer(issuer)


def test_store_trusted_issuer_writes_only_the_set_fields(k8s_helper):
    mlrun.mlconf.trusted_issuers.configmap_prefix = "custom-issuers"

    services.api.crud.TrustedIssuers().store_trusted_issuer(
        PROJECT, _issuer(audiences=["aud"])
    )

    store_call = k8s_helper.store_configmap_keys.call_args
    assert store_call.kwargs["name"] == f"custom-issuers-{PROJECT}"
    # The project label lets project deletion remove the ConfigMap with the project's other ConfigMaps.
    assert store_call.kwargs["labels"] == {
        mlrun_constants.MLRunInternalLabels.project: PROJECT
    }
    assert list(store_call.kwargs["data"]) == ["okta"]
    # Only the fields that were set are written, with no MLRun-side defaults.
    assert json.loads(_stored_value(k8s_helper)) == {
        "issuer_name": "okta",
        "issuer_url": "https://okta.example.com",
        "audiences": ["aud"],
    }


@pytest.mark.parametrize(
    "issuer_kwargs",
    [
        {},
        {
            "jwks_url": "https://okta.example.com/keys",
            "audiences": ["aud"],
            "identity_claim": "email",
        },
    ],
)
def test_stored_issuer_round_trip(k8s_helper, issuer_kwargs):
    issuer = _issuer(**issuer_kwargs)
    services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, issuer)
    stored = _stored_value(k8s_helper)
    assert "name" not in json.loads(stored)
    k8s_helper.read_configmap_data.return_value = {"okta": stored}

    for issuer_out in (
        services.api.crud.TrustedIssuers().get_trusted_issuer(
            PROJECT, "okta", full_access=True
        ),
        services.api.crud.TrustedIssuers().list_trusted_issuers(
            PROJECT, full_access=True
        )[0],
    ):
        assert issuer_out == mlrun.common.schemas.TrustedIssuer(**issuer.model_dump())


@pytest.mark.parametrize(
    "issuer_kwargs",
    [
        {"name": ""},
        {"name": "bad name"},
        {"name": "Upper"},
        {"name": "under_score"},
        {"name": ".."},
        {"name": "a" * 254},
        {"issuer_url": None},
        {"issuer_url": ""},
        {"issuer_url": "http://insecure.example.com"},
        {"issuer_url": "https://"},
        {"issuer_url": "https://["},
        {"jwks_url": "https://["},
        {"jwks_url": "http://insecure.example.com/jwks"},
    ],
)
def test_store_trusted_issuer_validation(k8s_helper, issuer_kwargs):
    issuer_kwargs = {
        "name": "okta",
        "issuer_url": "https://x.example.com",
    } | issuer_kwargs
    issuer = mlrun.common.schemas.TrustedIssuer(**issuer_kwargs)

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, issuer)

    k8s_helper.store_configmap_keys.assert_not_called()


@pytest.mark.parametrize(
    "optional_fields",
    [
        {},
        {"jwks_url": None, "audiences": None, "identity_claim": None},
        {"jwks_url": "", "audiences": [], "identity_claim": ""},
    ],
)
def test_store_trusted_issuer_with_unset_optional_fields(k8s_helper, optional_fields):
    services.api.crud.TrustedIssuers().store_trusted_issuer(
        PROJECT, _issuer(**optional_fields)
    )

    # Unset optional fields are left out of what is written, whatever form they arrived in.
    stored = _stored_value(k8s_helper)
    assert json.loads(stored) == {
        "issuer_name": "okta",
        "issuer_url": "https://okta.example.com",
    }


def test_store_trusted_issuer_ignores_jwks_cache_ttl(k8s_helper):
    issuer = mlrun.common.schemas.TrustedIssuer(
        name="okta", issuer_url="https://okta.example.com", jwks_cache_ttl="10m"
    )

    services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, issuer)

    stored = _stored_value(k8s_helper)
    assert "jwks_cache_ttl" not in json.loads(stored)


def test_list_trusted_issuers_names_only_without_full_access(k8s_helper):
    k8s_helper.read_configmap_data.return_value = {
        "b": _stored_issuer(_issuer("b")),
        "a": _stored_issuer(_issuer("a")),
    }

    issuers = services.api.crud.TrustedIssuers().list_trusted_issuers(PROJECT)

    assert issuers == [
        mlrun.common.schemas.TrustedIssuer(name="a"),
        mlrun.common.schemas.TrustedIssuer(name="b"),
    ]


def test_list_trusted_issuers_full_access(k8s_helper):
    k8s_helper.read_configmap_data.return_value = {
        "a": _stored_issuer(_issuer("a", audiences=["aud"]))
    }

    issuers = services.api.crud.TrustedIssuers().list_trusted_issuers(
        PROJECT, full_access=True
    )

    assert issuers == [
        mlrun.common.schemas.TrustedIssuer(
            name="a", issuer_url="https://a.example.com", audiences=["aud"]
        )
    ]


def test_list_trusted_issuers_missing_configmap_is_empty(k8s_helper):
    k8s_helper.read_configmap_data.return_value = None

    assert services.api.crud.TrustedIssuers().list_trusted_issuers(PROJECT) == []


def test_get_trusted_issuer(k8s_helper):
    k8s_helper.read_configmap_data.return_value = {"a": _stored_issuer(_issuer("a"))}

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(
        PROJECT, "a", full_access=True
    ) == mlrun.common.schemas.TrustedIssuer(
        name="a", issuer_url="https://a.example.com"
    )
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        services.api.crud.TrustedIssuers().get_trusted_issuer(PROJECT, "missing")


def test_get_trusted_issuer_names_only_without_full_access(k8s_helper):
    k8s_helper.read_configmap_data.return_value = {"a": _stored_issuer(_issuer("a"))}

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(
        PROJECT, "a"
    ) == mlrun.common.schemas.TrustedIssuer(name="a")


def test_get_trusted_issuer_without_stored_name_falls_back_to_key(k8s_helper):
    k8s_helper.read_configmap_data.return_value = {
        "a": json.dumps({"issuer_url": "https://a.example.com"})
    }

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(
        PROJECT, "a", full_access=True
    ) == mlrun.common.schemas.TrustedIssuer(
        name="a", issuer_url="https://a.example.com"
    )


def test_store_trusted_issuer_retries_on_conflict(k8s_helper):
    k8s_helper.store_configmap_keys.side_effect = [
        mlrun.errors.MLRunConflictError("conflict"),
        None,
    ]

    services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, _issuer())

    assert k8s_helper.store_configmap_keys.call_count == 2


def test_store_trusted_issuer_does_not_retry_other_errors(k8s_helper):
    k8s_helper.store_configmap_keys.side_effect = mlrun.errors.MLRunAccessDeniedError(
        "denied"
    )

    with pytest.raises(mlrun.errors.MLRunAccessDeniedError):
        services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, _issuer())

    assert k8s_helper.store_configmap_keys.call_count == 1


def test_delete_trusted_issuer_deletes_the_configmap_when_it_was_the_last(
    k8s_helper,
):
    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    k8s_helper.delete_configmap_keys.assert_called_once_with(
        name=f"{mlrun.mlconf.trusted_issuers.configmap_prefix}-{PROJECT}",
        keys=["a"],
        delete_if_empty=True,
    )


def test_delete_trusted_issuer_retries_on_conflict(k8s_helper):
    k8s_helper.delete_configmap_keys.side_effect = [
        mlrun.errors.MLRunConflictError("conflict"),
        None,
    ]

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    assert k8s_helper.delete_configmap_keys.call_count == 2


async def test_verify_issuer_not_in_use_counts_the_functions(nuclio_client):
    await services.api.crud.TrustedIssuers().verify_issuer_not_in_use(
        PROJECT, "a", AUTH_INFO
    )

    nuclio_client.client_factory.assert_called_once_with(AUTH_INFO)
    nuclio_client.count_functions_using_issuer.assert_awaited_once_with(PROJECT, "a")


async def test_verify_issuer_not_in_use_rejects_an_issuer_in_use(nuclio_client):
    nuclio_client.count_functions_using_issuer.return_value = 2

    with pytest.raises(mlrun.errors.MLRunConflictError, match="in use by 2 functions"):
        await services.api.crud.TrustedIssuers().verify_issuer_not_in_use(
            PROJECT, "a", AUTH_INFO
        )


async def test_verify_issuer_not_in_use_raises_when_nuclio_fails(nuclio_client):
    nuclio_client.count_functions_using_issuer.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await services.api.crud.TrustedIssuers().verify_issuer_not_in_use(
            PROJECT, "a", AUTH_INFO
        )


async def test_verify_issuer_not_in_use_skips_the_check_on_old_nuclio(nuclio_client):
    mlrun.mlconf.nuclio_version = "1.18.0"

    await services.api.crud.TrustedIssuers().verify_issuer_not_in_use(
        PROJECT, "a", AUTH_INFO
    )

    nuclio_client.count_functions_using_issuer.assert_not_called()


@pytest.mark.parametrize("project", ["", None])
def test_empty_project_name_is_rejected(k8s_helper, project):
    trusted_issuers = services.api.crud.TrustedIssuers()
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        trusted_issuers.store_trusted_issuer(project, _issuer())
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        trusted_issuers.delete_trusted_issuer(project, "okta")
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        trusted_issuers.list_trusted_issuers(project)
    k8s_helper.read_configmap_data.assert_not_called()
    k8s_helper.store_configmap_keys.assert_not_called()
    k8s_helper.delete_configmap_keys.assert_not_called()


def _stored_value(k8s_helper: unittest.mock.MagicMock) -> str:
    return next(iter(k8s_helper.store_configmap_keys.call_args.kwargs["data"].values()))

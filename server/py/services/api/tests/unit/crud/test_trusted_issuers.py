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

import mlrun.common.schemas
import mlrun.errors

import services.api.crud

PROJECT = "my-project"


@pytest.fixture
def k8s_helper(monkeypatch: pytest.MonkeyPatch) -> unittest.mock.MagicMock:
    helper = unittest.mock.MagicMock()
    helper.get_project_trusted_issuers.return_value = None
    monkeypatch.setattr(
        "framework.utils.singletons.k8s.get_k8s_helper", lambda *a, **k: helper
    )
    return helper


def _issuer(name: str = "okta", **kwargs) -> mlrun.common.schemas.TrustedIssuer:
    kwargs.setdefault("issuer_url", f"https://{name}.example.com")
    return mlrun.common.schemas.TrustedIssuer(name=name, **kwargs)


def test_store_trusted_issuer_adds_to_existing_issuers(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = {"other": '{"name": "other"}'}

    services.api.crud.TrustedIssuers().store_trusted_issuer(
        PROJECT, _issuer(audiences=["aud"])
    )

    project, stored = k8s_helper.store_project_trusted_issuers.call_args.args
    assert project == PROJECT
    assert stored["other"] == '{"name": "other"}'
    # Only the fields that were set are written, with no MLRun-side defaults.
    assert json.loads(stored["okta"]) == {
        "name": "okta",
        "issuer_url": "https://okta.example.com",
        "audiences": ["aud"],
    }


def test_store_trusted_issuers_replaces_the_whole_list(k8s_helper):
    services.api.crud.TrustedIssuers().store_trusted_issuers(
        PROJECT, [_issuer("a"), _issuer("b")]
    )

    k8s_helper.get_project_trusted_issuers.assert_not_called()
    project, stored = k8s_helper.store_project_trusted_issuers.call_args.args
    assert project == PROJECT
    assert set(stored) == {"a", "b"}


def test_store_trusted_issuers_empty_list_clears(k8s_helper):
    services.api.crud.TrustedIssuers().store_trusted_issuers(PROJECT, [])

    k8s_helper.store_project_trusted_issuers.assert_called_once_with(PROJECT, {})


def test_store_trusted_issuers_rejects_duplicate_names(k8s_helper):
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        services.api.crud.TrustedIssuers().store_trusted_issuers(
            PROJECT, [_issuer("a"), _issuer("a")]
        )

    k8s_helper.store_project_trusted_issuers.assert_not_called()


@pytest.mark.parametrize(
    "issuer_kwargs",
    [
        {"name": ""},
        {"name": "bad name"},
        {"name": "Upper"},
        {"name": "under_score"},
        {"name": ".."},
        {"name": "a" * 254},
        {"issuer_url": "http://insecure.example.com"},
        {"issuer_url": "https://"},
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

    k8s_helper.store_project_trusted_issuers.assert_not_called()


@pytest.mark.parametrize(
    "optional_fields",
    [
        {},
        {"jwks_url": None, "audiences": None, "identity_claim": None},
        # An unset optional field arrives from orca as an empty value.
        {
            "jwks_url": "",
            "audiences": [],
            "identity_claim": "",
            "jwks_cache_ttl": "",
        },
    ],
)
def test_store_trusted_issuer_with_unset_optional_fields(k8s_helper, optional_fields):
    issuer = _issuer(**optional_fields)

    services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, issuer)
    services.api.crud.TrustedIssuers().store_trusted_issuers(PROJECT, [issuer])

    # Unset optional fields are left out of what is written, whatever form they arrived in.
    for call in k8s_helper.store_project_trusted_issuers.call_args_list:
        assert json.loads(call.args[1]["okta"]) == {
            "name": "okta",
            "issuer_url": "https://okta.example.com",
        }


def test_store_trusted_issuer_rejects_jwks_cache_ttl(k8s_helper):
    issuer = _issuer(jwks_cache_ttl="10m")

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, issuer)
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        services.api.crud.TrustedIssuers().store_trusted_issuers(PROJECT, [issuer])

    k8s_helper.store_project_trusted_issuers.assert_not_called()


def test_list_trusted_issuers_names_only_without_full_access(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = {
        "b": _issuer("b").model_dump_json(),
        "a": _issuer("a").model_dump_json(),
    }

    issuers = services.api.crud.TrustedIssuers().list_trusted_issuers(PROJECT)

    assert issuers == [
        mlrun.common.schemas.TrustedIssuerOut(name="a"),
        mlrun.common.schemas.TrustedIssuerOut(name="b"),
    ]


def test_list_trusted_issuers_full_access(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = {
        "a": _issuer("a", audiences=["aud"]).model_dump_json(exclude_none=True)
    }

    issuers = services.api.crud.TrustedIssuers().list_trusted_issuers(
        PROJECT, full_access=True
    )

    assert issuers == [
        mlrun.common.schemas.TrustedIssuerOut(
            name="a", issuer_url="https://a.example.com", audiences=["aud"]
        )
    ]


def test_list_trusted_issuers_missing_configmap_is_empty(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = None

    assert services.api.crud.TrustedIssuers().list_trusted_issuers(PROJECT) == []


def test_get_trusted_issuer(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = {
        "a": _issuer("a").model_dump_json(exclude_none=True)
    }

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(PROJECT, "a") == (
        _issuer("a")
    )
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        services.api.crud.TrustedIssuers().get_trusted_issuer(PROJECT, "missing")


def test_delete_trusted_issuer(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = {"a": "{}", "b": "{}"}

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    k8s_helper.store_project_trusted_issuers.assert_called_once_with(
        PROJECT, {"b": "{}"}
    )


def test_delete_missing_trusted_issuer_is_a_noop(k8s_helper):
    k8s_helper.get_project_trusted_issuers.return_value = {"b": "{}"}

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    k8s_helper.store_project_trusted_issuers.assert_not_called()

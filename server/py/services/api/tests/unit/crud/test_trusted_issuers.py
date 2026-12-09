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


@pytest.fixture
def k8s_helper(monkeypatch: pytest.MonkeyPatch) -> unittest.mock.MagicMock:
    helper = unittest.mock.MagicMock()
    helper.read_configmap.return_value = None
    monkeypatch.setattr(
        "framework.utils.singletons.k8s.get_k8s_helper", lambda *a, **k: helper
    )
    return helper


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

    body = k8s_helper.create_configmap.call_args.kwargs["body"]
    assert body.metadata.name == f"custom-issuers-{PROJECT}"
    # The project label lets project deletion remove the ConfigMap with the project's other ConfigMaps.
    assert body.metadata.labels == {
        mlrun_constants.MLRunInternalLabels.project: PROJECT
    }
    assert list(body.data) == ["okta"]
    k8s_helper.replace_configmap.assert_not_called()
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
    k8s_helper.read_configmap.return_value = _configmap({"okta": stored})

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

    k8s_helper.create_configmap.assert_not_called()
    k8s_helper.replace_configmap.assert_not_called()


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
    k8s_helper.read_configmap.return_value = _configmap(
        {
            "b": _stored_issuer(_issuer("b")),
            "a": _stored_issuer(_issuer("a")),
        }
    )

    issuers = services.api.crud.TrustedIssuers().list_trusted_issuers(PROJECT)

    assert issuers == [
        mlrun.common.schemas.TrustedIssuer(name="a"),
        mlrun.common.schemas.TrustedIssuer(name="b"),
    ]


def test_list_trusted_issuers_full_access(k8s_helper):
    k8s_helper.read_configmap.return_value = _configmap(
        {"a": _stored_issuer(_issuer("a", audiences=["aud"]))}
    )

    issuers = services.api.crud.TrustedIssuers().list_trusted_issuers(
        PROJECT, full_access=True
    )

    assert issuers == [
        mlrun.common.schemas.TrustedIssuer(
            name="a", issuer_url="https://a.example.com", audiences=["aud"]
        )
    ]


def test_list_trusted_issuers_missing_configmap_is_empty(k8s_helper):
    k8s_helper.read_configmap.return_value = None

    assert services.api.crud.TrustedIssuers().list_trusted_issuers(PROJECT) == []


def test_get_trusted_issuer(k8s_helper):
    k8s_helper.read_configmap.return_value = _configmap(
        {"a": _stored_issuer(_issuer("a"))}
    )

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(
        PROJECT, "a", full_access=True
    ) == mlrun.common.schemas.TrustedIssuer(
        name="a", issuer_url="https://a.example.com"
    )
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        services.api.crud.TrustedIssuers().get_trusted_issuer(PROJECT, "missing")


def test_get_trusted_issuer_names_only_without_full_access(k8s_helper):
    k8s_helper.read_configmap.return_value = _configmap(
        {"a": _stored_issuer(_issuer("a"))}
    )

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(
        PROJECT, "a"
    ) == mlrun.common.schemas.TrustedIssuer(name="a")


def test_get_trusted_issuer_without_stored_name_falls_back_to_key(k8s_helper):
    k8s_helper.read_configmap.return_value = _configmap(
        {"a": json.dumps({"issuer_url": "https://a.example.com"})}
    )

    assert services.api.crud.TrustedIssuers().get_trusted_issuer(
        PROJECT, "a", full_access=True
    ) == mlrun.common.schemas.TrustedIssuer(
        name="a", issuer_url="https://a.example.com"
    )


def test_store_trusted_issuer_merges_into_the_configmap_that_was_read(k8s_helper):
    configmap = _configmap({"other": "{}"})
    k8s_helper.read_configmap.return_value = configmap

    services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, _issuer())

    # The object that was read is the one replaced, so its resourceVersion guards against a concurrent write.
    k8s_helper.replace_configmap.assert_called_once_with(
        f"{mlrun.mlconf.trusted_issuers.configmap_prefix}-{PROJECT}", configmap
    )
    assert configmap.data == {"other": "{}", "okta": _stored_issuer(_issuer())}
    k8s_helper.create_configmap.assert_not_called()


def test_store_trusted_issuer_retries_on_conflict(k8s_helper):
    k8s_helper.read_configmap.side_effect = lambda *args, **kwargs: _configmap({})
    k8s_helper.replace_configmap.side_effect = [
        mlrun.errors.MLRunConflictError("conflict"),
        None,
    ]

    services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, _issuer())

    assert k8s_helper.read_configmap.call_count == 2
    assert k8s_helper.replace_configmap.call_count == 2


def test_store_trusted_issuer_does_not_retry_other_errors(k8s_helper):
    k8s_helper.read_configmap.return_value = _configmap({})
    k8s_helper.replace_configmap.side_effect = mlrun.errors.MLRunAccessDeniedError(
        "denied"
    )

    with pytest.raises(mlrun.errors.MLRunAccessDeniedError):
        services.api.crud.TrustedIssuers().store_trusted_issuer(PROJECT, _issuer())

    assert k8s_helper.replace_configmap.call_count == 1


def test_delete_trusted_issuer_keeps_the_other_issuers(k8s_helper):
    configmap = _configmap({"a": "{}", "b": "{}"})
    k8s_helper.read_configmap.return_value = configmap

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    k8s_helper.replace_configmap.assert_called_once()
    assert k8s_helper.replace_configmap.call_args.args[1] is configmap
    assert configmap.data == {"b": "{}"}
    k8s_helper.delete_configmap.assert_not_called()


def test_delete_last_trusted_issuer_deletes_the_configmap(k8s_helper):
    configmap = _configmap({"a": "{}"})
    configmap.metadata.resource_version = "7"
    configmap.metadata.uid = "uid-1"
    k8s_helper.read_configmap.return_value = configmap

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    k8s_helper.delete_configmap.assert_called_once()
    delete_call = k8s_helper.delete_configmap.call_args
    assert (
        delete_call.args[0]
        == f"{mlrun.mlconf.trusted_issuers.configmap_prefix}-{PROJECT}"
    )
    preconditions = delete_call.kwargs["body"].preconditions
    assert preconditions.resource_version == "7"
    assert preconditions.uid == "uid-1"
    k8s_helper.replace_configmap.assert_not_called()


def test_delete_trusted_issuer_retries_on_conflict(k8s_helper):
    k8s_helper.read_configmap.side_effect = lambda *args, **kwargs: _configmap(
        {"a": "{}", "b": "{}"}
    )
    k8s_helper.replace_configmap.side_effect = [
        mlrun.errors.MLRunConflictError("conflict"),
        None,
    ]

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    assert k8s_helper.read_configmap.call_count == 2
    assert k8s_helper.replace_configmap.call_count == 2


@pytest.mark.parametrize(
    "configmap_data, failing_call",
    [
        ({"a": "{}"}, "delete_configmap"),
        ({"a": "{}", "b": "{}"}, "replace_configmap"),
    ],
)
def test_delete_trusted_issuer_of_a_configmap_deleted_concurrently_is_a_noop(
    k8s_helper, configmap_data, failing_call
):
    k8s_helper.read_configmap.return_value = _configmap(configmap_data)
    getattr(k8s_helper, failing_call).side_effect = mlrun.errors.MLRunNotFoundError(
        "not found"
    )

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    getattr(k8s_helper, failing_call).assert_called_once()


@pytest.mark.parametrize("configmap_data", [None, {"b": "{}"}])
def test_delete_missing_trusted_issuer_is_a_noop(k8s_helper, configmap_data):
    k8s_helper.read_configmap.return_value = (
        None if configmap_data is None else _configmap(configmap_data)
    )

    services.api.crud.TrustedIssuers().delete_trusted_issuer(PROJECT, "a")

    k8s_helper.replace_configmap.assert_not_called()
    k8s_helper.delete_configmap.assert_not_called()


@pytest.mark.parametrize("project", ["", None])
def test_empty_project_name_is_rejected(k8s_helper, project):
    trusted_issuers = services.api.crud.TrustedIssuers()
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        trusted_issuers.store_trusted_issuer(project, _issuer())
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        trusted_issuers.delete_trusted_issuer(project, "okta")
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        trusted_issuers.list_trusted_issuers(project)
    k8s_helper.read_configmap.assert_not_called()
    k8s_helper.create_configmap.assert_not_called()
    k8s_helper.replace_configmap.assert_not_called()
    k8s_helper.delete_configmap.assert_not_called()


def _configmap(data: dict[str, str]) -> unittest.mock.Mock:
    return unittest.mock.Mock(data=data)


def _stored_value(k8s_helper: unittest.mock.MagicMock) -> str:
    return next(
        iter(k8s_helper.create_configmap.call_args.kwargs["body"].data.values())
    )

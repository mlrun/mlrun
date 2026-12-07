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

# test_httpdb.py actually holds integration tests (that should be migrated to tests/integration/sdk_api/httpdb)
# currently we are running it in the integration tests CI step so adding this file for unit tests for the httpdb
import enum
import io
import json
import unittest.mock

import pytest
import requests
import requests_mock
import urllib3.exceptions

import mlrun.artifacts.base
import mlrun.common.schemas
import mlrun.config
import mlrun.db.httpdb
from mlrun.common.types import AuthenticationMode


class SomeEnumClass(enum.StrEnum):
    value1 = "value1"
    value2 = "value2"


def test_api_call_enum_conversion():
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.session = unittest.mock.Mock()

    # ensure not exploding when no headers/params
    db.api_call("GET", "some-path")

    db.api_call(
        "GET",
        "some-path",
        headers={"enum-value": SomeEnumClass.value1, "string-value": "value"},
        params={"enum-value": SomeEnumClass.value2, "string-value": "value"},
    )
    for dict_key in ["headers", "params"]:
        for value in db.session.request.call_args_list[1][1][dict_key].values():
            assert isinstance(value, str)


@pytest.mark.parametrize(
    "feature_config,exception_type,exception_args,call_amount",
    [
        # feature enabled
        ("enabled", Exception, ("some-error",), 1),
        (
            "enabled",
            ConnectionError,
            ("some-error",),
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "enabled",
            ConnectionError,
            ("Connection aborted",),
            # one try + the max retries
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "enabled",
            ConnectionResetError,
            ("Connection reset by peer",),
            # one try + the max retries
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "enabled",
            ConnectionRefusedError,
            ("Connection refused",),
            # one try + the max retries
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "enabled",
            ConnectionAbortedError,
            ("Connection aborted",),
            # one try + the max retries
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "enabled",
            urllib3.exceptions.ReadTimeoutError,
            (urllib3.HTTPConnectionPool(host="dummy"), "dummy", ""),
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "enabled",
            requests.exceptions.ConnectionError,
            ("Connection aborted.",),
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        # feature disabled
        ("disabled", Exception, ("some-error",), 1),
        ("disabled", ConnectionError, ("some-error",), 1),
        ("disabled", ConnectionResetError, ("some-error",), 1),
        ("disabled", ConnectionError, ("Connection aborted",), 1),
        (
            "disabled",
            ConnectionResetError,
            ("Connection reset by peer",),
            1,
        ),
        (
            "disabled",
            ConnectionRefusedError,
            ("Connection refused",),
            1,
        ),
        (
            "disabled",
            ConnectionAbortedError,
            ("Connection aborted",),
            # one try + the max retries
            1,
        ),
    ],
)
def test_connection_reset_causes_retries(
    feature_config, exception_type, exception_args, call_amount
):
    mlrun.mlconf.httpdb.retry_api_call_on_exception = feature_config
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    original_request = requests.Session.request
    requests.Session.request = unittest.mock.Mock()
    requests.Session.request.side_effect = exception_type(*exception_args)

    # patch sleep to make test faster
    with unittest.mock.patch("time.sleep"):
        # Catching also MLRunRuntimeError as if the exception inherits from requests.RequestException, it will be
        # wrapped with MLRunRuntimeError
        with pytest.raises((exception_type, mlrun.errors.MLRunRuntimeError)):
            db.api_call("GET", "some-path")

    assert requests.Session.request.call_count == call_amount
    requests.Session.request = original_request


@pytest.mark.parametrize(
    "client_value,server_value,expected",
    [
        (None, None, None),
        (True, None, True),
        (False, None, False),
        (None, True, True),
        (None, False, False),
        (True, True, True),
        (True, False, True),
        (False, True, False),
        (False, False, False),
    ],
)
def test_client_spec_generate_target_path_from_artifact_hash_enrichment(
    client_value,
    server_value,
    expected,
):
    mlrun.mlconf.artifacts.generate_target_path_from_artifact_hash = client_value
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")

    db.api_call = unittest.mock.Mock()
    db.api_call.return_value = unittest.mock.Mock(
        status_code=201,
        json=lambda: {
            "version": "v1.1.0",
            "generate_artifact_target_path_from_artifact_hash": server_value,
        },
    )

    db.connect()
    assert expected == mlrun.mlconf.artifacts.generate_target_path_from_artifact_hash


def test_resolve_artifacts_to_tag_objects():
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    key = "some-key"
    tree = "some-tree"
    iteration = 1

    artifact = mlrun.artifacts.base.Artifact(
        metadata=mlrun.artifacts.base.ArtifactMetadata(
            key=key,
            tree=tree,
            iter=iteration,
        ),
        spec=mlrun.artifacts.base.ArtifactSpec(
            body="some-data",
            db_key=key,
        ),
    )

    tag_objects = db._resolve_artifacts_to_tag_objects([artifact])
    assert len(tag_objects.identifiers) == 1
    assert tag_objects.identifiers[0].key == key
    assert tag_objects.identifiers[0].iter == iteration
    assert tag_objects.identifiers[0].kind == "artifact"
    assert tag_objects.identifiers[0].producer_id == tree


@pytest.mark.parametrize(
    "method, path, call_amount",
    [
        (
            "POST",
            "projects/default/artifacts/uid/tag",
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "POST",
            "projects/default/artifacts/8bbaaa9f-919e-4438-8e6c-edbf6d37f3bf/v1",
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        (
            "POST",
            "/projects/default/artifacts/uid/tag",
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        ("POST", "run/default/uid", 1 + mlrun.mlconf.http_retry_defaults.max_retries),
        (
            "POST",
            "run/default/8bbaaa9f-919e-4438-8e6c-edbf6d37f3bf",
            1 + mlrun.mlconf.http_retry_defaults.max_retries,
        ),
        ("POST", "/run/default/uid", 1 + mlrun.mlconf.http_retry_defaults.max_retries),
        # non-retriable
        ("POST", "/not/retriable", 1),
        ("PUT", "user-secrets/tokens", 1),
        ("PUT", "/user-secrets/tokens", 1),
    ],
)
def test_retriable_requests(method, path, call_amount):
    mlrun.mlconf.httpdb.retry_api_call_on_exception = "enabled"
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    original_request = requests.Session.request
    requests.Session.request = unittest.mock.Mock()
    requests.Session.request.side_effect = ConnectionRefusedError(
        "Connection refused",
    )

    # patch sleep to make test faster
    with unittest.mock.patch("time.sleep"):
        # Catching also MLRunRuntimeError as if the exception inherits from requests.RequestException, it will be
        # wrapped with MLRunRuntimeError
        with pytest.raises(ConnectionRefusedError):
            db.api_call(method, path)

    assert requests.Session.request.call_count == call_amount
    requests.Session.request = original_request


def test_watch_logs_continue():
    mlrun.mlconf.httpdb.logs.decode.errors = "replace"

    # create logs with invalid utf-8 byte
    log_lines = [
        b"Firstrow",
        b"Secondrow",
        b"Thirdrow",
        b"Smiley\xf0\x9f\x98\x86",
        b"\xf0",  # invalid utf-8 - should be replaced with U+FFFD (�)
        b"LastRow",
    ]
    log_contents = b"".join(log_lines)
    db = mlrun.db.httpdb.HTTPRunDB("https://wherever.com")
    run_uid = "some-uid"
    project = "some-project"
    adapter = requests_mock.Adapter()
    current_log_line = 0

    # assert that the log contents are invalid utf-8
    with pytest.raises(UnicodeDecodeError):
        for log_line in log_lines:
            log_line.decode()

    def callback(request, context):
        nonlocal current_log_line
        offset = int(request.qs["offset"][0])
        if current_log_line == len(log_lines):
            return
        current_log_line += 1

        # when offset is 0 -> return first log line
        # when offset is len(log_lines[i]) -> return second log line, and so on
        # the idea is to always return the next log line, extracted by the log contents
        # to test offset calculation is valid from the client set
        context.status_code = 200
        if current_log_line < len(log_lines):
            context.headers["x-mlrun-run-state"] = "running"
        len_next_word = len(log_lines[current_log_line - 1])
        contents = log_contents[offset : offset + len_next_word]
        return contents

    adapter.register_uri(
        "GET",
        f"https://wherever.com/api/v1/projects/{project}/logs/{run_uid}",
        content=callback,
    )
    db.session = db._init_session()
    db.session.mount("https://", adapter)
    mlrun.mlconf.httpdb.logs.pull_logs_default_interval = 0.1
    with unittest.mock.patch("sys.stdout", new_callable=io.StringIO) as newprint:
        db.watch_log(run_uid, project=project)
        # the first log line is printed with a newline
        assert newprint.getvalue() == "Firstrow\nSecondrowThirdrowSmiley😆�LastRow"

    assert adapter.call_count == len(log_lines) + 1, (
        "should have called the adapter once per log line, and one more time at the end of log"
    )


@pytest.mark.parametrize(
    "params,expected_page_params",
    [
        # defaults
        (
            {},
            {"page": 1, "page-size": mlrun.mlconf.httpdb.pagination.default_page_size},
        ),
        # override `page-size`
        ({"page-size": 1}, {"page": 1, "page-size": 1}),
        # override `page`
        (
            {"page": 2},
            {"page": 2, "page-size": mlrun.mlconf.httpdb.pagination.default_page_size},
        ),
    ],
)
def test_resolve_page_params(params, expected_page_params):
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    resolved_page_params = db._resolve_page_params(params)
    assert expected_page_params == resolved_page_params


@pytest.mark.parametrize(
    "method_name",
    [
        "store_secret_token",
        "store_secret_tokens",
        "list_secret_tokens",
        "delete_secret_token",
    ],
)
def test_restricted_methods_in_wrong_mode(monkeypatch, method_name):
    mlrun.mlconf.httpdb.authentication.mode = AuthenticationMode.BASIC
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    method = getattr(db, method_name)
    with pytest.raises(mlrun.errors.MLRunRuntimeError) as exc_info:
        method(None)
    assert "This method is only supported in an Iguazio V4 system" in str(
        exc_info.value
    )


@pytest.mark.parametrize(
    "method_name, args, response_json",
    [
        ("list_secret_tokens", (), {"secret_tokens": []}),
        ("delete_secret_token", ("t1",), {"deleted": True, "username": "user"}),
        (
            "delete_secret_tokens",
            (),
            {"deleted_count": 1, "failed_tokens": [], "username": "user"},
        ),
    ],
)
def test_deprecated_secret_token_methods_warn(
    monkeypatch, method_name, args, response_json
):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.authentication, "mode", AuthenticationMode.IGUAZIO_V4
    )
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.api_call = unittest.mock.Mock()
    db.api_call.return_value.json.return_value = response_json

    with pytest.warns(FutureWarning, match=f"'{method_name}' is deprecated"):
        getattr(db, method_name)(*args)


DEFAULTS = {
    "job": "mlrun/mlrun",
    "serving": "mlrun/mlrun",
    "nuclio": "mlrun/mlrun",
}


@pytest.mark.parametrize(
    "client_image_by_kind,server_image_by_kind,expected_image_by_kind",
    [
        # Server provides custom images for a subset of kinds
        (
            DEFAULTS,
            {
                "job": "custom/job-image",
                "serving": "custom/serving-image",
            },
            {
                "job": "custom/job-image",
                "serving": "custom/serving-image",
                "nuclio": "mlrun/mlrun",
            },
        ),
        # Server provides custom images for all kinds
        (
            DEFAULTS,
            {
                "job": "custom/job-image",
                "serving": "custom/serving-image",
                "nuclio": "custom/nuclio-image",
            },
            {
                "job": "custom/job-image",
                "serving": "custom/serving-image",
                "nuclio": "custom/nuclio-image",
            },
        ),
        # User has an override and server provides another override
        (
            {
                "job": "custom/job-image",
                "serving": "mlrun/mlrun",
                "nuclio": "mlrun/mlrun",
            },
            {
                "serving": "custom/serving-image",
            },
            {
                "job": "custom/job-image",
                "serving": "custom/serving-image",
                "nuclio": "mlrun/mlrun",
            },
        ),
        # Server does not override (returns None)
        (DEFAULTS, None, DEFAULTS),
        # Server provides a kind not in the whitelist (dropped)
        (DEFAULTS, {"foo": "foo"}, DEFAULTS),
    ],
)
def test_client_spec_default_runtime_image_by_kind_enrichment(
    requests_mock,
    client_image_by_kind,
    server_image_by_kind,
    expected_image_by_kind,
):
    mlrun.mlconf.function_defaults.image_by_kind = client_image_by_kind.copy()

    requests_mock.get(
        "https://fake-url/api/v1/client-spec",
        json={
            "version": "v1.1.0",
            "default_runtime_image_by_kind": server_image_by_kind,
        },
    )

    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.connect()

    assert (
        mlrun.mlconf.function_defaults.image_by_kind.to_dict() == expected_image_by_kind
    )


def test_client_spec_telemetry_sync_overrides_local(requests_mock):
    """Operator-set telemetry values in /client-spec overwrite local mlconf.
    Critical: bool False and the False / 0 edge cases must not be skipped
    as if they were falsy (regression guard on the `is not None` check).
    """
    # Set local mlconf to something distinguishable, then verify it gets
    # overwritten by the server's values.
    mlrun.mlconf.telemetry.enabled = False
    mlrun.mlconf.telemetry.otlp_endpoint = ""
    mlrun.mlconf.telemetry.insecure = True
    mlrun.mlconf.telemetry.model_monitoring.interval = 60

    requests_mock.get(
        "https://fake-url/api/v1/client-spec",
        json={
            "version": "v1.1.0",
            "telemetry_enabled": True,
            "telemetry_otlp_endpoint": (
                "otel-collector.iguazio.svc.cluster.local:4317"
            ),
            # False (not the default True) must propagate, not be skipped
            # as falsy.
            "telemetry_insecure": False,
            # Non-default integer.
            "telemetry_model_monitoring_interval": 30,
        },
    )

    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.connect()

    assert mlrun.mlconf.telemetry.enabled is True
    assert (
        mlrun.mlconf.telemetry.otlp_endpoint
        == "otel-collector.iguazio.svc.cluster.local:4317"
    )
    assert mlrun.mlconf.telemetry.insecure is False
    assert mlrun.mlconf.telemetry.model_monitoring.interval == 30

    # Restore defaults so we don't leak into other tests.
    mlrun.mlconf.telemetry.enabled = False
    mlrun.mlconf.telemetry.otlp_endpoint = ""
    mlrun.mlconf.telemetry.insecure = True
    mlrun.mlconf.telemetry.model_monitoring.interval = 60


def test_client_spec_telemetry_sync_keeps_local_when_server_omits(requests_mock):
    """When the operator hasn't overridden telemetry config the server emits
    None for every telemetry field — local mlconf must be preserved (e.g. an
    env-var-set MLRUN_TELEMETRY__ENABLED=true on the dev's machine).
    """
    mlrun.mlconf.telemetry.enabled = True
    mlrun.mlconf.telemetry.otlp_endpoint = "https://local-collector:4317"
    mlrun.mlconf.telemetry.insecure = False
    mlrun.mlconf.telemetry.model_monitoring.interval = 15

    requests_mock.get(
        "https://fake-url/api/v1/client-spec",
        json={
            "version": "v1.1.0",
            # Server emits None / omits the telemetry_* fields entirely.
            "telemetry_enabled": None,
            "telemetry_otlp_endpoint": None,
            "telemetry_insecure": None,
            "telemetry_model_monitoring_interval": None,
        },
    )

    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.connect()

    # Local values preserved.
    assert mlrun.mlconf.telemetry.enabled is True
    assert mlrun.mlconf.telemetry.otlp_endpoint == "https://local-collector:4317"
    assert mlrun.mlconf.telemetry.insecure is False
    assert mlrun.mlconf.telemetry.model_monitoring.interval == 15

    # Restore defaults.
    mlrun.mlconf.telemetry.enabled = False
    mlrun.mlconf.telemetry.otlp_endpoint = ""
    mlrun.mlconf.telemetry.insecure = True
    mlrun.mlconf.telemetry.model_monitoring.interval = 60


@pytest.mark.parametrize(
    "local_value, server_value, expected_local_value",
    [
        (False, True, True),
        (True, None, True),
    ],
)
def test_client_spec_nuclio_function_authentication_enabled_sync(
    requests_mock, local_value, server_value, expected_local_value
):
    mlrun.mlconf.httpdb.nuclio.function_authentication_enabled = local_value

    requests_mock.get(
        "https://fake-url/api/v1/client-spec",
        json={
            "version": "v1.1.0",
            "nuclio_function_authentication_enabled": server_value,
        },
    )

    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.connect()

    assert (
        mlrun.mlconf.httpdb.nuclio.function_authentication_enabled
        == expected_local_value
    )

    # Restore defaults so we don't leak into other tests.
    mlrun.mlconf.httpdb.nuclio.function_authentication_enabled = False


@pytest.mark.parametrize(
    "projects_leader, expected_log_level, unexpected_log_level, expected_message",
    [
        (
            "orca",
            "warning",
            "error",
            "Project deletion was accepted and is in progress. The system is "
            "eventually consistent and will complete it automatically; there is no "
            "need to retry. The project name can be reused once deletion completes.",
        ),
        ("mlrun", "error", "warning", "Project deletion failed"),
    ],
)
def test_delete_project_failed_background_task(
    requests_mock,
    projects_leader,
    expected_log_level,
    unexpected_log_level,
    expected_message,
):
    mlrun.mlconf.httpdb.projects.leader = projects_leader
    task_error = "Orca sync-project action for project p1 (op_id=abc) failed"
    requests_mock.delete(
        "https://fake-url/api/v2/projects/p1",
        status_code=202,
        json=_background_task(state="running"),
    )
    requests_mock.get(
        "https://fake-url/api/v1/background-tasks/delete-p1",
        json=_background_task(state="failed", error=task_error),
    )
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")

    with unittest.mock.patch.object(mlrun.db.httpdb, "logger") as logger:
        db.delete_project("p1")

    getattr(logger, expected_log_level).assert_called_once_with(
        expected_message, project_name="p1", error=task_error
    )
    getattr(logger, unexpected_log_level).assert_not_called()


def _background_task(state: str, error: str | None = None) -> dict:
    return {
        "metadata": {"name": "delete-p1"},
        "spec": {},
        "status": {"state": state, "error": error},
    }


@pytest.fixture
def api_call_db() -> mlrun.db.httpdb.HTTPRunDB:
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-url")
    db.api_call = unittest.mock.Mock()
    return db


@pytest.mark.parametrize(
    "issuer",
    [
        mlrun.common.schemas.TrustedIssuer(
            name="okta", issuer_url="https://okta.example.com", audiences=["aud"]
        ),
        {
            "name": "okta",
            "issuer_url": "https://okta.example.com",
            "audiences": ["aud"],
        },
    ],
)
def test_store_trusted_issuer(api_call_db, issuer):
    api_call_db.store_trusted_issuer("proj", issuer)

    method, path, _ = api_call_db.api_call.call_args.args
    assert (method, path) == ("POST", "projects/proj/trusted-issuers")
    # Unset optional fields are left out of the request.
    assert json.loads(api_call_db.api_call.call_args.kwargs["body"]) == {
        "name": "okta",
        "issuer_url": "https://okta.example.com",
        "audiences": ["aud"],
    }


def test_list_trusted_issuers(api_call_db):
    api_call_db.api_call.return_value.json.return_value = [{"name": "a"}, {"name": "b"}]

    issuers = api_call_db.list_trusted_issuers("proj")

    assert api_call_db.api_call.call_args.args[:2] == (
        "GET",
        "projects/proj/trusted-issuers",
    )
    assert issuers == [
        mlrun.common.schemas.TrustedIssuerOut(name="a"),
        mlrun.common.schemas.TrustedIssuerOut(name="b"),
    ]


@pytest.mark.parametrize(
    "response, expected",
    [
        (
            {"name": "okta", "issuer_url": "https://okta.example.com"},
            mlrun.common.schemas.TrustedIssuerOut(
                name="okta", issuer_url="https://okta.example.com"
            ),
        ),
        # A caller without full access gets the name only.
        ({"name": "okta"}, mlrun.common.schemas.TrustedIssuerOut(name="okta")),
    ],
)
def test_get_trusted_issuer(api_call_db, response, expected):
    api_call_db.api_call.return_value.json.return_value = response

    issuer = api_call_db.get_trusted_issuer("proj", "okta")

    assert api_call_db.api_call.call_args.args[:2] == (
        "GET",
        "projects/proj/trusted-issuers/okta",
    )
    assert issuer == expected


def test_delete_trusted_issuer(api_call_db):
    api_call_db.delete_trusted_issuer("proj", "okta")

    assert api_call_db.api_call.call_args.args[:2] == (
        "DELETE",
        "projects/proj/trusted-issuers/okta",
    )

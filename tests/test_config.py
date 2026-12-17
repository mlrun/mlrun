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

import http.server
import io
import json
import os
import pathlib
import subprocess
import sys
import threading
import unittest.mock
import warnings
from contextlib import contextmanager
from os import environ
from tempfile import NamedTemporaryFile

import deepdiff
import dotenv
import pytest
import yaml

import mlrun
import mlrun.errors
import mlrun.projects.project
import mlrun.utils
from mlrun.common.schemas import SecurityContextEnrichmentModes
from tests.conftest import out_path

assets_path = pathlib.Path(__file__).parent / "assets"

namespace_env_key = f"{mlrun.config.env_prefix}NAMESPACE"
default_function_pod_resources_env_key = (
    f"{mlrun.config.env_prefix}DEFAULT_FUNCTION_POD_RESOURCES__"
)
default_function_pod_resources_request_gpu_env_key = (
    f"{default_function_pod_resources_env_key}REQUESTS__GPU"
)
default_function_pod_resources_limits_gpu_env_key = (
    f"{default_function_pod_resources_env_key}LIMITS__GPU"
)
default_function_pod_resources_request_cpu_env_key = (
    f"{default_function_pod_resources_env_key}REQUESTS__CPU"
)
default_function_pod_resources_request_memory_env_key = (
    f"{default_function_pod_resources_env_key}REQUESTS__MEMORY"
)
default_function_pod_resources_limits_cpu_env_key = (
    f"{default_function_pod_resources_env_key}LIMITS__CPU"
)


@pytest.fixture
def config():
    old = mlrun.config.config
    mlrun.config.config = mlrun.config.Config.from_dict(mlrun.config.default_config)
    mlrun.config._loaded = False

    yield mlrun.config.config

    mlrun.config.config = old
    mlrun.config._loaded = False


@contextmanager
def patch_env(kw):
    old, new = [], []
    for key, value in kw.items():
        old_val = environ.get(key)
        if old_val:
            old.append((key, old_val))
        else:
            new.append(key)
        environ[key] = value

    yield

    for key, value in old:
        environ[key] = value
    for key in new:
        del environ[key]


def test_nothing(config):
    expected = mlrun.config.default_config["namespace"]
    assert config.namespace == expected, "namespace changed"


def create_yaml_config(**kw):
    tmp = NamedTemporaryFile(mode="wt", suffix=".yml", delete=False)
    yaml.safe_dump(kw, tmp, default_flow_style=False)
    tmp.flush()
    return tmp.name


def test_file(config):
    ns = "banana"
    config_path = create_yaml_config(namespace=ns)

    with patch_env({mlrun.config.env_file_key: config_path}):
        mlrun.mlconf.reload()

    assert config.namespace == ns, "not populated from file"


@pytest.mark.parametrize(
    "mlrun_dbpath,v3io_api,v3io_framesd,expected_v3io_api,expected_v3io_framesd",
    (
        (
            "http://mlrun-api:8080",
            "",
            "",
            "http://v3io-webapi:8081",
            "http://framesd:8080",
        ),
        (
            "http://mlrun-api:8080",
            "http://v3io-webapi:8081",
            "",
            "http://v3io-webapi:8081",
            "http://framesd:8080",
        ),
        (
            "https://mlrun-api.default-tenant.app.somedev.cluster.amzn.com",
            "",
            "",
            "https://webapi.default-tenant.app.somedev.cluster.amzn.com",
            "https://framesd.default-tenant.app.somedev.cluster.amzn.com",
        ),
        (
            "https://mlrun-api.default-tenant.app.somedev.cluster.amzn.com",
            "https://webapi.default-tenant.app.somedev.cluster.amzn.com",
            "",
            "https://webapi.default-tenant.app.somedev.cluster.amzn.com",
            "https://framesd.default-tenant.app.somedev.cluster.amzn.com",
        ),
        (
            "https://mlrun-api.default-tenant.app.somedev.cluster.amzn.com",
            "",
            "https://framesd.default-tenant.app.somedev.cluster.amzn.com",
            "https://webapi.default-tenant.app.somedev.cluster.amzn.com",
            "https://framesd.default-tenant.app.somedev.cluster.amzn.com",
        ),
    ),
)
def test_v3io_api_and_framesd_enrichment_from_dbpath(
    config,
    mlrun_dbpath,
    v3io_api,
    v3io_framesd,
    expected_v3io_api,
    expected_v3io_framesd,
    monkeypatch,
):
    with unittest.mock.patch.object(mlrun.db, "get_run_db", return_value=None):
        env = {
            "MLRUN_DBPATH": mlrun_dbpath,
            "V3IO_API": v3io_api,
            "V3IO_FRAMESD": v3io_framesd,
        }
        with patch_env(env):
            mlrun.mlconf.reload()

            assert config.v3io_api == expected_v3io_api
            assert config.v3io_framesd == expected_v3io_framesd


def test_env(config):
    ns = "orange"
    with patch_env({namespace_env_key: ns}):
        mlrun.mlconf.reload()

    assert config.namespace == ns, "not populated from env"


def test_env_override(config):
    env_ns = "daffy"
    config_ns = "bugs"

    config_path = create_yaml_config(namespace=config_ns)
    env = {
        mlrun.config.env_file_key: config_path,
        namespace_env_key: env_ns,
    }

    with patch_env(env):
        mlrun.mlconf.reload()

    assert config.namespace == env_ns, "env did not override"


def test_decode_base64_config_and_load_to_object():
    encoded_dict_attribute = "eyJlbmNvZGVkIjogImF0dHJpYnV0ZSJ9"
    expected_decoded_dict_output = {"encoded": "attribute"}

    encoded_list = "W3sidGVzdCI6IHsidGVzdF9kaWN0IjogMX19LCAxLCAyXQ=="
    expected_decoded_list_output = [{"test": {"test_dict": 1}}, 1, 2]

    # Non-hierarchical attribute loading with passing of expected type
    mlrun.mlconf.encoded_attribute = encoded_dict_attribute
    decoded_output = mlrun.mlconf.decode_base64_config_and_load_to_object(
        "encoded_attribute", dict
    )
    assert isinstance(decoded_output, dict)
    assert decoded_output == expected_decoded_dict_output

    # Hierarchical attribute loading without passing of expected type
    mlrun.mlconf.for_test = {"encoded_attribute": encoded_dict_attribute}
    decoded_output = mlrun.mlconf.decode_base64_config_and_load_to_object(
        "for_test.encoded_attribute"
    )
    assert isinstance(decoded_output, dict)
    assert decoded_output == expected_decoded_dict_output

    # Not defined attribute without passing of expected type
    mlrun.mlconf.for_test = {"encoded_attribute": None}
    decoded_output = mlrun.mlconf.decode_base64_config_and_load_to_object(
        "for_test.encoded_attribute"
    )
    assert isinstance(decoded_output, dict)
    assert decoded_output == {}

    # Not defined attribute with passing of expected type
    mlrun.mlconf.for_test = {"encoded_attribute": None}
    decoded_output = mlrun.mlconf.decode_base64_config_and_load_to_object(
        "for_test.encoded_attribute", list
    )
    assert isinstance(decoded_output, list)
    assert decoded_output == []

    # Non existing attribute loading
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        mlrun.mlconf.decode_base64_config_and_load_to_object("non_existing_attribute")

    # Attribute defined but not encoded
    mlrun.mlconf.for_test = {"encoded_attribute": "notencoded"}
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentTypeError):
        mlrun.mlconf.decode_base64_config_and_load_to_object(
            "for_test.encoded_attribute"
        )

    # list attribute loading
    mlrun.mlconf.for_test = {"encoded_attribute": encoded_list}
    decoded_list_output = mlrun.mlconf.decode_base64_config_and_load_to_object(
        "for_test.encoded_attribute", list
    )
    assert isinstance(decoded_list_output, list)
    assert decoded_list_output == expected_decoded_list_output


def test_with_gpu_option_get_default_function_pod_resources(config):
    requests_cpu = "30mi"
    limits_cpu = "4"
    requests_memory = "1M"
    requests_gpu = "2"
    limits_gpu = "2"
    env = {
        default_function_pod_resources_request_cpu_env_key: requests_cpu,
        default_function_pod_resources_limits_cpu_env_key: limits_cpu,
        default_function_pod_resources_request_memory_env_key: requests_memory,
        default_function_pod_resources_request_gpu_env_key: requests_gpu,
        default_function_pod_resources_limits_gpu_env_key: limits_gpu,
    }
    with patch_env(env):
        mlrun.mlconf.reload()

        for test_case in [
            {
                "with_gpu_requests": True,
                "with_gpu_limits": True,
                "expected_resources": {
                    "requests": {
                        "cpu": requests_cpu,
                        "memory": requests_memory,
                        "nvidia.com/gpu": requests_gpu,
                    },
                    "limits": {
                        "cpu": limits_cpu,
                        "memory": None,
                        "nvidia.com/gpu": limits_gpu,
                    },
                },
            },
            {
                "with_gpu_requests": False,
                "with_gpu_limits": True,
                "expected_resources": {
                    "requests": {"cpu": requests_cpu, "memory": requests_memory},
                    "limits": {
                        "cpu": limits_cpu,
                        "memory": None,
                        "nvidia.com/gpu": limits_gpu,
                    },
                },
            },
            {
                "with_gpu_requests": True,
                "with_gpu_limits": False,
                "expected_resources": {
                    "requests": {
                        "cpu": requests_cpu,
                        "memory": requests_memory,
                        "nvidia.com/gpu": requests_gpu,
                    },
                    "limits": {
                        "cpu": limits_cpu,
                        "memory": None,
                    },
                },
            },
            {
                "with_gpu_requests": False,
                "with_gpu_limits": False,
                "expected_resources": {
                    "requests": {"cpu": requests_cpu, "memory": requests_memory},
                    "limits": {"cpu": limits_cpu, "memory": None},
                },
            },
        ]:
            with_requests_gpu = test_case.get("with_gpu_requests")
            with_gpu_limits = test_case.get("with_gpu_limits")
            resources = config.get_default_function_pod_resources(
                with_requests_gpu, with_gpu_limits
            )
            assert (
                deepdiff.DeepDiff(
                    resources,
                    test_case.get("expected_resources"),
                    ignore_order=True,
                )
                == {}
            )


def test_get_default_function_pod_requirement_resources(config):
    requests_gpu = "2"
    limits_gpu = "2"
    env = {
        default_function_pod_resources_request_gpu_env_key: requests_gpu,
        default_function_pod_resources_limits_gpu_env_key: limits_gpu,
    }
    expected_resources_without_gpu = {
        "requests": {"cpu": None, "memory": None},
        "limits": {"cpu": None, "memory": None},
    }
    expected_resources_with_gpu = {
        "requests": {"cpu": None, "memory": None, "nvidia.com/gpu": requests_gpu},
        "limits": {"cpu": None, "memory": None, "nvidia.com/gpu": limits_gpu},
    }
    with patch_env(env):
        mlrun.mlconf.reload()
        requests = config.get_default_function_pod_requirement_resources(
            "requests", with_gpu=True
        )
        assert (
            deepdiff.DeepDiff(
                requests,
                expected_resources_with_gpu["requests"],
                ignore_order=True,
            )
            == {}
        )
        limits = config.get_default_function_pod_requirement_resources(
            "limits", with_gpu=True
        )
        assert (
            deepdiff.DeepDiff(
                limits,
                expected_resources_with_gpu["limits"],
                ignore_order=True,
            )
            == {}
        )
        requests = config.get_default_function_pod_requirement_resources(
            "requests", with_gpu=False
        )
        assert (
            deepdiff.DeepDiff(
                requests,
                expected_resources_without_gpu["requests"],
                ignore_order=True,
            )
            == {}
        )
        limits = config.get_default_function_pod_requirement_resources(
            "limits", with_gpu=False
        )
        assert (
            deepdiff.DeepDiff(
                limits,
                expected_resources_without_gpu["limits"],
                ignore_order=True,
            )
            == {}
        )


def test_gpu_validation(config):
    # when gpu requests and gpu limits are not equal
    requests_gpu = "3"
    limits_gpu = "2"
    env = {
        default_function_pod_resources_request_gpu_env_key: requests_gpu,
        default_function_pod_resources_limits_gpu_env_key: limits_gpu,
    }
    with patch_env(env):
        with pytest.raises(mlrun.errors.MLRunConflictError):
            mlrun.mlconf.reload()

    # when only gpu request is set
    requests_gpu = "3"
    env = {default_function_pod_resources_request_gpu_env_key: requests_gpu}
    with patch_env(env):
        with pytest.raises(mlrun.errors.MLRunConflictError):
            mlrun.mlconf.reload()

    # when gpu requests and gpu limits are equal
    requests_gpu = "2"
    limits_gpu = "2"
    env = {
        default_function_pod_resources_request_gpu_env_key: requests_gpu,
        default_function_pod_resources_limits_gpu_env_key: limits_gpu,
    }
    with patch_env(env):
        mlrun.mlconf.reload()
    assert config.default_function_pod_resources.requests.gpu == requests_gpu
    assert config.default_function_pod_resources.limits.gpu == limits_gpu

    # None of the requests and limits gpu are set
    env = {}
    with patch_env(env):
        mlrun.mlconf.reload()
    assert config.default_function_pod_resources.requests.gpu is None
    assert config.default_function_pod_resources.limits.gpu is None


##################################
# Unit Test Memory Sharing Tests #
##################################
#
# These tests are no longer relevant, since we run unit tests with pytest-fork.
# pytest-fork creates a new process for each test, so the memory space is not shared between tests.
# Each test receives its own memory page, so changes made in one test do not affect the memory of another test.
#
# old_config_value = None
# new_config_value = "blabla"
#
#
# def test_overriding_config_not_remain_for_next_tests_setter():
#     global old_config_value, new_config_value
#     old_config_value = mlrun.mlconf.igz_version
#     mlrun.mlconf.igz_version = new_config_value
#     mlrun.mlconf.httpdb.data_volume = new_config_value
#
#
# def test_overriding_config_not_remain_for_next_tests_tester():
#     global old_config_value
#     assert old_config_value == mlrun.mlconf.igz_version
#     assert old_config_value == mlrun.mlconf.httpdb.data_volume
#####################################
# EO Unit Test Memory Sharing Tests #
#####################################


def test_get_parsed_igz_version():
    # open source - version not set
    mlrun.mlconf.igz_version = None
    assert mlrun.mlconf.get_parsed_igz_version() is None

    # 3.2 (or after) - semver compatible
    mlrun.mlconf.igz_version = "3.2.0-b26.20210904121245"
    igz_version = mlrun.mlconf.get_parsed_igz_version()
    assert igz_version.major == 3
    assert igz_version.minor == 2
    assert igz_version.patch == 0

    # 3.0 (or before) - non semver compatible
    mlrun.mlconf.igz_version = "3.0_b154_20210326104738"
    igz_version = mlrun.mlconf.get_parsed_igz_version()
    assert igz_version.major == 3
    assert igz_version.minor == 0
    assert igz_version.patch == 0


def test_get_default_function_node_selector():
    mlrun.mlconf.default_function_node_selector = None
    assert mlrun.mlconf.get_default_function_node_selector() == {}

    mlrun.mlconf.default_function_node_selector = ""
    assert mlrun.mlconf.get_default_function_node_selector() == {}

    mlrun.mlconf.default_function_node_selector = "e30="
    assert mlrun.mlconf.get_default_function_node_selector() == {}

    mlrun.mlconf.default_function_node_selector = "bnVsbA=="
    assert mlrun.mlconf.get_default_function_node_selector() == {}


def test_validate_config_rejects_malformed_default_function_pod_labels(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf, "default_function_pod_labels", "not-valid-base64!@#"
    )
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentTypeError):
        mlrun.config._validate_config(mlrun.mlconf)


def test_db_connection_deferred_until_reload(monkeypatch):
    """
    This test verifies that setting `mlconf.dbpath` does not eagerly trigger a DB connection.
    Instead, the connection should be established only at the end of `mlconf.reload()` when populating the config.
    """

    url = "https://mlrun-api"
    monkeypatch.setenv("MLRUN_DBPATH", url)
    import mlrun

    with unittest.mock.patch("mlrun.db.get_run_db") as mock_get_run_db:
        mlrun.mlconf.dbpath = url

        # ensure setting dbpath does not trigger DB connection
        mock_get_run_db.assert_not_called()

        # this triggers config update and calls get_run_db at the end
        mlrun.mlconf.reload()

        # verify the connection happened
        mock_get_run_db.assert_called_once_with(url, force_reconnect=True)


def test_verify_security_context_enrichment_mode_is_allowed_success():
    mlrun.mlconf.verify_security_context_enrichment_mode_is_allowed()

    mlrun.mlconf.function.spec.security_context.enrichment_mode = (
        SecurityContextEnrichmentModes.override.value
    )
    mlrun.mlconf.igz_version = "3.5.1-b1"
    mlrun.mlconf.verify_security_context_enrichment_mode_is_allowed()

    mlrun.mlconf.function.spec.security_context.enrichment_mode = (
        SecurityContextEnrichmentModes.override.value
    )
    mlrun.mlconf.igz_version = "3.6.0-b1"
    mlrun.mlconf.verify_security_context_enrichment_mode_is_allowed()


def test_verify_security_context_enrichment_mode_is_allowed_failure():
    igz_version = "3.5.0-b1"
    mlrun.mlconf.igz_version = igz_version
    mlrun.mlconf.function.spec.security_context.enrichment_mode = (
        SecurityContextEnrichmentModes.override.value
    )
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError) as exc:
        mlrun.mlconf.verify_security_context_enrichment_mode_is_allowed()
    assert (
        f"Security context enrichment mode enabled (override/retain) "
        f"is not allowed for iguazio version: {igz_version} < 3.5.1" in str(exc.value)
    )

    igz_version = "3.4.2-b1"
    mlrun.mlconf.igz_version = igz_version
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError) as exc:
        mlrun.mlconf.verify_security_context_enrichment_mode_is_allowed()
    assert (
        f"Security context enrichment mode enabled (override/retain) "
        f"is not allowed for iguazio version: {igz_version} < 3.5.1" in str(exc.value)
    )

    mlrun.mlconf.igz_version = ""
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError) as exc:
        mlrun.mlconf.verify_security_context_enrichment_mode_is_allowed()
    assert (
        "Unable to determine if security context enrichment mode is allowed. Missing iguazio version"
        in str(exc.value)
    )


def test_set_environment_cred():
    old_key = os.environ.get("V3IO_ACCESS_KEY")
    old_user = os.environ.get("V3IO_USERNAME")
    artifact_path = mlrun.mlconf.artifact_path or "./"
    mlrun.set_environment(access_key="xyz", username="joe", artifact_path=artifact_path)
    assert os.environ["V3IO_ACCESS_KEY"] == "xyz"
    assert os.environ["V3IO_USERNAME"] == "joe"

    if old_key:
        os.environ["V3IO_ACCESS_KEY"] = old_key
    else:
        del os.environ["V3IO_ACCESS_KEY"]
    if old_user:
        os.environ["V3IO_USERNAME"] = old_user
    else:
        del os.environ["V3IO_USERNAME"]


def test_env_from_file():
    env_path = str(assets_path / "envfile")
    env_dict = mlrun.set_env_from_file(env_path, return_dict=True)
    assert env_dict == {
        "ENV_ARG1": "123",
        "ENV_ARG2": "abc",
        "MLRUN_HTTPDB__HTTP__VERIFY": "false",
        "MLRUN_KFP_TTL": "12345",
    }
    assert mlrun.mlconf.kfp_ttl == 12345
    for key, value in env_dict.items():
        assert os.environ[key] == value
    for key in env_dict.keys():
        del os.environ[key]

    # test setting env_file using set_environment()
    artifact_path = mlrun.mlconf.artifact_path or "./"
    mlrun.set_environment(env_file=env_path, artifact_path=artifact_path)
    for key, value in env_dict.items():
        assert os.environ[key] == value
    for key in env_dict.keys():
        del os.environ[key]


def test_env_from_file_overrides_default_env_file(tmp_path):
    """Test that set_env_from_file values take precedence over ~/.mlrun.env"""
    # Create a "default" env file simulating ~/.mlrun.env
    default_env = tmp_path / "default.env"
    default_env.write_text("MLRUN_KFP_TTL=111\n")

    # Create a project-specific env file with different value
    project_env = tmp_path / "project.env"
    project_env.write_text("MLRUN_KFP_TTL=222\n")

    original_default = mlrun.config.default_env_file
    original_kfp_ttl = os.environ.get("MLRUN_KFP_TTL")
    try:
        mlrun.config.default_env_file = str(default_env)
        env_dict = mlrun.set_env_from_file(str(project_env), return_dict=True)

        # The project file value must win over the default env file
        assert os.environ["MLRUN_KFP_TTL"] == "222"
        assert env_dict["MLRUN_KFP_TTL"] == "222"
        assert mlrun.mlconf.kfp_ttl == 222
    finally:
        mlrun.config.default_env_file = original_default
        if original_kfp_ttl is None:
            os.environ.pop("MLRUN_KFP_TTL", None)
        else:
            os.environ["MLRUN_KFP_TTL"] = original_kfp_ttl


def test_mock_functions():
    mock_nuclio_config = mlrun.mlconf.mock_nuclio_deployment
    local_config = mlrun.mlconf.force_run_local

    # test setting env_file using set_environment()
    artifact_path = mlrun.mlconf.artifact_path or "./"
    mlrun.set_environment(mock_functions=True, artifact_path=artifact_path)
    assert mlrun.mlconf.mock_nuclio_deployment == "1"
    assert mlrun.mlconf.force_run_local == "1"

    mlrun.set_environment(mock_functions="auto", artifact_path=artifact_path)
    assert mlrun.mlconf.mock_nuclio_deployment == "auto"
    assert mlrun.mlconf.force_run_local == "auto"

    mlrun.mlconf.mock_nuclio_deployment = mock_nuclio_config
    mlrun.mlconf.force_run_local = local_config


def test_bad_env_files():
    bad_envs = ["badenv1"]

    for env in bad_envs:
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
            mlrun.set_env_from_file(str(assets_path / env))


def test_env_file_does_not_exist():
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        mlrun.set_env_from_file("some-nonexistent-path")


def test_auto_load_env_file():
    os.environ["MLRUN_ENV_FILE"] = str(assets_path / "envfile")
    mlrun.mlconf.reload()
    assert mlrun.mlconf.kfp_ttl == 12345
    expected = {"ENV_ARG1": "123", "ENV_ARG2": "abc", "MLRUN_KFP_TTL": "12345"}
    count = 0
    for key in os.environ.keys():
        if key in expected:
            assert os.environ[key] == expected[key]
            count += 1
    assert count == 3
    for key in expected.keys():
        del os.environ[key]


def test_deduct_v3io_paths():
    cluster = ".default-tenant.app.xxx.iguazio-cd1.com"
    conf = mlrun.config.read_env({"MLRUN_DBPATH": "https://mlrun-api" + cluster})
    assert conf["v3io_api"] == "https://webapi" + cluster
    assert conf["v3io_framesd"] == "https://framesd" + cluster


def test_read_env_httpdb_priority():
    """
    Test that `read_env` correctly prioritizes the 'MLRUN_HTTPDB__HTTP__VERIFY' env variable by ensuring that
    'httpdb' appears first in the configuration dictionary.
    """
    env = {
        "MLRUN_DBPATH": "https://mlrun-api",
        "MLRUN_KFP_TTL": "12345",
        "MLRUN_HTTPDB__HTTP__VERIFY": "false",
    }
    conf = mlrun.config.read_env(env=env)

    # Ensure that httpdb is returned first in the config
    first_key = next(iter(conf))
    assert first_key == "httpdb", "httpdb was not prioritized first"
    assert conf["httpdb"]["http"]["verify"] is False


def test_set_config():
    env_path = f"{out_path}/env/myenv.env"
    api = "http://localhost:8080"
    pathlib.Path(env_path).parent.mkdir(parents=True, exist_ok=True)
    _exec_mlrun(
        f"config set -f {env_path} -a {api} -u joe -k mykey -p /c/y -e XXX=myvar"
    )

    expected = {
        "MLRUN_DBPATH": api,
        "MLRUN_ARTIFACT_PATH": "/c/y",
        "V3IO_USERNAME": "joe",
        "V3IO_ACCESS_KEY": "mykey",
        "XXX": "myvar",
    }
    env_vars = dotenv.dotenv_values(env_path)
    assert len(env_vars) == 5
    for key, val in expected.items():
        assert env_vars[key] == val


def test_set_and_load_default_config():
    env_path = os.path.expanduser(mlrun.config.default_env_file)
    env_body = None
    if os.path.isfile(env_path):
        with open(env_path) as fp:
            env_body = fp.read()

    # set two config (mlrun and custom vars) and read/verify the default .env file
    _exec_mlrun("config set -e YYYY=myvar -e MLRUN_KFP_TTL=12345")
    env_vars = dotenv.dotenv_values(env_path)
    assert env_vars["YYYY"] == "myvar"
    assert env_vars["MLRUN_KFP_TTL"] == "12345"

    # verify the new env impact mlrun config
    mlrun.mlconf.reload()
    assert mlrun.mlconf.kfp_ttl == 12345

    _exec_mlrun("config clear")
    assert not os.path.isfile(env_path), "config file was not deleted"

    # write back old content and del env vars
    if env_body:
        with open(env_path, "w") as fp:
            fp.write(env_body)
    print(os.environ)
    if "YYYY" in os.environ:
        del os.environ["YYYY"]
    if "MLRUN_KFP_TTL" in os.environ:
        del os.environ["MLRUN_KFP_TTL"]


@pytest.mark.parametrize(
    "service_account_str, expected_service_accounts",
    [
        ("", []),
        ("service-account-1", ["service-account-1"]),
        (
            "service-account-1,service-account-2, service-account-3 ",
            ["service-account-1", "service-account-2", "service-account-3"],
        ),
    ],
)
def test_default_forbidden_service_account_config(
    service_account_str, expected_service_accounts
):
    mlrun.mlconf.function.spec.service_account.forbidden_service_accounts = (
        service_account_str
    )
    assert (
        mlrun.mlconf.default_forbidden_service_accounts() == expected_service_accounts
    )


@pytest.mark.parametrize(
    "labels_str, expected_labels",
    [
        ("", []),
        ("blocked-key=blocked", [("blocked-key", "blocked")]),
        (
            "blocked-key=blocked, blocked.example.com/name=a=b ,no-value,=x,",
            [("blocked-key", "blocked"), ("blocked.example.com/name", "a=b")],
        ),
    ],
)
def test_get_forbidden_function_labels(labels_str, expected_labels):
    mlrun.mlconf.function.spec.forbidden_labels = labels_str
    assert mlrun.mlconf.get_forbidden_function_labels() == expected_labels


def test_config_keys_and_values():
    """Test that Config.keys() and Config.values() return the correct data.

    Regression test for a bug where keys() and values() referenced self.data
    (which doesn't exist) instead of self._cfg, causing AttributeError.
    """
    cfg = mlrun.config.Config({"a": 1, "b": 2, "nested": {"x": 10}})

    # keys() should return all top-level keys
    keys = list(cfg.keys())
    assert sorted(keys) == ["a", "b", "nested"]

    # values() should return all top-level values
    values = list(cfg.values())
    assert sorted(values, key=str) == sorted([1, 2, {"x": 10}], key=str)

    # items() should match keys and values
    items = list(cfg.items())
    assert sorted(items) == sorted([("a", 1), ("b", 2), ("nested", {"x": 10})])

    # __iter__ should yield the same keys
    iter_keys = list(cfg)
    assert sorted(iter_keys) == ["a", "b", "nested"]


_DEPRECATED_KEY_ALIAS_CASES = [
    # (old env var, new env var, old config path, new config path, a non default value)
    (
        "MLRUN_IGUAZIO_API_URL",
        "MLRUN_ORCA_API_URL",
        "iguazio_api_url",
        "orca_api_url",
        "https://orca.internal",
    ),
    (
        "MLRUN_IGUAZIO_API_URL_INGRESS",
        "MLRUN_ORCA_API_URL_INGRESS",
        "iguazio_api_url_ingress",
        "orca_api_url_ingress",
        "https://orca.external",
    ),
    (
        "MLRUN_IGUAZIO_API_SSL_VERIFY",
        "MLRUN_ORCA_API_SSL_VERIFY",
        "iguazio_api_ssl_verify",
        "orca_api_ssl_verify",
        False,
    ),
    (
        "MLRUN_HTTPDB__AUTHENTICATION__IGUAZIO__SESSION_VERIFICATION_ENDPOINT",
        "MLRUN_HTTPDB__AUTHENTICATION__ORCA__SESSION_VERIFICATION_ENDPOINT",
        "httpdb.authentication.iguazio.session_verification_endpoint",
        "httpdb.authentication.orca.session_verification_endpoint",
        "custom/verification",
    ),
    (
        "MLRUN_HTTPDB__AUTHENTICATION__IGUAZIO__AUTHENTICATION_ENDPOINT",
        "MLRUN_HTTPDB__AUTHENTICATION__ORCA__AUTHENTICATION_ENDPOINT",
        "httpdb.authentication.iguazio.authentication_endpoint",
        "httpdb.authentication.orca.authentication_endpoint",
        "custom/refresh",
    ),
    (
        "MLRUN_HTTPDB__AUTHENTICATION__IGUAZIO__TOKEN_CACHE__MAX_SIZE",
        "MLRUN_HTTPDB__AUTHENTICATION__ORCA__TOKEN_CACHE__MAX_SIZE",
        "httpdb.authentication.iguazio.token_cache.max_size",
        "httpdb.authentication.orca.token_cache.max_size",
        7,
    ),
    (
        "MLRUN_HTTPDB__AUTHENTICATION__IGUAZIO__TOKEN_CACHE__TTL_SECONDS",
        "MLRUN_HTTPDB__AUTHENTICATION__ORCA__TOKEN_CACHE__TTL_SECONDS",
        "httpdb.authentication.iguazio.token_cache.ttl_seconds",
        "httpdb.authentication.orca.token_cache.ttl_seconds",
        9,
    ),
    (
        "MLRUN_HTTPDB__PROJECTS__IGUAZIO_PROJECT_STATES_POLL_INTERVAL",
        "MLRUN_HTTPDB__PROJECTS__ORCA_PROJECT_STATES_POLL_INTERVAL",
        "httpdb.projects.iguazio_project_states_poll_interval",
        "httpdb.projects.orca_project_states_poll_interval",
        "7 seconds",
    ),
    (
        "MLRUN_HTTPDB__PROJECTS__IGUAZIO_PROJECT_STATES_POLL_TIMEOUT",
        "MLRUN_HTTPDB__PROJECTS__ORCA_PROJECT_STATES_POLL_TIMEOUT",
        "httpdb.projects.iguazio_project_states_poll_timeout",
        "httpdb.projects.orca_project_states_poll_timeout",
        "11 seconds",
    ),
    (
        "MLRUN_HTTPDB__PROJECTS__IGUAZIO_REQUEST_TIMEOUT",
        "MLRUN_HTTPDB__PROJECTS__ORCA_REQUEST_TIMEOUT",
        "httpdb.projects.iguazio_request_timeout",
        "httpdb.projects.orca_request_timeout",
        "13 seconds",
    ),
]


@pytest.mark.parametrize(
    "old_env, new_env, old_path, new_path, value", _DEPRECATED_KEY_ALIAS_CASES
)
def test_deprecated_key_alone_is_aliased_and_warns_once(
    monkeypatch, old_env, new_env, old_path, new_path, value
):
    # shared keys warn only in IG4 mode
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", "orca")
    monkeypatch.setenv(old_env, _env_value(value))
    with pytest.warns(FutureWarning, match=_deprecation_message(old_env, new_env)):
        mlrun.mlconf.reload()
    assert _get_config_value(new_path) == value
    assert _get_config_value(old_path) == value

    # warns once per config load
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mlrun.mlconf.warn_on_deprecated_keys()


@pytest.mark.parametrize(
    "old_env, new_env, old_path, new_path, value", _DEPRECATED_KEY_ALIAS_CASES
)
def test_new_key_alone_does_not_warn(
    monkeypatch, old_env, new_env, old_path, new_path, value
):
    monkeypatch.setenv(new_env, _env_value(value))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mlrun.mlconf.reload()
    assert _get_config_value(new_path) == value


@pytest.mark.parametrize(
    "old_env, new_env, old_path, new_path, value", _DEPRECATED_KEY_ALIAS_CASES
)
def test_both_keys_set_new_wins(
    monkeypatch, old_env, new_env, old_path, new_path, value
):
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", "orca")
    monkeypatch.setenv(old_env, _env_value(_other_value(value)))
    monkeypatch.setenv(new_env, _env_value(value))
    with pytest.warns(FutureWarning, match=_deprecation_message(old_env, new_env)):
        mlrun.mlconf.reload()
    assert _get_config_value(new_path) == value


@pytest.mark.parametrize("new_in_file", [True, False])
def test_deprecated_keys_across_config_file_and_env(monkeypatch, tmp_path, new_in_file):
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", "orca")
    config_file = tmp_path / "mlrun.yaml"
    if new_in_file:
        config_file.write_text(yaml.safe_dump({"orca_api_url": "https://from-file"}))
        monkeypatch.setenv("MLRUN_IGUAZIO_API_URL", "https://from-env")
        expected = "https://from-file"
    else:
        config_file.write_text(yaml.safe_dump({"iguazio_api_url": "https://from-file"}))
        monkeypatch.setenv("MLRUN_ORCA_API_URL", "https://from-env")
        expected = "https://from-env"
    monkeypatch.setenv("MLRUN_CONFIG_FILE", str(config_file))

    with pytest.warns(FutureWarning):
        mlrun.mlconf.reload()
    assert mlrun.mlconf.orca_api_url == expected


def test_deprecated_key_in_config_file_is_aliased(monkeypatch, tmp_path):
    config_file = tmp_path / "mlrun.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {"httpdb": {"projects": {"iguazio_request_timeout": "3 seconds"}}}
        )
    )
    monkeypatch.setenv("MLRUN_CONFIG_FILE", str(config_file))

    with pytest.warns(FutureWarning):
        mlrun.mlconf.reload()
    assert mlrun.mlconf.httpdb.projects.orca_request_timeout == "3 seconds"


@pytest.mark.parametrize(
    "old_env, new_env, old_path, new_path, value", _DEPRECATED_KEY_ALIAS_CASES
)
def test_new_key_defaults_to_the_deprecated_key_default(
    old_env, new_env, old_path, new_path, value
):
    assert _get_config_value(new_path) == _get_config_value(old_path)


def test_deprecation_warning_repeats_after_reload(monkeypatch):
    monkeypatch.setenv("MLRUN_IGUAZIO_API_URL_INGRESS", "https://x")
    for _ in range(2):
        with pytest.warns(FutureWarning):
            mlrun.mlconf.reload()


def test_server_mode_iguazio_v4_resolves_to_orca_and_warns(monkeypatch):
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", "iguazio-v4")
    with pytest.warns(
        FutureWarning,
        match="'iguazio-v4' \\(httpdb.authentication.mode\\) is deprecated",
    ) as record:
        mlrun.mlconf.reload()
    assert len(record) == 1
    assert mlrun.mlconf.httpdb.authentication.mode == "orca"
    assert mlrun.mlconf.is_orca_mode()


def test_authentication_mode_iguazio_v4_in_config_file_resolves_to_orca(
    monkeypatch, tmp_path
):
    config_file = tmp_path / "mlrun.yaml"
    config_file.write_text(
        yaml.safe_dump({"httpdb": {"authentication": {"mode": "iguazio-v4"}}})
    )
    monkeypatch.setenv("MLRUN_CONFIG_FILE", str(config_file))
    with pytest.warns(
        FutureWarning, match="httpdb.authentication.mode\\) is deprecated"
    ):
        mlrun.mlconf.reload()
    assert mlrun.mlconf.httpdb.authentication.mode == "orca"


def test_authentication_mode_orca_does_not_warn(monkeypatch):
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", "orca")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mlrun.mlconf.reload()
    assert mlrun.mlconf.is_orca_mode()


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("orca", True),
        ("iguazio-v4", True),
        ("iguazio", False),
        ("none", False),
    ],
)
def test_is_orca_mode(mode, expected):
    mlrun.mlconf.httpdb.authentication.mode = mode
    assert mlrun.mlconf.is_orca_mode() is expected


def test_is_iguazio_v4_mode_is_deprecated_alias_of_is_orca_mode():
    mlrun.mlconf.httpdb.authentication.mode = "orca"
    with pytest.warns(FutureWarning, match="use 'is_orca_mode' instead"):
        assert mlrun.mlconf.is_iguazio_v4_mode() is True


def test_resolve_deprecated_authentication_mode():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (
            mlrun.config.resolve_deprecated_authentication_mode(
                "iguazio-v4", warn=False
            )
            == "orca"
        )
        assert mlrun.config.resolve_deprecated_authentication_mode("orca") == "orca"
        assert mlrun.config.resolve_deprecated_authentication_mode("none") == "none"
    with pytest.warns(FutureWarning):
        assert (
            mlrun.config.resolve_deprecated_authentication_mode("iguazio-v4") == "orca"
        )


def test_import_syncs_config_from_server_without_warning():
    class ClientSpecHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(
                {"version": "1.14.0", "authentication_mode": "none"}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), ClientSpecHandler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {
            **os.environ,
            "MLRUN_DBPATH": f"http://127.0.0.1:{server.server_port}",
        }
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                "import mlrun; print(mlrun.mlconf.httpdb.authentication.mode)",
            ],
            capture_output=True,
            env=env,
        )
        server.shutdown()

    assert out.returncode == 0, out.stderr.decode()
    assert "Failed syncing config from server" not in out.stdout.decode()
    assert out.stdout.decode().strip().endswith("none")


@pytest.mark.parametrize("mode", ["none", "iguazio"])
def test_shared_deprecated_key_in_non_ig4_mode_is_untouched_without_warning(
    monkeypatch, mode
):
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", mode)
    monkeypatch.setenv("MLRUN_IGUAZIO_API_URL", "https://igz3")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mlrun.mlconf.reload()
    assert mlrun.mlconf.iguazio_api_url == "https://igz3"


def test_shared_deprecated_key_warns_once_the_mode_becomes_ig4(monkeypatch):
    monkeypatch.setenv("MLRUN_IGUAZIO_API_URL", "https://igz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mlrun.mlconf.reload()

    mlrun.mlconf.httpdb.authentication.mode = "orca"
    with pytest.warns(FutureWarning, match="MLRUN_IGUAZIO_API_URL"):
        mlrun.mlconf.warn_on_deprecated_keys()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mlrun.mlconf.warn_on_deprecated_keys()


def test_ig4_only_deprecated_key_warns_in_any_mode(monkeypatch):
    monkeypatch.setenv("MLRUN_HTTPDB__AUTHENTICATION__MODE", "none")
    monkeypatch.setenv("MLRUN_IGUAZIO_API_URL_INGRESS", "https://x")
    with pytest.warns(FutureWarning, match="MLRUN_IGUAZIO_API_URL_INGRESS"):
        mlrun.mlconf.reload()


def test_deprecated_key_warning_is_also_logged_with_structured_fields(monkeypatch):
    monkeypatch.setenv("MLRUN_IGUAZIO_API_URL_INGRESS", "https://x")
    with unittest.mock.patch.object(mlrun.utils.logger, "warning") as logger_warning:
        with pytest.warns(FutureWarning):
            mlrun.mlconf.reload()
    logger_warning.assert_any_call(
        "Deprecated config key is set",
        deprecated_key="MLRUN_IGUAZIO_API_URL_INGRESS",
        replacement="MLRUN_ORCA_API_URL_INGRESS",
        deprecated_in="1.14.0",
        removal_version="1.16.0",
    )


def test_importing_mlrun_with_a_deprecated_key_set():
    env = {**environ, "MLRUN_IGUAZIO_API_URL_INGRESS": "https://x"}
    for module in ("mlrun.config", "mlrun"):
        out = subprocess.run(
            [sys.executable, "-c", f"import {module}"], capture_output=True, env=env
        )
        assert out.returncode == 0, out.stderr.decode()


@pytest.mark.parametrize(
    "dsn, password",
    [
        (
            "postgresql+psycopg2://mlrun:S3cr3t@mlrun-db:5432/mlrun",  # ggignore
            "S3cr3t",
        ),
        ("mysql+pymysql://mlrun:S3cr3t@mlrun-db:3306/mlrun", "S3cr3t"),  # ggignore
        (
            "postgresql://mlrun:p@ss/w:rd#1@mlrun-db:5432/mlrun",  # ggignore
            "p@ss/w:rd#1",
        ),
        ("postgresql://mlrun:a%40b@mlrun-db:5432/mlrun", "a%40b"),  # ggignore
        ("postgresql://:S3cr3t@mlrun-db:5432/mlrun", "S3cr3t"),  # ggignore
    ],
)
def test_dump_yaml_redacts_dsn_password(config, dsn, password):
    config.httpdb.dsn = dsn
    dumped = config.dump_yaml()
    assert password not in dumped
    assert "mlrun-db" in dumped
    assert "***" in dumped


@pytest.mark.parametrize(
    "dsn",
    [
        "sqlite:///db/mlrun.db?check_same_thread=false",
        "postgresql://mlrun@mlrun-db:5432/mlrun",
    ],
)
def test_dump_yaml_keeps_dsn_without_password(config, dsn):
    config.httpdb.dsn = dsn
    assert dsn in config.dump_yaml()


def test_dump_yaml_redacts_sensitive_keys(config):
    sentinel = "sentinel-value-123"
    config.httpdb.password = sentinel
    config.httpdb.token = sentinel
    config.httpdb.authentication.basic.password = sentinel
    config.httpdb.authentication.bearer.token = sentinel
    config.httpdb.projects.iguazio_access_key = sentinel
    config.events.access_key = sentinel
    config.secret_stores.vault.user_token = sentinel

    dumped = config.dump_yaml()

    assert sentinel not in dumped
    assert yaml.unsafe_load(dumped)["httpdb"]["token"] == "***"
    assert yaml.unsafe_load(dumped)["secret_stores"]["vault"]["user_token"] == "***"


def test_dump_yaml_redacts_url_user_info_and_query_params(config):
    config.nuclio_dashboard_url = "https://user:pw123@dashboard:8070"  # ggignore
    config.redis.url = "redis://:pw456@redis:6379"  # ggignore
    config.kfp_url = "https://kfp/api?password=pw789&sslmode=require"  # ggignore

    dumped = yaml.unsafe_load(config.dump_yaml())

    assert dumped["nuclio_dashboard_url"] == "https://user:***@dashboard:8070"
    assert dumped["redis"]["url"] == "redis://:***@redis:6379"
    assert dumped["kfp_url"] == "https://kfp/api?password=***&sslmode=require"


def test_dump_yaml_redacts_env_populated_values(config):
    env = {
        "MLRUN_HTTPDB__DSN": "postgresql://mlrun:EnvS3cr3t@mlrun-db:5432/mlrun",  # ggignore
        "MLRUN_HTTPDB__TOKEN": "env-token-value",
    }
    with patch_env(env):
        mlrun.config._do_populate()
    dumped = config.dump_yaml()
    assert "EnvS3cr3t" not in dumped
    assert "env-token-value" not in dumped


def test_dump_yaml_keeps_non_sensitive_values(config):
    dumped = yaml.unsafe_load(config.dump_yaml())

    assert dumped["httpdb"]["port"] == 8080
    assert dumped["auth_with_oauth_token"]["runtime_token_refresh_timeout"] == 120
    assert dumped["secret_stores"]["vault"]["token_ttl"] == 180000
    assert dumped["secret_stores"]["kubernetes"]["project_secret_name"] == (
        "mlrun-project-secrets-{project}"
    )


def test_dump_yaml_keeps_empty_sensitive_values(config):
    config.httpdb.password = ""
    config.httpdb.token = None
    dumped = yaml.unsafe_load(config.dump_yaml())
    assert dumped["httpdb"]["password"] == ""
    assert dumped["httpdb"]["token"] is None


def test_dump_yaml_keeps_structure(config):
    config.httpdb.dsn = "postgresql://mlrun:S3cr3t@mlrun-db:5432/mlrun"  # ggignore
    config.httpdb.token = "sentinel"
    redacted = yaml.unsafe_load(config.dump_yaml())
    raw = yaml.unsafe_load(config.dump_yaml(redact=False))

    diff = deepdiff.DeepDiff(raw, redacted)
    assert not {"dictionary_item_added", "dictionary_item_removed"} & set(diff)
    assert set(diff["values_changed"]) == {
        "root['httpdb']['dsn']",
        "root['httpdb']['token']",
    }


def test_dump_yaml_does_not_modify_config(config):
    dsn = "postgresql://mlrun:S3cr3t@mlrun-db:5432/mlrun"  # ggignore
    config.httpdb.dsn = dsn
    config.dump_yaml()
    assert config.httpdb.dsn == dsn


def test_dump_yaml_without_redaction(config):
    config.httpdb.dsn = "postgresql://mlrun:S3cr3t@mlrun-db:5432/mlrun"  # ggignore
    assert "S3cr3t" in config.dump_yaml(redact=False)


def test_dump_yaml_writes_redacted_output_to_stream(config):
    config.httpdb.dsn = "postgresql://mlrun:S3cr3t@mlrun-db:5432/mlrun"  # ggignore
    stream = io.StringIO()
    assert config.dump_yaml(stream) is None
    assert "S3cr3t" not in stream.getvalue()
    assert "mlrun-db" in stream.getvalue()


def test_config_repr_redacts_sensitive_values(config):
    config.httpdb.dsn = "postgresql://mlrun:S3cr3t@mlrun-db:5432/mlrun"  # ggignore
    config.httpdb.token = "sentinel"
    representation = repr(config)
    assert "S3cr3t" not in representation
    assert "sentinel" not in representation


def test_dump_yaml_redacts_non_scalar_values_under_sensitive_keys():
    config = mlrun.config.Config({"token": ["a", "b"], "password": {"nested": "v"}})
    dumped = yaml.safe_load(config.dump_yaml())
    assert dumped == {"token": "***", "password": "***"}


@pytest.mark.parametrize(
    "key", ["sasl_pwd", "authorization", "api_key", "private_key", "Password"]
)
def test_dump_yaml_redacts_sensitive_key_variants(key):
    config = mlrun.config.Config({"section": {key: "sentinel"}})
    assert yaml.safe_load(config.dump_yaml()) == {"section": {key: "***"}}


def test_dump_yaml_keeps_names_of_secrets():
    config = mlrun.config.Config(
        {
            "docker_registry_secret": "registry-secret",
            "pip_ca_secret_key": "ca.crt",
            "auth_with_oauth_token": {"token_file": "/tmp/t"},
        }
    )
    assert yaml.safe_load(config.dump_yaml()) == yaml.safe_load(
        config.dump_yaml(redact=False)
    )


@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "mysql://mlrun:pa?ss@db:3306/mlrun",  # ggignore
            "mysql://mlrun:***@db:3306/mlrun",
        ),
        ("postgresql://u:pw@h/db?x=y@z", "postgresql://u:***@z"),  # ggignore
        ("https://h/path/a:b", "https://h/path/a:b"),
        ("https://user@h:80/a", "https://user@h:80/a"),
        ("not a url: a@b", "not a url: a@b"),
    ],
)
def test_dump_yaml_url_user_info_redaction(url, expected):
    config = mlrun.config.Config({"some_url": url})
    assert yaml.safe_load(config.dump_yaml()) == {"some_url": expected}


def test_dump_yaml_keeps_tuples():
    config = mlrun.config.Config(
        {
            "ports": (80, "https://u:pw@h"),  # ggignore
            "items": [1, 2],
        }
    )
    dumped = yaml.unsafe_load(config.dump_yaml())
    assert dumped == {"ports": (80, "https://u:***@h"), "items": [1, 2]}
    assert isinstance(dumped["ports"], tuple)
    assert isinstance(dumped["items"], list)


def _exec_mlrun(cmd, cwd=None):
    cmd = [sys.executable, "-m", "mlrun"] + cmd.split()
    out = subprocess.run(cmd, capture_output=True, cwd=cwd)
    if out.returncode != 0:
        print(out.stderr.decode("utf-8"), file=sys.stderr)
        print(out.stdout.decode("utf-8"), file=sys.stderr)
        raise Exception(out.stderr.decode("utf-8"))
    return out.stdout.decode("utf-8")


def _env_value(value) -> str:
    return json.dumps(value) if not isinstance(value, str) else value


def _other_value(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    return f"{value}-other"


def _deprecation_message(old_env: str, new_env: str) -> str:
    return (
        f"'{old_env}' is deprecated in 1.14.0 and will be removed in 1.16.0, "
        f"use '{new_env}' instead"
    )


def _get_config_value(path: str):
    value = mlrun.mlconf
    for name in path.split("."):
        value = getattr(value, name)
    return value

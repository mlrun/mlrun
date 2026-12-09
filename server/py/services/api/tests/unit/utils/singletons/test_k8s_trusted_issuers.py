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

import http
import unittest.mock

import kubernetes.client.rest as k8s_client_rest
import pytest

import mlrun
import mlrun.common.constants as mlrun_constants
import mlrun.errors

import framework.utils.singletons.k8s


@pytest.fixture
def k8s_helper() -> framework.utils.singletons.k8s.K8sHelper:
    helper = framework.utils.singletons.k8s.K8sHelper(namespace="ns", silent=True)
    helper.v1api = unittest.mock.MagicMock()
    return helper


def test_configmap_name_is_prefix_plus_project(k8s_helper):
    mlrun.mlconf.trusted_issuers.configmap_prefix = "custom-issuers"
    assert (
        k8s_helper.get_project_trusted_issuers_configmap_name("my-project")
        == "custom-issuers-my-project"
    )


@pytest.mark.parametrize("project_name", ["", None])
def test_empty_project_name_is_rejected(k8s_helper, project_name):
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        k8s_helper.store_project_trusted_issuer(project_name, "okta", "{}")
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        k8s_helper.delete_project_trusted_issuer(project_name, "okta")
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        k8s_helper.get_project_trusted_issuers(project_name)
    k8s_helper.v1api.create_namespaced_config_map.assert_not_called()
    k8s_helper.v1api.read_namespaced_config_map.assert_not_called()


def test_store_creates_missing_configmap_with_project_label(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
    )

    k8s_helper.store_project_trusted_issuer("my-project", "okta", '{"name": "okta"}')

    body = k8s_helper.v1api.create_namespaced_config_map.call_args.kwargs["body"]
    assert body.metadata.name == k8s_helper.get_project_trusted_issuers_configmap_name(
        "my-project"
    )
    assert body.metadata.labels == {
        mlrun_constants.MLRunInternalLabels.project: "my-project"
    }
    assert body.data == {"okta": '{"name": "okta"}'}
    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()


def test_store_merges_into_the_configmap_that_was_read(k8s_helper):
    configmap = unittest.mock.Mock(data={"other": "{}"})
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    k8s_helper.store_project_trusted_issuer("my-project", "okta", '{"name": "okta"}')

    # The object that was read is the one replaced, so its resourceVersion guards against a concurrent write.
    replace_call = k8s_helper.v1api.replace_namespaced_config_map
    replace_call.assert_called_once()
    assert replace_call.call_args.kwargs["body"] is configmap
    assert configmap.data == {"other": "{}", "okta": '{"name": "okta"}'}
    k8s_helper.v1api.create_namespaced_config_map.assert_not_called()


def test_store_retries_on_conflict(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data={}
    )
    k8s_helper.v1api.replace_namespaced_config_map.side_effect = [
        k8s_client_rest.ApiException(status=http.HTTPStatus.CONFLICT.value),
        None,
    ]

    k8s_helper.store_project_trusted_issuer("my-project", "okta", "{}")

    assert k8s_helper.v1api.read_namespaced_config_map.call_count == 2
    assert k8s_helper.v1api.replace_namespaced_config_map.call_count == 2


def test_store_propagates_other_errors(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data={}
    )
    k8s_helper.v1api.replace_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.FORBIDDEN.value)
    )

    with pytest.raises(mlrun.errors.MLRunAccessDeniedError):
        k8s_helper.store_project_trusted_issuer("my-project", "okta", "{}")

    assert k8s_helper.v1api.replace_namespaced_config_map.call_count == 1


def test_delete_removes_only_the_given_key(k8s_helper):
    configmap = unittest.mock.Mock(data={"a": "{}", "b": "{}"})
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    k8s_helper.delete_project_trusted_issuer("my-project", "a")

    replace_call = k8s_helper.v1api.replace_namespaced_config_map
    assert replace_call.call_args.kwargs["body"] is configmap
    assert configmap.data == {"b": "{}"}
    k8s_helper.v1api.delete_namespaced_config_map.assert_not_called()


def test_delete_last_issuer_deletes_the_configmap(k8s_helper):
    configmap = unittest.mock.Mock(data={"a": "{}"})
    configmap.metadata.resource_version = "7"
    configmap.metadata.uid = "uid-1"
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    name = k8s_helper.delete_project_trusted_issuer("my-project", "a")

    k8s_helper.v1api.delete_namespaced_config_map.assert_called_once()
    delete_call = k8s_helper.v1api.delete_namespaced_config_map.call_args
    assert delete_call.args[0] == name
    preconditions = delete_call.kwargs["body"].preconditions
    assert preconditions.resource_version == "7"
    assert preconditions.uid == "uid-1"
    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()


def test_delete_missing_issuer_is_a_noop(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data={"b": "{}"}
    )

    k8s_helper.delete_project_trusted_issuer("my-project", "a")

    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()
    k8s_helper.v1api.delete_namespaced_config_map.assert_not_called()


def test_delete_from_missing_configmap_is_a_noop(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
    )

    k8s_helper.delete_project_trusted_issuer("my-project", "a")

    k8s_helper.v1api.create_namespaced_config_map.assert_not_called()
    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()
    k8s_helper.v1api.delete_namespaced_config_map.assert_not_called()


def test_get_returns_data_or_none_when_missing(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data={"okta": "{}"}
    )
    assert k8s_helper.get_project_trusted_issuers("my-project") == {"okta": "{}"}

    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data=None
    )
    assert k8s_helper.get_project_trusted_issuers("my-project") == {}

    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
    )
    assert k8s_helper.get_project_trusted_issuers("my-project") is None

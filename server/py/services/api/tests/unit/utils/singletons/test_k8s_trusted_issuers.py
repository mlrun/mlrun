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
    assert (
        k8s_helper.get_project_trusted_issuers_configmap_name("my-project")
        == f"{mlrun.mlconf.trusted_issuers.configmap_prefix}my-project"
    )


@pytest.mark.parametrize("project_name", ["", None])
def test_empty_project_name_is_rejected(k8s_helper, project_name):
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        k8s_helper.store_project_trusted_issuers(project_name, {})
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        k8s_helper.get_project_trusted_issuers(project_name)
    k8s_helper.v1api.create_namespaced_config_map.assert_not_called()
    k8s_helper.v1api.read_namespaced_config_map.assert_not_called()


def test_store_creates_configmap_with_project_label(k8s_helper):
    issuers = {"okta": '{"name": "okta"}'}

    name = k8s_helper.store_project_trusted_issuers("my-project", issuers)

    assert name == k8s_helper.get_project_trusted_issuers_configmap_name("my-project")
    body = k8s_helper.v1api.create_namespaced_config_map.call_args.kwargs["body"]
    assert body.metadata.name == name
    assert body.metadata.labels == {
        mlrun_constants.MLRunInternalLabels.project: "my-project"
    }
    assert body.data == issuers
    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()


def test_store_replaces_existing_configmap(k8s_helper):
    k8s_helper.v1api.create_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.CONFLICT.value)
    )

    name = k8s_helper.store_project_trusted_issuers("my-project", {})

    replace_call = k8s_helper.v1api.replace_namespaced_config_map
    replace_call.assert_called_once()
    assert replace_call.call_args.args[0] == name
    # An empty list clears the issuers but keeps the ConfigMap.
    assert replace_call.call_args.kwargs["body"].data == {}


def test_store_propagates_other_errors(k8s_helper):
    k8s_helper.v1api.create_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.FORBIDDEN.value)
    )

    with pytest.raises(mlrun.errors.MLRunAccessDeniedError):
        k8s_helper.store_project_trusted_issuers("my-project", {})

    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()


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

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

import kubernetes.client
import kubernetes.client.rest as k8s_client_rest
import pytest

import mlrun.errors

import framework.utils.singletons.k8s

CONFIGMAP_NAME = "my-configmap"


@pytest.fixture
def k8s_helper() -> framework.utils.singletons.k8s.K8sHelper:
    helper = framework.utils.singletons.k8s.K8sHelper(namespace="ns", silent=True)
    helper.v1api = unittest.mock.MagicMock()
    return helper


def test_read_configmap_returns_the_object_or_none_when_missing(k8s_helper):
    configmap = unittest.mock.Mock()
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap
    assert k8s_helper.read_configmap(CONFIGMAP_NAME) is configmap

    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
    )
    assert k8s_helper.read_configmap(CONFIGMAP_NAME) is None


def test_read_configmap_propagates_other_errors(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.FORBIDDEN.value)
    )

    with pytest.raises(mlrun.errors.MLRunAccessDeniedError):
        k8s_helper.read_configmap(CONFIGMAP_NAME)


def test_replace_configmap_sends_the_given_object(k8s_helper):
    configmap = unittest.mock.Mock()

    k8s_helper.replace_configmap(CONFIGMAP_NAME, configmap)

    replace_call = k8s_helper.v1api.replace_namespaced_config_map
    assert replace_call.call_args.args[0] == CONFIGMAP_NAME
    assert replace_call.call_args.kwargs["body"] is configmap


def test_replace_configmap_conflict_is_a_conflict_error(k8s_helper):
    k8s_helper.v1api.replace_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.CONFLICT.value)
    )

    with pytest.raises(mlrun.errors.MLRunConflictError):
        k8s_helper.replace_configmap(CONFIGMAP_NAME, unittest.mock.Mock())


def test_delete_configmap_passes_the_delete_options(k8s_helper):
    delete_options = kubernetes.client.V1DeleteOptions(
        preconditions=kubernetes.client.V1Preconditions(resource_version="7")
    )

    k8s_helper.delete_configmap(CONFIGMAP_NAME, body=delete_options)

    delete_call = k8s_helper.v1api.delete_namespaced_config_map
    assert delete_call.call_args.kwargs["name"] == CONFIGMAP_NAME
    assert delete_call.call_args.kwargs["body"] is delete_options


def test_delete_configmap_precondition_failure_is_a_conflict_error(k8s_helper):
    k8s_helper.v1api.delete_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.CONFLICT.value)
    )

    with pytest.raises(mlrun.errors.MLRunConflictError):
        k8s_helper.delete_configmap(
            CONFIGMAP_NAME, body=kubernetes.client.V1DeleteOptions()
        )

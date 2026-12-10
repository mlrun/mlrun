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


def test_read_configmap_data_returns_the_data_or_none_when_missing(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data={"a": "1"}
    )
    assert k8s_helper.read_configmap_data(CONFIGMAP_NAME) == {"a": "1"}

    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data=None
    )
    assert k8s_helper.read_configmap_data(CONFIGMAP_NAME) == {}

    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
    )
    assert k8s_helper.read_configmap_data(CONFIGMAP_NAME) is None


def test_store_configmap_keys_creates_a_missing_configmap(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
    )

    k8s_helper.store_configmap_keys(
        CONFIGMAP_NAME, {"a": "1"}, labels={"label": "value"}
    )

    body = k8s_helper.v1api.create_namespaced_config_map.call_args.args[1]
    assert body.metadata.name == CONFIGMAP_NAME
    assert body.metadata.labels == {"label": "value"}
    assert body.data == {"a": "1"}
    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()


def test_store_configmap_keys_merges_into_the_configmap_that_was_read(k8s_helper):
    configmap = unittest.mock.Mock(data={"other": "0"})
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    k8s_helper.store_configmap_keys(CONFIGMAP_NAME, {"a": "1"})

    # The object that was read is the one replaced, so its resourceVersion guards against a concurrent write.
    replace_call = k8s_helper.v1api.replace_namespaced_config_map
    assert replace_call.call_args.args[0] == CONFIGMAP_NAME
    assert replace_call.call_args.kwargs["body"] is configmap
    assert configmap.data == {"other": "0", "a": "1"}
    k8s_helper.v1api.create_namespaced_config_map.assert_not_called()


def test_store_configmap_keys_conflict_is_a_conflict_error(k8s_helper):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data={}
    )
    k8s_helper.v1api.replace_namespaced_config_map.side_effect = (
        k8s_client_rest.ApiException(status=http.HTTPStatus.CONFLICT.value)
    )

    with pytest.raises(mlrun.errors.MLRunConflictError):
        k8s_helper.store_configmap_keys(CONFIGMAP_NAME, {"a": "1"})


def test_delete_configmap_keys_keeps_the_other_keys(k8s_helper):
    configmap = unittest.mock.Mock(data={"a": "1", "b": "2"})
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    k8s_helper.delete_configmap_keys(CONFIGMAP_NAME, ["a"], delete_if_empty=True)

    replace_call = k8s_helper.v1api.replace_namespaced_config_map
    assert replace_call.call_args.kwargs["body"] is configmap
    assert configmap.data == {"b": "2"}
    k8s_helper.v1api.delete_namespaced_config_map.assert_not_called()


def test_delete_configmap_keys_deletes_the_emptied_configmap_with_preconditions(
    k8s_helper,
):
    configmap = unittest.mock.Mock(data={"a": "1"})
    configmap.metadata.resource_version = "7"
    configmap.metadata.uid = "uid-1"
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    k8s_helper.delete_configmap_keys(CONFIGMAP_NAME, ["a"], delete_if_empty=True)

    delete_call = k8s_helper.v1api.delete_namespaced_config_map
    assert delete_call.call_args.kwargs["name"] == CONFIGMAP_NAME
    preconditions = delete_call.call_args.kwargs["body"].preconditions
    assert preconditions.resource_version == "7"
    assert preconditions.uid == "uid-1"
    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()


def test_delete_configmap_keys_keeps_the_emptied_configmap_by_default(k8s_helper):
    configmap = unittest.mock.Mock(data={"a": "1"})
    k8s_helper.v1api.read_namespaced_config_map.return_value = configmap

    k8s_helper.delete_configmap_keys(CONFIGMAP_NAME, ["a"])

    assert configmap.data == {}
    k8s_helper.v1api.replace_namespaced_config_map.assert_called_once()
    k8s_helper.v1api.delete_namespaced_config_map.assert_not_called()


@pytest.mark.parametrize(
    "configmap_data, failing_call",
    [
        ({"a": "1"}, "delete_namespaced_config_map"),
        ({"a": "1", "b": "2"}, "replace_namespaced_config_map"),
    ],
)
def test_delete_configmap_keys_of_a_configmap_deleted_concurrently_is_a_noop(
    k8s_helper, configmap_data, failing_call
):
    k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
        data=configmap_data
    )
    getattr(k8s_helper.v1api, failing_call).side_effect = k8s_client_rest.ApiException(
        status=http.HTTPStatus.NOT_FOUND.value
    )

    k8s_helper.delete_configmap_keys(CONFIGMAP_NAME, ["a"], delete_if_empty=True)

    getattr(k8s_helper.v1api, failing_call).assert_called_once()


@pytest.mark.parametrize("configmap_data", [None, {"b": "2"}])
def test_delete_configmap_keys_of_missing_keys_is_a_noop(k8s_helper, configmap_data):
    if configmap_data is None:
        k8s_helper.v1api.read_namespaced_config_map.side_effect = (
            k8s_client_rest.ApiException(status=http.HTTPStatus.NOT_FOUND.value)
        )
    else:
        k8s_helper.v1api.read_namespaced_config_map.return_value = unittest.mock.Mock(
            data=configmap_data
        )

    k8s_helper.delete_configmap_keys(CONFIGMAP_NAME, ["a"], delete_if_empty=True)

    k8s_helper.v1api.replace_namespaced_config_map.assert_not_called()
    k8s_helper.v1api.delete_namespaced_config_map.assert_not_called()

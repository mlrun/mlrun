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

import base64
import json
import os
import re
import unittest.mock
from contextlib import nullcontext as does_not_raise

import deepdiff
import pytest
from kubernetes import client

import mlrun
import mlrun.common.constants
import mlrun.common.schemas
import mlrun.k8s_utils
import mlrun.utils.version
from mlrun.config import config
from mlrun.runtimes import RuntimeKinds

import framework.api.utils
import framework.utils.singletons.k8s
import services.api.utils.builder


def test_build_runtime_use_base_image_when_no_build():
    fn = mlrun.new_function(
        "some-function", "some-project", "some-tag", kind=RuntimeKinds.job
    )
    base_image = "mlrun/mlrun"
    fn.build_config(base_image=base_image)
    assert fn.spec.image == ""
    ready = services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        fn,
    )
    assert ready is True
    assert fn.spec.image == base_image


def test_build_runtime_enrich_base_image(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    with unittest.mock.patch(
        "services.api.utils.builder.kaniko.make_kaniko_pod",
        new=unittest.mock.MagicMock(),
    ):
        docker_registry = "default.docker.registry/default-repository"
        config.httpdb.builder.docker_registry = docker_registry

        fn = mlrun.new_function(
            "some-function", "some-project", "some-tag", kind=RuntimeKinds.job
        )
        base_image = "some/image"
        fn.build_config(
            base_image=f"{mlrun.common.constants.IMAGE_NAME_ENRICH_REGISTRY_PREFIX}{base_image}"
        )
        assert fn.spec.image == ""
        services.api.utils.builder.build_runtime(
            mlrun.common.schemas.AuthInfo(),
            fn,
        )

        dockerfile = services.api.utils.builder.kaniko.make_kaniko_pod.call_args[1][
            "dockertext"
        ]
        dockerfile_lines = dockerfile.splitlines()
        assert dockerfile_lines[0] == f"FROM {docker_registry}/{base_image}"

        # verify that the target image is populated properly
        target_image = services.api.utils.builder.kaniko.make_kaniko_pod.call_args[0][2]
        assert (
            target_image
            == f"{docker_registry}/func-{fn.metadata.project}-{fn.metadata.name}:{fn.metadata.tag}"
        )


def test_build_runtime_use_image_when_no_build():
    image = "mlrun/mlrun"
    fn = mlrun.new_function(
        "some-function", "some-project", "some-tag", image=image, kind=RuntimeKinds.job
    )
    assert fn.spec.image == image
    ready = services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        fn,
        with_mlrun=False,
    )
    assert ready is True
    assert fn.spec.image == image


@pytest.mark.parametrize(
    "pull_mode,push_mode,secret,flags_expected",
    [
        ("auto", "auto", "", True),
        ("auto", "auto", "some-secret-name", False),
        ("enabled", "enabled", "some-secret-name", True),
        ("enabled", "enabled", "", True),
        ("disabled", "disabled", "some-secret-name", False),
        ("disabled", "disabled", "", False),
    ],
)
def test_build_runtime_insecure_registries(
    monkeypatch, pull_mode, push_mode, secret, flags_expected
):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = "registry.hub.docker.com/username"
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )

    insecure_flags = {"--insecure", "--insecure-pull"}
    mlrun.mlconf.httpdb.builder.insecure_pull_registry_mode = pull_mode
    mlrun.mlconf.httpdb.builder.insecure_push_registry_mode = push_mode
    mlrun.mlconf.httpdb.builder.docker_registry_secret = secret
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    assert (
        insecure_flags.issubset(
            set(
                framework.utils.singletons.k8s.get_k8s_helper()
                .create_pod.call_args[0][0]
                .pod.spec.containers[0]
                .args
            )
        )
        == flags_expected
    )


def test_build_runtime_target_image(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    registry = "registry.hub.docker.com/username"
    docker_registry_secret = "whatever"
    mlrun.mlconf.httpdb.builder.docker_registry = registry
    mlrun.mlconf.httpdb.builder.docker_registry_secret = docker_registry_secret
    mlrun.mlconf.httpdb.builder.function_target_image_name_prefix_template = (
        "my-cool-prefix-{project}-{name}"
    )
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )
    image_name_prefix = (
        mlrun.mlconf.httpdb.builder.function_target_image_name_prefix_template.format(
            project=function.metadata.project, name=function.metadata.name
        )
    )

    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )

    # assert the default target image
    target_image = _get_target_image_from_create_pod_mock()
    assert target_image == f"{registry}/{image_name_prefix}:{function.metadata.tag}"

    # verify the secret is populated to function spec build
    assert docker_registry_secret == function.spec.build.secret

    # assert we can override the target image as long as we stick to the prefix
    function.spec.build.image = (
        f"{registry}/{image_name_prefix}-some-addition:{function.metadata.tag}"
    )
    function.spec.build.secret = docker_registry_secret + "-other"
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    target_image = _get_target_image_from_create_pod_mock()
    assert target_image == function.spec.build.image

    # verify function spec build secret overrides the default mlrun config
    assert docker_registry_secret + "-other" == function.spec.build.secret

    # assert the same with the registry enrich prefix
    # assert we can override the target image as long as we stick to the prefix
    function.spec.build.image = (
        f"{mlrun.common.constants.IMAGE_NAME_ENRICH_REGISTRY_PREFIX}username"
        f"/{image_name_prefix}-some-addition:{function.metadata.tag}"
    )
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    target_image = _get_target_image_from_create_pod_mock()
    assert (
        target_image
        == f"{registry}/{image_name_prefix}-some-addition:{function.metadata.tag}"
    )

    # assert it raises if we don't stick to the prefix
    for invalid_image in [
        f"{mlrun.common.constants.IMAGE_NAME_ENRICH_REGISTRY_PREFIX}username/without-prefix:{function.metadata.tag}",
        f"{registry}/without-prefix:{function.metadata.tag}",
    ]:
        function.spec.build.image = invalid_image
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
            services.api.utils.builder.build_runtime(
                mlrun.common.schemas.AuthInfo(),
                function,
            )

    # assert if we can not-stick to the regex if it's a different registry
    function.spec.build.image = (
        f"registry.hub.docker.com/some-other-username/image-not-by-prefix"
        f":{function.metadata.tag}"
    )
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    target_image = _get_target_image_from_create_pod_mock()
    assert target_image == function.spec.build.image


def test_build_runtime_use_default_node_selector_and_sets_gpu_limits_to_zero(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = "registry.hub.docker.com/username"

    # Default and function-level node selectors
    default_node_selector = {
        "label-1": "val1",
        "label-2": "val2",
    }
    preemptible_selector = {"spot": "true"}

    func_node_selector = {"label-3": "val3"}
    mlrun.mlconf.default_function_node_selector = base64.b64encode(
        json.dumps(default_node_selector).encode("utf-8")
    )

    # Set preemptible nodes configuration
    preemptible_tolerations = [
        {
            "key": "spot",
            "operator": "Equal",
            "value": "true",
            "effect": "NoSchedule",
        }
    ]
    mlrun.mlconf.preemptible_nodes.node_selector = base64.b64encode(
        json.dumps(preemptible_selector).encode("utf-8")
    )
    mlrun.mlconf.preemptible_nodes.tolerations = base64.b64encode(
        json.dumps(preemptible_tolerations).encode("utf-8")
    )

    # Create function with preemption mode and GPU request
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )
    function.with_limits(gpus=1, gpu_type="nvidia.com/gpu")
    function.spec.node_selector = func_node_selector | preemptible_selector
    function.with_preemption_mode("prevent")

    # Run the builder
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )

    kaniko_pod_spec_mock = _create_pod_mock_pod_spec()
    pod_node_selector = kaniko_pod_spec_mock.node_selector
    pod_tolerations = kaniko_pod_spec_mock.tolerations

    # GPU limit should be reset to 0
    resources = client.ApiClient().sanitize_for_serialization(
        kaniko_pod_spec_mock.containers[0].resources
    )
    assert resources["limits"]["nvidia.com/gpu"] == "0"

    # Node selector should include both defaults and function-level
    expected_node_selector = {**default_node_selector, **func_node_selector}
    assert (
        deepdiff.DeepDiff(pod_node_selector, expected_node_selector, ignore_order=True)
        == {}
    )

    # Preemptible tolerations should be removed in 'prevent' mode
    assert pod_tolerations is None or pod_tolerations == []


def test_function_build_with_attributes_from_spec(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = "registry.hub.docker.com/username"
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )
    node_selector = {
        "label-1": "val1",
        "label-2": "val2",
    }
    node_name = "node_test"
    priority_class_name = "test-priority"

    function.spec.node_name = node_name
    function.spec.node_selector = node_selector
    function.spec.priority_class_name = priority_class_name
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    assert (
        deepdiff.DeepDiff(
            _create_pod_mock_pod_spec().node_name, node_name, ignore_order=True
        )
        == {}
    )
    assert (
        deepdiff.DeepDiff(
            _create_pod_mock_pod_spec().node_selector, node_selector, ignore_order=True
        )
        == {}
    )
    assert (
        deepdiff.DeepDiff(
            _create_pod_mock_pod_spec().priority_class_name,
            priority_class_name,
            ignore_order=True,
        )
        == {}
    )


def test_function_build_with_default_requests(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = "registry.hub.docker.com/username"
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    expected_resources = {"requests": {}}
    # assert that both limits requirements and gpu requests are not defined
    assert (
        deepdiff.DeepDiff(
            client.ApiClient().sanitize_for_serialization(
                _create_pod_mock_pod_spec().containers[0].resources
            ),
            expected_resources,
            ignore_order=True,
        )
        == {}
    )
    mlrun.mlconf.default_function_pod_resources.requests = {
        "cpu": "25m",
        "memory": "1m",
        "gpu": None,
    }
    expected_resources = {"requests": {"cpu": "25m", "memory": "1m"}}

    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    assert (
        deepdiff.DeepDiff(
            client.ApiClient().sanitize_for_serialization(
                _create_pod_mock_pod_spec().containers[0].resources
            ),
            expected_resources,
            ignore_order=True,
        )
        == {}
    )

    mlrun.mlconf.default_function_pod_resources = {
        "requests": {
            "cpu": "25m",
            "memory": "1m",
            "gpu": 2,
        },
        "limits": {
            "cpu": "1",
            "memory": "1G",
            "gpu": 2,
        },
    }
    expected_resources = {"requests": {"cpu": "25m", "memory": "1m"}}

    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    assert (
        deepdiff.DeepDiff(
            client.ApiClient().sanitize_for_serialization(
                _create_pod_mock_pod_spec().containers[0].resources
            ),
            expected_resources,
            ignore_order=True,
        )
        == {}
    )


def test_resolve_mlrun_install_command_version():
    cases = [
        {
            "test_description": "when mlrun_version_specifier configured, expected to install mlrun_version_specifier",
            "mlrun_version_specifier": "mlrun[complete] @ git+https://github.com/mlrun/mlrun@v0.10.0",
            "client_version": "0.9.3",
            "server_mlrun_version_specifier": None,
            "expected_mlrun_install_command_version": "mlrun[complete] @ git+https://github.com/mlrun/mlrun@v0.10.0",
        },
        {
            "test_description": "when mlrun_version_specifier is not configured and the server_mlrun_version_specifier"
            " is setup, expected to install the server_mlrun_version_specifier even if"
            " the client_version configured",
            "mlrun_version_specifier": None,
            "client_version": "0.9.3",
            "server_mlrun_version_specifier": "mlrun[complete]==0.10.0-server-version",
            "expected_mlrun_install_command_version": "mlrun[complete]==0.10.0-server-version",
        },
        {
            "test_description": "when client_version is specified and stable and mlrun_version_specifier and"
            " server_mlrun_version_specifier are not configured,"
            " expected to install stable client version",
            "mlrun_version_specifier": None,
            "client_version": "0.9.3",
            "server_mlrun_version_specifier": None,
            "expected_mlrun_install_command_version": "mlrun[complete]==0.9.3",
        },
        {
            "test_description": "when client_version is specified and unstable and mlrun_version_specifier and"
            " server_mlrun_version_specifier are not configured,"
            " expected to install mlrun/mlrun@development",
            "mlrun_version_specifier": None,
            "client_version": "unstable",
            "server_mlrun_version_specifier": None,
            "expected_mlrun_install_command_version": "mlrun[complete] @ "
            "git+https://github.com/mlrun/mlrun@development",
        },
        {
            "test_description": "when only the config.version is configured and unstable,"
            " expected to install mlrun/mlrun@development",
            "mlrun_version_specifier": None,
            "client_version": None,
            "server_mlrun_version_specifier": None,
            "version": "unstable",
            "expected_mlrun_install_command_version": "mlrun[complete] @ "
            "git+https://github.com/mlrun/mlrun@development",
        },
        {
            "test_description": "when only the config.version is configured and stable,"
            " expected to install config.version",
            "mlrun_version_specifier": None,
            "client_version": None,
            "server_mlrun_version_specifier": None,
            "version": "0.9.2",
            "expected_mlrun_install_command_version": "mlrun[complete]==0.9.2",
        },
    ]
    for case in cases:
        config.httpdb.builder.mlrun_version_specifier = case.get(
            "server_mlrun_version_specifier"
        )
        config.package_path = case.get("package_path", "mlrun")
        if case.get("version") is not None:
            mlrun.utils.version.Version().get = unittest.mock.Mock(
                return_value={"version": case["version"]}
            )

        mlrun_version_specifier = case.get("mlrun_version_specifier")
        client_version = case.get("client_version")
        expected_result = case.get("expected_mlrun_install_command_version")

        result = services.api.utils.builder.resolve_mlrun_install_command_version(
            mlrun_version_specifier, client_version
        )
        assert result == expected_result, (
            f"Test supposed to pass {case.get('test_description')}"
        )


def test_build_runtime_ecr_with_ec2_iam_policy(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = (
        "aws_account_id.dkr.ecr.region.amazonaws.com"
    )
    project = mlrun.new_project("some-project", save=False)
    project.set_secrets(
        secrets={
            "AWS_ACCESS_KEY_ID": "test-a",
            "AWS_SECRET_ACCESS_KEY": "test-b",
        }
    )
    function = mlrun.new_function(
        "some-function",
        "some-project",
        kind=RuntimeKinds.job,
    )
    function = project.set_function(function)
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
        force_build=True,
    )
    pod_spec = _create_pod_mock_pod_spec()
    assert {"name": "AWS_SDK_LOAD_CONFIG", "value": "true", "value_from": None} in [
        env.to_dict() for env in pod_spec.containers[0].env
    ]

    # ensure both envvars are not set, so they won't interfere with the iam policy/docker registry secret
    for env_name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]:
        assert env_name not in (env.name for env in pod_spec.containers[0].env)

    # 1 for the AWS_SDK_LOAD_CONFIG=true
    # 1 for the project secret
    # == 2
    assert len(pod_spec.containers[0].env) == 2, "expected 2 env items"

    assert len(pod_spec.init_containers) == 2
    for init_container in pod_spec.init_containers:
        if init_container.name == "create-repos":
            assert (
                "aws ecr create-repository --region region --repository-name mlrun/func-some-project-some-function"
                in init_container.args[1]
            )
            break
    else:
        pytest.fail("no create-repos init container")


def test_build_runtime_resolve_ecr_registry(monkeypatch):
    registry = "aws_account_id.dkr.ecr.us-east-2.amazonaws.com"
    for case in [
        {
            "name": "sanity",
            "repo": "some-repo",
            "tag": "latest",
        },
        {
            "name": "nested repo",
            "repo": "mlrun/some-repo",
            "tag": "1.2.3",
        },
        {
            "name": "no tag",
            "repo": "some-repo",
            "tag": None,
        },
    ]:
        _patch_k8s_helper(monkeypatch)
        mlrun.mlconf.httpdb.builder.docker_registry = ""
        function = mlrun.new_function(
            "some-function",
            "some-project",
            kind=RuntimeKinds.job,
        )
        image = f"{registry}/{case.get('repo')}"
        if case.get("tag"):
            image += f":{case.get('tag')}"
        function.spec.build.image = image
        services.api.utils.builder.build_runtime(
            mlrun.common.schemas.AuthInfo(),
            function,
            force_build=True,
        )
        pod_spec = _create_pod_mock_pod_spec()
        for init_container in pod_spec.init_containers:
            if init_container.name == "create-repos":
                assert (
                    f"aws ecr create-repository --region us-east-2 --repository-name {case.get('repo')}"
                    in init_container.args[1]
                ), f"test case: {case.get('name')}"
                break
        else:
            pytest.fail(
                f"no create-repos init container, test case: {case.get('name')}"
            )


def test_build_runtime_ecr_with_aws_secret(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = (
        "aws_account_id.dkr.ecr.region.amazonaws.com"
    )
    mlrun.mlconf.httpdb.builder.docker_registry_secret = "aws-secret"
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    pod_spec = _create_pod_mock_pod_spec()
    assert "aws-secret" in [
        volume.secret.to_dict()["secret_name"]
        for volume in pod_spec.volumes
        if volume.secret
    ]
    aws_mount = client.V1VolumeMount(name="aws-secret", mount_path="/tmp/aws")
    assert len(pod_spec.containers[0].volume_mounts) > 0
    assert aws_mount.to_dict() in [
        volume_mount.to_dict() for volume_mount in pod_spec.containers[0].volume_mounts
    ]

    aws_creds_location_env = {
        "name": "AWS_SHARED_CREDENTIALS_FILE",
        "value": "/tmp/aws/credentials",
        "value_from": None,
    }
    assert aws_creds_location_env in [
        env.to_dict() for env in pod_spec.containers[0].env
    ]
    for init_container in pod_spec.init_containers:
        if init_container.name == "create-repos":
            assert aws_mount.to_dict() in [
                volume_mount.to_dict() for volume_mount in init_container.volume_mounts
            ]
            assert aws_creds_location_env in [
                env.to_dict() for env in init_container.env
            ]
            break
    else:
        pytest.fail("no create-repos init container")


def test_build_runtime_ecr_with_repository(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    repo_name = "my-repo"
    mlrun.mlconf.httpdb.builder.docker_registry = (
        f"aws_account_id.dkr.ecr.us-east-2.amazonaws.com/{repo_name}"
    )
    mlrun.mlconf.httpdb.builder.docker_registry_secret = "aws-secret"
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
        requirements=["some-package"],
    )
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )
    pod_spec = _create_pod_mock_pod_spec()

    for init_container in pod_spec.init_containers:
        if init_container.name == "create-repos":
            assert (
                f"aws ecr create-repository --region us-east-2 --repository-name "
                f"{repo_name}/func-some-project-some-function" in init_container.args[1]
            )
            break
    else:
        pytest.fail("no create-repos init container")


@pytest.mark.parametrize(
    "image_target,registry,default_repository,expected_dest",
    [
        (
            "test-image",
            None,
            None,
            "test-image",
        ),
        (
            "test-image",
            "test-registry",
            None,
            "test-registry/test-image",
        ),
        (
            "test-image",
            "test-registry/test-repository",
            None,
            "test-registry/test-repository/test-image",
        ),
        (
            ".test-image",
            None,
            "default.docker.registry/default-repository",
            "default.docker.registry/default-repository/test-image",
        ),
        (
            ".default-repository/test-image",
            None,
            "default.docker.registry/default-repository",
            "default.docker.registry/default-repository/test-image",
        ),
        (
            ".test-image",
            None,
            "default.docker.registry",
            "default.docker.registry/test-image",
        ),
    ],
)
def test_resolve_image_dest(image_target, registry, default_repository, expected_dest):
    docker_registry_secret = "default-docker-registry-secret"
    config.httpdb.builder.docker_registry = default_repository
    config.httpdb.builder.docker_registry_secret = docker_registry_secret

    image_target = services.api.utils.builder.resolve_image_target(
        image_target, registry
    )
    assert image_target == expected_dest


def test_kaniko_pod_spec_default_service_account_enrichment(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    docker_registry = "default.docker.registry/default-repository"
    config.httpdb.builder.docker_registry = docker_registry

    service_account = "my-service-account"
    _mock_default_service_account(monkeypatch, service_account)

    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
    )
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
        force_build=True,
    )
    pod_spec = _create_pod_mock_pod_spec()
    assert pod_spec.service_account == service_account


def test_kaniko_pod_spec_user_service_account_enrichment(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    docker_registry = "default.docker.registry/default-repository"
    config.httpdb.builder.docker_registry = docker_registry

    _mock_default_service_account(monkeypatch, "my-default-service-account")

    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
    )
    service_account = "my-actual-sa"
    function.spec.service_account = service_account
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
        force_build=True,
    )
    pod_spec = _create_pod_mock_pod_spec()
    assert pod_spec.service_account == service_account


@pytest.mark.parametrize(
    "source_code_target_dir,expected_source_dir",
    [
        (None, "ADD /path/some-source.tgz /home/mlrun_code/"),
        ("", "ADD /path/some-source.tgz /home/mlrun_code/"),
        ("./path/to/code", "ADD /path/some-source.tgz /home/mlrun_code/path/to/code"),
        ("rel_path", "ADD /path/some-source.tgz /home/mlrun_code/rel_path"),
        ("/some/workdir", "ADD /path/some-source.tgz /some/workdir"),
    ],
)
def test_builder_workdir(monkeypatch, source_code_target_dir, expected_source_dir):
    _patch_k8s_helper(monkeypatch)
    with unittest.mock.patch(
        "services.api.utils.builder.kaniko.make_kaniko_pod",
        new=unittest.mock.MagicMock(),
    ):
        docker_registry = "default.docker.registry/default-repository"
        config.httpdb.builder.docker_registry = docker_registry

        function = mlrun.new_function(
            "some-function",
            "some-project",
            "some-tag",
            image="mlrun/mlrun",
            kind=RuntimeKinds.job,
        )
        if source_code_target_dir is not None:
            function.spec.build.source_code_target_dir = source_code_target_dir
        function.spec.build.source = "/path/some-source.tgz"
        services.api.utils.builder.build_runtime(
            mlrun.common.schemas.AuthInfo(),
            function,
        )
        dockerfile = services.api.utils.builder.kaniko.make_kaniko_pod.call_args[1][
            "dockertext"
        ]
        dockerfile_lines = dockerfile.splitlines()
        dockerfile_lines = [
            line
            for line in list(dockerfile_lines)
            if not line.startswith(("ARG", "ENV"))
        ]
        expected_source_dir_re = re.compile(expected_source_dir)
        assert expected_source_dir_re.match(dockerfile_lines[1])


@pytest.mark.parametrize(
    "source, expectation, expected_v3io_remote",
    [
        ("v3io:///path/some-source.tar.gz", does_not_raise(), "/path"),
        ("v3io:///path//./some-source.tar.gz", does_not_raise(), "/path"),
        (
            "v3io:///path/to//blank/.././some-source.tar.gz",
            does_not_raise(),
            "/path/to",
        ),
        ("/path/some-source.tar.gz", does_not_raise(), None),
        ("/path/some-source.zip", does_not_raise(), None),
        (
            "./relative/some-source",
            pytest.raises(mlrun.errors.MLRunInvalidArgumentError),
            None,
        ),
        ("./", pytest.raises(mlrun.errors.MLRunInvalidArgumentError), None),
    ],
)
def test_builder_source(monkeypatch, source, expectation, expected_v3io_remote):
    _patch_k8s_helper(monkeypatch)
    with unittest.mock.patch(
        "services.api.utils.builder.kaniko.make_kaniko_pod",
        new=unittest.mock.MagicMock(),
    ):
        docker_registry = "default.docker.registry/default-repository"
        config.httpdb.builder.docker_registry = docker_registry

        function = mlrun.new_function(
            "some-function",
            "some-project",
            "some-tag",
            image="mlrun/mlrun",
            kind=RuntimeKinds.job,
        )

        with expectation:
            function.spec.build.source = source
            services.api.utils.builder.build_runtime(
                mlrun.common.schemas.AuthInfo(),
                function,
            )

            dockerfile = services.api.utils.builder.kaniko.make_kaniko_pod.call_args[1][
                "dockertext"
            ]
            dockerfile_lines = dockerfile.splitlines()
            dockerfile_lines = [
                line
                for line in list(dockerfile_lines)
                if not line.startswith(("ARG", "ENV"))
            ]

            expected_source = source
            if "://" in source:
                _, expected_source = os.path.split(source)

            if source.endswith(".zip"):
                expected_output_re = re.compile(
                    rf"ADD {expected_source} /home/mlrun_code/source"
                )
                expected_line_index = 2

            else:
                expected_output_re = re.compile(
                    rf"ADD {expected_source} /home/mlrun_code"
                )
                expected_line_index = 1

            assert expected_output_re.match(
                dockerfile_lines[expected_line_index].strip()
            )

        # assert v3io remote is normalized
        if expected_v3io_remote:
            k8s_helper_mock = framework.utils.singletons.k8s.get_k8s_helper()
            mount_v3io_args = k8s_helper_mock.create_pod.call_args[0][
                0
            ].mount_v3io.call_args
            assert mount_v3io_args[-1]["remote"] == expected_v3io_remote


@pytest.mark.parametrize(
    "requirements, commands, with_mlrun, mlrun_version_specifier, client_version, expected_commands, "
    "expected_requirements_list, expected_requirements_path",
    [
        ([], [], False, None, None, [], [], ""),
        (
            [],
            [],
            True,
            None,
            None,
            [
                f"python -m pip install --upgrade pip{mlrun.mlconf.httpdb.builder.pip_version}"
            ],
            ["mlrun[complete] @ git+https://github.com/mlrun/mlrun@development"],
            "/empty/requirements.txt",
        ),
        (
            [],
            ["some command"],
            True,
            "mlrun~=1.4",
            None,
            [
                "some command",
                f"python -m pip install --upgrade pip{mlrun.mlconf.httpdb.builder.pip_version}",
            ],
            ["mlrun~=1.4"],
            "/empty/requirements.txt",
        ),
        (
            [],
            [],
            True,
            "",
            "1.4.0",
            [
                f"python -m pip install --upgrade pip{mlrun.mlconf.httpdb.builder.pip_version}"
            ],
            ["mlrun[complete]==1.4.0"],
            "/empty/requirements.txt",
        ),
        (
            ["pandas"],
            [],
            True,
            "",
            "1.4.0",
            [
                f"python -m pip install --upgrade pip{mlrun.mlconf.httpdb.builder.pip_version}"
            ],
            ["mlrun[complete]==1.4.0", "pandas"],
            "/empty/requirements.txt",
        ),
        (["pandas"], [], False, "", "1.4.0", [], ["pandas"], "/empty/requirements.txt"),
    ],
)
def test_resolve_build_requirements(
    requirements,
    commands,
    with_mlrun,
    mlrun_version_specifier,
    client_version,
    expected_commands,
    expected_requirements_list,
    expected_requirements_path,
):
    (
        commands,
        requirements_list,
        requirements_path,
    ) = services.api.utils.builder._resolve_build_requirements(
        requirements, commands, with_mlrun, mlrun_version_specifier, client_version
    )
    assert commands == expected_commands
    assert requirements_list == expected_requirements_list
    assert requirements_path == expected_requirements_path


@pytest.mark.parametrize(
    "mlrun_version_specifier, base_image, client_version, expected_mlrun_version",
    [
        (
            None,
            "mlrun/mlrun",
            "1.4.0",
            "==1.4.0",
        ),
        (
            None,
            "registry:80/quay.io/mlrun/mlrun:1.6.0-rc7",
            "1.6.0-rc7",
            "==1.6.0-rc7",
        ),
        (
            None,
            "",
            "1.6.0-rc7",
            "==1.6.0-rc7",
        ),
        (
            None,
            "mlrun/mlrun:1.5.2",
            "1.4.0",
            "==1.5.2",
        ),
        (
            None,
            "mlrun/mlrun:1.5.2-rc10",
            None,
            "==1.5.2-rc10",
        ),
        (
            None,
            "not-an-mlrun/image:1.5.1",
            "1.4.0",
            "==1.4.0",
        ),
        (
            "mlrun[complete]==1.6.0",
            "not-an-mlrun/image:1.5.1",
            "1.4.0",
            "",
        ),
        (
            None,
            "mlrun/mlrun:unstable",
            "1.4.0",
            None,
        ),
        (
            None,
            "mlrun/mlrun",
            "0.0.0+unstable",
            None,
        ),
        (
            None,
            "mlrun/mlrun:1.4.0-rc5-feature",
            "1.4.0",
            None,
        ),
        (
            "mlrun~=1.5.0",
            "mlrun/mlrun:1.6.0",
            "1.4.0",
            "",
        ),
        (
            "mlrun==1.5.0",
            "mlrun/mlrun:not-semver",
            "1.4.0",
            "",
        ),
        (
            "mlrun==1.5.0",
            "mlrun/mlrun",
            "1.4.0",
            "",
        ),
        (
            "mlrun==1.5.0",
            "mlrun/mlrun",
            None,
            "",
        ),
        (
            "mlrun==1.5.0",
            "",
            "1.4.0",
            "",
        ),
        (
            "mlrun==1.5.0",
            "mlrun/mlrun",
            "unstable",
            "",
        ),
        (
            "mlrun==1.5.0",
            "mlrun/mlrun:unstable",
            "unstable",
            "",
        ),
    ],
)
def test_mlrun_base_image_with_requirements(
    monkeypatch,
    mlrun_version_specifier,
    base_image,
    client_version,
    expected_mlrun_version,
):
    docker_registry = "default.docker.registry/default-repository"
    config.httpdb.builder.docker_registry = docker_registry
    _patch_k8s_helper(monkeypatch)

    with unittest.mock.patch(
        "services.api.utils.builder.kaniko.make_kaniko_pod",
        new=unittest.mock.MagicMock(),
    ):
        function = mlrun.new_function(
            "some-function",
            "some-project",
            "some-tag",
            kind=RuntimeKinds.job,
            requirements=["some-package"],
        )
        function.spec.build.base_image = base_image

        services.api.utils.builder.build_runtime(
            mlrun.common.schemas.AuthInfo(),
            function,
            client_version=client_version,
            mlrun_version_specifier=mlrun_version_specifier,
        )

        requirements = services.api.utils.builder.kaniko.make_kaniko_pod.call_args[1][
            "requirements"
        ]
        if expected_mlrun_version is None:
            assert requirements == [
                "some-package",
            ]
        elif mlrun_version_specifier:
            assert requirements == [
                mlrun_version_specifier,
                "some-package",
            ]
        else:
            assert requirements == [
                f"mlrun[complete]{expected_mlrun_version}",
                "some-package",
            ]


def test_mlrun_base_image_no_requirements():
    with unittest.mock.patch(
        "services.api.utils.builder.build_image", new=unittest.mock.MagicMock()
    ):
        function = mlrun.new_function(
            "some-function",
            "some-project",
            "some-tag",
            kind=RuntimeKinds.job,
            source="some-source.zip",
        )
        function.spec.build.base_image = "mlrun/mlrun:1.6.0"

        services.api.utils.builder.build_runtime(
            mlrun.common.schemas.AuthInfo(),
            function,
        )

        requirements = services.api.utils.builder.build_image.call_args[1][
            "requirements"
        ]
        with_mlrun = services.api.utils.builder.build_image.call_args[1]["with_mlrun"]
        assert requirements == []
        assert with_mlrun is False


@pytest.mark.parametrize(
    "builder_env,source,commands,extra_args,expected_in_stage",
    [
        (
            [client.V1EnvVar(name="GIT_TOKEN", value="blakjhuy")],
            None,
            ["git+https://${GIT_TOKEN}@github.com/GiladShapira94/new-mlrun.git}"],
            "--build-arg A=b C=d --test",
            [
                "ARG GIT_TOKEN",
                "ARG A",
                "ARG C",
            ],
        ),
        (
            [client.V1EnvVar(name="GIT_TOKEN", value="blakjhuy")],
            "source.zip",
            ["echo bla"],
            [],
            [
                "ARG GIT_TOKEN",
            ],
        ),
        (
            [
                client.V1EnvVar(name="GIT_TOKEN", value="jfksjnflsfnhg"),
                client.V1EnvVar(name="Test", value="test"),
            ],
            "source.zip",
            [],
            [],
            [
                "ARG GIT_TOKEN",
                "ARG Test",
            ],
        ),
        (None, "source.zip", [], "", []),
    ],
)
def test_make_dockerfile_with_build_and_extra_args(
    builder_env,
    source,
    commands,
    extra_args,
    expected_in_stage,
):
    dock = services.api.utils.builder.base.make_dockerfile(
        base_image="mlrun/mlrun",
        builder_env=builder_env,
        source=source,
        commands=commands,
        extra_args=extra_args,
    )

    # Check that the ARGS and ENV vars are declared in each stage of the Dockerfile
    pattern = r"^FROM.*$"
    lines = dock.strip().split("\n")
    lines = [line.strip() for line in lines]

    for i, line in enumerate(lines):
        if re.match(pattern, line):
            assert lines[i + 1 : i + 1 + len(expected_in_stage)] == expected_in_stage


def test_make_dockerfile_zip_source_chowns_via_copy_from_extractor():
    # a .zip source is staged through the extractor stage's COPY --from=, not a plain ADD - the
    # chown must land on that COPY as --chown too, same as the non-zip case in make_dockerfile.
    dock = services.api.utils.builder.base.make_dockerfile(
        base_image="mlrun/mlrun",
        source="source.zip",
        target_dir="/home/mlrun_code",
        user_unix_id=1000,
        enriched_group_id=1000,
    )
    assert (
        "COPY --chown=1000:1000 --from=extractor /home/mlrun_code/source/ /home/mlrun_code"
        in dock
    )
    assert "RUN chown" not in dock


@pytest.mark.parametrize(
    "builder_env,extra_args,parsed_extra_args",
    [
        ([client.V1EnvVar(name="GIT_TOKEN", value="f1a2b3c4d5e6f7g8h9i")], "", []),
        (
            [
                client.V1EnvVar(name="GIT_TOKEN", value="f1a2b3c4d5e6f7g8h9i"),
                client.V1EnvVar(name="TEST", value="test"),
            ],
            "",
            [],
        ),
        (
            [client.V1EnvVar(name="GIT_TOKEN", value="f1a2b3c4d5e6f7g8h9i")],
            "--build-arg test1=val1",
            ["test1=val1"],
        ),
        ([], "", []),
        (
            [
                client.V1EnvVar(name="GIT_TOKEN", value="f1a2b3c4d5e6f7g8h9i"),
                client.V1EnvVar(name="TEST", value="test"),
            ],
            "--build-arg a=b c=d",
            ["a=b", "c=d"],
        ),
    ],
)
def test_make_kaniko_pod_command_using_build_args(
    builder_env, extra_args, parsed_extra_args
):
    with unittest.mock.patch(
        "framework.api.utils.resolve_project_service_account_details",
        return_value=(None, None, None),
    ):
        function = mlrun.new_function("test", kind="job")
        function.with_preemption_mode("prevent")
        function.spec.node_selector = {"some": "selector"}
        function.spec.tolerations = []
        function.spec.affinity = None

        # now call make_kaniko_pod with this function
        kpod = services.api.utils.builder.kaniko.make_kaniko_pod(
            project="test",
            context="/context",
            dest="docker-hub/",
            dockerfile="./Dockerfile",
            builder_env=builder_env,
            extra_args=extra_args,
            runtime_spec=function.spec,
        )

    expected_env_vars = [f"{env_var.name}={env_var.value}" for env_var in builder_env]
    if extra_args:
        expected_env_vars.extend(parsed_extra_args)

    args = kpod.args
    actual_env_vars = [
        args[i + 1] for i in range(len(args)) if args[i] == "--build-arg"
    ]
    assert expected_env_vars == actual_env_vars


@pytest.mark.parametrize(
    "builder_pod_labels,expected_present,not_expected",
    [
        # no configured labels - pod carries only the internal mlrun/* labels
        ({}, {}, ["azure.workload.identity/use"]),
        # workload-identity label is plumbed onto the builder pod
        (
            {"azure.workload.identity/use": "true"},
            {"azure.workload.identity/use": "true"},
            [],
        ),
        # multiple labels are all applied
        (
            {"azure.workload.identity/use": "true", "team": "platform"},
            {"azure.workload.identity/use": "true", "team": "platform"},
            [],
        ),
    ],
)
def test_make_kaniko_pod_labels(builder_pod_labels, expected_present, not_expected):
    mlrun.mlconf.httpdb.builder.pod_labels = base64.b64encode(
        json.dumps(builder_pod_labels).encode("utf-8")
    )
    with unittest.mock.patch(
        "framework.api.utils.resolve_project_service_account_details",
        return_value=(None, None, None),
    ):
        function = mlrun.new_function("test", kind="job")
        kpod = services.api.utils.builder.kaniko.make_kaniko_pod(
            project="test",
            context="/context",
            dest="docker-hub/",
            dockerfile="./Dockerfile",
            runtime_spec=function.spec,
        )

    pod_labels = kpod.pod.metadata.labels
    for key, value in expected_present.items():
        assert pod_labels[key] == value
    for key in not_expected:
        assert key not in pod_labels
    # system-assigned mlrun/* labels are always present
    assert pod_labels[mlrun.common.constants.MLRunInternalLabels.mlrun_class] == "build"
    assert pod_labels[mlrun.common.constants.MLRunInternalLabels.project] == "test"


def test_make_kaniko_pod_labels_internal_labels_take_precedence():
    # a configured label that collides with a system-assigned mlrun/* label must not override it
    mlrun.mlconf.httpdb.builder.pod_labels = base64.b64encode(
        json.dumps(
            {
                mlrun.common.constants.MLRunInternalLabels.mlrun_class: "should-be-ignored",
                "azure.workload.identity/use": "true",
            }
        ).encode("utf-8")
    )
    with unittest.mock.patch(
        "framework.api.utils.resolve_project_service_account_details",
        return_value=(None, None, None),
    ):
        function = mlrun.new_function("test", kind="job")
        kpod = services.api.utils.builder.kaniko.make_kaniko_pod(
            project="test",
            context="/context",
            dest="docker-hub/",
            dockerfile="./Dockerfile",
            runtime_spec=function.spec,
        )

    pod_labels = kpod.pod.metadata.labels
    assert pod_labels[mlrun.common.constants.MLRunInternalLabels.mlrun_class] == "build"
    assert pod_labels["azure.workload.identity/use"] == "true"


@pytest.mark.parametrize(
    "extra_args,expected_result",
    [
        ("--arg1 value1", {"--arg1": ["value1"]}),
        ("--arg1 value1 --arg2 value2", {"--arg1": ["value1"], "--arg2": ["value2"]}),
        (
            "--arg1 value1 value2 value3 --arg2 value4 value5",
            {"--arg1": ["value1", "value2", "value3"], "--arg2": ["value4", "value5"]},
        ),
        ("--arg1 --arg2", {"--arg1": [], "--arg2": []}),
        ("--arg1 value1 --arg1 value2", {"--arg1": ["value1", "value2"]}),
        (
            "--arg1 value1 --arg2 value2 --arg1 value3",
            {"--arg1": ["value1", "value3"], "--arg2": ["value2"]},
        ),
        ("", {}),
    ],
)
def test_parse_extra_args(extra_args, expected_result):
    assert (
        services.api.utils.builder.base._parse_extra_args(extra_args) == expected_result
    )


@pytest.mark.parametrize(
    "extra_args,expected",
    [
        ("--build-arg KEY1=VALUE1 --build-arg KEY2=VALUE2", does_not_raise()),
        ("--build-arg KEY=VALUE", does_not_raise()),
        ("--build-arg KEY=VALUE key2=value2", does_not_raise()),
        ("--build-arg KEY=abc_ABC", does_not_raise()),
        (
            "--build-arg",
            pytest.raises(
                ValueError,
                match="Invalid '--build-arg' usage. It must be followed by a non-flag argument.",
            ),
        ),
        (
            "--build-arg KEY=VALUE invalid_argument",
            pytest.raises(
                ValueError,
                match="Invalid arguments format: 'invalid_argument'."
                " Please make sure all arguments are in a valid format",
            ),
        ),
        (
            "a5 --build-arg --tls --build-arg a=7 c",
            pytest.raises(
                ValueError,
                match="Invalid argument sequence. Value must be followed by a flag preceding it.",
            ),
        ),
        (
            "--build-arg a=3 b=4 --tls --build-arg a=7 c d",
            pytest.raises(
                ValueError,
                match="Invalid arguments format: 'c,d'. Please make sure all arguments are in a valid format",
            ),
        ),
    ],
)
def test_validate_extra_args(extra_args, expected):
    with expected:
        services.api.utils.builder._validate_extra_args(extra_args)


@pytest.mark.parametrize(
    "args, extra_args, expected_result",
    [
        # Test cases with different input arguments and expected results
        (
            ["--arg1", "--arg2", "value2"],
            "--build-arg KEY1=VALUE1 --build-arg KEY2=VALUE2",
            [
                "--arg1",
                "--arg2",
                "value2",
                "--build-arg",
                "KEY1=VALUE1",
                "--build-arg",
                "KEY2=VALUE2",
            ],
        ),
        (
            ["--arg1", "--arg2", "value2"],
            "--build-arg KEY1=VALUE1 --arg1 new_value1 --build-arg KEY2=new_value2",
            [
                "--arg1",
                "--arg2",
                "value2",
                "--build-arg",
                "KEY1=VALUE1",
                "--build-arg",
                "KEY2=new_value2",
            ],
        ),
        (
            ["--arg1", "value1"],
            "--build-arg KEY1=VALUE1 --build-arg KEY2=VALUE2",
            [
                "--arg1",
                "value1",
                "--build-arg",
                "KEY1=VALUE1",
                "--build-arg",
                "KEY2=VALUE2",
            ],
        ),
        (
            ["--arg1", "--build-arg", "KEY1=VALUE1"],
            "--build-arg KEY2=VALUE2",
            [
                "--arg1",
                "--build-arg",
                "KEY1=VALUE1",
                "--build-arg",
                "KEY2=VALUE2",
            ],
        ),
        (
            [],
            "--build-arg KEY1=VALUE1",
            ["--build-arg", "KEY1=VALUE1"],
        ),
        (
            ["--arg1"],
            "--build-arg KEY1=VALUE1",
            ["--arg1", "--build-arg", "KEY1=VALUE1"],
        ),
        (
            [],
            "",
            [],
        ),
    ],
)
def test_validate_and_merge_args_with_extra_args(args, extra_args, expected_result):
    assert (
        services.api.utils.builder.kaniko._validate_and_merge_args_with_extra_args(
            args, extra_args
        )
        == expected_result
    )


@pytest.mark.parametrize(
    "extra_args, expected_result",
    [
        # Test cases with valid --build-arg values
        ("--build-arg KEY=VALUE --skip-tls-verify", {"KEY": "VALUE"}),
        (
            "--build-arg KEY=VALUE --build-arg ANOTHER=123 --context context",
            {"KEY": "VALUE", "ANOTHER": "123"},
        ),
        ("--build-arg name=Name30", {"name": "Name30"}),
        (
            "--build-arg _var=value1 --build-arg var2=val2",
            {"_var": "value1", "var2": "val2"},
        ),
        # Test cases with invalid --build-arg values
        (
            "--build-arg KEY",
            pytest.raises(ValueError, match=r"Invalid --build-arg value: KEY"),
        ),
        (
            "--build-arg =VALUE",
            pytest.raises(ValueError, match=r"Invalid --build-arg value: =VALUE"),
        ),
        (
            "--build-arg 123=456",
            pytest.raises(ValueError, match=r"Invalid --build-arg value: 123=456"),
        ),
        (
            "--build-arg KEY==VALUE",
            pytest.raises(ValueError, match=r"Invalid --build-arg value: KEY==VALUE"),
        ),
        (
            "--build-arg KEY=name=Name",
            pytest.raises(
                ValueError, match=r"Invalid --build-arg value: KEY=name=Name"
            ),
        ),
        (
            "--build-arg VALID=valid --build-arg invalid=inv=alid",
            pytest.raises(
                ValueError, match=r"Invalid --build-arg value: invalid=inv=alid"
            ),
        ),
    ],
)
def test_parse_extra_args_for_dockerfile(extra_args, expected_result):
    if isinstance(expected_result, dict):
        assert (
            services.api.utils.builder.base._parse_extra_args_for_dockerfile(extra_args)
            == expected_result
        )
    else:
        with expected_result:
            services.api.utils.builder.base._parse_extra_args_for_dockerfile(extra_args)


@pytest.mark.parametrize(
    "builder_env,source,extra_args",
    [
        (
            [client.V1EnvVar(name="GIT_TOKEN", value="blakjhuy")],
            None,
            "--build-arg A=b C=d --test",
        ),
        (
            [
                client.V1EnvVar(name="GIT_TOKEN", value="blakjhuy"),
                client.V1EnvVar(name="TETS", value="test"),
            ],
            None,
            "--build-arg A=b C=d --test --build-arg X=y",
        ),
    ],
)
def test_matching_args_dockerfile_and_kpod(builder_env, source, extra_args):
    dock = services.api.utils.builder.base.make_dockerfile(
        base_image="mlrun/mlrun",
        builder_env=builder_env,
        source=source,
        commands=None,
        extra_args=extra_args,
    )
    with unittest.mock.patch(
        "services.api.utils.builder.base.resolve_build_pod_spec_attributes",
        return_value={},
    ):
        kpod = services.api.utils.builder.kaniko.make_kaniko_pod(
            project="test",
            context="/context",
            dest="docker-hub/",
            dockerfile="./Dockerfile",
            builder_env=builder_env,
            extra_args=extra_args,
        )

    kpod_args = kpod.args
    kpod_build_args = [
        kpod_args[i + 1]
        for i in range(len(kpod.args) - 1)
        if kpod_args[i] == "--build-arg"
    ]

    dock_arg_lines = [line for line in dock.splitlines() if line.startswith("ARG")]
    for arg in kpod_build_args:
        arg_key, arg_val = arg.split("=")
        assert f"ARG {arg_key}" in dock_arg_lines


@pytest.mark.parametrize(
    "default_registry,resolved_image_target,secret_name,default_secret_name,expected_secret_name",
    [
        # no secret name is given and image is not auto-enrich-able or known as default registry
        # do not enrich secret
        (
            None,
            "test-image",
            None,
            "default-secret-name",
            None,
        ),
        # secret name is given, so it should be used
        (
            None,
            "test-image",
            "test-secret-name",
            "default-secret-name",
            "test-secret-name",
        ),
        # auto-enrich registry name is given without secret name, use default secret name
        (
            None,
            ".test-image",
            None,
            "default-secret-name",
            "default-secret-name",
        ),
        # auto-enrich registry name is given without secret name, use default secret name
        (
            "test-registry",
            "test-registry/test-image",
            None,
            "default-secret-name",
            "default-secret-name",
        ),
        # auto enrich registry name is given with secret name, use given secret name
        (
            None,
            ".test-image",
            "test-secret-name",
            "default-secret-name",
            "test-secret-name",
        ),
        # auto enrich registry is given but not secret name and no default secret name, leave as default
        (
            None,
            ".test-image",
            None,
            None,
            None,
        ),
    ],
)
def test_resolve_function_image_secret(
    default_registry,
    resolved_image_target,
    secret_name,
    default_secret_name,
    expected_secret_name,
):
    config.httpdb.builder.docker_registry = default_registry
    config.httpdb.builder.docker_registry_secret = default_secret_name
    assert (
        expected_secret_name
        == services.api.utils.builder._resolve_function_image_secret(
            resolved_image_target, secret_name
        )
    )


@pytest.mark.parametrize(
    "default_secret_name,secret_name,expected_secret_name",
    [
        # the default applies even when the target image is outside the default registry
        ("a", None, "a"),
        ("a,b", "c", "a,b,c"),
        # a user secret is added to the default rather than replacing it
        ("a", "b", "a,b"),
        ("a", "a", "a"),
        # on overlap the user secret ends up last, so it wins per registry host
        ("a,b", "a", "b,a"),
        (" a , ,b,", None, "a,b"),
        # resolving an already resolved value changes nothing
        ("a,b", "a,b,c", "a,b,c"),
        (None, "c", "c"),
        (None, None, None),
        # values without any secret name resolve to no secret
        ("", "", None),
        (" , ", ",", None),
    ],
)
def test_resolve_function_image_secret_buildah(
    monkeypatch, default_secret_name, secret_name, expected_secret_name
):
    monkeypatch.setattr(config.httpdb.builder, "builder_backend", "buildah")
    monkeypatch.setattr(config.httpdb.builder, "docker_registry", "default-registry.io")
    monkeypatch.setattr(
        config.httpdb.builder, "docker_registry_secret", default_secret_name
    )
    assert (
        services.api.utils.builder._resolve_function_image_secret(
            "other-registry.io/test-image", secret_name
        )
        == expected_secret_name
    )


@pytest.mark.parametrize(
    "default_secret_name,secret_name",
    [("a,b", None), (None, "a,b"), ("a", "b,c")],
)
def test_resolve_function_image_secret_kaniko_rejects_multiple_secrets(
    monkeypatch, default_secret_name, secret_name
):
    monkeypatch.setattr(config.httpdb.builder, "builder_backend", "kaniko")
    monkeypatch.setattr(config.httpdb.builder, "docker_registry", "default-registry.io")
    monkeypatch.setattr(
        config.httpdb.builder, "docker_registry_secret", default_secret_name
    )
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        services.api.utils.builder._resolve_function_image_secret(
            "default-registry.io/test-image", secret_name
        )


@pytest.mark.parametrize(
    "secret_name,expected_secret_name",
    [
        ("a,", "a"),
        (" a", "a"),
        ("a,a", "a"),
        (",a", "a"),
        # no secret name at all
        ("", None),
        (",", None),
        (" , ", None),
    ],
)
def test_resolve_function_image_secret_kaniko_normalizes_single_secret(
    monkeypatch, secret_name, expected_secret_name
):
    monkeypatch.setattr(config.httpdb.builder, "builder_backend", "kaniko")
    monkeypatch.setattr(config.httpdb.builder, "docker_registry_secret", None)
    assert (
        services.api.utils.builder._resolve_function_image_secret(
            "test-image", secret_name
        )
        == expected_secret_name
    )


@pytest.mark.parametrize(
    "secret,expected",
    [
        (None, []),
        ("", []),
        ("a", ["a"]),
        (" a , b ,, c,", ["a", "b", "c"]),
        # a repeated name keeps its last position
        ("a,b,a", ["b", "a"]),
    ],
)
def test_parse_secret_names(secret, expected):
    assert services.api.utils.builder.base.parse_secret_names(secret) == expected


def _get_target_image_from_create_pod_mock():
    return _create_pod_mock_pod_spec().containers[0].args[5]


def _create_pod_mock_pod_spec():
    return (
        framework.utils.singletons.k8s.get_k8s_helper()
        .create_pod.call_args[0][0]
        .pod.spec
    )


def _patch_k8s_helper(monkeypatch):
    get_k8s_helper_mock = unittest.mock.Mock()
    get_k8s_helper_mock.resolve_namespace.return_value = "some-namespace"
    get_k8s_helper_mock.create_pod = unittest.mock.Mock(
        side_effect=lambda pod: (pod, "some-namespace")
    )
    get_k8s_helper_mock.get_project_secret_name = unittest.mock.Mock(
        side_effect=lambda name: "name"
    )
    get_k8s_helper_mock.get_project_secret_keys = unittest.mock.Mock(
        side_effect=lambda project, filter_internal: ["KEY"]
    )
    get_k8s_helper_mock.get_project_secret_data = unittest.mock.Mock(
        side_effect=lambda project, keys: {"KEY": "val"}
    )
    monkeypatch.setattr(
        framework.utils.singletons.k8s,
        "get_k8s_helper",
        lambda *args, **kwargs: get_k8s_helper_mock,
    )


def _mock_default_service_account(monkeypatch, service_account):
    resolve_project_service_account_details_mock = unittest.mock.MagicMock()
    resolve_project_service_account_details_mock.return_value = (
        [],
        [],
        service_account,
    )
    monkeypatch.setattr(
        framework.api.utils,
        "resolve_project_service_account_details",
        resolve_project_service_account_details_mock,
    )


# --- ML-12710: kaniko-incompatible archive sources via fetch-source init container ----------------


def _build_with_source(source: str) -> None:
    function = mlrun.new_function(
        "some-function",
        "some-project",
        "some-tag",
        image="mlrun/mlrun",
        kind=RuntimeKinds.job,
    )
    function.spec.build.source = source
    services.api.utils.builder.build_runtime(
        mlrun.common.schemas.AuthInfo(),
        function,
    )


def _kaniko_context_arg() -> str:
    args = _create_pod_mock_pod_spec().containers[0].args
    return args[args.index("--context") + 1]


def _init_container_by_name(name: str):
    for container in _create_pod_mock_pod_spec().init_containers or []:
        if container.name == name:
            return container
    return None


@pytest.mark.parametrize(
    "source",
    [
        "az://data/iguazio/naipi-artifacts/project.tar.gz",
        "wasb://container@account.blob.core.windows.net/path/project.tar.gz",
        "wasbs://container@account.blob.core.windows.net/path/project.tar.gz",
        "ds://my-profile/path/project.tar.gz",
        "oss://bucket/path/project.tar.gz",
        # gs/gcs are kaniko-native but routed through fetch for GCP's file-based creds
        "gs://bucket/path/project.tar.gz",
        "gcs://bucket/path/project.tar.gz",
    ],
)
def test_build_runtime_kaniko_incompatible_source_uses_fetch_init_container(
    monkeypatch, source
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    _build_with_source(source)

    assert _kaniko_context_arg() == "/empty"

    fetch_container = _init_container_by_name("fetch-source")
    assert fetch_container is not None
    assert fetch_container.args == [
        "-m",
        "mlrun",
        "load-source",
        source,
        "--target",
        "/empty/source",
    ]
    assert fetch_container.command == ["python"]

    # fetch-source writes to /empty/source; without the shared mount kaniko cannot
    # see those writes as part of its build context.
    fetch_mounts = {
        (vm.name, vm.mount_path) for vm in fetch_container.volume_mounts or []
    }
    assert ("empty", "/empty") in fetch_mounts


def test_build_runtime_kaniko_incompatible_source_dockerfile_adds_extracted_dir(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    with unittest.mock.patch(
        "services.api.utils.builder.kaniko.make_kaniko_pod",
        new=unittest.mock.MagicMock(),
    ):
        _build_with_source("az://container/path/project.tar.gz")
        dockerfile = services.api.utils.builder.kaniko.make_kaniko_pod.call_args[1][
            "dockertext"
        ]
    assert "ADD ./source /home/mlrun_code" in dockerfile


def test_build_runtime_kaniko_incompatible_source_applies_storage_auto_mount_env(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(config.storage, "auto_mount_type", "secret_env")
    monkeypatch.setattr(
        config.storage,
        "auto_mount_params",
        "cleartext_env=STORAGE_ACCOUNT:smoke-account",
    )

    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    env_by_name = {env_var.name: env_var.value for env_var in fetch_container.env or []}
    assert env_by_name.get("STORAGE_ACCOUNT") == "smoke-account"


def test_build_runtime_kaniko_incompatible_source_applies_storage_auto_mount_env_from(
    monkeypatch,
):
    """secret_env without keys (the CE chart default) mounts the auto-mount secret via
    envFrom; the fetch-source init container must reference it so k8s resolves it."""
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(config.storage, "auto_mount_type", "secret_env")
    monkeypatch.setattr(
        config.storage, "auto_mount_params", "secret_name=storage-credentials"
    )

    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    assert [
        env_from.secret_ref.name for env_from in fetch_container.env_from or []
    ] == ["storage-credentials"]
    # project secrets stay in env, which k8s ranks above envFrom
    assert [env_var.name for env_var in fetch_container.env or []] == ["KEY"]


def test_build_runtime_kaniko_incompatible_source_auto_mount_none_adds_no_env(
    monkeypatch,
):
    """auto_mount_type=none must not push any extra env onto the fetch-source
    init container — operators that opt out of auto-mount opt out everywhere."""
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(config.storage, "auto_mount_type", "none")
    monkeypatch.setattr(config.storage, "auto_mount_params", "")

    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    env_names = [env_var.name for env_var in fetch_container.env or []]
    assert env_names == ["KEY"]


def test_build_runtime_kaniko_incompatible_source_project_secret_wins_over_auto_mount(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    helper = framework.utils.singletons.k8s.get_k8s_helper()
    helper.get_project_secret_keys = unittest.mock.Mock(
        side_effect=lambda project, filter_internal: ["STORAGE_ACCOUNT"]
    )
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(config.storage, "auto_mount_type", "secret_env")
    monkeypatch.setattr(
        config.storage,
        "auto_mount_params",
        "cleartext_env=STORAGE_ACCOUNT:from-auto-mount-should-not-win",
    )

    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    storage_entries = [
        env_var
        for env_var in fetch_container.env or []
        if env_var.name == "STORAGE_ACCOUNT"
    ]
    assert len(storage_entries) == 1
    # surviving entry must be the project-secret-backed one (value_from),
    # not the plain-value copy from auto_mount_params
    assert storage_entries[0].value is None
    assert storage_entries[0].value_from is not None


def test_build_runtime_kaniko_incompatible_source_skips_mount_style_auto_mount(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(config.storage, "auto_mount_type", "pvc")
    monkeypatch.setattr(
        config.storage, "auto_mount_params", "pvc_name=my-pvc,volume_mount_path=/data"
    )

    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    env_names = [env_var.name for env_var in fetch_container.env or []]
    assert env_names == ["KEY"]


def test_build_runtime_kaniko_incompatible_source_applies_s3_auto_mount_env(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(config.storage, "auto_mount_type", "s3")
    monkeypatch.setattr(config.storage, "auto_mount_params", "aws_region=us-east-1")

    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    env_by_name = {env_var.name: env_var.value for env_var in fetch_container.env or []}
    assert env_by_name.get("AWS_REGION") == "us-east-1"
    assert not fetch_container.env_from


def test_build_runtime_kaniko_incompatible_source_passes_secrets_to_fetcher(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    _build_with_source("az://container/path/project.tar.gz")

    fetch_container = _init_container_by_name("fetch-source")
    env_names = [env.name for env in fetch_container.env or []]
    assert "KEY" in env_names


def test_build_runtime_kaniko_incompatible_source_honours_image_override(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    custom_image = "my-registry.example.com/custom-fetcher:1.0"
    monkeypatch.setattr(
        config.httpdb.builder,
        "kaniko_source_fetch_init_container_image",
        custom_image,
    )
    _build_with_source("az://container/path/project.tar.gz")

    assert _init_container_by_name("fetch-source").image == custom_image


def test_build_runtime_kaniko_incompatible_source_combines_init_containers(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    _build_with_source("az://container/path/project.tar.gz")

    pod_spec = _create_pod_mock_pod_spec()
    init_names = {ic.name for ic in pod_spec.init_containers or []}
    assert {"create-dockerfile", "fetch-source"}.issubset(init_names)

    # both write into /empty (Dockerfile and source/), so both must mount the shared
    # `empty` volume - otherwise the main kaniko container would not see the writes.
    for name in ("create-dockerfile", "fetch-source"):
        container = _init_container_by_name(name)
        mounts = {(vm.name, vm.mount_path) for vm in container.volume_mounts or []}
        assert ("empty", "/empty") in mounts, (
            f"{name} init container missing /empty mount"
        )


def test_build_runtime_kaniko_incompatible_source_combines_with_ecr_init_container(
    monkeypatch,
):
    _patch_k8s_helper(monkeypatch)
    mlrun.mlconf.httpdb.builder.docker_registry = (
        "aws_account_id.dkr.ecr.region.amazonaws.com"
    )
    _build_with_source("az://container/path/project.tar.gz")

    pod_spec = _create_pod_mock_pod_spec()
    init_names = {ic.name for ic in pod_spec.init_containers or []}
    assert {"create-dockerfile", "fetch-source", "create-repos"}.issubset(init_names)


def test_build_runtime_kaniko_incompatible_source_default_image_is_mlrun(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    monkeypatch.setattr(
        config.httpdb.builder,
        "kaniko_source_fetch_init_container_image",
        "",
    )
    _build_with_source("az://container/path/project.tar.gz")

    # enrich_image_url may prefix a registry and/or attach a tag; only assert the repo.
    image = _init_container_by_name("fetch-source").image
    assert "mlrun/mlrun" in image


def test_build_runtime_kaniko_incompatible_source_rejects_non_archive(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="archive"):
        _build_with_source("az://container/path/handler.py")


@pytest.mark.parametrize(
    "source,expected_context",
    [
        # kaniko-native: URL is the build context
        ("s3://bucket/path/project.tar.gz", "s3://bucket/path/project.tar.gz"),
        (
            "git://github.com/mlrun/example.git#main",
            "git://github.com/mlrun/example.git#refs/heads/main",
        ),
        # http/https are routed via Dockerfile ADD; context stays at the default /context
        ("https://example.com/project.tar.gz", "/context"),
        ("http://example.com/project.tar.gz", "/context"),
    ],
)
def test_build_runtime_kaniko_native_source_no_fetch_init_container(
    monkeypatch, source, expected_context
):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    _build_with_source(source)

    assert _kaniko_context_arg() == expected_context
    assert _init_container_by_name("fetch-source") is None


def test_build_runtime_v3io_source_unchanged_by_fix(monkeypatch):
    _patch_k8s_helper(monkeypatch)
    config.httpdb.builder.docker_registry = "default.docker.registry/default-repository"
    _build_with_source("v3io:///some/path/project.tar.gz")

    assert _init_container_by_name("fetch-source") is None


@pytest.mark.parametrize(
    "source,expected",
    [
        ("az://x/y.tar.gz", True),
        ("wasb://x/y.tar.gz", True),
        ("wasbs://x@a.blob.core.windows.net/y.tar.gz", True),
        ("ds://profile/path/y.tar.gz", True),
        ("oss://bucket/path/y.tar.gz", True),
        # gs/gcs are kaniko-native but routed through fetch for GCP's file-based creds
        ("gs://x/y.tar.gz", True),
        ("gcs://x/y.tar.gz", True),
        # kaniko-native or otherwise handled out-of-band - must NOT be routed
        # through the fetch init container.
        ("abfs://x/y.tar.gz", False),
        ("abfss://x/y.tar.gz", False),
        ("dbfs://path/y.tar.gz", False),
        ("s3://x/y.tar.gz", False),
        ("git://x/y", False),
        ("https://x/y.tar.gz", False),
        ("http://x/y.tar.gz", False),
        ("v3io://x/y", False),
        ("file:///x/y.tar.gz", False),
        ("/absolute/path/y.tar.gz", False),
        ("relative/path", False),
        ("", False),
    ],
)
def test_needs_source_fetch_init_container_allowlist(source, expected):
    assert (
        services.api.utils.builder.kaniko._needs_source_fetch_init_container(source)
        is expected
    )


@pytest.mark.parametrize(
    "source,raises",
    [
        # accepted: the same archive formats `mlrun load-source` handles
        ("az://x/y.tar.gz", False),
        ("az://x/y.zip", False),
        # rejected: case-sensitive match against load_source_code; uppercased
        # extensions would not be picked up by the runtime extractor either,
        # so we reject at the API boundary for a clearer error
        ("az://x/y.TAR.GZ", True),
        # rejected: extensions mlrun load-source does not support
        ("az://x/y.tgz", True),
        ("az://x/y.tar.bz2", True),
        ("az://x/y.tar", True),
        ("az://x/y.py", True),
        ("az://x/y.notes", True),
        ("az://x/y", True),
    ],
)
def test_validate_source_fetch_archive(source, raises):
    if raises:
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
            services.api.utils.builder.kaniko._validate_source_fetch_archive(source)
    else:
        services.api.utils.builder.kaniko._validate_source_fetch_archive(source)

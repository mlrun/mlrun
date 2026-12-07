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

import pathlib
import sys
from contextlib import nullcontext as does_not_raise
from unittest.mock import MagicMock, patch

import pytest
from deepdiff import DeepDiff

import mlrun
import mlrun.common.schemas
import mlrun.errors
from mlrun import code_to_function
from mlrun.datastore.datastore_profile import DatastoreProfileRabbitMQ
from mlrun.utils.helpers import resolve_git_reference_from_source
from tests.runtimes.test_base import TestAutoMount


def test_generate_nuclio_volumes():
    volume_1_name = "volume-name"
    volume_1 = {
        "name": volume_1_name,
        "flexVolume": {
            "driver": "v3io/fuse",
            "options": {
                "container": "users",
                "accessKey": "4dbc1521-f6f2-4b28-aeac-29073413b9ae",
                "subPath": "/pipelines/.mlrun",
            },
        },
    }
    volume_2_name = "second-volume-name"
    volume_2 = {
        "name": volume_2_name,
        "secret": {"secretName": "secret-name"},
    }
    volume_1_volume_mount_1 = {
        "name": volume_1_name,
        "mountPath": "/v3io/volume/mount/path",
    }
    volume_1_volume_mount_2 = {
        "name": volume_1_name,
        "mountPath": "/v3io/volume/mount/2/path",
    }
    volume_2_volume_mount_1 = {
        "name": volume_2_name,
        "mountPath": "/secret/second/volume/mount/path",
    }
    runtime = {
        "kind": "nuclio",
        "metadata": {"name": "some-function", "project": "default"},
        "spec": {
            "volumes": [volume_1, volume_2],
            "volume_mounts": [
                volume_1_volume_mount_1,
                volume_1_volume_mount_2,
                volume_2_volume_mount_1,
            ],
        },
    }
    expected_nuclio_volumes = [
        {"volume": volume_1, "volumeMount": volume_1_volume_mount_1},
        {"volume": volume_1, "volumeMount": volume_1_volume_mount_2},
        {"volume": volume_2, "volumeMount": volume_2_volume_mount_1},
    ]
    function = mlrun.new_function(runtime=runtime)
    nuclio_volumes = function.spec.generate_nuclio_volumes()
    assert (
        DeepDiff(
            expected_nuclio_volumes,
            nuclio_volumes,
            ignore_order=True,
        )
        == {}
    )


class TestAutoMountNuclio(TestAutoMount):
    def setup_method(self, method):
        super().setup_method(method)
        self.assets_path = (
            pathlib.Path(sys.modules[self.__module__].__file__).absolute().parent
            / "assets"
        )
        self.code_filename = str(self.assets_path / "sample_function.py")
        self.code_handler = "test_func"

    def _generate_runtime(self, disable_auto_mount=False):
        runtime = code_to_function(
            name=self.name,
            project=self.project,
            filename=self.code_filename,
            handler=self.code_handler,
            kind="nuclio",
            image=self.image_name,
            description="test function",
        )
        runtime.spec.disable_auto_mount = disable_auto_mount
        return runtime

    def _execute_run(self, runtime):
        runtime.deploy(project=self.project)


def test_http_trigger():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.with_http(
        workers=2,
        host="x",
        worker_timeout=5,
        extra_attributes={"yy": "123"},
    )

    trigger = function.spec.config["spec.triggers.http"]
    print(trigger)
    assert trigger["maxWorkers"] == 2
    assert trigger["attributes"]["ingresses"] == {"0": {"host": "x", "paths": ["/"]}}
    assert trigger["attributes"]["yy"] == "123"
    assert trigger["workerAvailabilityTimeoutMilliseconds"] == 5000
    assert (
        trigger["annotations"]["nginx.ingress.kubernetes.io/proxy-connect-timeout"]
        == "65"
    )


@pytest.mark.parametrize(
    "mode, creds, expected_mode_value",
    [
        (mlrun.common.schemas.HTTPTriggerAuthenticationMode.api, None, "api"),
        (mlrun.common.schemas.HTTPTriggerAuthenticationMode.browser, None, "browser"),
        (mlrun.common.schemas.HTTPTriggerAuthenticationMode.none, None, "none"),
        (
            mlrun.common.schemas.HTTPTriggerAuthenticationMode.basic,
            ("user", "pass"),
            "basicAuth",
        ),
    ],
)
def test_with_http_authentication_mode(monkeypatch, mode, creds, expected_mode_value):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    function.with_http(authentication_mode=mode, authentication_creds=creds)

    trigger = function.spec.config["spec.triggers.http"]
    assert trigger["attributes"]["authenticationMode"] == expected_mode_value
    if mode == mlrun.common.schemas.HTTPTriggerAuthenticationMode.basic:
        username, password = creds
        assert trigger["attributes"]["authentication"] == {
            "basicAuth": {"username": username, "password": password}
        }
    else:
        assert "authentication" not in trigger["attributes"]


def test_with_http_authentication_flag_off_raises(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", False
    )
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="not supported"):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.api
        )


def test_with_http_authentication_requires_min_nuclio_version(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    monkeypatch.setattr(mlrun.mlconf, "nuclio_version", "1.17.3")
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(mlrun.errors.MLRunIncompatibleVersionError, match="1.17.5"):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.api
        )


def test_with_http_authentication_basic_missing_creds(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError,
        match="authentication_creds",
    ):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.basic
        )


def test_with_http_authentication_creds_non_basic_rejected(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError,
        match="only valid for 'basicAuth'",
    ):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.api,
            authentication_creds=("user", "pass"),
        )


def test_with_http_authentication_external(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    monkeypatch.setattr(mlrun.mlconf, "nuclio_version", "1.18.0")
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    function.with_http(
        authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.external,
        authentication_issuer="okta",
    )

    attributes = function.spec.config["spec.triggers.http"]["attributes"]
    assert attributes["authenticationMode"] == "external"
    assert attributes["authentication"] == {"external": {"issuer": "okta"}}


def test_with_http_authentication_external_requires_min_nuclio_version(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    monkeypatch.setattr(mlrun.mlconf, "nuclio_version", "1.17.5")
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(mlrun.errors.MLRunIncompatibleVersionError, match="1.18.0"):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.external,
            authentication_issuer="okta",
        )


def test_with_http_authentication_external_missing_issuer(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    monkeypatch.setattr(mlrun.mlconf, "nuclio_version", "1.18.0")
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="authentication_issuer"
    ):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.external
        )


def test_with_http_authentication_issuer_non_external_rejected(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("test", kind="nuclio")
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="only valid for 'external'"
    ):
        function.with_http(
            authentication_mode=mlrun.common.schemas.HTTPTriggerAuthenticationMode.api,
            authentication_issuer="okta",
        )


def test_nuclio_deploy_set_token_name():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    db = mlrun.get_run_db()
    db.token_provider = MagicMock(token_name="provider-nuclio-token")
    db.deploy_nuclio_function = MagicMock(
        return_value={"data": {"status": {}, "spec": function.spec}}
    )
    function._wait_for_function_deployment = MagicMock()
    function._update_credentials_from_remote_build = MagicMock()
    function._enrich_command_from_status = MagicMock(return_value={})

    function.deploy()

    assert function.spec.auth["token_name"] == "provider-nuclio-token"

    with mlrun.RuntimeConfigurationContext(auth_token_name="context-nuclio-token"):
        function.deploy()
        assert function.spec.auth["token_name"] == "context-nuclio-token"


def _mock_nuclio_deploy(function):
    """Mock deploy internals for submit-only tests."""
    db = mlrun.get_run_db()
    db.deploy_nuclio_function = MagicMock(
        return_value={"data": {"status": {}, "spec": function.spec}}
    )
    function._wait_for_function_deployment = MagicMock()
    function._update_credentials_from_remote_build = MagicMock()
    function._enrich_command_from_status = MagicMock(return_value="http://invocation")


def test_nuclio_deploy_wait_false_skips_wait_and_enrich():
    """``deploy(wait=False)`` submits and skips wait/enrich."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    _mock_nuclio_deploy(function)

    result = function.deploy(wait=False)

    assert result is function
    function._wait_for_function_deployment.assert_not_called()
    function._enrich_command_from_status.assert_not_called()


def test_serving_deploy_forwards_wait():
    """``ServingRuntime.deploy`` must forward ``wait`` to ``super().deploy``."""
    function = mlrun.new_function("tst", kind="serving")
    function.set_topology("router")

    with patch.object(
        mlrun.runtimes.nuclio.function.RemoteRuntime, "deploy", return_value="cmd"
    ) as super_deploy:
        function.deploy(wait=False)

    assert super_deploy.call_args.kwargs.get("wait") is False


def test_deploy_forwards_timeout():
    """``deploy(wait=True, timeout=...)`` forwards the deadline to wait_for_deployment."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    _mock_nuclio_deploy(function)
    function.wait_for_deployment = MagicMock(return_value="http://invocation")

    function.deploy(timeout=30)

    assert function.wait_for_deployment.call_args.kwargs.get("timeout") == 30


def test_serving_deploy_forwards_timeout():
    """``ServingRuntime.deploy`` must forward ``timeout`` to ``super().deploy``."""
    function = mlrun.new_function("tst", kind="serving")
    function.set_topology("router")

    with patch.object(
        mlrun.runtimes.nuclio.function.RemoteRuntime, "deploy", return_value="cmd"
    ) as super_deploy:
        function.deploy(wait=False, timeout=30)

    assert super_deploy.call_args.kwargs.get("timeout") == 30


def test_nuclio_deploy_wait_true_waits_and_enriches():
    """``deploy(wait=True)`` keeps legacy wait+enrich behavior."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    _mock_nuclio_deploy(function)

    result = function.deploy()

    function._wait_for_function_deployment.assert_called_once()
    function._enrich_command_from_status.assert_called_once()
    assert result == "http://invocation"


def test_wait_for_deployment_finalizes_after_submit():
    """``deploy(wait=False)`` + ``wait_for_deployment()`` finalizes normally."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    _mock_nuclio_deploy(function)

    submitted = function.deploy(wait=False)
    assert submitted is function
    function._wait_for_function_deployment.assert_not_called()
    function._enrich_command_from_status.assert_not_called()

    result = function.wait_for_deployment()
    function._wait_for_function_deployment.assert_called_once()
    function._enrich_command_from_status.assert_called_once()
    assert result == "http://invocation"


def test_wait_for_deployment_times_out():
    """A non-terminal deploy fails after ``timeout`` instead of polling forever."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.status.state = "building"  # never reaches a terminal state
    db = MagicMock()
    db.get_nuclio_deploy_status = MagicMock(return_value=("", 1))

    # deadline=110; second loop check (120) times out.
    with (
        patch("mlrun.runtimes.nuclio.function.sleep"),
        patch(
            "mlrun.runtimes.nuclio.function.monotonic",
            side_effect=[100.0, 100.0, 120.0],
        ),
        pytest.raises(mlrun.errors.MLRunTimeoutError, match="timed out after 10s"),
    ):
        function._wait_for_function_deployment(db, timeout=10)


def test_wait_for_deployment_clears_background_tasks_after_processing():
    """Model-endpoint background tasks are consumed once."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function._wait_for_function_deployment = MagicMock()
    function._enrich_command_from_status = MagicMock(return_value="http://invocation")
    function._check_model_endpoint_task_state = MagicMock()

    task = mlrun.common.schemas.BackgroundTask(
        metadata=mlrun.common.schemas.BackgroundTaskMetadata(name="t"),
        spec=mlrun.common.schemas.BackgroundTaskSpec(),
        status=mlrun.common.schemas.BackgroundTaskStatus(state="running"),
    )
    function._deploy_background_tasks = {"background_tasks": [task.dict()]}

    function.wait_for_deployment()
    function.wait_for_deployment()

    function._check_model_endpoint_task_state.assert_called_once()
    assert function._deploy_background_tasks == {"background_tasks": []}


@pytest.fixture
def user_and_service_account_clients(monkeypatch):
    monkeypatch.setattr(mlrun.mlconf, "dbpath", "https://mock-server")
    user_client = mlrun.Client(credentials=mlrun.Credentials(token="user-token"))
    service_account_client = mlrun.Client(
        credentials=mlrun.Credentials(token="service-account-token")
    )
    for client in (user_client, service_account_client):
        client._http_db.store_function = MagicMock()
        client._http_db.deploy_nuclio_function = MagicMock()
        client._http_db.get_nuclio_deploy_status = MagicMock()
        client._http_db.remote_builder = MagicMock()
        client._http_db.get_builder_status = MagicMock()
    return user_client, service_account_client


def test_wait_for_deployment_uses_active_session_db(user_and_service_account_clients):
    """Submit as the user and wait as a read-only service account.

    The wait must poll with the service account's DB rather than the DB cached at submit time,
    and must not store the function, since the server persists the invocation command.
    """
    user_client, service_account_client = user_and_service_account_clients
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function(
        "tst", kind="nuclio", project="proj"
    )
    user_client._http_db.deploy_nuclio_function.return_value = {
        "data": {"status": {"state": "deploying"}, "spec": function.spec.to_dict()}
    }
    ready_headers = {
        "x-mlrun-function-status": "ready",
        "x-mlrun-internal-invocation-urls": "tst.svc:8080",
        "x-mlrun-external-invocation-urls": "tst.example.com",
        "x-mlrun-address": "tst.example.com",
    }

    def get_ready_deploy_status(func, **kwargs):
        mlrun.runtimes.nuclio.function.enrich_nuclio_function_from_headers(
            func, ready_headers
        )
        return "", 1

    service_account_client._http_db.get_nuclio_deploy_status.side_effect = (
        get_ready_deploy_status
    )

    with user_client.session():
        assert function.deploy(wait=False) is function
    with (
        service_account_client.session(),
        patch("mlrun.runtimes.nuclio.function.sleep"),
    ):
        command = function.wait_for_deployment()

    user_client._http_db.deploy_nuclio_function.assert_called_once()
    service_account_client._http_db.deploy_nuclio_function.assert_not_called()
    service_account_client._http_db.get_nuclio_deploy_status.assert_called_once()
    user_client._http_db.get_nuclio_deploy_status.assert_not_called()
    user_client._http_db.store_function.assert_not_called()
    service_account_client._http_db.store_function.assert_not_called()
    expected_command = mlrun.runtimes.nuclio.function.resolve_invocation_command(
        external_invocation_urls=["tst.example.com"],
        internal_invocation_urls=["tst.svc:8080"],
        address="tst.example.com",
    )
    assert command == expected_command == "http://tst.example.com"
    assert function.spec.command == expected_command


def test_build_watch_uses_active_session_db(user_and_service_account_clients):
    """Submit a job image build as the user and watch it as a service account."""
    user_client, service_account_client = user_and_service_account_clients
    function: mlrun.runtimes.KubejobRuntime = mlrun.new_function(
        "tst", kind="job", project="proj", image="mlrun/mlrun"
    )
    function.spec.build.requirements = ["pandas"]
    user_client._http_db.remote_builder.return_value = {
        "data": {"status": {"state": "pending"}, "spec": {}},
        "ready": False,
    }
    states = iter(["running", "ready"])

    def get_builder_status(func, **kwargs):
        func.status.state = next(states)
        return "", None, None

    service_account_client._http_db.get_builder_status.side_effect = get_builder_status

    with user_client.session():
        assert function.deploy(watch=False) is False
    with service_account_client.session(), patch("mlrun.runtimes.pod.time.sleep"):
        state = function._build_watch()

    assert state == "ready"
    user_client._http_db.remote_builder.assert_called_once()
    service_account_client._http_db.remote_builder.assert_not_called()
    assert service_account_client._http_db.get_builder_status.call_count == 2
    user_client._http_db.get_builder_status.assert_not_called()
    user_client._http_db.store_function.assert_not_called()
    service_account_client._http_db.store_function.assert_not_called()


@pytest.mark.parametrize(
    "external_invocation_urls, internal_invocation_urls, address, expected",
    [
        (["ext"], ["int"], "addr", "http://ext"),
        ([""], ["int"], "addr", "http://int"),
        ([], [""], "addr", "http://addr"),
        (None, None, "", None),
        (
            ["https://gateway.example.com/path"],
            ["int"],
            "",
            "https://gateway.example.com/path",
        ),
        (["http://gateway.example.com"], [], "", "http://gateway.example.com"),
    ],
)
def test_resolve_invocation_command(
    external_invocation_urls, internal_invocation_urls, address, expected
):
    assert (
        mlrun.runtimes.nuclio.function.resolve_invocation_command(
            external_invocation_urls=external_invocation_urls,
            internal_invocation_urls=internal_invocation_urls,
            address=address,
        )
        == expected
    )


def test_v3io_stream_trigger():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.add_v3io_stream_trigger(
        "v3io:///projects/x/y",
        name="mystream",
        extra_attributes={"yy": "123"},
        ack_window_size=10,
    )
    trigger = function.spec.config["spec.triggers.mystream"]
    assert trigger["attributes"]["containerName"] == "projects"
    assert trigger["attributes"]["streamPath"] == "x/y"
    assert trigger["password"] == mlrun.model.Credentials.generate_access_key
    assert trigger["attributes"]["yy"] == "123"
    assert trigger["attributes"]["ackWindowSize"] == 10


@pytest.mark.parametrize(
    "consumer_group,expected",
    [
        ("my_group", does_not_raise()),
        ("_mygroup", pytest.raises(mlrun.errors.MLRunInvalidArgumentError)),
    ],
)
def test_v3io_stream_trigger_validate_consumer_group(consumer_group, expected):
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    with expected:
        function.add_v3io_stream_trigger(
            "v3io:///projects/x/y",
            name="mystream",
            group=consumer_group,
        )
        trigger = function.spec.config["spec.triggers.mystream"]
        assert trigger["attributes"]["consumerGroup"] == consumer_group


def test_rabbitmq_trigger_with_queue_name():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.add_rabbitmq_trigger(
        url="amqp://rabbitmq-host:5672",
        exchange_name="my-exchange",
        queue_name="my-queue",
        username="user",
        password="pass",
        prefetch_count=10,
        durable_exchange=True,
        durable_queue=True,
        num_workers=4,
    )
    trigger = function.spec.config["spec.triggers.rabbitmq"]
    assert trigger["kind"] == "rabbit-mq"
    assert trigger["url"] == "amqp://rabbitmq-host:5672"
    assert trigger["numWorkers"] == 4
    assert trigger["username"] == "user"
    assert trigger["password"] == "pass"
    assert trigger["attributes"]["exchangeName"] == "my-exchange"
    assert trigger["attributes"]["queueName"] == "my-queue"
    assert trigger["attributes"]["prefetchCount"] == 10
    assert trigger["attributes"]["durableExchange"] is True
    assert trigger["attributes"]["durableQueue"] is True


def test_rabbitmq_trigger_with_topics():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.add_rabbitmq_trigger(
        url="amqp://rabbitmq-host:5672",
        exchange_name="my-exchange",
        topics=["key1", "key2"],
        name="my-rabbitmq",
    )
    trigger = function.spec.config["spec.triggers.my-rabbitmq"]
    assert trigger["kind"] == "rabbit-mq"
    assert trigger["attributes"]["exchangeName"] == "my-exchange"
    assert trigger["attributes"]["topics"] == ["key1", "key2"]
    assert "queueName" not in trigger["attributes"]


def test_rabbitmq_trigger_extracts_credentials_from_url():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.add_rabbitmq_trigger(
        url="amqp://myuser:mypass@rabbitmq-host:5672",
        exchange_name="my-exchange",
        queue_name="my-queue",
    )
    trigger = function.spec.config["spec.triggers.rabbitmq"]
    assert trigger["url"] == "amqp://rabbitmq-host:5672"
    assert trigger["username"] == "myuser"
    assert trigger["password"] == "mypass"


def test_rabbitmq_trigger_decodes_url_encoded_credentials():
    """Test that URL-encoded special characters in credentials are decoded."""
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    # Password contains special characters: p@ss word (encoded as p%40ss%20word)
    function.add_rabbitmq_trigger(
        url="amqp://my%40user:p%40ss%20word@rabbitmq-host:5672",
        queue_name="my-queue",
    )
    trigger = function.spec.config["spec.triggers.rabbitmq"]
    assert trigger["url"] == "amqp://rabbitmq-host:5672"
    assert trigger["username"] == "my@user"
    assert trigger["password"] == "p@ss word"


def test_rabbitmq_trigger_error_handling_config():
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.add_rabbitmq_trigger(
        url="amqp://rabbitmq-host:5672",
        exchange_name="my-exchange",
        queue_name="my-queue",
        on_error="ack",
        requeue_on_error=True,
    )
    trigger = function.spec.config["spec.triggers.rabbitmq"]
    assert trigger["attributes"]["onError"] == "ack"
    assert trigger["attributes"]["requeueOnError"] is True


@pytest.mark.parametrize(
    "queue_name,topics,expected",
    [
        # Both specified - error (mutually exclusive)
        ("queue", ["key"], pytest.raises(ValueError)),
        # Only queue_name - OK
        ("queue", None, does_not_raise()),
        # Only topics - OK
        (None, ["key"], does_not_raise()),
        # Neither specified - OK (let Nuclio handle validation)
        (None, None, does_not_raise()),
    ],
)
def test_rabbitmq_trigger_queue_or_topics_validation(queue_name, topics, expected):
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    with expected:
        function.add_rabbitmq_trigger(
            url="amqp://rabbitmq-host:5672",
            queue_name=queue_name,
            topics=topics,
        )


@pytest.mark.parametrize(
    "on_error,expected",
    [
        ("ack", does_not_raise()),
        ("nack", does_not_raise()),
        ("invalid", pytest.raises(ValueError)),
    ],
)
def test_rabbitmq_trigger_on_error_validation(on_error, expected):
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    with expected:
        function.add_rabbitmq_trigger(
            url="amqp://rabbitmq-host:5672",
            queue_name="my-queue",
            on_error=on_error,
        )


def test_rabbitmq_trigger_with_datastore_profile():
    # Create a mock profile
    mock_profile = DatastoreProfileRabbitMQ(
        name="test-rabbitmq",
        broker_url="amqp://profile-host:5672",
        exchange_name="profile-exchange",
        queue_name="profile-queue",
        username="profile-user",
        password="profile-pass",
        prefetch_count=5,
        durable_exchange=True,
    )

    with patch(
        "mlrun.datastore.datastore_profile.datastore_profile_read",
        return_value=mock_profile,
    ):
        function: mlrun.runtimes.RemoteRuntime = mlrun.new_function(
            "tst", kind="nuclio"
        )
        function.add_rabbitmq_trigger(url="ds://test-rabbitmq")

        trigger = function.spec.config["spec.triggers.rabbitmq"]
        assert trigger["kind"] == "rabbit-mq"
        assert trigger["url"] == "amqp://profile-host:5672"
        assert trigger["username"] == "profile-user"
        assert trigger["password"] == "profile-pass"
        assert trigger["attributes"]["exchangeName"] == "profile-exchange"
        assert trigger["attributes"]["queueName"] == "profile-queue"
        assert trigger["attributes"]["prefetchCount"] == 5
        assert trigger["attributes"]["durableExchange"] is True


def test_rabbitmq_trigger_explicit_falsy_values_override_profile():
    """Test that explicitly passed falsy values (0, False) override profile defaults."""
    # Create a profile with non-default values
    mock_profile = DatastoreProfileRabbitMQ(
        name="test-rabbitmq",
        broker_url="amqp://profile-host:5672",
        exchange_name="profile-exchange",
        queue_name="profile-queue",
        prefetch_count=10,  # Profile has 10
        durable_exchange=True,  # Profile has True
        durable_queue=True,  # Profile has True
        num_workers=5,  # Profile has 5
    )

    with patch(
        "mlrun.datastore.datastore_profile.datastore_profile_read",
        return_value=mock_profile,
    ):
        function: mlrun.runtimes.RemoteRuntime = mlrun.new_function(
            "tst", kind="nuclio"
        )
        # Explicitly pass falsy values that should override profile
        function.add_rabbitmq_trigger(
            url="ds://test-rabbitmq",
            prefetch_count=0,  # Explicit 0 should override profile's 10
            durable_exchange=False,  # Explicit False should override profile's True
            durable_queue=False,  # Explicit False should override profile's True
            num_workers=1,  # Explicit 1 should override profile's 5
        )

        trigger = function.spec.config["spec.triggers.rabbitmq"]
        # Verify explicit falsy values were used, not profile values
        assert trigger["attributes"]["prefetchCount"] == 0
        assert trigger["attributes"]["durableExchange"] is False
        assert trigger["attributes"]["durableQueue"] is False
        assert trigger["numWorkers"] == 1


def test_resolve_git_reference_from_source():
    cases = [
        # source, (repo, refs, branch)
        ("repo", ("repo", "", "")),
        ("repo#br", ("repo", "", "br")),
        ("repo#refs/heads/main", ("repo", "refs/heads/main", "")),
        ("repo#refs/heads/main#commit", ("repo", "refs/heads/main#commit", "")),
    ]
    for source, expected in cases:
        assert expected == resolve_git_reference_from_source(source)


@pytest.mark.parametrize("function_kind", ["serving", "remote"])
def test_update_credentials_from_remote_build(function_kind):
    secret_name = "secret-name"
    remote_data = {
        "metadata": {"credentials": {"access_key": secret_name}},
        "spec": {
            "env": [
                {"name": "V3IO_ACCESS_KEY", "value": secret_name},
                {"name": "MLRUN_AUTH_SESSION", "value": secret_name},
            ],
        },
    }

    function = mlrun.new_function("tst", kind=function_kind)
    function.metadata.credentials.access_key = "access_key"
    function.spec.env = [
        {"name": "V3IO_ACCESS_KEY", "value": "access_key"},
        {"name": "MLRUN_AUTH_SESSION", "value": "access_key"},
    ]
    function._update_credentials_from_remote_build(remote_data)

    assert function.metadata.credentials.access_key == secret_name
    assert function.spec.env == remote_data["spec"]["env"]


@pytest.mark.parametrize(
    "tag,expected",
    [
        ("valid_tag", does_not_raise()),
        ("invalid%$tag", pytest.raises(mlrun.errors.MLRunInvalidArgumentError)),
        ("too-long-tag" * 10, pytest.raises(mlrun.errors.MLRunInvalidArgumentError)),
    ],
)
def test_invalid_tags(tag, expected, rundb_mock):
    function = mlrun.new_function("test", kind="nuclio", tag=tag)
    with expected:
        function.pre_deploy_validation()


@pytest.mark.parametrize(
    "command, args, expected_sidecars",
    (
        [
            None,
            ["a", "b"],
            [
                {
                    "name": "tst-sidecar",
                    "ports": [
                        {
                            "containerPort": None,
                            "name": "tst-sidecar-0",
                            "protocol": "TCP",
                        }
                    ],
                }
            ],
        ],
        [
            "abc",
            ["a", "b"],
            [
                {
                    "args": ["a", "b"],
                    "command": ["abc"],
                    "name": "tst-sidecar",
                    "ports": [
                        {
                            "containerPort": None,
                            "name": "tst-sidecar-0",
                            "protocol": "TCP",
                        }
                    ],
                }
            ],
        ],
    ),
)
def test_with_sidecar(command: str, args: list, expected_sidecars: list):
    function: mlrun.runtimes.RemoteRuntime = mlrun.new_function("tst", kind="nuclio")
    function.with_sidecar(
        command=command,
        args=args,
    )

    assert function.spec.config["spec.sidecars"] == expected_sidecars


@pytest.mark.parametrize(
    "external_url, default_service_type, spec_service_type, expected_scheme",
    [
        # scheme-less URL: scheme follows the service type. NodePort serves plain HTTP
        # (no TLS termination), ClusterIP is fronted by TLS ingress. Regression for ML-12522:
        # a NodePort host:port must resolve to http, not https.
        ("192.168.238.32:32649", "NodePort", None, "http://"),
        ("my-gateway.default-tenant.app.example.com", "ClusterIP", None, "https://"),
        # the function's own service type overrides the cluster default
        ("192.168.238.32:32649", "ClusterIP", "NodePort", "http://"),
        ("my-gateway.example.com", "NodePort", "ClusterIP", "https://"),
        # an explicit scheme on the URL is preserved regardless of service type
        ("https://my-gateway.example.com", "NodePort", None, "https://"),
        ("http://my-gateway.example.com", "ClusterIP", None, "http://"),
    ],
)
def test_resolve_invocation_url_scheme_for_external_urls(
    monkeypatch, external_url, default_service_type, spec_service_type, expected_scheme
):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "default_service_type", default_service_type
    )
    fn = mlrun.new_function("test-fn", kind="nuclio")
    fn.status.external_invocation_urls = [external_url]
    fn.spec.service_type = spec_service_type

    resolved = fn._resolve_invocation_url("/test-path", force_external_address=False)

    assert resolved.startswith(expected_scheme)
    assert "/test-path" in resolved


def test_with_source_archive_removes_inline_code(logs_stream):
    # Verify that when a Nuclio function already contains inline code and the user attaches a source archive
    # (without using with_repo),the inline code is removed and a warning is logged so the archive will actually be used.
    fn = mlrun.new_function("test-func", kind="nuclio")
    fn.spec.build.functionSourceCode = "some-code"
    source = "git://github.com/org/repo.git"

    # call with_source_archive with a dummy source
    fn.with_source_archive(source=source)

    # assert inline code was cleared
    assert fn.spec.build.functionSourceCode is None, "Inline code should be cleared"

    # assert warning was issued
    assert (
        "Cannot specify both code and source archive. Removing the code so the provided "
        "source archive will be used instead" in logs_stream.getvalue()
    )

    # assert that the source was set correctly
    assert fn.spec.build.source == source


@pytest.fixture
def function_authentication_enabled(monkeypatch):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", True
    )


@pytest.fixture
def run_db_token_provider():
    token_provider = MagicMock()
    token_provider.get_token.return_value = "env-token"
    token_provider.is_iguazio_session.return_value = False
    with patch.object(
        mlrun, "get_run_db", return_value=MagicMock(token_provider=token_provider)
    ):
        yield token_provider


def test_invoke_unauthenticated_when_function_auth_disabled(
    monkeypatch, run_db_token_provider
):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.nuclio, "function_authentication_enabled", False
    )
    fn = mlrun.new_function("test-fn", kind="nuclio")

    request_kwargs = _invoke_and_get_request_kwargs(fn)

    assert request_kwargs.get("auth") is None
    run_db_token_provider.get_token.assert_not_called()


def test_invoke_falls_back_to_run_db_token(
    function_authentication_enabled, run_db_token_provider
):
    # ML-13135: on EcliptOS the HTTP trigger defaults to "api" auth and rejects credential-less invocations
    fn = mlrun.new_function("test-fn", kind="nuclio")

    request_kwargs = _invoke_and_get_request_kwargs(fn)

    assert _bearer_header_of(request_kwargs["auth"]) == "Bearer env-token"


def test_invoke_uses_auth_info_request_headers(
    monkeypatch, function_authentication_enabled, run_db_token_provider
):
    monkeypatch.setattr(
        mlrun.mlconf.httpdb.authentication,
        "mode",
        mlrun.common.types.AuthenticationMode.IGUAZIO_V4,
    )
    fn = mlrun.new_function("test-fn", kind="nuclio")
    auth_info = mlrun.common.schemas.AuthInfo(
        request_headers={
            "Authorization": "Bearer caller-token",
            "Host": "mlrun-api",
            "Content-Length": "42",
        }
    )

    request_kwargs = _invoke_and_get_request_kwargs(fn, auth_info=auth_info)

    assert _bearer_header_of(request_kwargs["auth"]) == "Bearer caller-token"
    # only the credential is taken from the caller's request headers
    assert "Host" not in request_kwargs["headers"]
    assert "Content-Length" not in request_kwargs["headers"]
    run_db_token_provider.get_token.assert_not_called()


def test_invoke_empty_auth_info_falls_back_to_run_db_token(
    function_authentication_enabled, run_db_token_provider
):
    fn = mlrun.new_function("test-fn", kind="nuclio")

    request_kwargs = _invoke_and_get_request_kwargs(
        fn, auth_info=mlrun.common.schemas.AuthInfo()
    )

    assert _bearer_header_of(request_kwargs["auth"]) == "Bearer env-token"


@pytest.mark.parametrize(
    "invoke_kwargs",
    [
        {"headers": {"authorization": "Bearer explicit-token"}},
        {"auth": ("user", "password")},
    ],
)
def test_invoke_keeps_caller_credentials(
    function_authentication_enabled, run_db_token_provider, invoke_kwargs
):
    fn = mlrun.new_function("test-fn", kind="nuclio")
    expected_auth = invoke_kwargs.get("auth")

    request_kwargs = _invoke_and_get_request_kwargs(fn, **invoke_kwargs)

    assert request_kwargs.get("auth") == expected_auth
    run_db_token_provider.get_token.assert_not_called()


def test_invoke_unauthenticated_when_token_resolution_fails(
    function_authentication_enabled, run_db_token_provider, logs_stream
):
    run_db_token_provider.get_token.side_effect = RuntimeError("token endpoint down")
    fn = mlrun.new_function("test-fn", kind="nuclio")

    request_kwargs = _invoke_and_get_request_kwargs(fn)

    assert request_kwargs["auth"] is None
    assert "Failed to resolve credentials for function invocation" in (
        logs_stream.getvalue()
    )


def _invoke_and_get_request_kwargs(fn, **invoke_kwargs) -> dict:
    fn._http_session = MagicMock()
    fn._http_session.request.return_value = MagicMock(ok=True, content=b"")
    fn.invoke("http://test-fn:8080/path", mock=False, **invoke_kwargs)
    return fn._http_session.request.call_args.kwargs


def _bearer_header_of(auth) -> str:
    request = MagicMock(headers={})
    auth(request)
    return request.headers["Authorization"]


class TestSetupModelMonitoring:
    def _nuclio_fn(self, name="test-fn"):
        return mlrun.new_function(name, kind="nuclio")

    def test_extra_instructions_as_dicts(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn()
        fn_name = fn.metadata.name
        extra = [
            {"name": fn_name, "input_schema": ["f1"]},
            {"name": fn_name, "output_schema": ["label"]},
        ]
        fn.setup_model_monitoring(extra_model_endpoint_instructions=extra)

        instructions = fn.spec.model_endpoints_instructions
        assert len(instructions) == 3  # 1 default + 2 extra
        assert all(isinstance(i, ModelEndpointInstruction) for i in instructions)
        # Verify dict-to-object conversion preserved the schema fields
        assert any(i.input_schema == ["f1"] for i in instructions)
        assert any(i.output_schema == ["label"] for i in instructions)

    def test_extra_instructions_as_objects(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn()
        fn_name = fn.metadata.name
        extra = [
            ModelEndpointInstruction(name=fn_name),
            ModelEndpointInstruction(name=fn_name, input_schema=["x"]),
        ]
        fn.setup_model_monitoring(extra_model_endpoint_instructions=extra)

        instructions = fn.spec.model_endpoints_instructions
        assert len(instructions) == 3
        assert all(isinstance(i, ModelEndpointInstruction) for i in instructions)
        assert any(i.input_schema == ["x"] for i in instructions)

    def test_extra_instructions_with_explicit_primary(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn()
        fn_name = fn.metadata.name
        primary = ModelEndpointInstruction(name=fn_name)
        extra = [{"name": fn_name}]
        fn.setup_model_monitoring(
            general_model_endpoint_instructions=primary,
            extra_model_endpoint_instructions=extra,
        )

        instructions = fn.spec.model_endpoints_instructions
        assert len(instructions) == 2
        assert all(i.name == fn_name for i in instructions)
        assert fn.spec.track_models is True

    def test_returns_self_for_chaining(self):
        fn = self._nuclio_fn()
        result = fn.setup_model_monitoring()
        assert result is fn

    def test_setup_model_monitoring_warns_on_override(self):
        import warnings

        fn = self._nuclio_fn()
        fn.setup_model_monitoring()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn.setup_model_monitoring()
        assert len(w) == 1
        assert "overridden" in str(w[0].message).lower()

    def test_extra_instructions_mixed_types_raises(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn()
        mixed = [
            ModelEndpointInstruction(name="ep-obj"),
            {"name": "ep-dict"},
        ]
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="mix"):
            fn.setup_model_monitoring(extra_model_endpoint_instructions=mixed)

    def test_function_name_provided_raises(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        # Providing function_name is rejected, even when it matches metadata.name.
        instruction = ModelEndpointInstruction(name="my-ep", function_name="my-fn")
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="function_name must not be set",
        ):
            fn.setup_model_monitoring(general_model_endpoint_instructions=instruction)

    def test_function_tag_provided_raises(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        fn.metadata.tag = "v1"
        # Providing function_tag is rejected, even when it matches metadata.tag.
        instruction = ModelEndpointInstruction(name="my-ep", function_tag="v1")
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="function_tag must not be set",
        ):
            fn.setup_model_monitoring(general_model_endpoint_instructions=instruction)

    def test_extra_instructions_function_name_provided_raises(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        extra = [ModelEndpointInstruction(name="my-ep", function_name="my-fn")]
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="function_name must not be set",
        ):
            fn.setup_model_monitoring(extra_model_endpoint_instructions=extra)

    def test_extra_instructions_function_tag_provided_raises(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        fn.metadata.tag = "v1"
        extra = [ModelEndpointInstruction(name="my-ep", function_tag="v1")]
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="function_tag must not be set",
        ):
            fn.setup_model_monitoring(extra_model_endpoint_instructions=extra)

    def test_no_function_identity_kept_none(self):
        # Reproduces ML-12727: omitting function_name/function_tag is the supported usage.
        # The instruction is stored as-is with None values; the deployment side derives them
        # from the function's metadata.
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        fn.metadata.tag = "v2"
        instruction = ModelEndpointInstruction(
            name="my-ep",
            input_schema=["age", "income"],
            output_schema=["approved"],
        )
        fn.setup_model_monitoring(general_model_endpoint_instructions=instruction)
        stored = fn.spec.model_endpoints_instructions[0]
        assert stored.name == "my-ep"
        assert stored.function_name is None
        assert stored.function_tag is None

    def test_extra_instructions_no_function_identity_kept_none(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        fn.metadata.tag = "v2"
        extra = [
            ModelEndpointInstruction(name="ep-a"),
            ModelEndpointInstruction(name="ep-b"),
        ]
        fn.setup_model_monitoring(extra_model_endpoint_instructions=extra)
        # primary default + 2 extras
        assert len(fn.spec.model_endpoints_instructions) == 3
        # The primary default still carries the function identity (set explicitly when
        # generated). Extras intentionally stay None — the deployment side fills them in.
        for instr in fn.spec.model_endpoints_instructions[1:]:
            assert instr.function_name is None
            assert instr.function_tag is None

    def test_function_name_provided_error_includes_endpoint(self):
        from mlrun.common.schemas.model_monitoring.model_endpoints import (
            ModelEndpointInstruction,
        )

        fn = self._nuclio_fn(name="my-fn")
        instruction = ModelEndpointInstruction(name="my-ep", function_name="anything")
        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError) as exc_info:
            fn.setup_model_monitoring(general_model_endpoint_instructions=instruction)
        assert "my-ep" in str(exc_info.value)

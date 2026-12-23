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

from collections.abc import Callable, Iterator
from unittest.mock import Mock, patch

import botocore.exceptions
import pytest

import mlrun.datastore
import mlrun.datastore.datastore_profile
import mlrun.datastore.google_cloud_storage
import mlrun.datastore.spark_utils
import mlrun.errors
import tests.datastore.spark_hadoop_fakes as spark_hadoop_fakes
from mlrun.datastore.s3 import S3Store, _BytesLikeStream


class TestS3StoreExceptionHandling:
    """Unit tests for S3Store exception handling logic.

    Tests specifically cover the exception handling in the S3Store.get() method,
    focusing on the conversion of NoSuchKey errors to FileNotFoundError.
    """

    @pytest.fixture
    @patch("boto3.resource")
    @patch("mlrun.datastore.s3.DataStore.__init__")
    @patch("mlrun.datastore.s3.S3Store._get_secret_or_env")
    def s3_store(
        self,
        mock_get_secret_or_env: Mock,
        mock_datastore_init: Mock,
        mock_boto3_resource: Mock,
    ) -> S3Store:
        """Create a real S3Store instance with mocked boto3 dependencies."""
        mock_datastore_init.return_value = None
        mock_get_secret_or_env.return_value = None  # No environment secrets

        # Create real S3Store instance
        s3_store = S3Store(
            parent=None, schema="s3", name="test", endpoint="test-bucket", secrets=None
        )

        # Manually set up required attributes that DataStore.__init__ would normally set
        s3_store._secrets = {}
        s3_store._parent = None
        s3_store.kind = "s3"
        s3_store.name = "test"
        s3_store.endpoint = "test-bucket"
        s3_store._filesystem = None

        # Mock required methods that might be called
        s3_store._get_parent_secret = Mock(return_value=None)
        s3_store._join = Mock(side_effect=lambda key: f"/{key}")
        s3_store._sanitize_options = Mock(side_effect=lambda x: x)

        # Mock the boto3 resource
        s3_store.s3 = mock_boto3_resource.return_value

        return s3_store

    @pytest.fixture
    def mock_s3_obj(self, s3_store: S3Store) -> Mock:
        """Create a mock S3 object for testing."""
        mock_obj = Mock()
        s3_store.s3.Object.return_value = mock_obj
        return mock_obj

    def test_get_handles_nosuchkey_error_raises_filenotfound(
        self, s3_store: S3Store, mock_s3_obj: Mock
    ) -> None:
        """Test that NoSuchKey error is converted to FileNotFoundError.

        Verifies that when AWS S3 returns a NoSuchKey error, the S3Store.get() method
        correctly converts it to a FileNotFoundError with proper S3 URI format and
        preserves the original exception as the cause.
        """
        # Create a mock ClientError with NoSuchKey error code
        error_response = {
            "Error": {
                "Code": "NoSuchKey",
                "Message": "The specified key does not exist.",
            }
        }
        client_error = botocore.exceptions.ClientError(
            error_response=error_response, operation_name="GetObject"
        )

        # Mock the object.get() method to raise the ClientError
        mock_s3_obj.get.side_effect = client_error

        # Test that FileNotFoundError is raised with correct message
        with pytest.raises(FileNotFoundError) as exc_info:
            s3_store.get("test-key")

        assert str(exc_info.value) == "s3://test-bucket/test-key"
        assert exc_info.value.__cause__ is client_error

    def test_get_handles_nosuchkey_error_with_size_and_offset_raises_filenotfound(
        self, s3_store: S3Store, mock_s3_obj: Mock
    ) -> None:
        """Test that NoSuchKey error is converted to FileNotFoundError when using range requests.

        Verifies that partial read requests (with size and offset) also properly handle
        NoSuchKey errors and that the Range header is correctly set.
        """
        # Create a mock ClientError with NoSuchKey error code
        error_response = {
            "Error": {
                "Code": "NoSuchKey",
                "Message": "The specified key does not exist.",
            }
        }
        client_error = botocore.exceptions.ClientError(
            error_response=error_response, operation_name="GetObject"
        )

        # Mock the object.get() method to raise the ClientError
        mock_s3_obj.get.side_effect = client_error

        # Test that FileNotFoundError is raised with size and offset parameters
        with pytest.raises(FileNotFoundError) as exc_info:
            s3_store.get("test-key", size=100, offset=50)

        assert str(exc_info.value) == "s3://test-bucket/test-key"
        assert exc_info.value.__cause__ is client_error

        # Verify that get() was called with Range parameter
        mock_s3_obj.get.assert_called_once_with(Range="bytes=50-149")

    def test_get_reraises_other_client_errors(
        self, s3_store: S3Store, mock_s3_obj: Mock
    ) -> None:
        """Test that non-NoSuchKey ClientErrors are re-raised as-is.

        Ensures that other AWS errors (like AccessDenied) are not converted to
        FileNotFoundError but are passed through unchanged.
        """
        # Create a mock ClientError with a different error code
        error_response = {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}}
        client_error = botocore.exceptions.ClientError(
            error_response=error_response, operation_name="GetObject"
        )

        # Mock the object.get() method to raise the ClientError
        mock_s3_obj.get.side_effect = client_error

        # Test that the original ClientError is re-raised
        with pytest.raises(botocore.exceptions.ClientError) as exc_info:
            s3_store.get("test-key")

        assert exc_info.value is client_error

    def test_get_success_without_size_offset(
        self, s3_store: S3Store, mock_s3_obj: Mock
    ) -> None:
        """Test successful get operation without size and offset.

        Verifies the happy path where S3 returns data successfully for a full object read.
        """
        # Mock successful response
        mock_body = Mock()
        mock_body.read.return_value = b"test data"
        mock_s3_obj.get.return_value = {"Body": mock_body}

        result = s3_store.get("test-key")

        assert result == b"test data"
        mock_s3_obj.get.assert_called_once_with()

    def test_get_success_with_size_and_offset(
        self, s3_store: S3Store, mock_s3_obj: Mock
    ) -> None:
        """Test successful get operation with size and offset.

        Verifies that partial read requests work correctly and generate proper Range headers.
        """
        # Mock successful response
        mock_body = Mock()
        mock_body.read.return_value = b"partial data"
        mock_s3_obj.get.return_value = {"Body": mock_body}

        result = s3_store.get("test-key", size=100, offset=50)

        assert result == b"partial data"
        mock_s3_obj.get.assert_called_once_with(Range="bytes=50-149")

    def test_get_success_with_offset_only(
        self, s3_store: S3Store, mock_s3_obj: Mock
    ) -> None:
        """Test successful get operation with offset only.

        Verifies that reads from a specific offset to end-of-file work correctly.
        """
        # Mock successful response
        mock_body = Mock()
        mock_body.read.return_value = b"data from offset"
        mock_s3_obj.get.return_value = {"Body": mock_body}

        result = s3_store.get("test-key", offset=100)

        assert result == b"data from offset"
        mock_s3_obj.get.assert_called_once_with(Range="bytes=100-")

    def test_get_range_static_method(self) -> None:
        """Test the static get_range method used by get().

        Verifies that the Range header generation logic works correctly for various
        combinations of size and offset parameters.
        """
        # Test with size and offset
        range_header = S3Store.get_range(100, 50)
        assert range_header == "bytes=50-149"

        # Test with offset only (size=None)
        range_header = S3Store.get_range(None, 100)
        assert range_header == "bytes=100-"

        # Test with size=0 (should be treated as no size)
        range_header = S3Store.get_range(0, 50)
        assert range_header == "bytes=50-"

    def test_put_wiring(self, s3_store: S3Store) -> None:
        """Smoke test for put(): happy path + append/type guards.

        put() is otherwise only exercised by AWS-gated integration tests;
        this covers the upload_fileobj wiring, str->bytes encode, append
        guard, and type validation in CI without needing AWS credentials.
        """
        # Capture upload_fileobj args before the stream's `with` block closes it.
        captured: dict = {}

        # boto3's upload_fileobj passes `Config=` as a PascalCase kwarg
        # (AWS SDK convention), so the side-effect signature matches.
        def capture(fileobj, key, Config=None):  # noqa: N803
            captured["data"] = fileobj.read()
            captured["key"] = key
            captured["config"] = Config

        s3_store.s3.Bucket.return_value.upload_fileobj.side_effect = capture

        # bytes → upload_fileobj called with the right bucket, key, config, data
        s3_store.put("some/key", b"hello")
        s3_store.s3.Bucket.assert_called_with("test-bucket")
        assert captured == {
            "data": b"hello",
            "key": "some/key",
            "config": s3_store.config,
        }

        # str is encoded to bytes before upload
        s3_store.put("some/key", "world")
        assert captured["data"] == b"world"

        # append=True raises before touching upload_fileobj
        s3_store.s3.Bucket.return_value.upload_fileobj.reset_mock()
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="S3 does not support appending",
        ):
            s3_store.put("some/key", b"x", append=True)

        # wrong type → TypeError naming the data type and the backend
        with pytest.raises(
            TypeError, match="Unable to put a value of type int to S3Store"
        ):
            s3_store.put("some/key", 123)


class TestS3StoreAnonymousAccessFallback:
    """Tests for ML-11829: S3Store should use the AWS default credential chain
    (IAM roles, IRSA, etc.) when no explicit credentials are provided, and only
    fall back to anonymous access when no credentials are available at all.
    """

    @patch("mlrun.datastore.s3.S3Store._has_default_credentials", return_value=True)
    @patch("boto3.resource")
    @patch("mlrun.datastore.s3.DataStore.__init__", return_value=None)
    @patch("mlrun.datastore.s3.S3Store._get_secret_or_env", return_value=None)
    def test_no_anonymous_when_default_credentials_available(
        self,
        mock_get_secret: Mock,
        mock_init: Mock,
        mock_boto3_resource: Mock,
        mock_has_creds: Mock,
    ):
        """When IAM role or other default credentials exist, request signing stays enabled."""
        mock_resource = Mock()
        mock_boto3_resource.return_value = mock_resource

        S3Store(parent=None, schema="s3", name="test", endpoint="bucket")

        mock_resource.meta.client.meta.events.register.assert_not_called()

    @patch("mlrun.datastore.s3.S3Store._has_default_credentials", return_value=False)
    @patch("boto3.resource")
    @patch("mlrun.datastore.s3.DataStore.__init__", return_value=None)
    @patch("mlrun.datastore.s3.S3Store._get_secret_or_env", return_value=None)
    def test_anonymous_when_no_credentials_available(
        self,
        mock_get_secret: Mock,
        mock_init: Mock,
        mock_boto3_resource: Mock,
        mock_has_creds: Mock,
    ):
        """When no credentials are available at all, falls back to anonymous access."""
        mock_resource = Mock()
        mock_boto3_resource.return_value = mock_resource

        S3Store(parent=None, schema="s3", name="test", endpoint="bucket")

        mock_resource.meta.client.meta.events.register.assert_called_once()
        assert (
            mock_resource.meta.client.meta.events.register.call_args[0][0]
            == "choose-signer.s3.*"
        )


class TestS3StoreGetStorageOptions:
    """Tests for ML-13000: get_storage_options() (used by fsspec/s3fs, e.g. for
    context.log_dataset) must mirror __init__'s signing decision, so that default
    credentials (IAM roles, IRSA, etc.) are honored instead of forcing anonymous
    (unsigned) access, which fails against SSE-KMS encrypted buckets.
    """

    def test_not_anonymous_when_default_credentials_available(self) -> None:
        """When default credentials (e.g. IRSA on EKS) exist, storage options
        must not force anonymous access, even though no explicit AWS keys or
        S3_NON_ANONYMOUS were provided."""
        with (
            patch("mlrun.datastore.s3.DataStore.__init__", return_value=None),
            patch("mlrun.datastore.s3.S3Store._get_secret_or_env", return_value=None),
            patch("boto3.resource"),
            patch(
                "mlrun.datastore.s3.S3Store._has_default_credentials",
                return_value=True,
            ),
        ):
            store = S3Store(parent=None, schema="s3", name="test", endpoint="bucket")
            store._sanitize_options = Mock(side_effect=lambda x: x)

            storage_options = store.get_storage_options()

        assert storage_options["anon"] is False

    def test_anonymous_when_no_credentials_available(self) -> None:
        """When no credentials are available through any provider, storage
        options fall back to anonymous access."""
        with (
            patch("mlrun.datastore.s3.DataStore.__init__", return_value=None),
            patch("mlrun.datastore.s3.S3Store._get_secret_or_env", return_value=None),
            patch("boto3.resource"),
            patch(
                "mlrun.datastore.s3.S3Store._has_default_credentials",
                return_value=False,
            ),
        ):
            store = S3Store(parent=None, schema="s3", name="test", endpoint="bucket")
            store._sanitize_options = Mock(side_effect=lambda x: x)

            storage_options = store.get_storage_options()

        assert storage_options["anon"] is True


class TestS3StoreGetSparkOptions:
    """Tests for ML-13206: Spark options for S3 targets and sources carry the endpoint
    URL of a datastore profile, and never promote an ambient (env) or run-wide (store
    manager) endpoint to an explicit Spark option.
    """

    bucket = "ml-13206-bucket"
    endpoint_url = "https://s3.us-east-2.amazonaws.com/"
    ambient_endpoint_url = "http://minio.ambient.example:9000"
    run_wide_endpoint_url = "http://minio.run-wide.example:9000"

    @pytest.fixture(autouse=True)
    def isolated_store_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # plain s3:// stores are cached in the shared store manager, and its secrets
        # are never cleared, so start each test from an empty cache and secrets
        monkeypatch.setattr(mlrun.datastore.store_manager, "_stores", {})
        monkeypatch.setattr(mlrun.datastore.store_manager, "_secrets", {})

    @pytest.fixture
    def profile_url(self) -> Iterator[str]:
        profile_name = "ml_13206_s3_prof"
        profile = mlrun.datastore.datastore_profile.DatastoreProfileS3(
            name=profile_name,
            access_key_id="placeholder-key-id",
            secret_key="placeholder-secret",
            bucket=self.bucket,
            endpoint_url=self.endpoint_url,
        )
        mlrun.datastore.datastore_profile.register_temporary_client_datastore_profile(
            profile
        )
        yield f"ds://{profile_name}"
        mlrun.datastore.datastore_profile.remove_temporary_client_datastore_profile(
            profile_name
        )

    @pytest.mark.parametrize(
        "spark_options_getter",
        [
            lambda url: mlrun.datastore.ParquetTarget(
                path=f"{url}/some/dir"
            ).get_spark_options(),
            lambda url: mlrun.datastore.CSVTarget(
                path=f"{url}/some/file.csv"
            ).get_spark_options(),
            lambda url: mlrun.datastore.ParquetSource(
                path=f"{url}/some/file.parquet"
            ).get_spark_options(),
            lambda url: mlrun.datastore.CSVSource(
                path=f"{url}/some/file.csv"
            ).get_spark_options(),
        ],
        ids=["parquet_target", "csv_target", "parquet_source", "csv_source"],
    )
    def test_profile_endpoint_url_in_spark_options(
        self,
        monkeypatch: pytest.MonkeyPatch,
        profile_url: str,
        spark_options_getter: Callable[[str], dict],
    ) -> None:
        monkeypatch.setenv("AWS_ENDPOINT_URL_S3", self.ambient_endpoint_url)
        monkeypatch.setitem(
            mlrun.datastore.store_manager._secrets,
            "AWS_ENDPOINT_URL_S3",
            self.run_wide_endpoint_url,
        )

        spark_options = spark_options_getter(profile_url)

        bucket_prefix = f"spark.hadoop.fs.s3a.bucket.{self.bucket}"
        assert spark_options[f"{bucket_prefix}.access.key"] == "placeholder-key-id"
        assert spark_options[f"{bucket_prefix}.secret.key"] == "placeholder-secret"
        assert spark_options.get(f"{bucket_prefix}.endpoint") == self.endpoint_url
        assert "spark.hadoop.fs.s3a.endpoint" not in spark_options

    def test_no_endpoint_option_from_ambient_env_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_ENDPOINT_URL_S3", self.ambient_endpoint_url)

        spark_options = self._get_plain_s3_spark_options(monkeypatch=monkeypatch)

        self._assert_keys_without_endpoint(spark_options=spark_options)

    def test_no_endpoint_option_from_store_manager_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
        monkeypatch.setitem(
            mlrun.datastore.store_manager._secrets,
            "AWS_ENDPOINT_URL_S3",
            self.run_wide_endpoint_url,
        )

        spark_options = self._get_plain_s3_spark_options(monkeypatch=monkeypatch)

        self._assert_keys_without_endpoint(spark_options=spark_options)

    def test_no_endpoint_option_without_endpoint_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)

        spark_options = self._get_plain_s3_spark_options(monkeypatch=monkeypatch)

        self._assert_keys_without_endpoint(spark_options=spark_options)

    def _get_plain_s3_spark_options(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "placeholder-key-id")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "placeholder-secret")
        return mlrun.datastore.ParquetTarget(
            path=f"s3://{self.bucket}/some/dir"
        ).get_spark_options()

    def _assert_keys_without_endpoint(self, spark_options: dict) -> None:
        bucket_prefix = f"spark.hadoop.fs.s3a.bucket.{self.bucket}"
        assert spark_options[f"{bucket_prefix}.access.key"] == "placeholder-key-id"
        assert spark_options[f"{bucket_prefix}.secret.key"] == "placeholder-secret"
        assert not [key for key in spark_options if key.endswith(".endpoint")]


class TestSparkSessionUpdateHadoopOptionsConflicts:
    """Tests for the conflict check of spark_session_update_hadoop_options: an S3A
    endpoint that differs from the preset value only by one trailing slash at the
    service root keeps the preset value, and any other difference still conflicts.
    """

    bucket_endpoint_key = "fs.s3a.bucket.ml-13206-bucket.endpoint"
    global_endpoint_key = "fs.s3a.endpoint"

    @pytest.mark.parametrize(
        "key", [bucket_endpoint_key, global_endpoint_key], ids=["bucket", "global"]
    )
    @pytest.mark.parametrize(
        "preset_value, new_value",
        [
            (
                "https://s3.us-east-2.amazonaws.com",
                "https://s3.us-east-2.amazonaws.com/",
            ),
            (
                "https://s3.us-east-2.amazonaws.com/",
                "https://s3.us-east-2.amazonaws.com",
            ),
            ("http://minio.example:9000", "http://minio.example:9000/"),
        ],
        ids=["new_has_slash", "preset_has_slash", "http_with_port"],
    )
    def test_root_trailing_slash_keeps_preset_endpoint(
        self, key: str, preset_value: str, new_value: str
    ) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={key: preset_value}
        )

        non_hadoop_options = (
            mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options={f"spark.hadoop.{key}": new_value, "other": "value"},
            )
        )

        assert non_hadoop_options == {"other": "value"}
        assert hadoop_conf.conf == {key: preset_value}
        assert hadoop_conf.set_keys == []

    @pytest.mark.parametrize(
        "key, preset_value, new_value",
        [
            (
                bucket_endpoint_key,
                "https://s3.us-east-2.amazonaws.com",
                "https://s3.us-west-1.amazonaws.com/",
            ),
            (
                bucket_endpoint_key,
                "https://host.example/path",
                "https://host.example/path/",
            ),
            (
                global_endpoint_key,
                "https://host.example/path/",
                "https://host.example/path",
            ),
            (bucket_endpoint_key, "https://host.example", "https://host.example//"),
            (bucket_endpoint_key, "http://host.example", "https://host.example/"),
            (
                bucket_endpoint_key,
                "https://host.example?a=b",
                "https://host.example?a=b/",
            ),
            (bucket_endpoint_key, "https://host.example#a", "https://host.example#a/"),
            (bucket_endpoint_key, "host.example", "host.example/"),
            ("fs.oss.endpoint", "https://host.example", "https://host.example/"),
            (
                "fs.s3a.bucket.ml-13206-bucket.assumed.role.sts.endpoint",
                "https://host.example",
                "https://host.example/",
            ),
            (
                "fs.s3a.bucket.ml-13206-bucket.access.key",
                "https://host.example",
                "https://host.example/",
            ),
        ],
        ids=[
            "different_host",
            "non_root_path_new_has_slash",
            "non_root_path_preset_has_slash",
            "double_slash",
            "different_scheme",
            "query",
            "fragment",
            "no_scheme",
            "other_connector_endpoint",
            "s3a_non_bucket_endpoint_key",
            "s3a_non_endpoint_key",
        ],
    )
    def test_other_differences_still_conflict(
        self, key: str, preset_value: str, new_value: str
    ) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={key: preset_value}
        )

        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="conflict"):
            mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options={f"spark.hadoop.{key}": new_value},
            )
        assert hadoop_conf.conf == {key: preset_value}

    def test_identical_and_unset_endpoints_are_set(self) -> None:
        endpoint_url = "https://s3.us-east-2.amazonaws.com/"
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={self.bucket_endpoint_key: endpoint_url}
        )

        mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
            session=_FakeSparkSession(hadoop_conf=hadoop_conf),
            spark_options={
                f"spark.hadoop.{self.bucket_endpoint_key}": endpoint_url,
                f"spark.hadoop.{self.global_endpoint_key}": endpoint_url,
            },
        )

        assert hadoop_conf.conf == {
            self.bucket_endpoint_key: endpoint_url,
            self.global_endpoint_key: endpoint_url,
        }
        assert hadoop_conf.set_keys == [
            self.bucket_endpoint_key,
            self.global_endpoint_key,
        ]

    def test_conflict_after_credentials_sets_nothing(self) -> None:
        bucket_prefix = "fs.s3a.bucket.ml-13206-bucket"
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={self.bucket_endpoint_key: "https://host.example"}
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options={
                    f"spark.hadoop.{bucket_prefix}.access.key": "placeholder-key-id",
                    f"spark.hadoop.{bucket_prefix}.secret.key": "placeholder-secret",
                    f"spark.hadoop.{self.bucket_endpoint_key}": "https://other.example",
                },
            )
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == {self.bucket_endpoint_key: "https://host.example"}

    def test_update_returns_non_hadoop_options_unchanged(self) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf={})
        non_hadoop_options = {
            "path": "s3a://ml-13206-bucket/some/dir",
            "format": "parquet",
            "partitionBy": ["year", "month"],
        }

        result = mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
            session=_FakeSparkSession(hadoop_conf=hadoop_conf),
            spark_options={
                **non_hadoop_options,
                f"spark.hadoop.{self.bucket_endpoint_key}": "https://host.example",
            },
        )

        assert result == non_hadoop_options
        assert hadoop_conf.conf == {self.bucket_endpoint_key: "https://host.example"}


class TestValidateHadoopOptions:
    """Tests for validate_hadoop_options: it checks several Spark option dicts in order, as if
    each were applied after the previous ones, by replaying them on a copy of the session's
    Hadoop configuration, without changing the session.
    """

    bucket_endpoint_key = "fs.s3a.bucket.ml-13206-bucket.endpoint"
    access_key_key = "fs.s3a.bucket.ml-13206-bucket.access.key"
    other_bucket_endpoint_key = "fs.s3a.bucket.ml-13206-other-bucket.endpoint"

    def test_conflict_with_value_of_earlier_options(self) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf={})

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.validate_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options_list=[
                    {
                        f"spark.hadoop.{self.access_key_key}": "placeholder-key-id",
                        f"spark.hadoop.{self.bucket_endpoint_key}": "https://host.example",
                    },
                    {
                        f"spark.hadoop.{self.bucket_endpoint_key}": "https://other.example"
                    },
                ],
            )
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == {}

    def test_conflict_with_preset_value(self) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={self.access_key_key: "preset-key-id"}
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.access_key_key}",
        ):
            mlrun.datastore.spark_utils.validate_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options_list=[
                    {f"spark.hadoop.{self.access_key_key}": "placeholder-key-id"}
                ],
            )
        assert hadoop_conf.set_keys == []

    @pytest.mark.parametrize(
        "preset_conf, endpoint_values",
        [
            ({}, ["https://host.example", "https://host.example"]),
            (
                {bucket_endpoint_key: "https://host.example"},
                ["https://host.example/", "https://host.example/"],
            ),
            ({}, ["https://host.example", "https://host.example/"]),
        ],
        ids=["repeated_value", "preset_root_slash", "earlier_root_slash"],
    )
    def test_compatible_options_pass_without_set(
        self, preset_conf: dict[str, str], endpoint_values: list[str]
    ) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)

        mlrun.datastore.spark_utils.validate_hadoop_options(
            session=_FakeSparkSession(hadoop_conf=hadoop_conf),
            spark_options_list=[
                {
                    f"spark.hadoop.{self.bucket_endpoint_key}": endpoint_value,
                    f"spark.hadoop.{self.access_key_key}": "placeholder-key-id",
                }
                for endpoint_value in endpoint_values
            ],
        )

        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == preset_conf

    def test_replays_options_on_one_copy_of_the_session_conf(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf={})
        session = _FakeSparkSession(hadoop_conf=hadoop_conf)
        conf_copies = _record_conf_copies(session=session, monkeypatch=monkeypatch)

        mlrun.datastore.spark_utils.validate_hadoop_options(
            session=session,
            spark_options_list=[
                {
                    f"spark.hadoop.{self.access_key_key}": "placeholder-key-id",
                    "path": "s3a://ml-13206-bucket/some/dir",
                },
                {f"spark.hadoop.{self.bucket_endpoint_key}": "https://host.example"},
            ],
        )

        assert [conf_copy.set_keys for conf_copy in conf_copies] == [
            [self.access_key_key, self.bucket_endpoint_key]
        ]
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == {}

    def test_options_without_hadoop_keys_dont_copy_the_conf(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session = _FakeSparkSession(
            hadoop_conf=spark_hadoop_fakes.FakeHadoopConfiguration(conf={})
        )
        conf_copies = _record_conf_copies(session=session, monkeypatch=monkeypatch)

        mlrun.datastore.spark_utils.validate_hadoop_options(
            session=session,
            spark_options_list=[{"path": "s3a://ml-13206-bucket/some/dir"}, {}],
        )

        assert conf_copies == []

    def test_empty_referenced_value_is_substituted(self) -> None:
        # the second bucket's preset endpoint references the first bucket's, preset to ""
        preset_conf = {
            self.bucket_endpoint_key: "",
            self.other_bucket_endpoint_key: f"${{{self.bucket_endpoint_key}}}",
        }
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.other_bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.validate_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options_list=[
                    {f"spark.hadoop.{self.bucket_endpoint_key}": "https://a.example"},
                    {
                        f"spark.hadoop.{self.other_bucket_endpoint_key}": "https://b.example"
                    },
                ],
            )
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == preset_conf

    def test_referenced_value_set_in_the_same_options_is_checked_before_it(
        self,
    ) -> None:
        # each dict is checked as a whole before its values are set, as when it's applied, so a
        # reference to a key set by the same dict still resolves to the preset ""
        preset_conf = {
            self.bucket_endpoint_key: "",
            self.other_bucket_endpoint_key: f"${{{self.bucket_endpoint_key}}}",
        }
        spark_options = {
            f"spark.hadoop.{self.bucket_endpoint_key}": "https://a.example",
            f"spark.hadoop.{self.other_bucket_endpoint_key}": "https://b.example",
        }
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)
        session = _FakeSparkSession(hadoop_conf=hadoop_conf)

        mlrun.datastore.spark_utils.validate_hadoop_options(
            session=session, spark_options_list=[spark_options]
        )
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == preset_conf

        mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
            session, spark_options
        )
        assert hadoop_conf.set_keys == [
            self.bucket_endpoint_key,
            self.other_bucket_endpoint_key,
        ]

    def test_unset_referenced_value_with_equal_values_passes(self) -> None:
        # the reference is unbound in the session, and bound to the same value by the first dict
        preset_conf = {
            self.other_bucket_endpoint_key: f"${{{self.bucket_endpoint_key}}}"
        }
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)

        mlrun.datastore.spark_utils.validate_hadoop_options(
            session=_FakeSparkSession(hadoop_conf=hadoop_conf),
            spark_options_list=[
                {f"spark.hadoop.{self.bucket_endpoint_key}": "https://same.example"},
                {
                    f"spark.hadoop.{self.other_bucket_endpoint_key}": "https://same.example"
                },
            ],
        )

        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == preset_conf

    def test_non_s3a_value_of_earlier_options_is_substituted(self) -> None:
        # an ordinary non-S3A Hadoop property set by the first dict is referenced by an S3A preset
        custom_key = "ml13206.custom.endpoint"
        preset_conf = {
            custom_key: "",
            self.bucket_endpoint_key: f"${{{custom_key}}}",
        }
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)
        spark_options_list = [
            {f"spark.hadoop.{custom_key}": "https://a.example"},
            {f"spark.hadoop.{self.bucket_endpoint_key}": "https://b.example"},
        ]

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.validate_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options_list=spark_options_list,
            )
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == preset_conf

        # applying the same options in the same order fails on the same key
        applied_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)
        applied_session = _FakeSparkSession(hadoop_conf=applied_conf)
        mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
            session=applied_session, spark_options=spark_options_list[0]
        )
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
                session=applied_session, spark_options=spark_options_list[1]
            )

    def test_gcs_marker_options_check_s3a_keys(self) -> None:
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={self.bucket_endpoint_key: "https://host.example"}
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.validate_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options_list=[
                    {
                        mlrun.datastore.spark_utils.GCS_SERVICE_ACCOUNT_OPTION: {
                            "type": "service_account"
                        },
                        f"spark.hadoop.{self.bucket_endpoint_key}": "https://other.example",
                    }
                ],
            )
        assert hadoop_conf.set_keys == []

    def test_gcs_marker_options_ignore_gcs_auth_and_non_hadoop_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gcs_key = "fs.gs.auth.service.account.private.key"
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(
            conf={gcs_key: "preset-value"}
        )
        apply_credentials = Mock()
        monkeypatch.setattr(
            mlrun.datastore.google_cloud_storage,
            "apply_spark_session_credentials",
            apply_credentials,
        )

        mlrun.datastore.spark_utils.validate_hadoop_options(
            session=_FakeSparkSession(hadoop_conf=hadoop_conf),
            spark_options_list=[
                {
                    mlrun.datastore.spark_utils.GCS_SERVICE_ACCOUNT_OPTION: {
                        "type": "service_account"
                    },
                    f"spark.hadoop.{gcs_key}": "other-value",
                    "path": "gs://ml-13206-bucket/some/dir",
                }
            ],
        )

        apply_credentials.assert_not_called()
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == {gcs_key: "preset-value"}

    def test_gcs_marker_options_replay_gcs_project_id(self) -> None:
        project_id_key = "fs.gs.project.id"
        preset_conf = {
            project_id_key: "",
            self.bucket_endpoint_key: f"${{{project_id_key}}}",
        }
        hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset_conf)

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=f"spark.hadoop.{self.bucket_endpoint_key}",
        ):
            mlrun.datastore.spark_utils.validate_hadoop_options(
                session=_FakeSparkSession(hadoop_conf=hadoop_conf),
                spark_options_list=[
                    {
                        mlrun.datastore.spark_utils.GCS_SERVICE_ACCOUNT_OPTION: {
                            "type": "service_account"
                        },
                        f"spark.hadoop.{project_id_key}": "ml-13206-project",
                    },
                    {f"spark.hadoop.{self.bucket_endpoint_key}": "https://b.example"},
                ],
            )
        assert hadoop_conf.set_keys == []
        assert hadoop_conf.conf == preset_conf


class _FakeSparkSession:
    def __init__(self, hadoop_conf: spark_hadoop_fakes.FakeHadoopConfiguration) -> None:
        self.sparkContext = spark_hadoop_fakes.make_spark_context(
            hadoop_conf=hadoop_conf
        )


def _record_conf_copies(
    session: _FakeSparkSession, monkeypatch: pytest.MonkeyPatch
) -> list[spark_hadoop_fakes.FakeHadoopConfiguration]:
    conf_copies = []

    def copy_conf(other):
        conf_copy = spark_hadoop_fakes.FakeHadoopConfiguration(conf=other)
        conf_copies.append(conf_copy)
        return conf_copy

    monkeypatch.setattr(
        session.sparkContext._jvm.org.apache.hadoop.conf, "Configuration", copy_conf
    )
    return conf_copies


def test_bytes_like_stream_lifecycle():
    """Smoke test for _BytesLikeStream: read, seek, memoryview pin, close release."""
    data = bytearray(b"hello world")
    stream = _BytesLikeStream(data)

    assert stream.readable() and stream.seekable()

    buf = bytearray(5)
    assert stream.readinto(buf) == 5
    assert bytes(buf) == b"hello"

    stream.seek(6)
    assert stream.readinto(buf) == 5
    assert bytes(buf) == b"world"

    # memoryview keeps the bytearray pinned until close()
    with pytest.raises(BufferError):
        data.append(ord("!"))
    stream.close()
    data.append(ord("!"))
    assert bytes(data) == b"hello world!"

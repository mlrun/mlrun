# Copyright 2024 Iguazio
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
import logging
import pathlib
import stat
import sys
import tempfile
import types
import uuid
from collections.abc import Callable, Iterator
from unittest.mock import MagicMock

import google.auth.credentials
import google.auth.exceptions
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

import mlrun.datastore
import mlrun.datastore.datastore_profile
import mlrun.datastore.google_cloud_storage
import mlrun.datastore.spark_utils
import mlrun.errors
from mlrun.datastore.google_cloud_storage import GoogleCloudStorageStore


def test_get_storage_options():
    st = GoogleCloudStorageStore(parent="parent", schema="schema", name="name")

    st._get_secret_or_env = MagicMock(return_value=None)
    use_listings_cache_dict = {"use_listings_cache": False}
    assert st.get_storage_options() == {**use_listings_cache_dict}

    st = GoogleCloudStorageStore(parent="parent", schema="schema", name="name")
    st._get_secret_or_env = MagicMock(
        return_value='{"key1": "value1", "key2": "value2"}'
    )
    assert st.get_storage_options() == {
        "token": {"key1": "value1", "key2": "value2"},
        **use_listings_cache_dict,
    }

    st = GoogleCloudStorageStore(parent="parent", schema="schema", name="name")
    st._get_secret_or_env = MagicMock(return_value="/path/to/gcs_credentials_file")
    assert st.get_storage_options() == {
        "token": "/path/to/gcs_credentials_file",
        **use_listings_cache_dict,
    }

    st = GoogleCloudStorageStore(parent="parent", schema="schema", name="name")
    st._get_secret_or_env = MagicMock(
        return_value={"token": {"key1": "value1", "key2": "value2"}}
    )
    assert st.get_storage_options() == {
        "token": {"token": {"key1": "value1", "key2": "value2"}},
        **use_listings_cache_dict,
    }


def _store_with_mock_client(endpoint="data", signed_url="https://signed"):
    store = GoogleCloudStorageStore(
        parent="parent", schema="gcs", name="name", endpoint=endpoint
    )
    blob = MagicMock()
    blob.generate_signed_url.return_value = signed_url
    client = MagicMock()
    client.bucket.return_value.blob.return_value = blob
    store._storage_client = client
    return store, client, blob


def test_read_only_url_signs_blob():
    store, client, blob = _store_with_mock_client()
    url = store.get_read_only_https_url("/projects/x/src.tar.gz")
    assert url == "https://signed"
    client.bucket.assert_called_once_with("data")
    client.bucket.return_value.blob.assert_called_once_with("projects/x/src.tar.gz")
    kwargs = blob.generate_signed_url.call_args.kwargs
    assert kwargs["version"] == "v4"
    assert kwargs["method"] == "GET"


def test_read_only_url_no_bucket_raises():
    store, _, _ = _store_with_mock_client(endpoint="")
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        store.get_read_only_https_url("/src.tar.gz")


def test_read_only_url_signing_failure_wrapped():
    store, _, blob = _store_with_mock_client()
    blob.generate_signed_url.side_effect = Exception("no signer")
    with pytest.raises(
        mlrun.errors.MLRunRuntimeError,
        match="failed to create read-only GCS signed URL",
    ) as exc_info:
        store.get_read_only_https_url("/src.tar.gz")
    assert "no signer" in str(exc_info.value)


def test_read_only_url_missing_credentials_raises_client_error(monkeypatch):
    store = GoogleCloudStorageStore(
        parent="parent", schema="gcs", name="name", endpoint="data"
    )
    store._get_secret_or_env = MagicMock(return_value=None)
    monkeypatch.setattr(
        "google.auth.default",
        MagicMock(
            side_effect=google.auth.exceptions.DefaultCredentialsError("no ADC found")
        ),
    )
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="GCP_CREDENTIALS"):
        store.get_read_only_https_url("/src.tar.gz")


def test_storage_client_requests_iam_scope_for_adc_fallback(monkeypatch):
    # Remote signing requires the IAM scope in addition to GCS access.
    store = GoogleCloudStorageStore(
        parent="parent", schema="gcs", name="name", endpoint="data"
    )
    store._get_secret_or_env = MagicMock(return_value=None)
    mock_default = MagicMock(
        return_value=(MagicMock(spec=google.auth.credentials.Signing), None)
    )
    monkeypatch.setattr("google.auth.default", mock_default)
    monkeypatch.setattr("mlrun.datastore.google_cloud_storage.Client", MagicMock())

    _ = store.storage_client

    mock_default.assert_called_once()
    scopes = mock_default.call_args.kwargs["scopes"]
    assert scopes == [
        "https://www.googleapis.com/auth/devstorage.full_control",
        "https://www.googleapis.com/auth/iam",
    ]


class _FakeWorkloadIdentityCredentials:
    """Model relevant google.auth.compute_engine.Credentials behavior."""

    def __init__(self, service_account_email="default"):
        self.service_account_email = service_account_email
        self.token = None

    def refresh(self, request):
        self.token = "fake-access-token"
        if self.service_account_email == "default":
            self.service_account_email = "sa@project.iam.gserviceaccount.com"


class _FakeUserADCCredentials:
    """Model google.oauth2.credentials.Credentials without a service account."""

    token = None

    def refresh(self, request):
        self.token = "fake-access-token"


def test_read_only_url_signs_via_iam_for_workload_identity():
    store, client, blob = _store_with_mock_client()
    client._credentials = _FakeWorkloadIdentityCredentials()
    store.get_read_only_https_url("/src.tar.gz")
    kwargs = blob.generate_signed_url.call_args.kwargs
    assert kwargs["service_account_email"] == "sa@project.iam.gserviceaccount.com"
    assert kwargs["access_token"] == "fake-access-token"


def test_read_only_url_skips_iam_signing_for_explicit_credentials():
    store, client, blob = _store_with_mock_client()
    client._credentials = MagicMock(spec=google.auth.credentials.Signing)
    store.get_read_only_https_url("/src.tar.gz")
    kwargs = blob.generate_signed_url.call_args.kwargs
    assert "service_account_email" not in kwargs
    assert "access_token" not in kwargs


def test_read_only_url_requires_resolvable_service_account_for_iam_signing():
    store, client, blob = _store_with_mock_client()
    client._credentials = _FakeUserADCCredentials()
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="GCP_CREDENTIALS"):
        store.get_read_only_https_url("/src.tar.gz")


_APACHE_GCS_CONNECTOR = "org.apache.hadoop.fs.gs.GoogleHadoopFileSystem"
_LEGACY_GCS_CONNECTOR = "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem"
# the internal entry is part of the GCS store -> spark_utils contract, so it's pinned here
_INTERNAL_SERVICE_ACCOUNT_OPTION = "mlrun.internal.gcs.service_account"
_AUTH_TYPE_KEY = "fs.gs.auth.type"
_KEYFILE_KEY = "fs.gs.auth.service.account.json.keyfile"
_PROJECT_ID_KEY = "fs.gs.project.id"
_KEYFILE_AUTH_TYPE = "SERVICE_ACCOUNT_JSON_KEYFILE"
_CORE_DEFAULT_SOURCE = "core-default.xml"
_SPARK_HADOOP_SOURCE = "Set by Spark from keys starting with 'spark.hadoop'"
_LEGACY_AUTH_KEYS = (
    "google.cloud.auth.service.account.enable",
    "fs.gs.auth.service.account.email",
    "fs.gs.auth.service.account.private.key",
    "fs.gs.auth.service.account.private.key.id",
    "fs.gs.client.id",
)


class _FakeHadoopConfiguration:
    """Model org.apache.hadoop.conf.Configuration values and property sources: a 3-arg set
    records the given source, a 2-arg set (even of an equal value) records
    'programmatically'. Seeded like hadoop-gcp's core-default.xml."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, list[str]]] = {
            _AUTH_TYPE_KEY: ("COMPUTE_ENGINE", [_CORE_DEFAULT_SOURCE])
        }

    def get(self, key: str, default: str | None = None) -> str | None:
        entry = self._entries.get(key)
        return entry[0] if entry else default

    def set(self, key: str, value: str, source: str = "programmatically") -> None:
        self._entries[key] = (value, [source])

    def getPropertySources(self, key: str) -> list[str] | None:  # noqa: N802
        entry = self._entries.get(key)
        return list(entry[1]) if entry else None

    def snapshot(self) -> dict[str, tuple[str, list[str]]]:
        return {
            key: (value, list(sources))
            for key, (value, sources) in self._entries.items()
        }


class _FakeJavaClass:
    def __init__(self, name: str) -> None:
        self._name = name

    def getName(self) -> str:  # noqa: N802
        return self._name


class _FakeHadoopFileSystem:
    """Model the static org.apache.hadoop.fs.FileSystem.getFileSystemClass lookup."""

    def __init__(
        self, connector_class: str, lookup_error: Exception | None = None
    ) -> None:
        self.connector_class = connector_class
        self.lookup_error = lookup_error
        self.lookups: list[str] = []

    def getFileSystemClass(  # noqa: N802
        self, scheme: str, conf: _FakeHadoopConfiguration
    ) -> _FakeJavaClass:
        self.lookups.append(scheme)
        if self.lookup_error:
            raise self.lookup_error
        return _FakeJavaClass(self.connector_class)


class _FakeJavaSystem:
    def __init__(self, user_dir: str) -> None:
        self._properties = {"user.dir": user_dir}

    def getProperty(self, key: str) -> str | None:  # noqa: N802
        return self._properties.get(key)


class _FakeJvm:
    def __init__(self, file_system: _FakeHadoopFileSystem, system: _FakeJavaSystem):
        self.org = types.SimpleNamespace(
            apache=types.SimpleNamespace(
                hadoop=types.SimpleNamespace(
                    fs=types.SimpleNamespace(FileSystem=file_system)
                )
            )
        )
        self.java = types.SimpleNamespace(lang=types.SimpleNamespace(System=system))


class _FakeScalaSparkContext:
    def __init__(self, is_local: bool) -> None:
        self._is_local = is_local

    def isLocal(self) -> bool:  # noqa: N802
        return self._is_local


class _FakeJavaSparkContext:
    def __init__(self, hadoop_conf: _FakeHadoopConfiguration, is_local: bool) -> None:
        self._hadoop_conf = hadoop_conf
        self._sc = _FakeScalaSparkContext(is_local=is_local)

    def hadoopConfiguration(self) -> _FakeHadoopConfiguration:  # noqa: N802
        return self._hadoop_conf

    def sc(self) -> _FakeScalaSparkContext:
        return self._sc


class _FakeAddFileError(Exception):
    pass


class _FakeSparkContext:
    def __init__(
        self,
        application_id: str,
        hadoop_conf: _FakeHadoopConfiguration,
        file_system: _FakeHadoopFileSystem,
        user_dir: str,
        is_local: bool,
    ) -> None:
        self.applicationId = application_id
        self._jsc = _FakeJavaSparkContext(hadoop_conf=hadoop_conf, is_local=is_local)
        self._jvm = _FakeJvm(
            file_system=file_system, system=_FakeJavaSystem(user_dir=user_dir)
        )
        self.added_files: list[str] = []
        self.add_file_error: Exception | None = None

    def addFile(self, path: str) -> None:  # noqa: N802
        if self.add_file_error:
            raise self.add_file_error
        self.added_files.append(path)


class _FakeSparkSession:
    def __init__(self, spark_context: _FakeSparkContext) -> None:
        self.sparkContext = spark_context

    @property
    def hadoop_conf(self) -> _FakeHadoopConfiguration:
        return self.sparkContext._jsc.hadoopConfiguration()

    @property
    def file_system(self) -> _FakeHadoopFileSystem:
        return self.sparkContext._jvm.org.apache.hadoop.fs.FileSystem

    @property
    def is_local(self) -> bool:
        return self.sparkContext._jsc.sc().isLocal()


class _FakePy4JError(Exception):
    pass


def _synthetic_service_account_info(client_email: str) -> dict:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    return {
        "type": "service_account",
        "project_id": "ml-13207-project",
        "private_key_id": "0123456789abcdef0123456789abcdef01234567",
        "private_key": private_key_pem,
        "client_email": client_email,
        "client_id": "123456789012345678901",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
        "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/"
        "ml-13207%40ml-13207-project.iam.gserviceaccount.com",
        "universe_domain": "googleapis.com",
    }


def _legacy_auth_values(service_account_info: dict) -> dict[str, str]:
    """Hadoop keys (without 'spark.hadoop.') that MLRun sets today for gcs-connector 2.x."""
    return {
        "google.cloud.auth.service.account.enable": "true",
        "fs.gs.auth.service.account.email": service_account_info["client_email"],
        "fs.gs.auth.service.account.private.key": service_account_info["private_key"],
        "fs.gs.auth.service.account.private.key.id": service_account_info[
            "private_key_id"
        ],
        "fs.gs.client.id": service_account_info["client_id"],
    }


def _apply_spark_options(session: _FakeSparkSession, spark_options: dict) -> dict:
    return mlrun.datastore.spark_utils.spark_session_update_hadoop_options(
        session, spark_options
    )


def _parquet_source_options(url: str) -> dict:
    return mlrun.datastore.ParquetSource(
        path=f"{url}/some/file.parquet"
    ).get_spark_options()


def _parquet_target_options(url: str) -> dict:
    return mlrun.datastore.ParquetTarget(path=f"{url}/some/dir").get_spark_options()


_SPARK_OPTIONS_GETTERS = pytest.mark.parametrize(
    "spark_options_getter",
    [
        _parquet_target_options,
        lambda url: mlrun.datastore.CSVTarget(
            path=f"{url}/some/file.csv"
        ).get_spark_options(),
        _parquet_source_options,
        lambda url: mlrun.datastore.CSVSource(
            path=f"{url}/some/file.csv"
        ).get_spark_options(),
    ],
    ids=["parquet_target", "csv_target", "parquet_source", "csv_source"],
)


class TestGoogleCloudStorageSparkCredentials:
    """Spark reads and writes on GCS authenticate with the service account MLRun resolves
    (GCP_CREDENTIALS, then GOOGLE_APPLICATION_CREDENTIALS, from the env or a datastore
    profile). With Apache hadoop-gcp (Spark 4) MLRun installs a private keyfile on the
    session's Hadoop conf (and ships it to executors); with gcs-connector 2.x (Spark 3)
    it keeps today's inline keys.
    """

    bucket = "ml-13207-bucket"

    @pytest.fixture(autouse=True)
    def isolated_store_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # plain gs:// stores are cached in the shared store manager, and its secrets
        # are never cleared, so start each test from an empty cache and secrets
        monkeypatch.setattr(mlrun.datastore.store_manager, "_stores", {})
        monkeypatch.setattr(mlrun.datastore.store_manager, "_secrets", {})
        for key in ("GCP_CREDENTIALS", "GOOGLE_APPLICATION_CREDENTIALS"):
            monkeypatch.delenv(key, raising=False)

    @pytest.fixture(autouse=True)
    def isolated_keyfile_registry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        # every fake session also gets a unique applicationId, so isolation holds
        # even if the registry isn't reset
        monkeypatch.setattr(
            mlrun.datastore.google_cloud_storage,
            "_spark_keyfiles_by_application",
            {},
            raising=False,
        )
        # local-mode keyfiles go to a private temp dir: keep them under tmp_path
        local_tmp = tmp_path / "local-tmp"
        local_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(local_tmp))

    @pytest.fixture
    def driver_dir(self, tmp_path: pathlib.Path) -> pathlib.Path:
        driver_dir = tmp_path / "driver-cwd"
        driver_dir.mkdir()
        return driver_dir

    @pytest.fixture
    def make_session(
        self, driver_dir: pathlib.Path
    ) -> Callable[..., _FakeSparkSession]:
        def make_session(
            connector_class: str = _APACHE_GCS_CONNECTOR,
            is_local: bool = False,
            user_dir: pathlib.Path = driver_dir,
            lookup_error: Exception | None = None,
        ) -> _FakeSparkSession:
            return _FakeSparkSession(
                _FakeSparkContext(
                    application_id=f"spark-application-{uuid.uuid4().hex}",
                    hadoop_conf=_FakeHadoopConfiguration(),
                    file_system=_FakeHadoopFileSystem(
                        connector_class=connector_class, lookup_error=lookup_error
                    ),
                    user_dir=str(user_dir),
                    is_local=is_local,
                )
            )

        return make_session

    @pytest.fixture(scope="class")
    def service_account_info(self) -> dict:
        return _synthetic_service_account_info(
            client_email="ml-13207@ml-13207-project.iam.gserviceaccount.com"
        )

    @pytest.fixture(scope="class")
    def other_key_service_account_info(self) -> dict:
        # same project and email, a different private key
        return _synthetic_service_account_info(
            client_email="ml-13207@ml-13207-project.iam.gserviceaccount.com"
        )

    @pytest.fixture
    def env_credentials(
        self, monkeypatch: pytest.MonkeyPatch, service_account_info: dict
    ) -> None:
        monkeypatch.setenv("GCP_CREDENTIALS", json.dumps(service_account_info))

    @pytest.fixture
    def profile_url(self, service_account_info: dict) -> Iterator[str]:
        profile_name = "ml_13207_gcs_prof"
        profile = mlrun.datastore.datastore_profile.DatastoreProfileGCS(
            name=profile_name,
            gcp_credentials=service_account_info,
            bucket=self.bucket,
        )
        mlrun.datastore.datastore_profile.register_temporary_client_datastore_profile(
            profile
        )
        yield f"ds://{profile_name}"
        mlrun.datastore.datastore_profile.remove_temporary_client_datastore_profile(
            profile_name
        )

    @pytest.fixture(params=["gs", "ds"])
    def credentials_url(self, request: pytest.FixtureRequest) -> str:
        if request.param == "gs":
            request.getfixturevalue("env_credentials")
            return f"gs://{self.bucket}"
        return request.getfixturevalue("profile_url")

    @_SPARK_OPTIONS_GETTERS
    @pytest.mark.parametrize("is_local", [False, True], ids=["distributed", "local"])
    def test_service_account_keyfile_installed(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
        credentials_url: str,
        spark_options_getter: Callable[[str], dict],
        is_local: bool,
    ) -> None:
        session = make_session(is_local=is_local)

        options = _apply_spark_options(session, spark_options_getter(credentials_url))

        self._assert_keyfile_installed(
            session=session,
            driver_dir=driver_dir,
            service_account_info=service_account_info,
            returned_options=options,
        )

    def test_service_account_keyfile_from_credentials_file_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: pathlib.Path,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
    ) -> None:
        credentials_file = tmp_path / "service-account.json"
        credentials_file.write_text(json.dumps(service_account_info))
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials_file))
        session = make_session()

        options = _apply_spark_options(
            session, _parquet_source_options(f"gs://{self.bucket}")
        )

        self._assert_keyfile_installed(
            session=session,
            driver_dir=driver_dir,
            service_account_info=service_account_info,
            returned_options=options,
        )

    def test_gcp_credentials_take_precedence_over_credentials_file_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: pathlib.Path,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
    ) -> None:
        other_service_account_info = _synthetic_service_account_info(
            client_email="other@ml-13207-project.iam.gserviceaccount.com"
        )
        credentials_file = tmp_path / "other-service-account.json"
        credentials_file.write_text(json.dumps(other_service_account_info))
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials_file))
        monkeypatch.setenv("GCP_CREDENTIALS", json.dumps(service_account_info))
        session = make_session()

        options = _apply_spark_options(
            session, _parquet_source_options(f"gs://{self.bucket}")
        )

        self._assert_keyfile_installed(
            session=session,
            driver_dir=driver_dir,
            service_account_info=service_account_info,
            returned_options=options,
        )

    @pytest.mark.usefixtures("env_credentials")
    def test_same_credentials_for_source_and_target_share_one_keyfile(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
    ) -> None:
        session = make_session()
        url = f"gs://{self.bucket}"

        _apply_spark_options(session, _parquet_source_options(url))
        first_keyfile = session.hadoop_conf.get(_KEYFILE_KEY)
        _apply_spark_options(session, _parquet_target_options(url))

        assert first_keyfile
        assert session.hadoop_conf.get(_KEYFILE_KEY) == first_keyfile
        assert len(self._driver_keyfiles(driver_dir)) == 1
        assert session.sparkContext.added_files == [str(driver_dir / first_keyfile)]

    @pytest.mark.parametrize(
        "relabel_auth_type", [False, True], ids=["mlrun_label", "relabeled_2_arg_set"]
    )
    @pytest.mark.usefixtures("env_credentials")
    def test_different_credentials_after_install_raise(
        self,
        monkeypatch: pytest.MonkeyPatch,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        other_key_service_account_info: dict,
        relabel_auth_type: bool,
    ) -> None:
        session = make_session()
        url = f"gs://{self.bucket}"
        _apply_spark_options(session, _parquet_source_options(url))
        assert session.hadoop_conf.get(_AUTH_TYPE_KEY) == _KEYFILE_AUTH_TYPE
        if relabel_auth_type:
            # a later 2-arg set of the same value replaces the 'mlrun' source label
            session.hadoop_conf.set(_AUTH_TYPE_KEY, _KEYFILE_AUTH_TYPE)
        conf_before = session.hadoop_conf.snapshot()
        monkeypatch.setenv(
            "GCP_CREDENTIALS", json.dumps(other_key_service_account_info)
        )
        mlrun.datastore.store_manager._stores.clear()

        with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match=_KEYFILE_KEY):
            _apply_spark_options(session, _parquet_target_options(url))

        assert session.hadoop_conf.snapshot() == conf_before
        assert len(self._driver_keyfiles(driver_dir)) == 1
        assert len(session.sparkContext.added_files) == 1

    @pytest.mark.usefixtures("env_credentials")
    def test_new_spark_context_gets_its_own_keyfile(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
    ) -> None:
        url = f"gs://{self.bucket}"
        first_session = make_session()
        _apply_spark_options(first_session, _parquet_source_options(url))
        # a new SparkContext in the same driver process and working directory,
        # without the first one's files being cleaned up
        second_session = make_session()

        options = _apply_spark_options(second_session, _parquet_source_options(url))

        second_keyfile = self._assert_keyfile_installed(
            session=second_session,
            driver_dir=driver_dir,
            service_account_info=service_account_info,
            returned_options=options,
        )
        assert second_keyfile.name != first_session.hadoop_conf.get(_KEYFILE_KEY)
        assert len(self._driver_keyfiles(driver_dir)) == 2

    @pytest.mark.usefixtures("env_credentials")
    def test_project_id_conflict_raises_before_any_change(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
    ) -> None:
        session = make_session()
        session.hadoop_conf.set(_PROJECT_ID_KEY, "another-project")
        conf_before = session.hadoop_conf.snapshot()

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError, match=_PROJECT_ID_KEY
        ):
            _apply_spark_options(
                session, _parquet_source_options(f"gs://{self.bucket}")
            )

        assert session.hadoop_conf.snapshot() == conf_before
        assert self._driver_keyfiles(driver_dir) == []
        assert session.sparkContext.added_files == []

    @pytest.mark.usefixtures("env_credentials")
    def test_add_file_failure_leaves_no_trace_and_retry_works(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
    ) -> None:
        session = make_session()
        session.sparkContext.add_file_error = _FakeAddFileError("addFile failed")
        conf_before = session.hadoop_conf.snapshot()
        url = f"gs://{self.bucket}"

        with pytest.raises(_FakeAddFileError):
            _apply_spark_options(session, _parquet_source_options(url))

        assert session.hadoop_conf.snapshot() == conf_before
        assert self._driver_keyfiles(driver_dir) == []

        session.sparkContext.add_file_error = None
        options = _apply_spark_options(session, _parquet_source_options(url))
        self._assert_keyfile_installed(
            session=session,
            driver_dir=driver_dir,
            service_account_info=service_account_info,
            returned_options=options,
        )

    @pytest.mark.usefixtures("env_credentials")
    def test_unwritable_driver_dir_raises(
        self,
        tmp_path: pathlib.Path,
        make_session: Callable[..., _FakeSparkSession],
    ) -> None:
        # a missing directory is unwritable for any user, root included
        session = make_session(user_dir=tmp_path / "missing-driver-cwd")
        conf_before = session.hadoop_conf.snapshot()

        with pytest.raises(
            mlrun.errors.MLRunRuntimeError, match="driver working directory"
        ):
            _apply_spark_options(
                session, _parquet_source_options(f"gs://{self.bucket}")
            )

        assert session.hadoop_conf.snapshot() == conf_before
        assert session.sparkContext.added_files == []

    @pytest.mark.parametrize(
        "fallback_connector, expect_keyfile",
        [(_APACHE_GCS_CONNECTOR, True), (None, False)],
        ids=["fs_gs_impl_apache", "fs_gs_impl_unset"],
    )
    @pytest.mark.usefixtures("env_credentials")
    def test_connector_lookup_java_error_falls_back_to_fs_gs_impl(
        self,
        monkeypatch: pytest.MonkeyPatch,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
        fallback_connector: str | None,
        expect_keyfile: bool,
    ) -> None:
        # py4j isn't installed in the unit test env, model its error module
        py4j_protocol = types.ModuleType("py4j.protocol")
        py4j_protocol.Py4JError = _FakePy4JError
        py4j_package = types.ModuleType("py4j")
        py4j_package.protocol = py4j_protocol
        monkeypatch.setitem(sys.modules, "py4j", py4j_package)
        monkeypatch.setitem(sys.modules, "py4j.protocol", py4j_protocol)
        session = make_session(lookup_error=_FakePy4JError("no FileSystem for gs"))
        if fallback_connector:
            session.hadoop_conf.set("fs.gs.impl", fallback_connector)

        options = _apply_spark_options(
            session, _parquet_source_options(f"gs://{self.bucket}")
        )

        if expect_keyfile:
            self._assert_keyfile_installed(
                session=session,
                driver_dir=driver_dir,
                service_account_info=service_account_info,
                returned_options=options,
            )
        else:
            self._assert_legacy_auth(
                session=session,
                driver_dir=driver_dir,
                service_account_info=service_account_info,
                returned_options=options,
            )

    @pytest.mark.usefixtures("env_credentials")
    def test_connector_lookup_non_java_error_propagates(
        self, make_session: Callable[..., _FakeSparkSession]
    ) -> None:
        session = make_session(lookup_error=KeyError("not a JVM error"))

        with pytest.raises(KeyError, match="not a JVM error"):
            _apply_spark_options(
                session, _parquet_source_options(f"gs://{self.bucket}")
            )

    @_SPARK_OPTIONS_GETTERS
    @pytest.mark.usefixtures("env_credentials")
    def test_legacy_connector_gets_inline_keys_only(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
        spark_options_getter: Callable[[str], dict],
    ) -> None:
        session = make_session(connector_class=_LEGACY_GCS_CONNECTOR)

        options = _apply_spark_options(
            session, spark_options_getter(f"gs://{self.bucket}")
        )

        self._assert_legacy_auth(
            session=session,
            driver_dir=driver_dir,
            service_account_info=service_account_info,
            returned_options=options,
        )

    def test_no_credentials_sets_no_auth_and_skips_jvm_lookup(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
    ) -> None:
        session = make_session()
        conf_before = session.hadoop_conf.snapshot()

        options = _apply_spark_options(
            session, _parquet_source_options(f"gs://{self.bucket}")
        )

        assert session.hadoop_conf.snapshot() == conf_before
        assert session.file_system.lookups == []
        assert self._driver_keyfiles(driver_dir) == []
        assert _INTERNAL_SERVICE_ACCOUNT_OPTION not in options

    def test_non_gcs_options_skip_jvm_lookup(
        self, make_session: Callable[..., _FakeSparkSession]
    ) -> None:
        session = make_session()
        spark_options = {
            "spark.hadoop.fs.s3a.access.key": "access-key",
            "spark.hadoop.fs.s3a.secret.key": "secret-key",
            "spark.hadoop.fs.s3a.endpoint": "https://s3.example.com",
            "path": "s3a://bucket/some/file.parquet",
            "format": "parquet",
        }

        options = _apply_spark_options(session, dict(spark_options))

        assert options == {
            "path": "s3a://bucket/some/file.parquet",
            "format": "parquet",
        }
        assert session.hadoop_conf.get("fs.s3a.access.key") == "access-key"
        assert session.hadoop_conf.get("fs.s3a.secret.key") == "secret-key"
        assert session.hadoop_conf.get("fs.s3a.endpoint") == "https://s3.example.com"
        assert session.file_system.lookups == []

    @pytest.mark.parametrize(
        "env, url, conflicting_key",
        [
            (
                {
                    "AWS_ACCESS_KEY_ID": "new-access-key",
                    "AWS_SECRET_ACCESS_KEY": "new-secret-key",
                },
                "s3://ml-13207-s3-bucket",
                "fs.s3a.bucket.ml-13207-s3-bucket.access.key",
            ),
            (
                {
                    "GCP_CREDENTIALS": json.dumps(
                        {
                            "type": "authorized_user",
                            "client_id": "123456789012-new.apps.googleusercontent.com",
                            "client_secret": "user-client-secret",
                            "refresh_token": "user-refresh-token",
                        }
                    )
                },
                f"gs://{bucket}",
                "fs.gs.client.id",
            ),
        ],
        ids=["s3", "gcs_authorized_user"],
    )
    def test_conflicting_hadoop_option_without_service_account_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        make_session: Callable[..., _FakeSparkSession],
        env: dict[str, str],
        url: str,
        conflicting_key: str,
    ) -> None:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        session = make_session()
        session.hadoop_conf.set(conflicting_key, "existing-value")
        source = mlrun.datastore.ParquetSource(
            name="source", path=f"{url}/some/file.parquet"
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError, match="is in conflict"
        ):
            source.to_spark_df(session)

        assert session.hadoop_conf.get(conflicting_key) == "existing-value"
        assert session.file_system.lookups == []

    @pytest.mark.parametrize(
        "preset_auth",
        [
            {
                _AUTH_TYPE_KEY: (_KEYFILE_AUTH_TYPE, _SPARK_HADOOP_SOURCE),
                _KEYFILE_KEY: ("/etc/user-secrets/sa.json", _SPARK_HADOOP_SOURCE),
            },
            {_AUTH_TYPE_KEY: ("APPLICATION_DEFAULT", _SPARK_HADOOP_SOURCE)},
            # the connector default value, but set by the user (hadoop_conf / spark_conf)
            {_AUTH_TYPE_KEY: ("COMPUTE_ENGINE", "programmatically")},
            {_KEYFILE_KEY: ("/etc/user-secrets/sa.json", "programmatically")},
        ],
        ids=[
            "spark_hadoop_keyfile",
            "spark_hadoop_adc",
            "compute_engine_set_by_user",
            "keyfile_only",
        ],
    )
    @pytest.mark.usefixtures("env_credentials")
    def test_user_configured_auth_is_kept(
        self,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        service_account_info: dict,
        preset_auth: dict[str, tuple[str, str]],
    ) -> None:
        session = make_session()
        for key, (value, source) in preset_auth.items():
            session.hadoop_conf.set(key, value, source)
        auth_before = {
            key: (
                session.hadoop_conf.get(key),
                session.hadoop_conf.getPropertySources(key),
            )
            for key in (_AUTH_TYPE_KEY, _KEYFILE_KEY)
        }

        _apply_spark_options(session, _parquet_source_options(f"gs://{self.bucket}"))

        assert {
            key: (
                session.hadoop_conf.get(key),
                session.hadoop_conf.getPropertySources(key),
            )
            for key in (_AUTH_TYPE_KEY, _KEYFILE_KEY)
        } == auth_before
        assert self._driver_keyfiles(driver_dir) == []
        assert session.sparkContext.added_files == []
        assert (
            session.hadoop_conf.get(_PROJECT_ID_KEY)
            == service_account_info["project_id"]
        )

    @pytest.mark.parametrize(
        "credentials",
        [
            {
                "type": "authorized_user",
                "client_id": "123456789012-abc.apps.googleusercontent.com",
                "client_secret": "user-client-secret",
                "refresh_token": "user-refresh-token",
            },
            {
                "type": "external_account",
                "audience": "//iam.googleapis.com/projects/1/locations/global/"
                "workloadIdentityPools/pool/providers/provider",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "https://sts.googleapis.com/v1/token",
                "credential_source": {"file": "/var/run/secrets/token"},
            },
        ],
        ids=["authorized_user", "external_account"],
    )
    def test_non_service_account_credentials_keep_legacy_keys(
        self,
        monkeypatch: pytest.MonkeyPatch,
        make_session: Callable[..., _FakeSparkSession],
        driver_dir: pathlib.Path,
        credentials: dict,
    ) -> None:
        monkeypatch.setenv("GCP_CREDENTIALS", json.dumps(credentials))
        expected_hadoop_options = {
            "spark.hadoop.google.cloud.auth.service.account.enable": "true"
        }
        if "client_id" in credentials:
            expected_hadoop_options["spark.hadoop.fs.gs.client.id"] = credentials[
                "client_id"
            ]
        session = make_session()

        spark_options = _parquet_source_options(f"gs://{self.bucket}")
        assert self._hadoop_options(spark_options) == expected_hadoop_options
        assert _INTERNAL_SERVICE_ACCOUNT_OPTION not in spark_options
        _apply_spark_options(session, spark_options)

        assert session.hadoop_conf.get(_AUTH_TYPE_KEY) == "COMPUTE_ENGINE"
        assert session.hadoop_conf.get(_KEYFILE_KEY) is None
        assert session.file_system.lookups == []
        assert self._driver_keyfiles(driver_dir) == []

    @pytest.mark.usefixtures("env_credentials")
    def test_credentials_never_in_errors_or_logs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tmp_path: pathlib.Path,
        make_session: Callable[..., _FakeSparkSession],
        service_account_info: dict,
        other_key_service_account_info: dict,
    ) -> None:
        caplog.set_level(logging.DEBUG, logger="mlrun")
        url = f"gs://{self.bucket}"
        installed_session = make_session()
        user_owned_session = make_session()
        user_owned_session.hadoop_conf.set(
            _AUTH_TYPE_KEY, "APPLICATION_DEFAULT", _SPARK_HADOOP_SOURCE
        )
        project_conflict_session = make_session()
        project_conflict_session.hadoop_conf.set(_PROJECT_ID_KEY, "another-project")
        sessions = [
            installed_session,
            make_session(connector_class=_LEGACY_GCS_CONNECTOR),
            user_owned_session,
            project_conflict_session,
            make_session(user_dir=tmp_path / "missing-driver-cwd"),
        ]
        messages = []
        for session in sessions:
            messages += self._apply_and_collect_errors(
                session=session, spark_options=_parquet_source_options(url)
            )
        monkeypatch.setenv(
            "GCP_CREDENTIALS", json.dumps(other_key_service_account_info)
        )
        mlrun.datastore.store_manager._stores.clear()
        messages += self._apply_and_collect_errors(
            session=installed_session, spark_options=_parquet_target_options(url)
        )

        assert messages
        # mlrun's logger keeps structured fields in the record's "with" attribute,
        # which caplog.text doesn't render
        messages += [
            f"{record.getMessage()} {getattr(record, 'with', {})!r}"
            for record in caplog.records
        ]
        secret_fragments = [
            line
            for info in (service_account_info, other_key_service_account_info)
            for line in info["private_key"].splitlines()
            if "PRIVATE KEY" not in line
        ] + [service_account_info["private_key_id"]]
        for fragment in secret_fragments:
            for message in messages:
                assert fragment not in message

    @pytest.mark.usefixtures("env_credentials")
    def test_get_spark_options_keeps_inline_keys(
        self, service_account_info: dict
    ) -> None:
        # Spark 3 / remote-spark (gcs-connector 2.x) read these keys; the only addition
        # is MLRun's internal entry, which never reaches Spark
        store, _, _ = mlrun.store_manager.get_or_create_store(
            f"gs://{self.bucket}/some/file.parquet"
        )

        spark_options = store.get_spark_options()

        assert self._hadoop_options(spark_options) == {
            **{
                f"spark.hadoop.{key}": value
                for key, value in _legacy_auth_values(service_account_info).items()
            },
            "spark.hadoop.fs.gs.project.id": service_account_info["project_id"],
        }
        assert set(spark_options) - set(self._hadoop_options(spark_options)) <= {
            _INTERNAL_SERVICE_ACCOUNT_OPTION
        }
        assert (
            spark_options.get(_INTERNAL_SERVICE_ACCOUNT_OPTION, service_account_info)
            == service_account_info
        )

    @staticmethod
    def _apply_and_collect_errors(
        session: _FakeSparkSession, spark_options: dict
    ) -> list[str]:
        try:
            _apply_spark_options(session, spark_options)
        except mlrun.errors.MLRunBaseError as exc:
            return [mlrun.errors.err_to_str(exc)]
        return []

    @staticmethod
    def _hadoop_options(spark_options: dict) -> dict:
        return {
            key: value
            for key, value in spark_options.items()
            if key.startswith("spark.hadoop.")
        }

    @staticmethod
    def _driver_keyfiles(driver_dir: pathlib.Path) -> list[pathlib.Path]:
        return sorted(driver_dir.glob("*.json"))

    def _assert_keyfile_installed(
        self,
        session: _FakeSparkSession,
        driver_dir: pathlib.Path,
        service_account_info: dict,
        returned_options: dict,
    ) -> pathlib.Path:
        hadoop_conf = session.hadoop_conf
        assert hadoop_conf.get(_AUTH_TYPE_KEY) == _KEYFILE_AUTH_TYPE
        keyfile = hadoop_conf.get(_KEYFILE_KEY)
        assert keyfile
        if session.is_local:
            keyfile_path = pathlib.Path(keyfile)
            assert keyfile_path.is_absolute()
            assert keyfile_path.parent != driver_dir
            assert session.sparkContext.added_files == []
        else:
            assert pathlib.Path(keyfile).name == keyfile
            keyfile_path = driver_dir / keyfile
            assert session.sparkContext.added_files == [str(keyfile_path)]
        assert json.loads(keyfile_path.read_text()) == service_account_info
        assert stat.S_IMODE(keyfile_path.stat().st_mode) == 0o600
        for key in _LEGACY_AUTH_KEYS:
            assert hadoop_conf.get(key) is None
        assert hadoop_conf.get(_PROJECT_ID_KEY) == service_account_info["project_id"]
        assert not self._hadoop_options(returned_options)
        assert _INTERNAL_SERVICE_ACCOUNT_OPTION not in returned_options
        return keyfile_path

    def _assert_legacy_auth(
        self,
        session: _FakeSparkSession,
        driver_dir: pathlib.Path,
        service_account_info: dict,
        returned_options: dict,
    ) -> None:
        hadoop_conf = session.hadoop_conf
        for key, value in _legacy_auth_values(service_account_info).items():
            assert hadoop_conf.get(key) == value
        assert hadoop_conf.get(_PROJECT_ID_KEY) == service_account_info["project_id"]
        assert hadoop_conf.get(_KEYFILE_KEY) is None
        assert hadoop_conf.get(_AUTH_TYPE_KEY) == "COMPUTE_ENGINE"
        assert hadoop_conf.getPropertySources(_AUTH_TYPE_KEY) == [_CORE_DEFAULT_SOURCE]
        assert self._driver_keyfiles(driver_dir) == []
        assert session.sparkContext.added_files == []
        assert _INTERNAL_SERVICE_ACCOUNT_OPTION not in returned_options

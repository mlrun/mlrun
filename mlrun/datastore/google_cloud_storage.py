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
import atexit
import contextlib
import dataclasses
import datetime
import hashlib
import json
import os
import secrets
import tempfile
import threading
from pathlib import Path

import google.auth
import google.auth.transport.requests
from fsspec.registry import get_filesystem_class
from google.auth.credentials import Credentials, Signing
from google.cloud.storage import Client, transfer_manager
from google.oauth2 import service_account

import mlrun.datastore.spark_utils
import mlrun.errors
from mlrun.utils import logger

from .base import DataStore, FileStats, make_datastore_schema_sanitizer

# Validity window for read-only signed URLs.
_SIGNED_URL_TTL = datetime.timedelta(hours=2)

# Without this scope, IAM signing fails with ACCESS_TOKEN_SCOPE_INSUFFICIENT even when the
# required role is granted.
_IAM_SIGN_BLOB_SCOPE = "https://www.googleapis.com/auth/iam"

# Spark GCS connector (Hadoop FileSystem) of Apache hadoop-gcp (Spark 4). It takes a service account only as a
# keyfile path, unlike gcs-connector 2.x (Spark 3), which takes it inline.
_APACHE_GCS_CONNECTOR_CLASS = "org.apache.hadoop.fs.gs.GoogleHadoopFileSystem"
_SPARK_INLINE_AUTH_OPTIONS = (
    "spark.hadoop.google.cloud.auth.service.account.enable",
    "spark.hadoop.fs.gs.auth.service.account.email",
    "spark.hadoop.fs.gs.auth.service.account.private.key",
    "spark.hadoop.fs.gs.auth.service.account.private.key.id",
    "spark.hadoop.fs.gs.client.id",
)
_SPARK_PROJECT_ID_OPTION = "spark.hadoop.fs.gs.project.id"
_HADOOP_PROJECT_ID_KEY = "fs.gs.project.id"
_HADOOP_AUTH_TYPE_KEY = "fs.gs.auth.type"
_HADOOP_KEYFILE_KEY = "fs.gs.auth.service.account.json.keyfile"
_KEYFILE_AUTH_TYPE = "SERVICE_ACCOUNT_JSON_KEYFILE"
# hadoop-gcp's core-default.xml value, which the user didn't choose
_CONNECTOR_DEFAULT_AUTH_TYPE = "COMPUTE_ENGINE"
_HADOOP_DEFAULTS_SOURCE = "core-default.xml"
_MLRUN_CONF_SOURCE = "mlrun"


@dataclasses.dataclass
class _SparkKeyfile:
    path: str  # absolute path on the driver
    # the connector's keyfile setting (the basename when shipped to executors)
    keyfile: str
    added: bool  # shipped to the executors with SparkContext.addFile
    directory: str | None = None  # the private temp dir MLRun created for it, if any


@dataclasses.dataclass
class _SparkApplicationKeyfiles:
    token: str  # unique per Spark application, keeps file names of SparkContexts apart
    keyfiles_by_digest: dict[str, _SparkKeyfile] = dataclasses.field(
        default_factory=dict
    )


# Keyfiles MLRun created for Spark sessions, by Spark applicationId
_spark_keyfiles_by_application: dict[str, _SparkApplicationKeyfiles] = {}
_spark_keyfiles_lock = threading.Lock()

# Google storage objects will be represented with the following URL: gcs://<bucket name>/<path> or gs://...


class GoogleCloudStorageStore(DataStore):
    using_bucket = True
    workers = 8
    chunk_size = 32 * 1024 * 1024

    def __init__(self, parent, schema, name, endpoint="", secrets: dict | None = None):
        super().__init__(parent, name, schema, endpoint, secrets=secrets)
        self._storage_client = None
        self._storage_options = None

    @property
    def storage_client(self):
        if self._storage_client:
            return self._storage_client

        token = self._get_credentials().get("token")
        access = "https://www.googleapis.com/auth/devstorage.full_control"
        if isinstance(token, str):
            if os.path.exists(token):
                credentials = service_account.Credentials.from_service_account_file(
                    token, scopes=[access]
                )
            else:
                raise mlrun.errors.MLRunInvalidArgumentError(
                    "gcsfs authentication file not found!"
                )
        elif isinstance(token, dict):
            credentials = service_account.Credentials.from_service_account_info(
                token, scopes=[access]
            )
        elif isinstance(token, Credentials):
            credentials = token
        elif token is None:
            # The IAM scope enables remote signing with Workload Identity.
            credentials, _ = google.auth.default(scopes=[access, _IAM_SIGN_BLOB_SCOPE])
        else:
            raise ValueError(f"Unsupported token type: {type(token)}")
        self._storage_client = Client(credentials=credentials)
        return self._storage_client

    def get_read_only_https_url(self, key, *, ttl=_SIGNED_URL_TTL):
        """Return a short-lived GET signed URL for a GCS object."""
        blob_name = key.lstrip("/")
        bucket_name = self.endpoint
        if not bucket_name or not blob_name:
            raise mlrun.errors.MLRunInvalidArgumentError(
                f"could not resolve GCS bucket/blob for key {key!r}"
            )

        try:
            blob = self.storage_client.bucket(bucket_name).blob(blob_name)
            sign_kwargs = self._get_identity_signing_kwargs()
        except Exception as exc:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "GCS signed URLs require GCP_CREDENTIALS or "
                "GOOGLE_APPLICATION_CREDENTIALS: "
                f"{mlrun.errors.err_to_str(exc)}"
            ) from exc

        try:
            return blob.generate_signed_url(
                version="v4",
                expiration=ttl,
                method="GET",
                **sign_kwargs,
            )
        except Exception as exc:
            raise mlrun.errors.MLRunRuntimeError(
                f"failed to create read-only GCS signed URL for {blob_name!r}: "
                f"{mlrun.errors.err_to_str(exc)}"
            ) from exc

    def _get_identity_signing_kwargs(self) -> dict:
        """Return remote-signing arguments for credentials without a private key.

        IAM signing requires ``roles/iam.serviceAccountTokenCreator`` on the service account.
        """
        credentials = self.storage_client._credentials
        if isinstance(credentials, Signing):
            return {}

        credentials.refresh(google.auth.transport.requests.Request())
        service_account_email = getattr(credentials, "service_account_email", None)
        if not service_account_email or service_account_email == "default":
            raise ValueError(
                "no private key and no resolvable service account identity (Application "
                "Default Credentials must belong to a service account, e.g. GCE/GKE "
                "Workload Identity)"
            )
        return dict(
            service_account_email=service_account_email, access_token=credentials.token
        )

    @property
    def filesystem(self):
        """return fsspec file system object, if supported"""
        if not self._filesystem:
            filesystem_class = get_filesystem_class(protocol=self.kind)
            self._filesystem = make_datastore_schema_sanitizer(
                filesystem_class,
                using_bucket=self.using_bucket,
                **self.storage_options,
            )
        return self._filesystem

    @property
    def storage_options(self):
        if self._storage_options:
            return self._storage_options
        credentials = self._get_credentials()
        # due to caching problem introduced in gcsfs 2024.3.1 (ML-7636)
        credentials["use_listings_cache"] = False
        self._storage_options = credentials
        return self._storage_options

    def _get_credentials(self):
        credentials = self._get_secret_or_env(
            "GCP_CREDENTIALS"
        ) or self._get_secret_or_env("GOOGLE_APPLICATION_CREDENTIALS")
        if credentials:
            try:
                # Try to handle credentials as a json connection string or do nothing if already a dict
                token = (
                    credentials
                    if isinstance(credentials, dict)
                    else json.loads(credentials)
                )
            except json.JSONDecodeError:
                # If it's not json, handle it as a filename
                token = credentials
            return self._sanitize_options(dict(token=token))
        else:
            logger.info(
                "No GCS credentials available - auth will rely on auto-discovery of credentials"
            )
            return self._sanitize_options(None)

    def get_storage_options(self):
        return self.storage_options

    def _make_path(self, key):
        key = key.strip("/")
        path = Path(self.endpoint, key).as_posix()
        return path

    def get(self, key, size=None, offset=0):
        path = self._make_path(key)

        end = offset + size if size else None
        blob = self.filesystem.cat_file(path, start=offset, end=end)
        return blob

    def put(self, key, data, append=False):
        path = self._make_path(key)

        if append:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "Append mode not supported for Google cloud storage datastore"
            )
        data, _ = self._prepare_put_data(data, append)
        if isinstance(data, str):
            data = data.encode("utf-8")
        # pipe_file streams in chunks; write() buffers the whole body.
        self.filesystem.pipe_file(path, data)

    def upload(self, key, src_path):
        file_size = os.path.getsize(src_path)
        united_path = self._make_path(key)

        # Multiple upload limitation recommendations as described in
        # https://cloud.google.com/storage/docs/multipart-uploads#storage-upload-object-chunks-python

        if file_size <= self.chunk_size:
            self.filesystem.put_file(src_path, united_path, overwrite=True)
            return

        bucket = self.storage_client.bucket(self.endpoint)
        blob = bucket.blob(key.strip("/"))

        try:
            transfer_manager.upload_chunks_concurrently(
                src_path, blob, chunk_size=self.chunk_size, max_workers=self.workers
            )
        except Exception as upload_chunks_concurrently_exception:
            logger.warning(
                f"gcs: failed to concurrently upload {src_path},"
                f" exception: {upload_chunks_concurrently_exception}. Retrying with single part upload."
            )
            self.filesystem.put_file(src_path, united_path, overwrite=True)

    def stat(self, key):
        path = self._make_path(key)

        files = self.filesystem.ls(path, detail=True)
        if len(files) == 1 and files[0]["type"] == "file":
            size = files[0]["size"]
            modified = files[0]["updated"]
        elif len(files) == 1 and files[0]["type"] == "directory":
            raise FileNotFoundError("Operation expects a file not a directory!")
        else:
            raise ValueError("Operation expects to receive a single file!")
        return FileStats(size, modified)

    def listdir(self, key):
        path = self._make_path(key)
        if self.filesystem.isfile(path):
            return key
        remote_path = f"{path}/**"
        files = self.filesystem.glob(remote_path)
        key_length = len(key)
        files = [
            f.split("/", 1)[1][key_length:] for f in files if len(f.split("/")) > 1
        ]
        return files

    def rm(self, path, recursive=False, maxdepth=None):
        path = self._make_path(path)
        # in order to raise an error in case of a connection error (ML-7056)
        self.filesystem.exists(path)
        super().rm(path, recursive=recursive, maxdepth=maxdepth)

    def get_spark_options(self, path=None):
        res = {}
        st = self._get_credentials()
        if "token" in st:
            res = {"spark.hadoop.google.cloud.auth.service.account.enable": "true"}
            if isinstance(st["token"], str):
                # Token is a filename, read json from it
                with open(st["token"]) as file:
                    credentials = json.load(file)
            else:
                # Token is a dictionary, use it directly
                credentials = st["token"]

            if "project_id" in credentials:
                res["spark.hadoop.fs.gs.project.id"] = credentials["project_id"]
            if "private_key_id" in credentials:
                res["spark.hadoop.fs.gs.auth.service.account.private.key.id"] = (
                    credentials["private_key_id"]
                )
            if "private_key" in credentials:
                res["spark.hadoop.fs.gs.auth.service.account.private.key"] = (
                    credentials["private_key"]
                )
            if "client_email" in credentials:
                res["spark.hadoop.fs.gs.auth.service.account.email"] = credentials[
                    "client_email"
                ]
            if "client_id" in credentials:
                res["spark.hadoop.fs.gs.client.id"] = credentials["client_id"]
            if (
                isinstance(credentials, dict)
                and credentials.get("type") == "service_account"
            ):
                # translated for the session's GCS connector by apply_spark_session_credentials
                res[mlrun.datastore.spark_utils.GCS_SERVICE_ACCOUNT_OPTION] = (
                    credentials
                )
        return res

    @property
    def spark_url(self):
        return f"gs://{self.endpoint}"


def apply_spark_session_credentials(session, spark_options: dict) -> dict:
    """
    Apply the GCS service account carried in MLRun's internal Spark option to a Spark session.

    With the Apache hadoop-gcp connector (Spark 4), which takes a service account only as a keyfile path, write the
    credentials to a private keyfile (shipped to the executors with ``SparkContext.addFile`` unless Spark runs in
    local mode) and set it on the session's Hadoop configuration, unless GCS auth is already configured there by the
    user. With any other connector, keep the inline service account options.

    :param session:       The Spark session.
    :param spark_options: Spark options, possibly with the internal GCS service account option.
    :return: A copy of the Spark options without the internal option (and, when the keyfile is used, without the
             inline service account options), for the generic Hadoop options update.
    """
    spark_options = dict(spark_options)
    credentials = spark_options.pop(
        mlrun.datastore.spark_utils.GCS_SERVICE_ACCOUNT_OPTION, None
    )
    if credentials is None:
        return spark_options

    hadoop_conf = session.sparkContext._jsc.hadoopConfiguration()
    connector_class = _get_gcs_connector_class(session=session, hadoop_conf=hadoop_conf)
    if connector_class != _APACHE_GCS_CONNECTOR_CLASS:
        logger.debug(
            "Using the inline GCS service account options for Spark",
            connector_class=connector_class,
        )
        return spark_options

    for option in _SPARK_INLINE_AUTH_OPTIONS:
        spark_options.pop(option, None)
    with _spark_keyfiles_lock:
        _install_service_account_keyfile(
            session=session,
            hadoop_conf=hadoop_conf,
            spark_options=spark_options,
            credentials=credentials,
        )
    return spark_options


def _get_gcs_connector_class(session, hadoop_conf) -> str | None:
    file_system = session.sparkContext._jvm.org.apache.hadoop.fs.FileSystem
    try:
        return file_system.getFileSystemClass("gs", hadoop_conf).getName()
    except _get_py4j_errors() as exc:
        logger.debug(
            "Failed to look up the Spark GCS connector class, using fs.gs.impl",
            error=mlrun.errors.err_to_str(exc),
        )
        return hadoop_conf.get("fs.gs.impl", None)


def _get_py4j_errors() -> tuple[type[Exception], ...]:
    try:
        import py4j.protocol
    except ImportError:
        # without py4j there's no JVM, hence no Java errors
        return ()
    return (py4j.protocol.Py4JError,)


def _install_service_account_keyfile(
    session, hadoop_conf, spark_options: dict, credentials: dict
) -> None:
    """Validate first, then create the keyfile if needed, and only then change the Hadoop configuration."""
    _validate_project_id(hadoop_conf=hadoop_conf, spark_options=spark_options)
    spark_context = session.sparkContext
    application_keyfiles = _spark_keyfiles_by_application.get(
        spark_context.applicationId
    )
    if not application_keyfiles:
        application_keyfiles = _SparkApplicationKeyfiles(token=secrets.token_hex(8))
        _spark_keyfiles_by_application[spark_context.applicationId] = (
            application_keyfiles
        )

    digest = _get_credentials_digest(credentials)
    installed_digest = _get_installed_digest(
        hadoop_conf=hadoop_conf, application_keyfiles=application_keyfiles
    )
    if installed_digest == digest:
        return
    if installed_digest:
        raise mlrun.errors.MLRunInvalidArgumentError(
            f"The 'spark.hadoop.{_HADOOP_AUTH_TYPE_KEY}' and 'spark.hadoop.{_HADOOP_KEYFILE_KEY}' values are in "
            "conflict due to a discrepancy with a previously established setting.\n"
            "This issue arises when using datastore profiles or credentials with differing GCS service accounts in "
            "the same Spark session."
        )
    if not _is_connector_default_auth(hadoop_conf):
        logger.debug("GCS auth is configured in the Spark session, keeping it")
        return

    keyfile = application_keyfiles.keyfiles_by_digest.get(digest) or _create_keyfile(
        spark_context=spark_context,
        application_keyfiles=application_keyfiles,
        credentials=credentials,
        digest=digest,
    )
    hadoop_conf.set(_HADOOP_AUTH_TYPE_KEY, _KEYFILE_AUTH_TYPE, _MLRUN_CONF_SOURCE)
    hadoop_conf.set(_HADOOP_KEYFILE_KEY, keyfile.keyfile, _MLRUN_CONF_SOURCE)


def _validate_project_id(hadoop_conf, spark_options: dict) -> None:
    # the generic Hadoop options update raises the same error, but only after MLRun's auth was set
    project_id = spark_options.get(_SPARK_PROJECT_ID_OPTION)
    original_project_id = hadoop_conf.get(_HADOOP_PROJECT_ID_KEY, None)
    if project_id and original_project_id and original_project_id != project_id:
        raise mlrun.errors.MLRunInvalidArgumentError(
            f"The '{_SPARK_PROJECT_ID_OPTION}' value is in conflict due to a discrepancy "
            "with a previously established setting.\n"
            f"This issue arises if '{_SPARK_PROJECT_ID_OPTION}' has been preset in the Spark session, "
            "or when using datastore profiles with differing security settings for this particular key."
        )


def _get_credentials_digest(credentials: dict) -> str:
    serialized_credentials = json.dumps(
        credentials, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized_credentials.encode()).hexdigest()


def _get_installed_digest(
    hadoop_conf, application_keyfiles: _SparkApplicationKeyfiles
) -> str | None:
    """Return the credentials digest of the MLRun keyfile set in the Hadoop configuration, if one is set."""
    keyfile_setting = hadoop_conf.get(_HADOOP_KEYFILE_KEY, None)
    if not keyfile_setting:
        return None
    for digest, keyfile in application_keyfiles.keyfiles_by_digest.items():
        if keyfile.keyfile == keyfile_setting:
            return digest
    return None


def _is_connector_default_auth(hadoop_conf) -> bool:
    if hadoop_conf.get(_HADOOP_KEYFILE_KEY, None):
        return False
    auth_type = hadoop_conf.get(_HADOOP_AUTH_TYPE_KEY, None)
    if auth_type is None:
        return True
    sources = hadoop_conf.getPropertySources(_HADOOP_AUTH_TYPE_KEY)
    return auth_type == _CONNECTOR_DEFAULT_AUTH_TYPE and list(sources or []) == [
        _HADOOP_DEFAULTS_SOURCE
    ]


def _create_keyfile(
    spark_context,
    application_keyfiles: _SparkApplicationKeyfiles,
    credentials: dict,
    digest: str,
) -> _SparkKeyfile:
    file_name = f"mlrun-gcs-{application_keyfiles.token}-{digest[:16]}.json"
    if spark_context._jsc.sc().isLocal():
        keyfile = _create_local_keyfile(file_name=file_name, credentials=credentials)
    else:
        keyfile = _create_distributed_keyfile(
            spark_context=spark_context, file_name=file_name, credentials=credentials
        )
    application_keyfiles.keyfiles_by_digest[digest] = keyfile
    logger.debug(
        "Created a GCS service account keyfile for Spark",
        keyfile=keyfile.keyfile,
        added=keyfile.added,
    )
    return keyfile


def _create_local_keyfile(file_name: str, credentials: dict) -> _SparkKeyfile:
    # the driver and the executors share one JVM, which opens the file by its absolute path
    directory = tempfile.mkdtemp(prefix="mlrun-gcs-")
    path = os.path.join(directory, file_name)
    try:
        _write_keyfile(path=path, credentials=credentials)
    except OSError:
        os.rmdir(directory)
        raise
    return _SparkKeyfile(path=path, keyfile=path, added=False, directory=directory)


def _create_distributed_keyfile(
    spark_context, file_name: str, credentials: dict
) -> _SparkKeyfile:
    # executors open a file shipped with addFile by its basename, from their working directory, so the driver
    # JVM must find it under the same relative name, in its own working directory
    directory = spark_context._jvm.java.lang.System.getProperty("user.dir")
    path = os.path.join(directory, file_name)
    try:
        _write_keyfile(path=path, credentials=credentials)
    except OSError as exc:
        raise mlrun.errors.MLRunRuntimeError(
            f"Failed to create the GCS credentials file in the Spark driver working directory {directory}: "
            f"{mlrun.errors.err_to_str(exc)}"
        ) from exc
    try:
        spark_context.addFile(path)
    except Exception:
        os.remove(path)
        raise
    return _SparkKeyfile(path=path, keyfile=file_name, added=True)


def _write_keyfile(path: str, credentials: dict) -> None:
    # O_EXCL: never truncate or reuse a file MLRun didn't create
    file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(file_descriptor, "w") as file:
        json.dump(credentials, file)


def _remove_spark_keyfiles() -> None:
    """Best-effort removal of the keyfiles MLRun created (and their temp dirs), at interpreter exit."""
    for application_keyfiles in _spark_keyfiles_by_application.values():
        for keyfile in application_keyfiles.keyfiles_by_digest.values():
            with contextlib.suppress(OSError):
                os.remove(keyfile.path)
            if keyfile.directory:
                with contextlib.suppress(OSError):
                    os.rmdir(keyfile.directory)


atexit.register(_remove_spark_keyfiles)

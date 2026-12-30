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

import io
import time
from urllib.parse import urlparse

import boto3
import botocore.config
import botocore.exceptions
from boto3.s3.transfer import TransferConfig
from fsspec.registry import get_filesystem_class

import mlrun.errors

from .base import DataStore, FileStats, make_datastore_schema_sanitizer
from .utils import parse_s3_bucket_and_key

__all__ = ["parse_s3_bucket_and_key"]


class _BytesLikeStream(io.RawIOBase):
    """Seekable, zero-copy file-like wrapper for bytes/bytearray.

    Backed by a memoryview over the input buffer. Being seekable lets
    s3transfer pick its seekable upload path: for sub-threshold payloads
    the stream is passed straight to a single PUT (no BytesIO copy), and
    multipart workers can seek to their chunk offset and read in parallel
    rather than serializing on a shared reader.
    """

    def __init__(self, data):
        self._view = memoryview(data)
        self._pos = 0

    def readable(self):
        return True

    def close(self):
        view = self._view
        if view is not None:
            self._view = None
            view.release()
        super().close()

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = len(self._view) + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        return self._pos

    def tell(self):
        return self._pos

    def readinto(self, b):
        n = len(b)
        chunk = self._view[self._pos : self._pos + n]
        n_read = len(chunk)
        b[:n_read] = chunk
        self._pos += n_read
        return n_read


class S3Store(DataStore):
    using_bucket = True

    def __init__(self, parent, schema, name, endpoint="", secrets: dict | None = None):
        super().__init__(parent, name, schema, endpoint, secrets)
        # will be used in case user asks to assume a role and work through fsspec
        self._temp_credentials = None
        region = None

        self.headers = None

        access_key_id = self._get_secret_or_env("AWS_ACCESS_KEY_ID")
        secret_key = self._get_secret_or_env("AWS_SECRET_ACCESS_KEY")
        session_token = self._get_secret_or_env("AWS_SESSION_TOKEN")
        token_file = self._get_secret_or_env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE")
        endpoint_url = self._get_secret_or_env("AWS_ENDPOINT_URL_S3")
        force_non_anonymous = self._get_secret_or_env("S3_NON_ANONYMOUS")
        profile_name = self._get_secret_or_env("AWS_PROFILE")
        assume_role_arn = self._get_secret_or_env("MLRUN_AWS_ROLE_ARN")

        self.config = TransferConfig(
            multipart_threshold=1024 * 1024 * 25,
            max_concurrency=10,
            multipart_chunksize=1024 * 1024 * 25,
        )

        # Neutral user-agent appended to (not replacing) botocore's default.
        client_config = botocore.config.Config(
            user_agent_extra=f"mlrun/{mlrun.__version__}"
        )

        # If user asks to assume a role, this needs to go through the STS client and retrieve temporary creds
        if assume_role_arn:
            client = boto3.client(
                "sts",
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_key,
                aws_session_token=session_token,
                config=client_config,
            )
            self._temp_credentials = client.assume_role(
                RoleArn=assume_role_arn, RoleSessionName="assumeRoleSession"
            ).get("Credentials")
            if not self._temp_credentials:
                raise mlrun.errors.MLRunInvalidArgumentError(
                    f"cannot assume role {assume_role_arn}"
                )

            self.s3 = boto3.resource(
                "s3",
                region_name=region,
                aws_access_key_id=self._temp_credentials["AccessKeyId"],
                aws_secret_access_key=self._temp_credentials["SecretAccessKey"],
                aws_session_token=self._temp_credentials["SessionToken"],
                endpoint_url=endpoint_url,
                config=client_config,
            )
            return

        # User asked for a profile to be used. We don't use access-key or secret-key for this, since the
        # parameters should be in the ~/.aws/credentials file for this to work
        if profile_name:
            session = boto3.session.Session(profile_name=profile_name)
            self.s3 = session.resource(
                "s3",
                region_name=region,
                endpoint_url=endpoint_url,
                config=client_config,
            )
            return

        if access_key_id or secret_key or force_non_anonymous:
            self.s3 = boto3.resource(
                "s3",
                region_name=region,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_key,
                aws_session_token=session_token,
                endpoint_url=endpoint_url,
                config=client_config,
            )
        else:
            # No explicit credentials provided. Let boto3 use the default
            # credential chain (env vars, instance profile, IRSA, etc.).
            self.s3 = boto3.resource(
                "s3",
                region_name=region,
                endpoint_url=endpoint_url,
                config=client_config,
            )
            if not token_file and not self._has_default_credentials():
                # No credentials available through any provider — fall back to
                # anonymous (unsigned) access for public buckets.
                from botocore.handlers import disable_signing

                self.s3.meta.client.meta.events.register(
                    "choose-signer.s3.*", disable_signing
                )

    @staticmethod
    def _has_default_credentials() -> bool:
        """Check if the AWS default credential chain can provide credentials.

        Returns True if credentials are available through any provider
        (environment variables, instance profile, IRSA, config files, etc.).
        This avoids falling back to anonymous access when IAM roles or other
        implicit credential sources are available (e.g., on EKS).
        """
        try:
            credentials = boto3.Session().get_credentials()
            return credentials is not None and credentials.access_key is not None
        except Exception:
            return False

    @staticmethod
    def get_range(size, offset):
        byterange = f"bytes={offset}-"
        if size:
            byterange += str(offset + size - 1)
        return byterange

    def get_spark_options(self, path=None):
        res = {}
        bucket_str = ""
        if path:
            parsed = urlparse(path)
            if parsed.scheme:  # s3:// or s3a://
                bucket = parsed.hostname
            else:
                # drop a leading slash, if any and take 1st segment
                bucket = path.lstrip("/").split("/", 1)[0]
            bucket_str = f".bucket.{bucket}"

        st = self.get_storage_options()
        if st.get("key"):
            res[f"spark.hadoop.fs.s3a{bucket_str}.access.key"] = st.get("key")
        if st.get("secret"):
            res[f"spark.hadoop.fs.s3a{bucket_str}.secret.key"] = st.get("secret")
        # read the endpoint from the store-local secrets (e.g. a datastore profile) only,
        # so that ambient or run-wide S3 defaults don't override explicit Spark settings
        endpoint_url = self._secrets.get("AWS_ENDPOINT_URL_S3")
        if endpoint_url:
            res[f"spark.hadoop.fs.s3a{bucket_str}.endpoint"] = endpoint_url
        if st.get("profile"):
            res[f"spark.hadoop.fs.s3a{bucket_str}.aws.profile"] = st.get("profile")
        return res

    @property
    def filesystem(self):
        """return fsspec file system object, if supported"""
        if self._filesystem:
            return self._filesystem
        try:
            import s3fs  # noqa
        except ImportError as exc:
            raise ImportError("AWS s3fs not installed") from exc
        filesystem_class = get_filesystem_class(protocol=self.kind)
        self._filesystem = make_datastore_schema_sanitizer(
            filesystem_class,
            using_bucket=self.using_bucket,
            **self.get_storage_options(),
        )
        return self._filesystem

    def get_storage_options(self):
        force_non_anonymous = self._get_secret_or_env("S3_NON_ANONYMOUS")
        profile = self._get_secret_or_env("AWS_PROFILE")
        endpoint_url = self._get_secret_or_env("AWS_ENDPOINT_URL_S3")
        access_key_id = self._get_secret_or_env("AWS_ACCESS_KEY_ID")
        secret = self._get_secret_or_env("AWS_SECRET_ACCESS_KEY")
        token = self._get_secret_or_env("AWS_SESSION_TOKEN")
        token_file = self._get_secret_or_env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE")

        if self._temp_credentials:
            access_key_id = self._temp_credentials["AccessKeyId"]
            secret = self._temp_credentials["SecretAccessKey"]
            token = self._temp_credentials["SessionToken"]

        storage_options = dict(
            anon=not (
                force_non_anonymous
                or (access_key_id and secret)
                or token_file
                or self._has_default_credentials()
            ),
            key=access_key_id,
            secret=secret,
            token=token,
            use_listings_cache=False,
            config_kwargs={"user_agent_extra": f"mlrun/{mlrun.__version__}"},
        )

        if endpoint_url:
            client_kwargs = {"endpoint_url": endpoint_url}
            storage_options["client_kwargs"] = client_kwargs

        if profile:
            storage_options["profile"] = profile

        return self._sanitize_options(storage_options)

    @property
    def spark_url(self):
        return f"s3a://{self.endpoint}"

    def get_bucket_and_key(self, key):
        path = self._join(key)[1:]
        return self.endpoint, path

    def upload(self, key, src_path):
        bucket, key = self.get_bucket_and_key(key)
        self.s3.Bucket(bucket).upload_file(src_path, key, Config=self.config)

    def get(self, key, size=None, offset=0):
        bucket, key = self.get_bucket_and_key(key)
        obj = self.s3.Object(bucket, key)
        try:
            if size or offset:
                return obj.get(Range=S3Store.get_range(size, offset))["Body"].read()
            return obj.get()["Body"].read()

        except botocore.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] == "NoSuchKey":
                # "NoSuchKey" errors codes - equivalent to `FileNotFoundError`
                raise FileNotFoundError(f"s3://{bucket}/{key}") from exc
            # Other errors are raised as-is
            raise

    def put(self, key, data, append=False):
        if append:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "S3 does not support appending to objects"
            )
        self._validate_put_data(data)
        if isinstance(data, str):
            data = data.encode()
        bucket, key = self.get_bucket_and_key(key)
        # `with` guarantees close(): releases the memoryview so a bytearray
        # caller can resize their data even if upload raises.
        with io.BufferedReader(_BytesLikeStream(data)) as stream:
            self.s3.Bucket(bucket).upload_fileobj(stream, key, Config=self.config)

    def stat(self, key):
        bucket, key = self.get_bucket_and_key(key)
        obj = self.s3.Object(bucket, key)
        size = obj.content_length
        modified = obj.last_modified
        return FileStats(size, time.mktime(modified.timetuple()))

    def listdir(self, key):
        bucket, key = self.get_bucket_and_key(key)
        if not key.endswith("/"):
            key += "/"
        # Object names is S3 are not fully following filesystem semantics - they do not start with /, even for
        # "absolute paths". Therefore, we are removing leading / from path filter.
        if key.startswith("/"):
            key = key[1:]
        key_length = len(key)
        bucket = self.s3.Bucket(bucket)
        return [obj.key[key_length:] for obj in bucket.objects.filter(Prefix=key)]

    def rm(self, path, recursive=False, maxdepth=None):
        bucket, key = self.get_bucket_and_key(path)
        path = f"{bucket}/{key}"
        #  In order to raise an error if there is connection error, ML-7056.
        self.filesystem.exists(path=path)
        self.filesystem.rm(path=path, recursive=recursive, maxdepth=maxdepth)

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
import json
import os
import uuid

import pandas as pd
import pytest

import mlrun
import mlrun.common.runtimes.constants
import mlrun.datastore.datastore_profile
import mlrun.datastore.sources
import mlrun.datastore.targets
import mlrun.errors
import mlrun.feature_store
import mlrun.runtimes
import mlrun.runtimes.utils
import tests.system.base
import tests.system.feature_store.spark_hadoop_test_base as spark_hadoop_test_base


@pytest.mark.skipif(
    not spark_hadoop_test_base.SparkHadoopTestBase._get_env_from_file().get(
        "GCS_BUCKET_NAME"
    ),
    reason="GCS_BUCKET_NAME is not set",
)
# Marked as enterprise because of v3io mount and remote spark
@pytest.mark.enterprise
class TestFeatureStoreGcsSparkEngine(spark_hadoop_test_base.SparkHadoopTestBase):
    @classmethod
    def custom_setup_class(cls):
        cls.configure_namespace("gcs")
        cls.env = os.environ
        cls.configure_image_deployment(
            spark_hadoop_test_base.Deployment.Remote, "google-cloud-storage"
        )

    def test_basic_remote_spark_ingest_ds_gcs(self):
        bucket = self.env["GCS_BUCKET_NAME"]
        with open(self.env["GOOGLE_APPLICATION_CREDENTIALS"]) as gcs_credentials_path:
            #  environ expect credentials as string
            credentials = gcs_credentials_path.read()
        ds_profile = mlrun.datastore.datastore_profile.DatastoreProfileGCS(
            name=self.ds_profile_name,
            gcp_credentials=credentials,
            bucket=bucket,
        )
        mlrun.datastore.datastore_profile.register_temporary_client_datastore_profile(
            ds_profile
        )
        self.project.register_datastore_profile(ds_profile)

        self.ds_upload_src(ds_profile)

        self.do_test(
            self.ds_src_path(ds_profile),
            self.ds_target_path(ds_profile),
        )


@tests.system.base.TestMLRunSystem.skip_test_if_env_not_configured
class TestFeatureStoreGcsSparkOperator(tests.system.base.TestMLRunSystem):
    """Spark 4 feature-store ingest from GCS on the Spark operator (`kind="spark"`)."""

    project_name = "fs-system-spark-operator-gcs"
    ds_profile_name = "gcs-spark-operator"
    handler_file = "spark_ingest_gcs_keyfile_code.py"
    files_count = 4
    rows_per_file = 250
    row_group_size = 50
    _default_image_deployed = False

    def custom_setup(self):
        self._gcs_client = None
        self._gcs_bucket = None
        self._gcs_prefix = None
        self._client_profile_registered = False
        self._ambient_gcp_credentials = None

    def teardown_method(self, method):
        try:
            super().teardown_method(method)
        finally:
            self._cleanup_gcs_test_resources()

    @pytest.mark.collect_pod_logs
    @pytest.mark.parametrize("credentials_setup", ["gs", "ds"])
    def test_ingest_parquet_with_service_account(self, credentials_setup):
        bucket, credentials = self._resolve_gcs_settings()
        # The client and the job must use the same credentials document
        self._ambient_gcp_credentials = os.environ.pop("GCP_CREDENTIALS", None)

        prefix = f"mlrun-system-tests/{self.project_name}/{uuid.uuid4().hex}/"
        # Register the cleanup before the first upload
        self._gcs_client = self._create_gcs_client(credentials)
        self._gcs_bucket = bucket
        self._gcs_prefix = prefix
        expected_ids = self._upload_dataset(prefix=f"{prefix}src/")

        if credentials_setup == "gs":
            self.project.set_secrets({"GCP_CREDENTIALS": credentials})
            base_url = f"gs://{bucket}/"
        else:
            ds_profile = mlrun.datastore.datastore_profile.DatastoreProfileGCS(
                name=self.ds_profile_name,
                gcp_credentials=credentials,
                bucket=bucket,
            )
            mlrun.datastore.datastore_profile.register_temporary_client_datastore_profile(
                ds_profile
            )
            self._client_profile_registered = True
            self.project.register_datastore_profile(ds_profile)
            base_url = f"ds://{self.ds_profile_name}/"

        target_url = f"{base_url}{prefix}out/"
        fset = mlrun.feature_store.FeatureSet(
            "gcs-parquet",
            entities=[mlrun.feature_store.Entity("id")],
            engine="spark",
        )
        fset.set_targets(
            [mlrun.datastore.targets.ParquetTarget(path=target_url)],
            with_defaults=False,
        )
        source = mlrun.datastore.sources.ParquetSource(
            "gcs-source", path=f"{base_url}{prefix}src/"
        )
        run = fset.ingest(
            source,
            run_config=mlrun.feature_store.RunConfig(
                local=False,
                function=self._create_spark_function(),
                handler="ingest_handler",
                watch=True,
            ),
        )

        assert run.status.state == mlrun.common.runtimes.constants.RunStates.completed
        assert run.outputs["gcs_keyfile_auth"] is True
        assert fset.status.targets
        target_path = fset.get_target_path()
        assert target_path.startswith(target_url)

        readback = self._read_parquet_dataset(prefix=target_path.removeprefix(base_url))
        assert len(readback) == len(expected_ids)
        assert int(readback["value"].sum()) == sum(
            3 * row_id + 7 for row_id in expected_ids
        )
        assert sorted(readback["id"].tolist()) == expected_ids

    def _resolve_gcs_settings(self) -> tuple[str, str]:
        bucket = os.environ.get("GCS_BUCKET_NAME")
        credentials_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if not bucket or not credentials_path:
            pytest.skip("GCS_BUCKET_NAME or GOOGLE_APPLICATION_CREDENTIALS is not set")
        if not (mlrun.mlconf.spark_app_image and mlrun.mlconf.spark_app_image_tag):
            pytest.skip("Spark application image is not configured")
        try:
            spark_version = mlrun.runtimes.utils.resolve_spark_version(
                explicit_version=None, image=None, base_image=None
            ).effective_version
        except mlrun.errors.MLRunInvalidArgumentError as exc:
            pytest.skip(
                f"Cannot resolve the Spark application image's Spark version: "
                f"{mlrun.errors.err_to_str(exc)}"
            )
        if int(spark_version.split(".")[0]) < 4:
            # The remote-spark class covers the Spark 3 GCS connector
            pytest.skip(f"Requires Spark 4 or later, the platform has {spark_version}")
        try:
            with open(credentials_path) as credentials_file:
                credentials = credentials_file.read()
        except OSError as exc:
            pytest.fail(
                f"Cannot read the GOOGLE_APPLICATION_CREDENTIALS file "
                f"{credentials_path}: {type(exc).__name__}. Point it to a readable "
                "service account key file, or unset it to skip this test."
            )
        return bucket, credentials

    @classmethod
    def _deploy_default_image_once(cls):
        if not cls._default_image_deployed:
            mlrun.runtimes.Spark3Runtime.deploy_default_image()
            cls._default_image_deployed = True

    def _create_spark_function(self) -> mlrun.runtimes.Spark3Runtime:
        image = os.environ.get("MLRUN_SYSTEM_TESTS_SPARK_FUNCTION_IMAGE")
        if not image:
            self._deploy_default_image_once()
            image = mlrun.runtimes.Spark3Runtime.default_mlrun_image

        function = mlrun.code_to_function(
            name="gcs-ingest",
            kind="spark",
            project=self.project_name,
            filename=str(self.assets_path / self.handler_file),
            handler="ingest_handler",
            image=image,
        )
        if not mlrun.runtimes.utils.extract_spark_version_from_image(image):
            # An image without a version tag (e.g. pinned by digest) is expected to be
            # built on the platform's configured Spark image
            function.spec.spark_version = (
                mlrun.runtimes.utils.extract_spark_version_from_image(
                    f"{mlrun.mlconf.spark_app_image}:{mlrun.mlconf.spark_app_image_tag}"
                )
            )
        function.with_driver_requests(cpu="500m", mem="1g")
        function.with_executor_requests(cpu="500m", mem="1g")
        function.spec.replicas = 2
        return function

    @staticmethod
    def _create_gcs_client(credentials: str):
        # Imported here so the module collects without the Google libraries
        import google.cloud.storage
        import google.oauth2.service_account

        credentials_info = json.loads(credentials)
        return google.cloud.storage.Client(
            project=credentials_info.get("project_id"),
            credentials=google.oauth2.service_account.Credentials.from_service_account_info(
                credentials_info
            ),
        )

    def _upload_dataset(self, prefix: str) -> list[int]:
        bucket = self._gcs_client.bucket(self._gcs_bucket)
        for file_index in range(self.files_count):
            ids = list(
                range(
                    file_index * self.rows_per_file,
                    (file_index + 1) * self.rows_per_file,
                )
            )
            df = pd.DataFrame({"id": ids, "value": [3 * row_id + 7 for row_id in ids]})
            buffer = io.BytesIO()
            df.to_parquet(buffer, index=False, row_group_size=self.row_group_size)
            bucket.blob(f"{prefix}part-{file_index}.parquet").upload_from_string(
                buffer.getvalue()
            )
        return list(range(self.files_count * self.rows_per_file))

    def _read_parquet_dataset(self, prefix: str) -> pd.DataFrame:
        blobs = [
            blob
            for blob in self._gcs_client.list_blobs(self._gcs_bucket, prefix=prefix)
            if blob.name.endswith(".parquet")
        ]
        assert blobs, f"No parquet files under {prefix}"
        return pd.concat(
            [pd.read_parquet(io.BytesIO(blob.download_as_bytes())) for blob in blobs]
        )

    def _cleanup_gcs_test_resources(self):
        try:
            if self._client_profile_registered:
                mlrun.datastore.datastore_profile.remove_temporary_client_datastore_profile(
                    self.ds_profile_name
                )
                self._client_profile_registered = False
            if self._gcs_client and self._gcs_prefix:
                for blob in self._gcs_client.list_blobs(
                    self._gcs_bucket, prefix=self._gcs_prefix
                ):
                    blob.delete()
                self._gcs_prefix = None
        finally:
            if self._ambient_gcp_credentials is not None:
                os.environ["GCP_CREDENTIALS"] = self._ambient_gcp_credentials
                self._ambient_gcp_credentials = None

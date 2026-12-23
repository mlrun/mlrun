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

import os
import pathlib
import uuid

import pandas as pd
import pytest

import mlrun
import mlrun.common.runtimes.constants
import mlrun.datastore.base
import mlrun.datastore.datastore_profile
import mlrun.datastore.sources
import mlrun.datastore.targets
import mlrun.feature_store as fstore
import mlrun.runtimes
import mlrun.runtimes.utils
from tests.system.base import TestMLRunSystem

_PROFILE_ENV_VARS = (
    "MLRUN_SYSTEM_TESTS_S3_PROFILE_ENDPOINT_URL",
    "MLRUN_SYSTEM_TESTS_S3_PROFILE_ACCESS_KEY_ID",
    "MLRUN_SYSTEM_TESTS_S3_PROFILE_SECRET_KEY",
    "MLRUN_SYSTEM_TESTS_S3_PROFILE_SOURCE_BUCKET",
    "MLRUN_SYSTEM_TESTS_S3_PROFILE_TARGET_BUCKET",
)
# an endpoint that can't be resolved, so that S3 access that doesn't use the
# datastore profile's endpoint fails instead of silently reaching a default store
_UNRESOLVABLE_ENDPOINT_URL = "https://ml-endpoint-not-set.invalid"
_SOURCE_FILE_NAME = "testdata.parquet"


@TestMLRunSystem.skip_test_if_env_not_configured
class TestSparkOperatorS3Profile(TestMLRunSystem):
    """
    Ingest with the Spark operator from an S3 datastore profile source into an S3
    datastore profile target in a different bucket. The pods' default S3 endpoint is
    unresolvable, so the target write succeeds only if the target profile's
    endpoint_url reaches Spark.
    """

    project_name = "fs-system-spark-operator-s3"

    @classmethod
    def custom_setup_class(cls):
        # checked before any test project is created, so a skip leaves nothing behind
        missing_env_vars = [
            env_var for env_var in _PROFILE_ENV_VARS if not os.environ.get(env_var)
        ]
        if missing_env_vars:
            pytest.skip(
                f"S3 datastore profile settings are not configured: {missing_env_vars}"
            )
        cls._endpoint_url = os.environ["MLRUN_SYSTEM_TESTS_S3_PROFILE_ENDPOINT_URL"]
        cls._source_bucket = os.environ["MLRUN_SYSTEM_TESTS_S3_PROFILE_SOURCE_BUCKET"]
        cls._target_bucket = os.environ["MLRUN_SYSTEM_TESTS_S3_PROFILE_TARGET_BUCKET"]
        if cls._source_bucket == cls._target_bucket:
            pytest.skip(
                "MLRUN_SYSTEM_TESTS_S3_PROFILE_SOURCE_BUCKET and "
                "MLRUN_SYSTEM_TESTS_S3_PROFILE_TARGET_BUCKET must be different buckets"
            )

    def custom_setup(self):
        self._prefix = f"/spark-operator-s3-profile-test/{uuid.uuid4().hex}"
        self._source_profile = self._register_profile(
            name="s3_operator_source", bucket=self._source_bucket
        )
        self._target_profile = self._register_profile(
            name="s3_operator_target", bucket=self._target_bucket
        )

    def custom_teardown(self):
        for profile in (
            getattr(self, "_source_profile", None),
            getattr(self, "_target_profile", None),
        ):
            if profile:
                mlrun.datastore.datastore_profile.remove_temporary_client_datastore_profile(
                    profile.name
                )

    @pytest.mark.collect_pod_logs
    def test_ingest_to_profile_target_in_another_bucket(self):
        source_path = f"{self._prefix}/input/{_SOURCE_FILE_NAME}"
        source_store = self._get_store(self._source_profile)
        try:
            source_store.upload(
                key=source_path, src_path=str(self.assets_path / _SOURCE_FILE_NAME)
            )

            spark_function = self._create_spark_function()
            measurements = fstore.FeatureSet(
                "measurements",
                entities=[fstore.Entity("patient_id")],
                timestamp_key="timestamp",
                engine="spark",
            )
            measurements.set_targets(
                [
                    mlrun.datastore.targets.ParquetTarget(
                        path=f"ds://{self._target_profile.name}{self._prefix}/output"
                    )
                ],
                with_defaults=False,
            )
            source = mlrun.datastore.sources.ParquetSource(
                "myparquet", path=f"ds://{self._source_profile.name}{source_path}"
            )

            run = measurements.ingest(
                source,
                run_config=fstore.RunConfig(
                    local=False, function=spark_function, handler="ingest_handler"
                ),
            )

            assert (
                run.status.state == mlrun.common.runtimes.constants.RunStates.completed
            )
            expected_df = pd.read_parquet(self.assets_path / _SOURCE_FILE_NAME)
            assert len(measurements.to_dataframe()) == len(expected_df)
        finally:
            self._remove_prefix(source_store)
            self._remove_prefix(self._get_store(self._target_profile))

    def _register_profile(
        self, name: str, bucket: str
    ) -> mlrun.datastore.datastore_profile.DatastoreProfileS3:
        profile = mlrun.datastore.datastore_profile.DatastoreProfileS3(
            name=name,
            bucket=bucket,
            endpoint_url=self._endpoint_url,
            access_key_id=os.environ["MLRUN_SYSTEM_TESTS_S3_PROFILE_ACCESS_KEY_ID"],
            secret_key=os.environ["MLRUN_SYSTEM_TESTS_S3_PROFILE_SECRET_KEY"],
        )
        mlrun.datastore.datastore_profile.register_temporary_client_datastore_profile(
            profile
        )
        self.project.register_datastore_profile(profile)
        return profile

    def _create_spark_function(self) -> mlrun.runtimes.Spark3Runtime:
        image = os.environ.get("MLRUN_SYSTEM_TESTS_SPARK_FUNCTION_IMAGE")
        if not image:
            if not (mlrun.mlconf.spark_app_image and mlrun.mlconf.spark_app_image_tag):
                pytest.skip("Spark application image is not configured")
            mlrun.runtimes.Spark3Runtime.deploy_default_image()
            image = mlrun.runtimes.Spark3Runtime.default_mlrun_image

        spark_function = mlrun.code_to_function(
            name="spark-operator-s3-ingest",
            kind="spark",
            project=self.project_name,
            filename=str(
                pathlib.Path(__file__).absolute().parent
                / "spark_ingest_remote_test_code.py"
            ),
            image=image,
        )
        if not mlrun.runtimes.utils.extract_spark_version_from_image(image):
            # an image without a version tag (e.g. pinned by digest) is expected to be
            # built on the platform's configured Spark image
            spark_function.spec.spark_version = (
                mlrun.runtimes.utils.extract_spark_version_from_image(
                    f"{mlrun.mlconf.spark_app_image}:{mlrun.mlconf.spark_app_image_tag}"
                )
            )
        spark_function.with_driver_requests(cpu=1, mem="512m")
        spark_function.with_executor_requests(cpu=1, mem="512m")
        # a plain user env value takes precedence over the platform's S3 defaults
        spark_function.set_env("AWS_ENDPOINT_URL_S3", _UNRESOLVABLE_ENDPOINT_URL)
        # the source bucket is configured explicitly in Spark, the target bucket
        # relies on the endpoint that MLRun takes from the target's datastore profile
        spark_function.spec.spark_conf.update(
            {
                f"spark.hadoop.fs.s3a.bucket.{self._source_bucket}.endpoint": self._endpoint_url,
                f"spark.hadoop.fs.s3a.bucket.{self._source_bucket}.path.style.access": "true",
                f"spark.hadoop.fs.s3a.bucket.{self._target_bucket}.path.style.access": "true",
            }
        )
        return spark_function

    def _get_store(
        self, profile: mlrun.datastore.datastore_profile.DatastoreProfileS3
    ) -> mlrun.datastore.base.DataStore:
        store, _, _ = mlrun.store_manager.get_or_create_store(
            f"ds://{profile.name}", project_name=self.project_name
        )
        return store

    def _remove_prefix(self, store: mlrun.datastore.base.DataStore):
        # remove only the objects under this run's unique prefix; an empty listing
        # means there's nothing left to clean, while connection or permission
        # errors are raised
        if store.listdir(self._prefix):
            store.rm(self._prefix, recursive=True)

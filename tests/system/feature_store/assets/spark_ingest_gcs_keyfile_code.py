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

from pyspark.sql import SparkSession

import mlrun.feature_store.api

KEYFILE_AUTH_TYPE = "SERVICE_ACCOUNT_JSON_KEYFILE"


def ingest_handler(context):
    """
    Run the feature set ingest, then log whether the session authenticates to GCS with a
    service account keyfile. Only a boolean is logged, never the keyfile path or contents.

    :param context: The MLRun context of the ingest run.
    """
    # The session is created here (rather than by ingest) so it is still alive after the
    # ingest and its effective Hadoop configuration can be inspected.
    spark = SparkSession.builder.appName(f"{context.name}-{context.uid}").getOrCreate()
    try:
        mlrun.feature_store.api.ingest(mlrun_context=context, spark_context=spark)
        hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
        keyfile_auth = hadoop_conf.get("fs.gs.auth.type") == KEYFILE_AUTH_TYPE and bool(
            hadoop_conf.get("fs.gs.auth.service.account.json.keyfile")
        )
        context.log_result("gcs_keyfile_auth", keyfile_auth)
    finally:
        spark.stop()

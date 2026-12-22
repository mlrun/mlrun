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

import re
from typing import Union

import mlrun
from mlrun.features import Entity

# Internal Spark option that carries a GCS service account (the resolved credentials dict)
# from the GCS datastore to the Spark session setup. It never reaches Spark.
GCS_SERVICE_ACCOUNT_OPTION = "mlrun.internal.gcs.service_account"

_S3A_ENDPOINT_KEY_PATTERN = re.compile(r"fs\.s3a\.(bucket\.[^.]+\.)?endpoint")
_ROOT_URL_PATTERN = re.compile(r"https?://[^/?#]+")
_HADOOP_SPARK_OPTION_PREFIX = "spark.hadoop."
_S3A_SPARK_OPTION_PREFIX = f"{_HADOOP_SPARK_OPTION_PREFIX}fs.s3a."
_GCS_PROJECT_ID_SPARK_OPTION = f"{_HADOOP_SPARK_OPTION_PREFIX}fs.gs.project.id"


def spark_session_update_hadoop_options(session, spark_options) -> dict[str, str]:
    if GCS_SERVICE_ACCOUNT_OPTION in spark_options:
        # the Google libraries are an optional extra, import them only for GCS options
        # (aliased, so the import doesn't make 'mlrun' a local name in this function)
        import mlrun.datastore.google_cloud_storage as google_cloud_storage

        spark_options = google_cloud_storage.apply_spark_session_credentials(
            session=session, spark_options=spark_options
        )
    hadoop_conf = session.sparkContext._jsc.hadoopConfiguration()
    # validate all the options before setting any of them
    hadoop_assignments, non_hadoop_spark_options = _plan_hadoop_options(
        hadoop_conf=hadoop_conf, spark_options=spark_options
    )
    for key, value in hadoop_assignments:
        hadoop_conf.set(key, value)
    return non_hadoop_spark_options


def validate_hadoop_options(session, spark_options_list: list[dict]) -> None:
    """
    Check that the Hadoop options of several Spark option dicts don't conflict with the session's
    Hadoop configuration, or with each other, without changing the session. The dicts are checked
    in order, as if each were applied after the previous ones: their assignments are replayed on a
    copy of the session's Hadoop configuration, so a "${...}" reference in a preset value resolves
    as it would when the options are applied.

    A dict with the internal GCS service account option contributes only its S3A options and the
    GCS project ID, since applying it may rewrite its GCS authentication options. GCS credentials
    are never installed. Non-Hadoop options are ignored.

    :param session:            The Spark session whose Hadoop configuration the options would update.
    :param spark_options_list: Spark option dicts, in the order they would be applied.
    :raise MLRunInvalidArgumentError: If an option conflicts with a preset or earlier value.
    """
    hadoop_spark_options_list = [
        _get_validated_hadoop_spark_options(spark_options=spark_options)
        for spark_options in spark_options_list
    ]
    if not any(hadoop_spark_options_list):
        return
    hadoop_conf = session.sparkContext._jsc.hadoopConfiguration()
    # Hadoop's copy constructor keeps the raw values, so get() on the copy substitutes as on the original
    hadoop_conf_copy = session.sparkContext._jvm.org.apache.hadoop.conf.Configuration(
        hadoop_conf
    )
    for hadoop_spark_options in hadoop_spark_options_list:
        hadoop_assignments, _ = _plan_hadoop_options(
            hadoop_conf=hadoop_conf_copy, spark_options=hadoop_spark_options
        )
        for key, value in hadoop_assignments:
            hadoop_conf_copy.set(key, value)


def check_special_columns_exists(
    spark_df, entities: list[Union[Entity, str]], timestamp_key: str, label_column: str
):
    columns = spark_df.columns
    entities = entities or []
    entities = [
        entity.name if isinstance(entity, Entity) else entity for entity in entities
    ]
    missing_entities = [entity for entity in entities if entity not in columns]
    cases_message = "Please check the letter cases (uppercase or lowercase)"
    if missing_entities:
        raise mlrun.errors.MLRunInvalidArgumentError(
            f"There are missing entities from dataframe during ingestion. missing_entities: {missing_entities}."
            f" {cases_message}"
        )
    if timestamp_key and timestamp_key not in columns:
        raise mlrun.errors.MLRunInvalidArgumentError(
            f"timestamp_key is missing from dataframe during ingestion. timestamp_key: {timestamp_key}."
            f" {cases_message}"
        )
    if label_column and label_column not in columns:
        raise mlrun.errors.MLRunInvalidArgumentError(
            f"label_column is missing from dataframe during ingestion. label_column: {label_column}. "
            f"{cases_message}"
        )


def _get_validated_hadoop_spark_options(spark_options: dict) -> dict:
    """Select the Hadoop options of a Spark option dict that validate_hadoop_options replays.

    :param spark_options: Spark options, where Hadoop options have the "spark.hadoop." prefix.
    :return: The S3A options and the GCS project ID for a dict with the internal GCS service account
             option, otherwise all the Hadoop options.
    """
    if GCS_SERVICE_ACCOUNT_OPTION in spark_options:
        return {
            key: value
            for key, value in spark_options.items()
            if key.startswith(_S3A_SPARK_OPTION_PREFIX)
            or key == _GCS_PROJECT_ID_SPARK_OPTION
        }
    return {
        key: value
        for key, value in spark_options.items()
        if key.startswith(_HADOOP_SPARK_OPTION_PREFIX)
    }


def _plan_hadoop_options(
    hadoop_conf, spark_options: dict
) -> tuple[list[tuple[str, str]], dict]:
    """Check the Hadoop options of a Spark option dict against the Hadoop configuration, without
    changing it, and split the dict into Hadoop assignments and non-Hadoop options.

    :param hadoop_conf:   A Hadoop configuration, only read.
    :param spark_options: Spark options, where Hadoop options have the "spark.hadoop." prefix.
    :return: The Hadoop (key, value) assignments in order, and the non-Hadoop options.
    """
    hadoop_assignments = []
    non_hadoop_spark_options = {}
    for key, value in spark_options.items():
        if not key.startswith(_HADOOP_SPARK_OPTION_PREFIX):
            non_hadoop_spark_options[key] = value
            continue
        key = key[len(_HADOOP_SPARK_OPTION_PREFIX) :]
        original_value = hadoop_conf.get(key, None)
        if original_value and original_value != value:
            if _is_equivalent_s3a_endpoint(
                key=key, value_a=original_value, value_b=value
            ):
                # keep the preset endpoint, it differs only by a root trailing slash
                continue
            raise mlrun.errors.MLRunInvalidArgumentError(
                f"The 'spark.hadoop.{key}' value is in conflict due to a discrepancy "
                "with a previously established setting.\n"
                f"This issue arises if 'spark.hadoop.{key}' has been preset in the Spark session, "
                "or when using datastore profiles with differing security settings for this particular key."
            )
        hadoop_assignments.append((key, value))
    return hadoop_assignments, non_hadoop_spark_options


def _is_equivalent_s3a_endpoint(key: str, value_a: str, value_b: str) -> bool:
    """Check whether two values of an S3A endpoint key are the same service root URL,
    one of them with a single trailing slash (e.g. "https://host" and "https://host/").

    :param key:     Hadoop configuration key, without the "spark.hadoop." prefix.
    :param value_a: One endpoint value.
    :param value_b: The other endpoint value.
    :return: True if the key is an S3A endpoint key and the values are equivalent.
    """
    if not _S3A_ENDPOINT_KEY_PATTERN.fullmatch(key):
        return False
    shorter, longer = sorted([value_a, value_b], key=len)
    return longer == f"{shorter}/" and bool(_ROOT_URL_PATTERN.fullmatch(shorter))

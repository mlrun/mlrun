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

import copy
import fnmatch
import re
import sys
import types
from collections.abc import Iterator

import pytest

import mlrun.datastore.datastore_profile
import mlrun.datastore.s3
import mlrun.datastore.sources
import mlrun.datastore.targets
import mlrun.errors
import mlrun.feature_store as fstore
import mlrun.feature_store.api
import mlrun.model
import tests.datastore.spark_hadoop_fakes as spark_hadoop_fakes

_PROFILE_NAME = "ml_13206_target_prof"
_SECOND_PROFILE_NAME = "ml_13206_second_target_prof"
_SOURCE_PROFILE_NAME = "ml_13206_source_prof"
_ENDPOINT_URL = "http://minio.example:9000"
_OTHER_ENDPOINT_URL = "http://other.example:9000"
_ACCESS_KEY_ID = "placeholder-key-id"
_SECRET_KEY = "placeholder-secret"
_PRIOR_RUN_ID = "1700000000000_1"
_TARGET_NAME = "parquet"
_SECOND_TARGET_NAME = "parquet_second"
_TREE_TARGET_NAME = "parquet_tree"
_TARGET_DIRECTORIES = {_TARGET_NAME: "out", _TREE_TARGET_NAME: "tree/out"}
_INFERRED_STATS = {"price": {"mean": 4242.0}}


class _Recorder:
    """Records the storage and Spark side effects of an ingestion, in order."""

    def __init__(self) -> None:
        self.events = []
        self.objects = set()
        self.write_modes = []

    @property
    def removed_paths(self) -> list[str]:
        return [path for kind, path in self.events if kind == "rm"]

    @property
    def written_paths(self) -> list[str]:
        return [path for kind, path in self.events if kind == "write"]


class _FakeSparkSession:
    def __init__(
        self,
        recorder: _Recorder,
        preset: dict[str, str] | None = None,
        source_columns: tuple[str, ...] = ("ticker", "price"),
    ) -> None:
        self.hadoop_conf = spark_hadoop_fakes.FakeHadoopConfiguration(conf=preset or {})
        self.sparkContext = spark_hadoop_fakes.make_spark_context(
            hadoop_conf=self.hadoop_conf
        )
        self.recorder = recorder
        self.source_columns = source_columns
        # (path, matching objects) per source load
        self.loads = []
        self.stopped = False

    @property
    def read(self) -> "_FakeSparkReader":
        return _FakeSparkReader(session=self)

    def stop(self) -> None:
        self.stopped = True


class _FakeSparkReader:
    """Reads a source like Spark's file sources: it lists the objects matching the path
    when the dataframe is created."""

    def __init__(self, session: _FakeSparkSession) -> None:
        self._session = session

    def format(self, _read_format: str) -> "_FakeSparkReader":
        return self

    def load(self, **options) -> "_FakeSparkDataFrame":
        path = options["path"]
        recorder = self._session.recorder
        recorder.events.append(("load", path))
        matching_objects = sorted(
            obj for obj in recorder.objects if fnmatch.fnmatch(f"s3a://{obj}", path)
        )
        self._session.loads.append((path, matching_objects))
        return _FakeSparkDataFrame(
            session=self._session,
            recorder=recorder,
            columns=list(self._session.source_columns),
        )


class _FakeSparkDataFrame:
    def __init__(
        self,
        session: _FakeSparkSession,
        recorder: _Recorder,
        columns: list[str] | None = None,
    ) -> None:
        self.sparkSession = session
        self.columns = columns or ["ticker", "price"]
        self._recorder = recorder

    @property
    def dtypes(self) -> list[tuple[str, str]]:
        return [(column, "string") for column in self.columns]

    def persist(self) -> "_FakeSparkDataFrame":
        return self

    def count(self) -> int:
        return len(self.columns)

    @property
    def write(self) -> "_FakeSparkWriter":
        return _FakeSparkWriter(recorder=self._recorder)


class _FakeSparkWriter:
    def __init__(self, recorder: _Recorder) -> None:
        self._recorder = recorder
        self._mode = None

    def format(self, _write_format: str) -> "_FakeSparkWriter":
        return self

    def mode(self, mode: str) -> "_FakeSparkWriter":
        self._mode = mode
        return self

    def save(self, **options) -> None:
        self._recorder.events.append(("write", options["path"]))
        self._recorder.write_modes.append(self._mode)


class _FakeFeatureSetDB:
    """Persists feature-set snapshots: reload() returns the last saved snapshot, and
    save() records a copy of every snapshot it persists."""

    def __init__(self, featureset: fstore.FeatureSet) -> None:
        self._featureset = featureset
        self.persisted = copy.deepcopy(featureset.to_dict())
        self.saved_snapshots = []

    def save(self, *args, **kwargs) -> None:
        self.persisted = copy.deepcopy(self._featureset.to_dict())
        self.saved_snapshots.append(self.persisted)

    def reload(self, update_spec: bool = True) -> None:
        persisted = fstore.FeatureSet.from_dict(copy.deepcopy(self.persisted))
        self._featureset.status = persisted.status
        if update_spec:
            self._featureset.spec = persisted.spec


class TestSparkOverwriteRejectsConflictingS3AOptionsBeforePurge:
    """An engine=spark overwrite whose S3A Hadoop options conflict is rejected before the
    existing target data or its status record are removed, and before any write.
    """

    bucket = "ml-13206-bucket"

    @pytest.fixture(autouse=True)
    def fake_pyspark(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pyspark = types.ModuleType("pyspark")
        pyspark_sql = types.ModuleType("pyspark.sql")
        pyspark_sql.DataFrame = _FakeSparkDataFrame
        pyspark.sql = pyspark_sql
        monkeypatch.setitem(sys.modules, "pyspark", pyspark)
        monkeypatch.setitem(sys.modules, "pyspark.sql", pyspark_sql)

    @pytest.fixture(autouse=True)
    def isolated_store_manager(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mlrun.datastore.store_manager, "_stores", {})
        monkeypatch.setattr(mlrun.datastore.store_manager, "_secrets", {})

    @pytest.fixture
    def recorder(self, monkeypatch: pytest.MonkeyPatch) -> _Recorder:
        recorder = _Recorder()

        def fake_rm(store, path, recursive=False, maxdepth=None):
            removed_path = f"{store.endpoint}{path}"
            recorder.events.append(("rm", removed_path))
            recorder.objects = {
                obj for obj in recorder.objects if not obj.startswith(removed_path)
            }

        monkeypatch.setattr(mlrun.datastore.s3.S3Store, "rm", fake_rm)
        return recorder

    @pytest.fixture(autouse=True)
    def stub_inference(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_infer_from_static_df(df, featureset, *args, **kwargs):
            featureset.status.stats = copy.deepcopy(_INFERRED_STATS)
            return df

        monkeypatch.setattr(
            mlrun.feature_store.api, "_infer_from_static_df", fake_infer_from_static_df
        )

    @pytest.fixture
    def register_profile(self) -> Iterator:
        registered = []

        def register(name: str, bucket: str, endpoint_url: str | None) -> None:
            profile = mlrun.datastore.datastore_profile.DatastoreProfileS3(
                name=name,
                access_key_id=_ACCESS_KEY_ID,
                secret_key=_SECRET_KEY,
                bucket=bucket,
                endpoint_url=endpoint_url,
            )
            mlrun.datastore.datastore_profile.register_temporary_client_datastore_profile(
                profile
            )
            registered.append(name)

        yield register
        for name in registered:
            mlrun.datastore.datastore_profile.remove_temporary_client_datastore_profile(
                name
            )

    @pytest.mark.parametrize(
        "bucket, profile_endpoint_url, preset_key_suffix, preset_value",
        [
            ("ml-13206-bucket", _OTHER_ENDPOINT_URL, "endpoint", _ENDPOINT_URL),
            ("ml-13206-bucket", _ENDPOINT_URL, "access.key", "other-key-id"),
            ("ml.13206.bucket", f"{_ENDPOINT_URL}/", "endpoint", _ENDPOINT_URL),
        ],
        ids=[
            "C_endpoint_other_host",
            "E_access_key_differs",
            "A_dotted_bucket_root_slash",
        ],
    )
    def test_conflicting_target_option_rejected_before_purge(
        self,
        rundb_mock,
        recorder: _Recorder,
        register_profile,
        bucket: str,
        profile_endpoint_url: str,
        preset_key_suffix: str,
        preset_value: str,
    ) -> None:
        register_profile(_PROFILE_NAME, bucket, profile_endpoint_url)
        conflicting_key = f"fs.s3a.bucket.{bucket}.{preset_key_suffix}"
        session = _FakeSparkSession(
            recorder=recorder, preset={conflicting_key: preset_value}
        )
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, bucket)},
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.{conflicting_key}"),
        ):
            featureset.ingest(
                _FakeSparkDataFrame(session=session, recorder=recorder),
                targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
                spark_context=session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, bucket)},
        )
        assert not session.stopped

    def test_compatible_overwrite_purges_once_before_write(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        session = _FakeSparkSession(
            recorder=recorder,
            preset={f"fs.s3a.bucket.{self.bucket}.endpoint": _ENDPOINT_URL},
        )
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )

        featureset.ingest(
            _FakeSparkDataFrame(session=session, recorder=recorder),
            targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
            spark_context=session,
        )

        new_target = featureset.status.targets[_TARGET_NAME]
        assert new_target.status == "ready"
        assert new_target.run_id not in (None, _PRIOR_RUN_ID)
        assert recorder.events == [
            ("rm", f"{self.bucket}/out/{_PRIOR_RUN_ID}/"),
            ("write", f"s3a://{self.bucket}/out/{new_target.run_id}/"),
        ]
        assert recorder.write_modes == ["overwrite"]
        assert not recorder.objects
        final_target = self._snapshot_targets(featureset_db.saved_snapshots[-1])[
            _TARGET_NAME
        ]
        assert final_target["run_id"] == new_target.run_id
        assert not session.stopped

    def test_conflict_between_targets_rejected_before_purge(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        register_profile(_SECOND_PROFILE_NAME, self.bucket, _OTHER_ENDPOINT_URL)
        session = _FakeSparkSession(recorder=recorder)
        prior_targets = {
            _TARGET_NAME: (_PROFILE_NAME, self.bucket),
            _SECOND_TARGET_NAME: (_SECOND_PROFILE_NAME, self.bucket),
        }
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock, recorder=recorder, prior_targets=prior_targets
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.fs.s3a.bucket.{self.bucket}.endpoint"),
        ):
            featureset.ingest(
                _FakeSparkDataFrame(session=session, recorder=recorder),
                targets=[
                    self._make_target(_TARGET_NAME, _PROFILE_NAME),
                    self._make_target(_SECOND_TARGET_NAME, _SECOND_PROFILE_NAME),
                ],
                spark_context=session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets=prior_targets,
        )
        assert session.hadoop_conf.set_keys == []

    def test_conflict_on_dataframe_session_rejected_before_purge(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        register_profile(_PROFILE_NAME, self.bucket, _OTHER_ENDPOINT_URL)
        supplied_session = _FakeSparkSession(recorder=recorder)
        dataframe_session = _FakeSparkSession(
            recorder=recorder,
            preset={f"fs.s3a.bucket.{self.bucket}.endpoint": _ENDPOINT_URL},
        )
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.fs.s3a.bucket.{self.bucket}.endpoint"),
        ):
            featureset.ingest(
                _FakeSparkDataFrame(session=dataframe_session, recorder=recorder),
                targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
                spark_context=supplied_session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )
        assert not supplied_session.stopped

    def test_overwrite_keeps_inferred_status(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        session = _FakeSparkSession(recorder=recorder)
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )

        featureset.ingest(
            _FakeSparkDataFrame(session=session, recorder=recorder),
            targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
            spark_context=session,
        )

        assert recorder.removed_paths == [f"{self.bucket}/out/{_PRIOR_RUN_ID}/"]
        assert featureset.status.stats == _INFERRED_STATS
        assert featureset_db.saved_snapshots[-1]["status"]["stats"] == _INFERRED_STATS

    def test_append_never_purges(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        session = _FakeSparkSession(recorder=recorder)
        featureset, _ = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )

        featureset.ingest(
            _FakeSparkDataFrame(session=session, recorder=recorder),
            targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
            spark_context=session,
            overwrite=False,
        )

        assert recorder.removed_paths == []
        assert recorder.written_paths == [f"s3a://{self.bucket}/out/{_PRIOR_RUN_ID}/"]
        assert recorder.write_modes == ["append"]
        assert featureset.status.targets[_TARGET_NAME].run_id == _PRIOR_RUN_ID

    def test_conflicting_source_option_rejected_before_purge(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        source_bucket = "ml-13206-source-bucket"
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        register_profile(_SOURCE_PROFILE_NAME, source_bucket, _OTHER_ENDPOINT_URL)
        source_endpoint_key = f"fs.s3a.bucket.{source_bucket}.endpoint"
        session = _FakeSparkSession(
            recorder=recorder, preset={source_endpoint_key: _ENDPOINT_URL}
        )
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.{source_endpoint_key}"),
        ):
            featureset.ingest(
                mlrun.datastore.sources.ParquetSource(
                    path=f"ds://{_SOURCE_PROFILE_NAME}/in/data.parquet"
                ),
                targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
                spark_context=session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )
        # rejected before the source was read, without changing the session
        assert session.loads == []
        assert session.hadoop_conf.set_keys == []
        assert session.hadoop_conf.conf == {source_endpoint_key: _ENDPOINT_URL}
        assert not session.stopped

    def test_source_read_after_purge(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        # the source glob also covers the previous output of the target
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        session = _FakeSparkSession(recorder=recorder)
        featureset, _ = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TREE_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )
        raw_object = f"{self.bucket}/tree/raw/snapshot/raw.parquet"
        old_object = f"{self.bucket}/tree/out/{_PRIOR_RUN_ID}/old.parquet"
        recorder.objects.add(raw_object)
        source_glob = f"s3a://{self.bucket}/tree/*/*/*.parquet"
        assert all(
            fnmatch.fnmatch(f"s3a://{obj}", source_glob)
            for obj in [raw_object, old_object]
        )
        assert recorder.objects == {raw_object, old_object}

        featureset.ingest(
            mlrun.datastore.sources.ParquetSource(
                path=f"ds://{_PROFILE_NAME}/tree/*/*/*.parquet"
            ),
            targets=[self._make_target(_TREE_TARGET_NAME, _PROFILE_NAME)],
            spark_context=session,
        )

        new_run_id = featureset.status.targets[_TREE_TARGET_NAME].run_id
        assert new_run_id not in (None, _PRIOR_RUN_ID)
        assert recorder.events == [
            ("rm", f"{self.bucket}/tree/out/{_PRIOR_RUN_ID}/"),
            ("load", source_glob),
            ("write", f"s3a://{self.bucket}/tree/out/{new_run_id}/"),
        ]
        assert session.loads == [(source_glob, [raw_object])]
        assert recorder.objects == {raw_object}

    def test_passthrough_checks_columns_without_writing(
        self, rundb_mock, recorder: _Recorder, register_profile, monkeypatch
    ) -> None:
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        target_options_calls = _record_target_spark_options_calls(
            monkeypatch=monkeypatch
        )
        source_path = f"ds://{_PROFILE_NAME}/in/data.parquet"

        missing_entity_session = _FakeSparkSession(
            recorder=recorder, source_columns=("price",)
        )
        featureset, _ = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
            passthrough=True,
        )
        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError, match="missing entities"
        ):
            featureset.ingest(
                mlrun.datastore.sources.ParquetSource(path=source_path),
                targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
                spark_context=missing_entity_session,
            )

        session = _FakeSparkSession(recorder=recorder)
        featureset, _ = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
            passthrough=True,
        )
        featureset.ingest(
            mlrun.datastore.sources.ParquetSource(path=source_path),
            targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
            spark_context=session,
        )

        assert len(session.loads) == 1
        assert recorder.written_paths == []
        assert target_options_calls == []

    def test_substituted_target_conflict_rejected_before_purge(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        second_bucket = "ml-13206-second-bucket"
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        register_profile(_SECOND_PROFILE_NAME, second_bucket, _OTHER_ENDPOINT_URL)
        first_endpoint_key = f"fs.s3a.bucket.{self.bucket}.endpoint"
        second_endpoint_key = f"fs.s3a.bucket.{second_bucket}.endpoint"
        # the second bucket's preset endpoint references the first bucket's, preset to ""
        preset = {
            first_endpoint_key: "",
            second_endpoint_key: f"${{{first_endpoint_key}}}",
        }
        session = _FakeSparkSession(recorder=recorder, preset=preset)
        prior_targets = {
            _TARGET_NAME: (_PROFILE_NAME, self.bucket),
            _SECOND_TARGET_NAME: (_SECOND_PROFILE_NAME, second_bucket),
        }
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock, recorder=recorder, prior_targets=prior_targets
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.{second_endpoint_key}"),
        ):
            featureset.ingest(
                _FakeSparkDataFrame(session=session, recorder=recorder),
                targets=[
                    self._make_target(_TARGET_NAME, _PROFILE_NAME),
                    self._make_target(_SECOND_TARGET_NAME, _SECOND_PROFILE_NAME),
                ],
                spark_context=session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets=prior_targets,
        )
        assert session.hadoop_conf.set_keys == []
        assert session.hadoop_conf.conf == preset

    def test_source_and_target_conflict_rejected_before_source_read(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        # the source and the target use the same bucket with different endpoints
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        register_profile(_SOURCE_PROFILE_NAME, self.bucket, _OTHER_ENDPOINT_URL)
        session = _FakeSparkSession(recorder=recorder)
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.fs.s3a.bucket.{self.bucket}.endpoint"),
        ):
            featureset.ingest(
                mlrun.datastore.sources.ParquetSource(
                    path=f"ds://{_SOURCE_PROFILE_NAME}/in/data.parquet"
                ),
                targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
                spark_context=session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )
        assert session.loads == []
        assert session.hadoop_conf.set_keys == []

    def test_bigquery_source_options_rejected_before_purge(
        self, rundb_mock, recorder: _Recorder, register_profile
    ) -> None:
        # BigQuerySource has no get_spark_options, it passes its spark_options to the reader
        register_profile(_PROFILE_NAME, self.bucket, _ENDPOINT_URL)
        endpoint_key = f"fs.s3a.bucket.{self.bucket}.endpoint"
        session = _FakeSparkSession(recorder=recorder)
        featureset, featureset_db = self._make_featureset(
            rundb_mock=rundb_mock,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )
        source = mlrun.datastore.sources.BigQuerySource(
            name="ml_13206_bq",
            table="ml_13206_dataset.ml_13206_table",
            spark_options={f"spark.hadoop.{endpoint_key}": _OTHER_ENDPOINT_URL},
        )
        with pytest.raises(NotImplementedError):
            source.get_spark_options()

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match=re.escape(f"spark.hadoop.{endpoint_key}"),
        ):
            featureset.ingest(
                source,
                targets=[self._make_target(_TARGET_NAME, _PROFILE_NAME)],
                spark_context=session,
            )

        self._assert_untouched(
            featureset=featureset,
            featureset_db=featureset_db,
            recorder=recorder,
            prior_targets={_TARGET_NAME: (_PROFILE_NAME, self.bucket)},
        )
        assert session.loads == []
        assert session.hadoop_conf.set_keys == []

    def _make_featureset(
        self,
        rundb_mock,
        recorder: _Recorder,
        prior_targets: dict[str, tuple[str, str]],
        passthrough: bool = False,
    ) -> tuple[fstore.FeatureSet, _FakeFeatureSetDB]:
        featureset = fstore.FeatureSet(
            "ml-13206-fset",
            entities=[fstore.Entity("ticker")],
            engine="spark",
            passthrough=passthrough,
        )
        featureset._run_db = rundb_mock
        # the state a previous successful ingestion left in the DB and in storage
        for target_name, (profile_name, bucket) in prior_targets.items():
            featureset.status.update_target(
                mlrun.model.DataTarget(
                    kind="parquet",
                    name=target_name,
                    path=self._prior_target_path(profile_name, target_name),
                )
            )
            featureset.status.targets[target_name].run_id = _PRIOR_RUN_ID
            featureset.status.targets[target_name].status = "ready"
            recorder.objects.add(
                f"{bucket}/{self._directory(target_name)}/{_PRIOR_RUN_ID}/old.parquet"
            )
        featureset_db = _FakeFeatureSetDB(featureset=featureset)
        featureset.save = featureset_db.save
        featureset.reload = featureset_db.reload
        return featureset, featureset_db

    def _make_target(
        self, target_name: str, profile_name: str
    ) -> mlrun.datastore.targets.ParquetTarget:
        return mlrun.datastore.targets.ParquetTarget(
            name=target_name,
            path=f"ds://{profile_name}/{self._directory(target_name)}",
            partitioned=False,
        )

    def _assert_untouched(
        self,
        featureset: fstore.FeatureSet,
        featureset_db: _FakeFeatureSetDB,
        recorder: _Recorder,
        prior_targets: dict[str, tuple[str, str]],
    ) -> None:
        assert recorder.removed_paths == []
        assert recorder.written_paths == []
        assert len(recorder.objects) == len(prior_targets)
        for snapshot in [featureset_db.persisted, *featureset_db.saved_snapshots]:
            snapshot_targets = self._snapshot_targets(snapshot)
            for target_name, (profile_name, _) in prior_targets.items():
                assert snapshot_targets[target_name]["run_id"] == _PRIOR_RUN_ID
                assert snapshot_targets[target_name]["status"] == "ready"
                assert snapshot_targets[target_name]["path"] == (
                    self._prior_target_path(profile_name, target_name)
                )
        for target_name, (profile_name, _) in prior_targets.items():
            status_target = featureset.status.targets[target_name]
            assert status_target.run_id == _PRIOR_RUN_ID
            assert status_target.status == "ready"
            assert status_target.path == self._prior_target_path(
                profile_name, target_name
            )

    def _prior_target_path(self, profile_name: str, target_name: str) -> str:
        return f"ds://{profile_name}/{self._directory(target_name)}/{{run_id}}/"

    @staticmethod
    def _directory(target_name: str) -> str:
        return _TARGET_DIRECTORIES.get(target_name, f"{target_name}-dir")

    @staticmethod
    def _snapshot_targets(snapshot: dict) -> dict[str, dict]:
        return {target["name"]: target for target in snapshot["status"]["targets"]}


def _record_target_spark_options_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls = []
    get_spark_options = mlrun.datastore.targets.ParquetTarget.get_spark_options

    def record_get_spark_options(target, *args, **kwargs):
        calls.append(target.name)
        return get_spark_options(target, *args, **kwargs)

    monkeypatch.setattr(
        mlrun.datastore.targets.ParquetTarget,
        "get_spark_options",
        record_get_spark_options,
    )
    return calls

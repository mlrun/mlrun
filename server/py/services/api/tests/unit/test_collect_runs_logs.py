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
import asyncio
import contextlib
import datetime
import time
import unittest.mock

import deepdiff
import fastapi.testclient
import pytest
import sqlalchemy.orm.session

import mlrun.common.runtimes.constants
import mlrun.common.schemas
import mlrun.config

import framework.db.sqldb.models
import framework.utils.clients.log_collector
import framework.utils.singletons.db
import services.api.crud
from services.api.daemon import daemon
from services.api.tests.unit.utils.clients.test_log_collector import (
    BaseLogCollectorResponse,
    ListRunsResponse,
)


class TestCollectRunSLogs:
    def setup_method(self):
        # setting semaphore for each setup to ensure event loop is already running
        self.start_log_limit = asyncio.Semaphore(1)

    @pytest.mark.asyncio
    async def test_collect_logs_with_runs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"
        run_uids = ["some_uid", "some_uid2", "some_uid3"]
        for run_uid in run_uids:
            for i in range(3):
                _create_new_run(
                    db, project_name, uid=run_uid, name=run_uid, iteration=i, kind="job"
                )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == 3

        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        framework.utils.singletons.db.get_db().update_runs_requested_logs = (
            unittest.mock.Mock()
        )
        framework.utils.singletons.db.get_db().list_runs = unittest.mock.Mock(
            return_value=runs
        )

        await daemon.service._initiate_logs_collection(self.start_log_limit)

        assert (
            framework.utils.singletons.db.get_db().update_runs_requested_logs.call_count
            == 1
        )
        assert (
            deepdiff.DeepDiff(
                framework.utils.singletons.db.get_db().update_runs_requested_logs.call_args[
                    1
                ]["uids"],
                run_uids,
                ignore_order=True,
            )
            == {}
        )

    @pytest.mark.asyncio
    async def test_collect_logs_with_no_runs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == 0

        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        framework.utils.singletons.db.get_db().update_runs_requested_logs = (
            unittest.mock.Mock()
        )

        await daemon.service._initiate_logs_collection(self.start_log_limit)

        assert (
            framework.utils.singletons.db.get_db().update_runs_requested_logs.call_count
            == 0
        )

    @pytest.mark.asyncio
    async def test_collect_logs_on_startup(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        # run the loop once to initialize the time window tracker and set it to the current time before completing the
        # following runs. (this simulates the first ever startup of the server before any runs are created)
        await daemon.service._verify_log_collection_started_on_startup(
            self.start_log_limit
        )

        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"
        run_uids = ["some_uid", "some_uid2", "some_uid3"]
        for run_uid in run_uids:
            for i in range(3):
                _create_new_run(
                    db,
                    project_name,
                    uid=run_uid,
                    name=run_uid,
                    iteration=i,
                    kind="job",
                    state=mlrun.common.runtimes.constants.RunStates.completed,
                )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == 3

        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        framework.utils.singletons.db.get_db().update_runs_requested_logs = (
            unittest.mock.Mock()
        )
        framework.utils.singletons.db.get_db().list_runs = unittest.mock.Mock(
            return_value=runs
        )

        await daemon.service._verify_log_collection_started_on_startup(
            self.start_log_limit
        )

        assert (
            framework.utils.singletons.db.get_db().update_runs_requested_logs.call_count
            == 1
        )
        assert (
            deepdiff.DeepDiff(
                framework.utils.singletons.db.get_db().update_runs_requested_logs.call_args[
                    1
                ]["uids"],
                run_uids,
                ignore_order=True,
            )
            == {}
        )

    @pytest.mark.asyncio
    async def test_collect_logs_for_old_runs_on_startup(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        # change mlrun config so that the old run will be considered as old
        mlrun.mlconf.runtime_resources_deletion_grace_period = 2

        # run the loop once to initialize the time window tracker and set it to the current time before completing the
        # following runs. (this simulates the first ever startup of the server before any runs are created)
        await daemon.service._verify_log_collection_started_on_startup(
            self.start_log_limit
        )

        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"
        new_uid = "new_uid"
        old_uid = "old_uid"

        # create first run
        _create_new_run(
            db,
            project_name,
            uid=old_uid,
            name=old_uid,
            kind="job",
            state=mlrun.common.runtimes.constants.RunStates.completed,
        )

        # sleep for 3 seconds to make sure the runs are not created at the same time
        time.sleep(3)

        # create second run
        _, _, _, _, new_run = _create_new_run(
            db,
            project_name,
            uid=new_uid,
            name=new_uid,
            kind="job",
            state=mlrun.common.runtimes.constants.RunStates.completed,
        )

        # verify that we have 2 runs
        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == 2

        log_collector_call_mock = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        monkeypatch.setattr(log_collector, "_call", log_collector_call_mock)
        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )
        list_runs_mock = unittest.mock.Mock(return_value=[new_run])
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "list_runs",
            list_runs_mock,
        )

        await daemon.service._verify_log_collection_started_on_startup(
            self.start_log_limit
        )

        assert update_runs_requested_logs_mock.call_count == 1
        assert len(update_runs_requested_logs_mock.call_args[1]["uids"]) == 1
        assert update_runs_requested_logs_mock.call_args[1]["uids"][0] == new_uid

    @pytest.mark.asyncio
    async def test_collect_logs_on_startup_for_runs_over_limit(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        # run the loop once to initialize the time window tracker and set it to the current time before completing the
        # following runs. (this simulates the first ever startup of the server before any runs are created)
        await daemon.service._verify_log_collection_started_on_startup(
            self.start_log_limit
        )

        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"
        num_of_runs = int(mlrun.mlconf.log_collector.start_logs_startup_run_limit) * 2
        run_uids = [f"some_uid_{i}" for i in range(num_of_runs)]
        for run_uid in run_uids:
            _create_new_run(
                db,
                project_name,
                uid=run_uid,
                name=run_uid,
                kind="job",
                state=mlrun.common.runtimes.constants.RunStates.completed,
            )

        # verify that we have 1000 runs
        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == num_of_runs

        # sort the runs by their uid, so we can predict the order of the calls
        # split the uid by "_" and take the last part, which is the number
        runs = sorted(runs, key=lambda run: int(run["metadata"]["uid"].split("_")[-1]))

        log_collector_call_mock = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        monkeypatch.setattr(log_collector, "_call", log_collector_call_mock)
        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )
        list_runs_mock = unittest.mock.Mock(
            return_value=runs[
                : int(mlrun.mlconf.log_collector.start_logs_startup_run_limit)
            ]
        )
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "list_runs",
            list_runs_mock,
        )

        await daemon.service._verify_log_collection_started_on_startup(
            self.start_log_limit
        )

        # we expect to call update_runs_requested_logs twice - once for the runs that are under the limit,
        # and once for the rest
        assert update_runs_requested_logs_mock.call_count == 2

        # first call should have the number of runs that are under the limit
        assert len(update_runs_requested_logs_mock.call_args_list[0][1]["uids"]) == int(
            mlrun.mlconf.log_collector.start_logs_startup_run_limit
        )
        # second call should have the rest of the runs
        assert len(
            update_runs_requested_logs_mock.call_args_list[1][1]["uids"]
        ) == num_of_runs - int(mlrun.mlconf.log_collector.start_logs_startup_run_limit)

        # the runs are not sorted by creation time, so we can only verify there is no intersection between the two calls
        assert (
            len(
                set(
                    update_runs_requested_logs_mock.call_args_list[0][1]["uids"]
                ).intersection(
                    update_runs_requested_logs_mock.call_args_list[1][1]["uids"]
                )
            )
            == 0
        )

    @pytest.mark.asyncio
    async def test_collect_logs_consecutive_failures(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"
        success_uid = "success_uid"
        failure_uid = "failure_uid"

        for run_uid in [success_uid, failure_uid]:
            _create_new_run(
                db,
                project_name,
                uid=run_uid,
                name=run_uid,
                kind="job",
                state=mlrun.common.runtimes.constants.RunStates.completed,
            )

        # verify that we have 2 runs
        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == 2

        # change the max_consecutive_start_log_requests to 2, as per the following calculation:
        # max_consecutive_start_log_requests = int(
        #         int(config.log_collector.failed_runs_grace_period)
        #         / int(config.log_collector.periodic_start_log_interval)
        #     )
        mlrun.mlconf.log_collector.failed_runs_grace_period = 20
        mlrun.mlconf.log_collector.periodic_start_log_interval = 10

        # `list_distinct_runs_uids` doesn't guarantee row order, so the mocked
        # responses are keyed by run uid rather than by call order.
        responses_by_uid = {
            failure_uid: iter(
                [
                    # fails on both attempts, exhausting the consecutive
                    # start-log budget (max_consecutive_start_log_requests == 2)
                    BaseLogCollectorResponse(False, "some error"),
                    BaseLogCollectorResponse(False, "some error"),
                ]
            ),
            success_uid: iter(
                [
                    # succeeds on the first attempt, resetting its counter
                    BaseLogCollectorResponse(True, ""),
                    BaseLogCollectorResponse(False, "some error"),
                ]
            ),
        }

        def _call_mock(endpoint, request):
            return next(responses_by_uid[request.runUID])

        log_collector_call_mock = unittest.mock.AsyncMock(side_effect=_call_mock)
        monkeypatch.setattr(log_collector, "_call", log_collector_call_mock)
        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )
        list_runs_mock = unittest.mock.Mock(return_value=runs)
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "list_runs",
            list_runs_mock,
        )
        # Giving up on a run after exhausting consecutive start-log attempts is
        # the terminal "logs will never be collected" signal — it publishes the
        # MLRun.LogCollector.Failed system event.
        publish_mock = unittest.mock.MagicMock()
        monkeypatch.setattr(
            "services.api.utils.events.log_collector_errors.publish_log_collector_failed",
            publish_mock,
        )

        for i in range(3):
            await daemon.service._initiate_logs_collection(self.start_log_limit)

        assert update_runs_requested_logs_mock.call_count == 2
        # verify that `failure_uid` is also updated in the second call
        assert failure_uid in update_runs_requested_logs_mock.call_args[1]["uids"]

        # the event fires for the run we gave up on (failure_uid) and never for
        # success_uid, whose counter was reset on its successful attempt
        assert publish_mock.call_count >= 1
        emitted_run_uids = {
            call.kwargs["run_uid"] for call in publish_mock.call_args_list
        }
        assert emitted_run_uids == {failure_uid}
        assert all(
            call.kwargs["project"] == project_name
            for call in publish_mock.call_args_list
        )

    @pytest.mark.asyncio
    async def test_collect_logs_with_runs_fails(
        self, db: sqlalchemy.orm.session.Session, client: fastapi.testclient.TestClient
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"
        run_uids = ["some_uid", "some_uid2", "some_uid3"]
        for run_uid in run_uids:
            for i in range(3):
                _create_new_run(
                    db, project_name, uid=run_uid, name=run_uid, iteration=i, kind="job"
                )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[False],
            only_uids=False,
        )
        assert len(runs) == 3

        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(False, "some error")
        )
        framework.utils.singletons.db.get_db().update_runs_requested_logs = (
            unittest.mock.Mock()
        )

        await daemon.service._initiate_logs_collection(self.start_log_limit)

        assert (
            framework.utils.singletons.db.get_db().update_runs_requested_logs.call_count
            == 0
        )

    @pytest.mark.asyncio
    async def test_start_log_for_run_success_local_kind(
        self, db: sqlalchemy.orm.session.Session, client: fastapi.testclient.TestClient
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        _, _, uid, _, run = _create_new_run(db, "some-project")
        run_uid = await daemon.service._start_log_for_run(
            run, self.start_log_limit, raise_on_error=False
        )
        assert run_uid == uid
        assert log_collector._call.call_count == 0

    @pytest.mark.asyncio
    async def test_start_log_for_run_success_job_kind(
        self, db: sqlalchemy.orm.session.Session, client: fastapi.testclient.TestClient
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        _, _, uid, _, run = _create_new_run(db, "some-project", kind="job")
        run_uid = await daemon.service._start_log_for_run(
            run, self.start_log_limit, raise_on_error=False
        )
        assert run_uid == uid
        assert log_collector._call.call_count == 1

    @pytest.mark.asyncio
    async def test_start_log_for_run_success_dask_kind(
        self, db: sqlalchemy.orm.session.Session, client: fastapi.testclient.TestClient
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        project_name = "some-project"
        uid = "my-uid"
        function_name = "some-function"
        function = f"{project_name}/{function_name}@{uid}"

        _, _, uid, _, run = _create_new_run(
            db, "some-project", kind="dask", function=function
        )
        run_uid = await daemon.service._start_log_for_run(
            run, self.start_log_limit, raise_on_error=False
        )
        assert run_uid == uid
        # not expected to call start log, because dask is not log collectable runtime
        assert log_collector._call.call_count == 0

    @pytest.mark.asyncio
    async def test_start_log_for_run_failure(
        self, db: sqlalchemy.orm.session.Session, client: fastapi.testclient.TestClient
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(False, "some error")
        )
        _, _, uid, _, run = _create_new_run(db, "some-project", kind="job")
        run_uid = await daemon.service._start_log_for_run(
            run, self.start_log_limit, raise_on_error=False
        )
        assert run_uid is None
        assert log_collector._call.call_count == 1

    @pytest.mark.asyncio
    async def test_stop_logs(
        self, db: sqlalchemy.orm.session.Session, client: fastapi.testclient.TestClient
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )

        # create a mock runs list
        num_of_runs, num_of_projects = 1000, 2
        runs, run_uids = [], []
        stop_logs_run_uids_chunk_size = 200

        for i in range(num_of_projects):
            project_name = f"some-project-{i}"
            for j in range(num_of_runs):
                run_uid = f"some-uid-{j}"
                runs.append(
                    {
                        "metadata": {
                            "project": project_name,
                            "uid": run_uid,
                        }
                    }
                )
                if run_uid not in run_uids:
                    run_uids.append(run_uid)

        await daemon.service._stop_logs_for_runs(
            runs, chunk_size=stop_logs_run_uids_chunk_size
        )

        # every time we stop <stop_logs_run_uids_chunk_size> amoutn of runs
        assert log_collector._call.call_count == num_of_projects * (
            num_of_runs / stop_logs_run_uids_chunk_size
        )

        stop_log_request = log_collector._call.call_args_list[0].args[1]

        # verify that the stop log request is correct, with the first project name
        assert stop_log_request.project == "some-project-0"
        assert len(stop_log_request.runUIDs) == stop_logs_run_uids_chunk_size
        assert (
            deepdiff.DeepDiff(
                list(stop_log_request.runUIDs),
                # takes the first <stop_logs_run_uids_chunk_size> runs
                run_uids[:stop_logs_run_uids_chunk_size],
                ignore_order=True,
            )
            == {}
        )

    @pytest.mark.asyncio
    async def test_release_finished_runs_logs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        project_name = "some-project"
        services.api.crud.Projects().create_project(
            db,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
                spec=mlrun.common.schemas.ProjectSpec(),
            ),
        )
        states = mlrun.common.runtimes.constants.RunStates
        old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=5)
        # uid -> (state, last update time)
        runs = {
            "old-completed": (states.completed, old),
            "old-unknown": (states.unknown, old),
            "old-retried": (states.error, old),
            "recent-completed": (states.completed, None),
            "old-running": (states.running, old),
        }
        for uid, (state, updated) in runs.items():
            _create_new_run(
                db, project_name, uid=uid, name=uid, kind="job", state=state
            )
            if updated:
                framework.utils.singletons.db.get_db().update_db_object(
                    db,
                    framework.db.sqldb.models.Run,
                    filters={"uid": uid},
                    updated=updated,
                )
        updated_before = {
            run.uid: run.updated
            for run in framework.utils.singletons.db.get_db().list_runs(
                db, project=project_name, return_as_run_structs=False
            )
        }

        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        log_collector._call_stream = unittest.mock.MagicMock(
            return_value=ListRunsResponse(
                run_uids=[
                    "old-completed",
                    "old-unknown",
                    "old-retried-attempt-2",
                    "recent-completed",
                    "old-running",
                    "deleted-run",
                ]
            )
        )

        await daemon.service._release_finished_runs_logs()

        assert log_collector._call_stream.call_args[0][0] == "ListRunsInProgress"
        assert log_collector._call_stream.call_args[0][1].project == project_name
        assert log_collector._call.call_count == 1
        assert log_collector._call.call_args[0][0] == "StopLogs"
        stop_log_request = log_collector._call.call_args[0][1]
        assert stop_log_request.project == project_name
        # retried run is stopped by the uid the log collector holds, run missing from the DB is stopped as well
        assert sorted(stop_log_request.runUIDs) == [
            "deleted-run",
            "old-completed",
            "old-retried-attempt-2",
            "old-unknown",
        ]

        runs_after = framework.utils.singletons.db.get_db().list_runs(
            db, project=project_name, return_as_run_structs=False
        )
        requested_logs = {run.uid: run.requested_logs for run in runs_after}
        assert requested_logs == {
            "old-completed": True,
            "old-unknown": True,
            "old-retried": True,
            "recent-completed": False,
            "old-running": False,
        }
        # last update time is kept
        assert {run.uid: run.updated for run in runs_after} == updated_before

    @pytest.mark.asyncio
    async def test_release_finished_runs_logs_stop_failure(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        project_name = "some-project"
        services.api.crud.Projects().create_project(
            db,
            mlrun.common.schemas.Project(
                metadata=mlrun.common.schemas.ProjectMetadata(name=project_name),
                spec=mlrun.common.schemas.ProjectSpec(),
            ),
        )
        _create_new_run(
            db,
            project_name,
            uid="old-completed",
            name="old-completed",
            kind="job",
            state=mlrun.common.runtimes.constants.RunStates.completed,
        )
        framework.utils.singletons.db.get_db().update_db_object(
            db,
            framework.db.sqldb.models.Run,
            filters={"uid": "old-completed"},
            updated=datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=5),
        )

        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            side_effect=RuntimeError("stop logs failed")
        )
        log_collector._call_stream = unittest.mock.MagicMock(
            return_value=ListRunsResponse(run_uids=["old-completed"])
        )

        await daemon.service._release_finished_runs_logs()

        assert log_collector._call.call_count == 1
        runs = framework.utils.singletons.db.get_db().list_runs(
            db, project=project_name, return_as_run_structs=False
        )
        # not updated after a failed stop
        assert runs[0].requested_logs is False

    @pytest.mark.asyncio
    async def test_release_finished_runs_logs_hyper_param_run(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        project_name = "some-project"
        _create_project(db, project_name)
        states = mlrun.common.runtimes.constants.RunStates
        # the parent is still running, while one of its iterations finished long ago
        _create_new_run(
            db, project_name, uid="hp", name="hp", iteration=0, state=states.running
        )
        _create_new_run(
            db, project_name, uid="hp", name="hp", iteration=1, state=states.completed
        )
        _set_runs_updated(db, "hp", datetime.timedelta(hours=5))

        log_collector = _mock_log_collector(["hp"])

        await daemon.service._release_finished_runs_logs()

        assert log_collector._call.call_count == 0
        runs = framework.utils.singletons.db.get_db().list_runs(
            db, project=project_name, uid="hp", return_as_run_structs=False
        )
        assert all(run.requested_logs is False for run in runs)

    @pytest.mark.asyncio
    async def test_release_finished_runs_logs_in_chunks(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        project_name = "some-project"
        _create_project(db, project_name)
        uids = [f"uid-{i}" for i in range(25)]
        for uid in uids:
            _create_new_run(
                db,
                project_name,
                uid=uid,
                name=uid,
                state=mlrun.common.runtimes.constants.RunStates.completed,
            )
            _set_runs_updated(db, uid, datetime.timedelta(hours=5))

        log_collector = _mock_log_collector(uids)

        await daemon.service._release_finished_runs_logs()

        # a single read of the runs, a stop logs request per chunk
        assert log_collector._call_stream.call_count == 1
        chunk_sizes = [
            len(call.args[1].runUIDs) for call in log_collector._call.call_args_list
        ]
        assert chunk_sizes == [10, 10, 5]
        released_uids = [
            uid
            for call in log_collector._call.call_args_list
            for uid in call.args[1].runUIDs
        ]
        assert sorted(released_uids) == sorted(uids)
        runs = framework.utils.singletons.db.get_db().list_runs(
            db, project=project_name, return_as_run_structs=False
        )
        assert len(runs) == len(uids)
        assert all(run.requested_logs is True for run in runs)

    @pytest.mark.asyncio
    async def test_release_finished_runs_logs_log_collector_unreachable(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        for project_name in ["some-project", "other-project"]:
            _create_project(db, project_name)
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        log_collector._call_stream = unittest.mock.MagicMock(
            side_effect=RuntimeError("log collector is down")
        )

        await daemon.service._release_finished_runs_logs()

        # gave up on the first failure instead of trying every project
        assert log_collector._call_stream.call_count == 1
        assert log_collector._call.call_count == 0

    @pytest.mark.asyncio
    async def test_verify_stop_logs_on_startup(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
    ):
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        project_name = "some-project"

        # iterate over some runs, for each run assign different state
        run_uids_to_state = [
            ("some_uid", mlrun.common.runtimes.constants.RunStates.completed),
            ("some_uid2", mlrun.common.runtimes.constants.RunStates.unknown),
            ("some_uid3", mlrun.common.runtimes.constants.RunStates.completed),
            ("some_uid4", mlrun.common.runtimes.constants.RunStates.completed),
            # keep it last, as we later on omit it from the run_uids list
            ("some_uid5", mlrun.common.runtimes.constants.RunStates.running),
        ]
        for run_uid, state in run_uids_to_state:
            _create_new_run(
                db,
                project_name,
                uid=run_uid,
                name=run_uid,
                kind="job",
                state=state,
            )

        run_uids = [run_uid for run_uid, _ in run_uids_to_state]

        # the first run is not currently being log collected
        run_uids_log_collected = run_uids[1:]

        # update requested logs field to True
        framework.utils.singletons.db.get_db().update_runs_requested_logs(
            db, run_uids, True
        )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[True],
            only_uids=False,
        )
        assert len(runs) == len(run_uids)

        log_collector._call = unittest.mock.AsyncMock(return_value=None)
        log_collector._call_stream = unittest.mock.MagicMock(
            return_value=ListRunsResponse(run_uids=run_uids_log_collected)
        )

        await daemon.service._verify_log_collection_stopped_on_startup()

        assert log_collector._call_stream.call_count == 1
        assert log_collector._call_stream.call_args[0][0] == "ListRunsInProgress"
        assert log_collector._call.call_count == 1
        assert log_collector._call.call_args[0][0] == "StopLogs"
        stop_log_request = log_collector._call.call_args[0][1]
        assert stop_log_request.project == project_name

        # one of the runs is in running state
        expected_run_uids = run_uids_log_collected[:-1]
        assert len(stop_log_request.runUIDs) == len(expected_run_uids)
        assert (
            deepdiff.DeepDiff(
                list(stop_log_request.runUIDs),
                expected_run_uids,
                ignore_order=True,
            )
            == {}
        )

        # update requested logs field to False for one run
        framework.utils.singletons.db.get_db().update_runs_requested_logs(
            db, [run_uids[1]], False
        )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[True],
            only_uids=False,
        )
        assert len(runs) == 4

        # mock it again so the stream will run again
        log_collector._call_stream = unittest.mock.MagicMock(
            return_value=ListRunsResponse(run_uids=run_uids_log_collected)
        )

        await daemon.service._verify_log_collection_stopped_on_startup()

        assert log_collector._call.call_count == 2
        assert log_collector._call.call_args[0][0] == "StopLogs"
        stop_log_request = log_collector._call.call_args[0][1]
        assert stop_log_request.project == project_name
        assert len(stop_log_request.runUIDs) == 2

        # the first run is not currently being log collected, second run has requested logs set to False
        # and the last run is in running state
        expected_run_uids = run_uids_log_collected[1:-1]
        assert (
            deepdiff.DeepDiff(
                list(stop_log_request.runUIDs),
                expected_run_uids,
                ignore_order=True,
            )
            == {}
        )

    @pytest.mark.asyncio
    async def test_verify_log_collection_started_no_runs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test _verify_log_collection_started when there are no runs to collect"""
        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )

        # Mock _list_runs_uids_to_collect_logs to return empty list
        list_runs_uids_mock = unittest.mock.Mock(return_value=[])
        with unittest.mock.patch.object(
            daemon.service, "_list_runs_uids_to_collect_logs", list_runs_uids_mock
        ):
            await daemon.service._verify_log_collection_started(
                db, datetime.datetime.now(datetime.UTC), self.start_log_limit
            )

        # Should not call update_runs_requested_logs when there are no runs
        assert update_runs_requested_logs_mock.call_count == 0

    @pytest.mark.asyncio
    async def test_verify_log_collection_started_with_runs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test _verify_log_collection_started with runs that need log collection"""
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        monkeypatch.setattr(
            framework.utils.clients.log_collector,
            "LogCollectorClient",
            lambda: log_collector,
        )

        project_name = "some-project"
        for run_uid in ["uid1", "uid2", "uid3"]:
            _create_new_run(
                db,
                project_name,
                uid=run_uid,
                name=run_uid,
                kind="job",
                state=mlrun.common.runtimes.constants.RunStates.running,
            )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[None, False],
            only_uids=False,
        )

        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )
        list_runs_mock = unittest.mock.Mock(return_value=runs)
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(), "list_runs", list_runs_mock
        )

        # Use real _list_runs_uids_to_collect_logs to get actual run UIDs
        last_update_time = datetime.datetime.now(datetime.UTC)
        await daemon.service._verify_log_collection_started(
            db, last_update_time, self.start_log_limit
        )

        # Should call update_runs_requested_logs at least once for the successful runs
        # (may be called multiple times if runs are processed in batches)
        assert update_runs_requested_logs_mock.call_count >= 1

    @pytest.mark.asyncio
    async def test_verify_log_collection_started_with_runs_over_limit(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test _verify_log_collection_started when runs exceed the startup limit"""
        log_collector = framework.utils.clients.log_collector.LogCollectorClient()

        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )
        monkeypatch.setattr(
            framework.utils.clients.log_collector,
            "LogCollectorClient",
            lambda: log_collector,
        )

        project_name = "some-project"
        num_runs = int(mlrun.mlconf.log_collector.start_logs_startup_run_limit) + 5
        run_uids = [f"uid_{i}" for i in range(num_runs)]
        for run_uid in run_uids:
            _create_new_run(
                db,
                project_name,
                uid=run_uid,
                name=run_uid,
                kind="job",
                state=mlrun.common.runtimes.constants.RunStates.running,
            )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[None, False],
            only_uids=False,
        )
        # Sort runs to ensure consistent ordering
        runs = sorted(runs, key=lambda run: run["metadata"]["uid"])

        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )
        list_runs_mock = unittest.mock.Mock(
            return_value=runs[
                : int(mlrun.mlconf.log_collector.start_logs_startup_run_limit)
            ]
        )
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(), "list_runs", list_runs_mock
        )

        last_update_time = datetime.datetime.now(datetime.UTC)
        await daemon.service._verify_log_collection_started(
            db, last_update_time, self.start_log_limit
        )

        # Should call update_runs_requested_logs twice:
        # 1. For runs within limit that were processed
        # 2. For skipped runs that exceeded the limit
        assert update_runs_requested_logs_mock.call_count == 2

        # First call should be for runs within limit
        first_call_uids = update_runs_requested_logs_mock.call_args_list[0][1]["uids"]
        assert len(first_call_uids) == int(
            mlrun.mlconf.log_collector.start_logs_startup_run_limit
        )

        # Second call should be for skipped runs
        second_call_uids = update_runs_requested_logs_mock.call_args_list[1][1]["uids"]
        assert len(second_call_uids) == 5  # The excess runs

    @pytest.mark.asyncio
    async def test_initiate_logs_collection_no_runs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test _initiate_logs_collection when there are no runs to collect"""
        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )

        # Mock _list_runs_uids_to_collect_logs to return empty list
        list_runs_uids_mock = unittest.mock.Mock(return_value=[])
        with unittest.mock.patch.object(
            daemon.service, "_list_runs_uids_to_collect_logs", list_runs_uids_mock
        ):
            await daemon.service._initiate_logs_collection(self.start_log_limit)

        # Should not call update_runs_requested_logs when there are no runs
        assert update_runs_requested_logs_mock.call_count == 0

    @pytest.mark.asyncio
    async def test_initiate_logs_collection_with_runs(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test _initiate_logs_collection with runs that need log collection"""

        log_collector = framework.utils.clients.log_collector.LogCollectorClient()
        log_collector._call = unittest.mock.AsyncMock(
            return_value=BaseLogCollectorResponse(True, "")
        )

        project_name = "some-project"
        run_uids = ["uid1", "uid2", "uid3"]
        for run_uid in run_uids:
            _create_new_run(
                db,
                project_name,
                uid=run_uid,
                name=run_uid,
                kind="job",
                state=mlrun.common.runtimes.constants.RunStates.running,
            )

        runs = framework.utils.singletons.db.get_db().list_distinct_runs_uids(
            db,
            requested_logs_modes=[None, False],
            only_uids=False,
        )

        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )
        list_runs_mock = unittest.mock.Mock(return_value=runs)
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(), "list_runs", list_runs_mock
        )

        # Use real _list_runs_uids_to_collect_logs - it will be called via run_in_threadpool
        await daemon.service._initiate_logs_collection(self.start_log_limit)

        # Should call update_runs_requested_logs at least once for the successful runs
        assert update_runs_requested_logs_mock.call_count >= 1

    @pytest.mark.asyncio
    async def test_initiate_logs_collection_uses_async_session(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test that _initiate_logs_collection uses async session context manager"""
        # Mock get_db_session_async to track if it's called
        get_db_session_async_called = False
        original_get_db_session_async = framework.db.session.get_db_session_async

        @contextlib.asynccontextmanager
        async def mock_get_db_session_async(commit=True):
            nonlocal get_db_session_async_called
            get_db_session_async_called = True
            async with original_get_db_session_async(commit=commit) as session:
                yield session

        with unittest.mock.patch(
            "framework.db.session.get_db_session_async", mock_get_db_session_async
        ):
            # Mock _list_runs_uids_to_collect_logs to return empty list
            list_runs_uids_mock = unittest.mock.Mock(return_value=[])
            with unittest.mock.patch.object(
                daemon.service, "_list_runs_uids_to_collect_logs", list_runs_uids_mock
            ):
                await daemon.service._initiate_logs_collection(self.start_log_limit)

        # Verify that async session context manager was used
        assert get_db_session_async_called

    @pytest.mark.asyncio
    async def test_verify_log_collection_started_with_last_update_time(
        self,
        db: sqlalchemy.orm.session.Session,
        client: fastapi.testclient.TestClient,
        monkeypatch,
    ):
        """Test _verify_log_collection_started with a specific last_update_time"""
        update_runs_requested_logs_mock = unittest.mock.Mock()
        monkeypatch.setattr(
            framework.utils.singletons.db.get_db(),
            "update_runs_requested_logs",
            update_runs_requested_logs_mock,
        )

        # Mock _list_runs_uids_to_collect_logs to verify it's called with correct params
        list_runs_uids_mock = unittest.mock.Mock(return_value=[])
        with unittest.mock.patch.object(
            daemon.service, "_list_runs_uids_to_collect_logs", list_runs_uids_mock
        ):
            last_update_time = datetime.datetime.now(datetime.UTC)
            await daemon.service._verify_log_collection_started(
                db, last_update_time, self.start_log_limit
            )

        # Verify _list_runs_uids_to_collect_logs was called with correct parameters
        assert list_runs_uids_mock.call_count == 1
        call_args = list_runs_uids_mock.call_args
        assert call_args[0][0] == db  # db_session
        assert call_args[0][1] == last_update_time  # last_update_time


def _create_new_run(
    db_session: sqlalchemy.orm.session.Session,
    project="project",
    name="run-name-1",
    uid="run-uid",
    iteration=0,
    kind="",
    function="",
    state=mlrun.common.runtimes.constants.RunStates.created,
    store: bool = True,
):
    labels = {"kind": kind}
    run = {
        "metadata": {
            "name": name,
            "uid": uid,
            "project": project,
            "iter": iteration,
            "labels": labels,
        },
        "status": {"state": state},
    }
    if function:
        run["spec"] = {"function": function}
    if store:
        services.api.crud.Runs().store_run(
            db_session, run, uid, iter=iteration, project=project
        )
    return project, name, uid, iteration, run


def _create_project(db_session: sqlalchemy.orm.session.Session, name: str):
    services.api.crud.Projects().create_project(
        db_session,
        mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name=name),
            spec=mlrun.common.schemas.ProjectSpec(),
        ),
    )


def _set_runs_updated(
    db_session: sqlalchemy.orm.session.Session, uid: str, age: datetime.timedelta
):
    # all the rows of the run, including its iterations
    db_session.query(framework.db.sqldb.models.Run).filter(
        framework.db.sqldb.models.Run.uid == uid
    ).update(
        {
            framework.db.sqldb.models.Run.updated: datetime.datetime.now(datetime.UTC)
            - age
        }
    )
    db_session.commit()


def _mock_log_collector(run_uids: list[str]):
    log_collector = framework.utils.clients.log_collector.LogCollectorClient()
    log_collector._call = unittest.mock.AsyncMock(
        return_value=BaseLogCollectorResponse(True, "")
    )
    log_collector._call_stream = unittest.mock.MagicMock(
        return_value=ListRunsResponse(run_uids=run_uids)
    )
    return log_collector

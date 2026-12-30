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
import collections
import concurrent.futures
import datetime
import traceback
import typing

import sqlalchemy.orm

import mlrun
import mlrun.common.db.dialects
import mlrun.common.formatters
import mlrun.common.runtimes.constants
import mlrun.common.schemas
import mlrun.errors
import mlrun.lists
import mlrun.utils
import mlrun.utils.notifications
import mlrun.utils.version
from mlrun import mlconf
from mlrun.common.db.dialects import Dialects
from mlrun.errors import err_to_str
from mlrun.runtimes import RuntimeClassMode, RuntimeKinds

import framework.api.utils
import framework.constants
import framework.db.base
import framework.db.sqldb.db
import framework.service
import framework.utils.background_tasks
import framework.utils.clients.chief
import framework.utils.clients.log_collector
import framework.utils.clients.messaging
import framework.utils.helpers
import framework.utils.notifications.notification_pusher
import framework.utils.pagination_cache
import framework.utils.time_window_tracker
import services.api.crud
import services.api.initial_data
import services.api.runtime_handlers
import services.api.utils.db.partitioner
import services.api.utils.events.db_errors
import services.api.utils.events.log_collector_errors
import services.api.utils.events.permission_denied
import services.api.utils.telemetry.inventory
from framework.db.session import close_session, create_session
from framework.utils.periodic import (
    run_function_periodically,
)
from framework.utils.singletons.db import get_db
from framework.utils.singletons.k8s import get_k8s_helper
from framework.utils.singletons.project_member import (
    get_project_member,
    initialize_project_member,
)
from services.api.api.api import api_router, api_v2_router
from services.api.runtime_handlers import get_runtime_handler
from services.api.utils.singletons.logs_dir import initialize_logs_dir
from services.api.utils.singletons.scheduler import (
    ensure_scheduler,
    get_scheduler,
    start_scheduler,
)

if typing.TYPE_CHECKING:
    import fastapi

# This is a dictionary which holds the number of consecutive start log requests for each run uid.
# We use this dictionary to make sure that we don't get stuck in an endless loop of trying to collect logs for a runs
# that keep failing start logs requests.
_run_uid_start_log_request_counters: collections.Counter = collections.Counter()


class Service(framework.service.Service):
    def __init__(self):
        super().__init__()
        self._paginated_methods = [
            (services.api.crud.Runs, "list_runs"),
            (services.api.crud.Functions, "list_functions"),
            (services.api.crud.Artifacts, "list_artifacts"),
        ]
        self._retry_in_progress_run_uids: dict[str, datetime.datetime] = {}

    async def _move_service_to_online(self):
        # scheduler is needed on both workers and chief
        # on workers - it allows to us to list/get scheduler(s)
        # on chief - it allows to us to create/update/delete schedule(s)
        ensure_scheduler()
        if (
            mlconf.httpdb.clusterization.role
            == mlrun.common.schemas.ClusterizationRole.chief
            and mlconf.httpdb.clusterization.chief.feature_gates.scheduler == "enabled"
        ):
            await start_scheduler()

        # In general, it makes more sense to initialize the project member before the scheduler but in 1.1.0 in follower
        # we've added the full sync on the project member initialization (see code there for details) which might delete
        # projects which requires the scheduler to be set
        await mlrun.utils.run_in_threadpool(initialize_project_member)
        get_project_member().start()

        # maintenance periodic functions should only run on the chief instance
        if (
            mlconf.httpdb.clusterization.role
            == mlrun.common.schemas.ClusterizationRole.chief
        ):
            await mlrun.utils.run_in_threadpool(
                services.api.initial_data.update_default_configuration_data
            )
            await self._start_periodic_functions()

        await self._move_mounted_services_to_online()

    async def _base_handler(
        self,
        request: "fastapi.Request",
        *args,
        **kwargs,
    ):
        return await self._messaging_client.proxy_request(request=request)

    def _register_routes(self):
        # TODO: This should be configurable and resolved in the base class
        self.app.include_router(api_router, prefix=self.base_versioned_service_prefix)
        self.app.include_router(api_v2_router, prefix=self.v2_service_prefix)
        # This is for backward compatibility, that is why we still leave it here but not include it in the schema
        # so new users won't use the old un-versioned api.
        # /api points to /api/v1 since it is used externally, and we don't want to break it.
        # TODO: make sure UI and all relevant Iguazio versions uses /api/v1 and deprecate this
        self.app.include_router(
            api_router, prefix=self.service_prefix, include_in_schema=False
        )

    async def _custom_setup_service(self):
        initialize_logs_dir()
        # Attach the DB connection-failed event listener before any DB work so
        # we capture connection issues that surface during initial migrations.
        services.api.utils.events.db_errors.register_for_default_engine()
        services.api.utils.events.permission_denied.register_for_opa_provider()
        await mlrun.utils.run_in_threadpool(self._initialize_chief)

    async def _custom_teardown_service(self):
        if get_project_member():
            get_project_member().shutdown()
        # Independent subsystems — gather so the OTel flush budget overlaps
        # with the scheduler stop instead of stacking on top of it.
        teardown_coros = []
        if get_scheduler():
            teardown_coros.append(get_scheduler().stop())
        if (
            mlconf.httpdb.clusterization.role
            == mlrun.common.schemas.ClusterizationRole.chief
        ):
            teardown_coros.append(
                mlrun.utils.run_in_threadpool(
                    services.api.utils.telemetry.inventory.shutdown
                )
            )
        if teardown_coros:
            await asyncio.gather(*teardown_coros)

    def _initialize_chief(self):
        if (
            mlconf.httpdb.clusterization.role
            == mlrun.common.schemas.ClusterizationRole.chief
        ):
            services.api.initial_data.init_data()
            # Inventory snapshots are emitted from a single source of truth.
            services.api.utils.telemetry.inventory.init()

    async def _start_periodic_functions(self):
        # runs cleanup/monitoring is not needed if we're not inside kubernetes cluster
        if not get_k8s_helper(silent=True).is_running_inside_kubernetes_cluster():
            return

        if mlconf.httpdb.clusterization.chief.feature_gates.cleanup == "enabled":
            self._start_periodic_cleanup()
        if (
            mlconf.httpdb.clusterization.chief.feature_gates.runs_monitoring
            == "enabled"
        ):
            self._start_periodic_runs_monitoring()
        if (
            mlconf.httpdb.clusterization.chief.feature_gates.pagination_cache
            == "enabled"
        ):
            self._start_periodic_pagination_cache_monitoring()
        if (
            mlconf.httpdb.clusterization.chief.feature_gates.project_summaries
            == "enabled"
        ):
            self._start_periodic_project_summaries_calculation()
        self._start_periodic_partition_management()
        self._start_periodic_refresh_smtp_configuration()
        self._start_periodic_background_task_cleanup()
        if mlconf.httpdb.clusterization.chief.feature_gates.retry_jobs == "enabled":
            self._start_periodic_retry_jobs()
        if mlconf.httpdb.clusterization.chief.feature_gates.start_logs == "enabled":
            await self._start_periodic_logs_collection()
        if mlconf.httpdb.clusterization.chief.feature_gates.stop_logs == "enabled":
            await self._start_periodic_stop_logs()

    async def _start_periodic_logs_collection(
        self,
    ):
        if mlconf.log_collector.mode == mlrun.common.schemas.LogsCollectorMode.legacy:
            self._logger.info(
                "Using legacy logs collection method, skipping logs collection periodic function",
                mode=mlconf.log_collector.mode,
            )
            return
        self._logger.info(
            "Starting logs collection periodic function",
            mode=mlconf.log_collector.mode,
            interval=mlconf.log_collector.periodic_start_log_interval,
        )
        start_logs_limit = asyncio.Semaphore(
            mlconf.log_collector.concurrent_start_logs_workers
        )

        await self._verify_log_collection_started_on_startup(start_logs_limit)

        run_function_periodically(
            interval=int(mlconf.log_collector.periodic_start_log_interval),
            name=self._initiate_logs_collection.__name__,
            replace=False,
            function=self._initiate_logs_collection,
            start_logs_limit=start_logs_limit,
        )

    async def _verify_log_collection_started_on_startup(
        self,
        start_logs_limit: asyncio.Semaphore,
    ):
        """
        Verifies that log collection was started on startup for all runs which might have started before the API
        initialization or after upgrade.
        In that case we want to make sure that all runs which are in non-terminal state will have their logs collected
        by the log-collector and runs which might have reached terminal state while the API was down will have their
        logs collected as well.
        If the amount of runs which require logs collection on startup exceeds the configured limit, we will skip the
        rest but mark them as requested logs collection, to not get the API stuck in an endless loop of trying to
        collect logs.
        :param start_logs_limit: Semaphore which limits the number of concurrent log collection tasks
        """
        await framework.utils.time_window_tracker.run_with_time_window_tracker(
            key=framework.utils.time_window_tracker.TimeWindowTrackerKeys.log_collection,
            # If the API was down for more than the grace period, we will only collect logs for runs which reached
            # terminal state within the grace period and not since the API actually went down.
            max_window_size_seconds=min(
                int(mlconf.log_collector.api_downtime_grace_period),
                int(mlconf.runtime_resources_deletion_grace_period),
            ),
            ensure_window_update=True,
            callback=self._verify_log_collection_started,
            start_logs_limit=start_logs_limit,
        )

    async def _verify_log_collection_started(
        self, db_session, last_update_time: datetime.datetime, start_logs_limit
    ):
        self._logger.debug(
            "Getting all runs which are in non terminal state and require logs collection",
            api_downtime_grace_period=mlconf.log_collector.api_downtime_grace_period,
        )
        runs_uids = await mlrun.utils.run_in_threadpool(
            self._list_runs_uids_to_collect_logs,
            db_session,
            last_update_time,
        )
        if runs_uids:
            skipped_run_uids = []
            if len(runs_uids) > int(
                mlrun.mlconf.log_collector.start_logs_startup_run_limit
            ):
                self._logger.warning(
                    "Amount of runs requiring logs collection on startup exceeds configured limit, "
                    "skipping the rest but marking them as requested",
                    total_runs_count=len(runs_uids),
                    start_logs_startup_run_limit=mlrun.mlconf.log_collector.start_logs_startup_run_limit,
                )
                skipped_run_uids = runs_uids[
                    int(mlrun.mlconf.log_collector.start_logs_startup_run_limit) :
                ]
                runs_uids = runs_uids[
                    : int(mlrun.mlconf.log_collector.start_logs_startup_run_limit)
                ]

            self._logger.debug(
                "Found runs which require logs collection on startup",
                runs_count=len(runs_uids),
            )

            # we're using best_effort=True so the api will mark the runs as requested logs collection even in cases
            # where the log collection failed (e.g. when the pod is not found for runs that might have reached
            # terminal state while the API was down)
            await self._start_log_and_update_runs(
                start_logs_limit=start_logs_limit,
                db_session=db_session,
                runs_uids=runs_uids,
                best_effort=True,
            )

            if skipped_run_uids:
                await mlrun.utils.run_in_threadpool(
                    get_db().update_runs_requested_logs,
                    db_session,
                    uids=skipped_run_uids,
                    requested_logs=True,
                )

    async def _initiate_logs_collection(self, start_logs_limit: asyncio.Semaphore):
        """
        This function is responsible for initiating the logs collection process. It will get a list of all runs which
        are in a state which requires logs collection and will initiate the logs collection process for each of them.
        :param start_logs_limit: a semaphore which limits the number of concurrent logs collection processes
        """

        async with framework.db.session.get_db_session_async() as db_session:
            # list all the runs currently still running in the system which we didn't request logs collection for yet
            runs_uids = await mlrun.utils.run_in_threadpool(
                self._list_runs_uids_to_collect_logs, db_session
            )
            if runs_uids:
                self._logger.debug(
                    "Found runs which require logs collection",
                    runs_uids=len(runs_uids),
                )
                await self._start_log_and_update_runs(
                    start_logs_limit=start_logs_limit,
                    db_session=db_session,
                    runs_uids=runs_uids,
                )

    async def _start_log_and_update_runs(
        self,
        start_logs_limit: asyncio.Semaphore,
        db_session: sqlalchemy.orm.Session,
        runs_uids: list[str],
        best_effort: bool = False,
    ):
        if not runs_uids:
            return

        # get the runs from the DB
        runs = await mlrun.utils.run_in_threadpool(
            get_db().list_runs,
            db_session,
            uid=runs_uids,
            project="*",
        )

        # the max number of consecutive start log requests for a run before we mark it as requested logs collection
        # basically represents the grace period before the run's resources are deleted
        max_consecutive_start_log_requests = int(
            int(mlconf.log_collector.failed_runs_grace_period)
            / int(mlconf.log_collector.periodic_start_log_interval)
        )

        global _run_uid_start_log_request_counters
        runs_to_mark_as_requested_logs = []
        start_logs_for_runs = []
        for run in runs:
            run_uid = run.get("metadata", {}).get("uid", None)

            # if we requested logs for the same run more times than the threshold, we mark it as requested logs
            # collection, so the API and the log collector won't be stuck in an endless loop of trying to collect
            # logs for it
            if (
                run_uid in _run_uid_start_log_request_counters
                and _run_uid_start_log_request_counters[run_uid]
                >= max_consecutive_start_log_requests
            ):
                self._logger.warning(
                    "Run reached max consecutive start log requests, marking it as requested logs collection",
                    run_uid=run_uid,
                    requests_count=_run_uid_start_log_request_counters[run_uid],
                )
                # We exhausted the grace period of attempts to start collecting
                # this run's logs and are now giving up — its logs will never be
                # collected. This is the terminal failure the system event
                # signals. Offloaded to a thread so the (synchronous, throttled)
                # emit does not block the event loop.
                await mlrun.utils.run_in_threadpool(
                    services.api.utils.events.log_collector_errors.publish_log_collector_failed,
                    run_uid=run_uid,
                    project=run.get("metadata", {}).get("project", None),
                    error=(
                        "Reached max consecutive start-log requests "
                        f"({_run_uid_start_log_request_counters[run_uid]}); "
                        "giving up on collecting this run's logs"
                    ),
                )
                runs_to_mark_as_requested_logs.append(run_uid)
                continue

            start_logs_for_runs.append(
                self._start_log_for_run(
                    run, start_logs_limit, raise_on_error=False, best_effort=best_effort
                )
            )
            if run_uid:
                _run_uid_start_log_request_counters.setdefault(run_uid, 0)
                _run_uid_start_log_request_counters[run_uid] += 1

        # each result contains either run_uid or None
        # if it's None it means something went wrong, and we should skip it
        # if it's run_uid it means we requested logs collection for it and we should update it's requested_logs field
        results = await asyncio.gather(*start_logs_for_runs, return_exceptions=True)
        successful_run_uids = [result for result in results if result]

        # distinct the runs uids
        runs_to_mark_as_requested_logs = list(
            set(runs_to_mark_as_requested_logs + successful_run_uids)
        )

        if len(runs_to_mark_as_requested_logs) > 0:
            self._logger.debug(
                "Updating runs to indicate that we requested logs collection for them",
                runs_uids=runs_to_mark_as_requested_logs,
            )
            # update the runs to indicate that we have requested log collection for them
            await mlrun.utils.run_in_threadpool(
                get_db().update_runs_requested_logs,
                db_session,
                uids=runs_to_mark_as_requested_logs,
            )

            # remove the counters for the runs we updated
            for run_uid in runs_to_mark_as_requested_logs:
                _run_uid_start_log_request_counters.pop(run_uid, None)

    def _list_runs_uids_to_collect_logs(
        self,
        db_session: sqlalchemy.orm.Session,
        last_update_time: datetime.datetime | None = None,
    ):
        # list all the runs currently still running in the system which we didn't request logs collection for yet
        runs_uids = get_db().list_distinct_runs_uids(
            db_session,
            requested_logs_modes=[None, False],
            only_uids=True,
            states=mlrun.common.runtimes.constants.RunStates.non_terminal_states(),
        )

        if not last_update_time:
            last_update_time = datetime.datetime.now(datetime.UTC) - datetime.timedelta(
                seconds=int(mlconf.runtime_resources_deletion_grace_period)
            )

        # Add all the completed/failed runs in the system which we didn't request logs collection for yet.
        # Aborted means the pods were deleted and logs were already fetched.
        run_states = mlrun.common.runtimes.constants.RunStates.terminal_states()
        run_states.remove(mlrun.common.runtimes.constants.RunStates.aborted)

        runs_uids.extend(
            get_db().list_distinct_runs_uids(
                db_session,
                requested_logs_modes=[None, False],
                only_uids=True,
                last_update_time_from=last_update_time,
                states=run_states,
            )
        )
        return runs_uids

    async def _start_log_for_run(
        self,
        run: dict,
        start_logs_limit: asyncio.Semaphore | None = None,
        raise_on_error: bool = True,
        best_effort: bool = False,
    ) -> typing.Union[str, None] | None:
        """
        Starts log collection for a specific run
        :param run: run object
        :param start_logs_limit: semaphore to limit the number of concurrent log collection requests
        :param raise_on_error: if True, will raise an exception if something went wrong, otherwise will return None and
        log the error
        :return: the run_uid of the run if log collection was started, None otherwise
        """
        # using semaphore to limit the number of concurrent log collection requests
        # this is to prevent opening too many connections to many connections
        async with start_logs_limit:
            logs_collector_client = (
                framework.utils.clients.log_collector.LogCollectorClient()
            )
            run_kind = run.get("metadata", {}).get("labels", {}).get("kind", None)
            project_name = run.get("metadata", {}).get("project", None)
            run_uid = run.get("metadata", {}).get("uid", None)
            retry_count = run.get("status", {}).get("retry_count", None)

            # information for why runtime isn't log collectable is inside the method
            if not mlrun.runtimes.RuntimeKinds.is_log_collectable_runtime(run_kind):
                # we mark the run as requested logs collection so we won't iterate over it again
                return run_uid
            try:
                runtime_handler: services.api.runtime_handlers.BaseRuntimeHandler = (
                    get_runtime_handler(run_kind)
                )
                object_id = runtime_handler.resolve_object_id(run)
                label_selector = runtime_handler.resolve_label_selector(
                    project=project_name,
                    object_id=object_id,
                    class_mode=RuntimeClassMode.run,
                    # when collecting logs for runtimes we only collect for the main runtime resource, as there could be
                    # runtimes that the user will create with hundreds of resources (e.g mpi job can have multiple
                    # workers which aren't really important for log collection
                    with_main_runtime_resource_label_selector=True,
                    retry_count=retry_count,
                )
                logs_run_uid = run_uid
                if retry_count:
                    # Adding the attempt number to the run uid since the log collector does not support multiple pods
                    # per run uid. This separates the attempts so that each attempt has its own logs file.
                    # Incrementing the retry count by 1 since the first retry is the 2nd attempt and so on.
                    logs_run_uid = f"{run_uid}-attempt-{int(retry_count) + 1}"
                success, _ = await logs_collector_client.start_logs(
                    run_uid=logs_run_uid,
                    selector=label_selector,
                    project=project_name,
                    best_effort=best_effort,
                    raise_on_error=True,
                )
                if success:
                    # update the run to mark that we requested logs collection for it
                    return run_uid

            except Exception as exc:
                if raise_on_error:
                    raise exc

                self._logger.warning(
                    "Failed to start logs for run",
                    run_uid=run_uid,
                    retry_count=retry_count,
                    exc=mlrun.errors.err_to_str(exc),
                )
                return None

    def _start_periodic_cleanup(self):
        interval = int(mlconf.runtimes_cleanup_interval)
        if interval > 0:
            self._logger.info("Starting periodic runtimes cleanup", interval=interval)
            run_function_periodically(
                interval, self._cleanup_runtimes.__name__, False, self._cleanup_runtimes
            )

    def _start_periodic_runs_monitoring(self):
        interval = int(mlconf.monitoring.runs.interval)
        if interval > 0:
            self._logger.info("Starting periodic runs monitoring", interval=interval)
            run_function_periodically(
                interval, self._monitor_runs.__name__, False, self._monitor_runs
            )

    def _start_periodic_pagination_cache_monitoring(self):
        interval = int(mlconf.httpdb.pagination.pagination_cache.interval)
        if interval > 0:
            self._logger.info(
                "Starting periodic pagination cache monitoring", interval=interval
            )
            run_function_periodically(
                interval,
                framework.utils.pagination_cache.PaginationCache().monitor_pagination_cache.__name__,
                False,
                framework.db.session.run_function_with_new_db_session,
                framework.utils.pagination_cache.PaginationCache().monitor_pagination_cache,
            )

    def _start_periodic_project_summaries_calculation(self):
        interval = int(mlconf.monitoring.projects.summaries.cache_interval)
        if interval > 0:
            self._logger.info(
                "Starting periodic project summaries calculation", interval=interval
            )
            run_function_periodically(
                interval,
                services.api.crud.projects.Projects().refresh_project_resources_counters_cache.__name__,
                False,
                framework.db.session.run_async_function_with_new_db_session,
                services.api.crud.projects.Projects().refresh_project_resources_counters_cache,
            )

    def _start_periodic_partition_management(self):
        if mlrun.mlconf.httpdb.dsn.startswith(Dialects.SQLITE):
            self._logger.debug("Partition management not supported for SQLite")
            return

        for table_name, retention_days in mlconf.object_retentions.items():
            self._logger.info(
                f"Starting periodic partition management for table {table_name}",
                retention_days=retention_days,
            )
            partition_interval = framework.db.session.run_function_with_new_db_session(
                services.api.utils.db.partitioner.DBPartitioner().get_partition_interval,
                table_name=table_name,
            )
            # run twice per interval
            interval_in_seconds = int(
                partition_interval.as_duration().total_seconds() / 2
            )
            run_function_periodically(
                interval_in_seconds,
                f"{self._create_new_and_drop_expired_partitions.__name__}_{table_name}",
                replace=False,
                function=self._create_new_and_drop_expired_partitions,
                table_name=table_name,
                retention_days=retention_days,
            )

    def _start_periodic_refresh_smtp_configuration(self):
        interval = int(mlconf.notifications.smtp.refresh_interval)
        if interval > 0:
            self._logger.info(
                "Starting periodic refresh SMTP configuration", interval=interval
            )
            run_function_periodically(
                interval,
                framework.utils.notifications.notification_pusher.RunNotificationPusher.get_mail_notification_default_params.__name__,
                False,
                framework.utils.notifications.notification_pusher.RunNotificationPusher.get_mail_notification_default_params,
                refresh=True,
            )

    def _start_periodic_retry_jobs(self):
        interval = int(mlconf.monitoring.runs.retry.interval)
        if interval > 0:
            self._logger.info("Starting periodic retry job", interval=interval)
            run_function_periodically(
                interval,
                self._retry_jobs.__name__,
                False,
                self._retry_jobs,
            )

    def _start_periodic_background_task_cleanup(self):
        interval = int(mlconf.background_task_cleanup_interval)
        if interval > 0:
            self._logger.info(
                "Starting periodic background task cleanup",
                interval=interval,
            )

            cleanup_func = framework.utils.background_tasks.ProjectBackgroundTasksHandler().cleanup_old_background_tasks
            func = framework.db.session.run_function_with_new_db_session(
                cleanup_func, int(mlconf.background_task_max_age)
            )
            run_function_periodically(
                interval=interval,
                name=cleanup_func.__name__,
                replace=False,
                function=func,
            )

    @staticmethod
    async def _create_new_and_drop_expired_partitions(
        table_name: str,
        retention_days: int,
    ):
        await mlrun.utils.run_in_threadpool(
            framework.db.session.run_function_with_new_db_session,
            services.api.utils.db.partitioner.DBPartitioner().create_and_drop_partitions,
            table_name=table_name,
            retention_days=retention_days,
        )

    async def _start_periodic_stop_logs(
        self,
    ):
        if mlconf.log_collector.mode == mlrun.common.schemas.LogsCollectorMode.legacy:
            self._logger.info(
                "Using legacy logs collection method, skipping stop logs periodic function",
                mode=mlconf.log_collector.mode,
            )
            return

        await self._verify_log_collection_stopped_on_startup()

        interval = int(mlconf.log_collector.stop_logs_interval)
        if interval > 0:
            self._logger.info("Starting periodic stop logs", interval=interval)
            run_function_periodically(
                interval, self._stop_logs.__name__, False, self._stop_logs
            )

    async def _verify_log_collection_stopped_on_startup(
        self,
    ):
        """
        First, list runs that are currently being collected in the log collector.
        Second, query the DB for those runs that are also in terminal state and have logs requested.
        Lastly, call stop logs for the runs that met all of the above conditions.
        This is done so that the log collector won't keep trying to collect logs for runs that are already
        in terminal state.
        """
        self._logger.debug("Listing runs currently being log collected")
        log_collector_client = (
            framework.utils.clients.log_collector.LogCollectorClient()
        )
        run_uids_in_progress = []
        failed_listing = False
        try:
            runs_in_progress_response_stream = (
                log_collector_client.list_runs_in_progress()
            )
            # collate the run uids from the response stream to a list
            async for run_uids in runs_in_progress_response_stream:
                run_uids_in_progress.extend(run_uids)
        except Exception as exc:
            failed_listing = True
            self._logger.warning(
                "Failed listing runs currently being log collected",
                exc=err_to_str(exc),
                traceback=traceback.format_exc(),
            )

        if len(run_uids_in_progress) == 0 and not failed_listing:
            self._logger.debug("No runs currently being log collected")
            return

        self._logger.debug(
            "Getting current log collected runs which have reached terminal state and already have logs requested",
            run_uids_in_progress_count=len(run_uids_in_progress),
        )
        async with framework.db.session.get_db_session_async() as db_session:
            runs = await mlrun.utils.run_in_threadpool(
                get_db().list_distinct_runs_uids,
                db_session,
                requested_logs_modes=[True],
                only_uids=False,
                states=mlrun.common.runtimes.constants.RunStates.terminal_states()
                + [
                    # add unknown state as well, as it's possible that the run reached such state
                    # usually it happens when run pods get preempted
                    mlrun.common.runtimes.constants.RunStates.unknown,
                ],
                specific_uids=run_uids_in_progress,
            )

        if len(runs) > 0:
            self._logger.debug(
                "Stopping logs for runs which reached terminal state before startup",
                runs_count=len(runs),
            )
            await self._stop_logs_for_runs(runs)

    def _monitor_runs(self):
        with framework.db.session.get_db_session() as db_session:
            stale_runs = self._monitor_runs_and_push_terminal_notifications(db_session)
        self._abort_stale_runs(stale_runs)

    def _monitor_runs_and_push_terminal_notifications(self, db_session):
        db = get_db()
        stale_runs = []
        for kind in RuntimeKinds.runtime_with_handlers():
            try:
                runtime_handler = get_runtime_handler(kind)
                runtime_stale_runs = runtime_handler.monitor_runs(db, db_session)
                stale_runs.extend(runtime_stale_runs)
            except Exception as exc:
                self._logger.warning(
                    "Failed monitoring runs. Ignoring",
                    exc=err_to_str(exc),
                    kind=kind,
                )
        try:
            framework.utils.time_window_tracker.run_with_time_window_tracker_sync(
                key=framework.utils.time_window_tracker.TimeWindowTrackerKeys.run_monitoring,
                max_window_size_seconds=int(
                    mlconf.runtime_resources_deletion_grace_period
                ),
                callback=self._push_terminal_run_notifications,
                db=db,
            )
        except Exception as exc:
            self._logger.warning(
                "Failed pushing terminal run notifications. Ignoring",
                exc=err_to_str(exc),
                traceback=traceback.format_exc(),
            )

        return stale_runs

    def _cleanup_runtimes(self):
        db_session = create_session()
        try:
            for kind in RuntimeKinds.runtime_with_handlers():
                try:
                    runtime_handler = get_runtime_handler(kind)
                    runtime_handler.delete_resources(get_db(), db_session)
                except Exception as exc:
                    self._logger.warning(
                        "Failed deleting resources. Ignoring",
                        exc=err_to_str(exc),
                        kind=kind,
                    )
        finally:
            close_session(db_session)

    def _push_terminal_run_notifications(
        self,
        db_session,
        last_update_time: datetime.datetime,
        db: framework.db.base.DBInterface,
    ):
        """
        Get all runs with notification configs which became terminal since the last call to the function (- grace)
        and push their notifications if they haven't been pushed yet.
        On the first time we push notifications, we'll push notifications for all runs that are in a terminal state
        and their notifications haven't been sent yet.
        """

        # Calculation of end_time_from creates an overlap between the current and the previous window to make sure we
        # don't miss any runs that ended just before the current window (ML-9572)
        end_time_from = last_update_time - datetime.timedelta(
            seconds=min(int(mlconf.monitoring.runs.interval) // 2, 5)
        )
        self._logger.debug(
            "Checking notifications since last end time",
            last_update_time=last_update_time,
            end_time_from=end_time_from,
        )

        runs = db.list_runs(
            db_session,
            project="*",
            states=mlrun.common.runtimes.constants.RunStates.terminal_states(),
            end_time_from=end_time_from,
            with_notifications=True,
        )

        if not len(runs):
            return

        # Unmasking the run parameters from secrets before handing them over to the notification handler
        # as importing the `Secrets` crud in the notification handler will cause a circular import
        unmasked_runs = []
        for run in runs:
            try:
                run = framework.utils.notifications.unmask_notification_params_secret_on_task(
                    db, db_session, run
                )
                unmasked_runs.append(run)
            except Exception as exc:
                self._logger.warning(
                    "Failed unmasking notification params secret. Ignoring",
                    project=run.metadata.project,
                    run_uid=run.metadata.uid,
                    exc=err_to_str(exc),
                )

        self._logger.debug(
            "Got terminal runs with configured notifications", runs_amount=len(runs)
        )
        run_notification_pusher_class = (
            framework.utils.notifications.notification_pusher.RunNotificationPusher
        )
        run_notification_pusher_class(
            unmasked_runs,
            run_notification_pusher_class.resolve_notifications_default_params(),
        ).push()

    def _abort_stale_runs(self, stale_runs: list[dict]):
        semaphore = int(
            mlrun.mlconf.monitoring.runs.concurrent_abort_stale_runs_workers
        )

        def abort_run(stale_run):
            # mark abort as internal, it doesn't have a background task
            stale_run["new_background_task_id"] = (
                framework.constants.internal_abort_task_id
            )
            with framework.db.session.get_db_session() as session:
                services.api.crud.Runs().abort_run(session, **stale_run)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=semaphore,
        ) as pool:
            futures = [pool.submit(abort_run, _stale_run) for _stale_run in stale_runs]
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    self._logger.warning(
                        "Failed aborting stale run. Ignoring",
                        exc=err_to_str(exc),
                    )

    async def _stop_logs(
        self,
    ):
        """
        Stop logs for runs that are in terminal state and last updated in the previous interval
        """
        self._logger.debug(
            "Getting all runs which reached terminal state in the previous interval and have logs requested",
            interval_seconds=int(mlconf.log_collector.stop_logs_interval),
        )
        async with framework.db.session.get_db_session_async() as db_session:
            runs = await mlrun.utils.run_in_threadpool(
                get_db().list_distinct_runs_uids,
                db_session,
                requested_logs_modes=[True],
                only_uids=False,
                states=mlrun.common.runtimes.constants.RunStates.terminal_states(),
                last_update_time_from=datetime.datetime.now(datetime.UTC)
                - datetime.timedelta(
                    seconds=1.5 * mlconf.log_collector.stop_logs_interval
                ),
            )

            if len(runs) > 0:
                self._logger.debug(
                    "Stopping logs for runs which reached terminal state in the previous interval",
                    runs_count=len(runs),
                )
                await self._stop_logs_for_runs(runs)

        try:
            await self._release_finished_runs_logs()
        except Exception as exc:
            self._logger.warning(
                "Failed releasing runs from log collector. Ignoring",
                exc=err_to_str(exc),
                traceback=traceback.format_exc(),
            )

    async def _release_finished_runs_logs(self, chunk_size: int = 10):
        """
        Stop log collection for runs that finished (or are in unknown state) and were last updated more than
        the runtime resources deletion grace period ago, and for runs that no longer exist in the DB.
        The runs are taken from the log collector, regardless of their requested logs value.
        """
        grace_period_seconds = int(mlconf.runtime_resources_deletion_grace_period)
        async with framework.db.session.get_db_session_async() as db_session:
            projects_output = await mlrun.utils.run_in_threadpool(
                get_db().list_projects,
                db_session,
                format_=mlrun.common.formatters.ProjectFormat.name_only,
            )

        log_collector_client = (
            framework.utils.clients.log_collector.LogCollectorClient()
        )
        released_runs_count = 0
        for project_name in projects_output.projects:
            try:
                logs_run_uids = []
                async for run_uids in log_collector_client.list_runs_in_progress(
                    project=project_name
                ):
                    logs_run_uids.extend(run_uids)
            except Exception as exc:
                # no point in trying the rest of the projects, the log collector is not reachable
                self._logger.warning(
                    "Failed listing runs currently being log collected. Skipping releasing runs",
                    exc=err_to_str(exc),
                    project=project_name,
                )
                break

            try:
                released_runs_count += (
                    await self._release_finished_runs_logs_for_project(
                        project_name=project_name,
                        logs_run_uids=logs_run_uids,
                        grace_period_seconds=grace_period_seconds,
                        chunk_size=chunk_size,
                    )
                )
            except Exception as exc:
                self._logger.warning(
                    "Failed releasing runs from log collector for project. Ignoring",
                    exc=err_to_str(exc),
                    project=project_name,
                )

        self._logger.info(
            "Released runs from log collector",
            released_runs_count=released_runs_count,
        )

    async def _release_finished_runs_logs_for_project(
        self,
        project_name: str,
        logs_run_uids: list[str],
        grace_period_seconds: int,
        chunk_size: int,
    ) -> int:
        """
        :param logs_run_uids: The runs the log collector holds for the project, as known by the log collector
        :return: The number of runs released
        """
        # retried runs are held by the log collector as "<uid>-attempt-N", while the DB holds the plain uid
        logs_run_uids_by_uid = collections.defaultdict(list)
        for logs_run_uid in logs_run_uids:
            logs_run_uids_by_uid[
                framework.utils.clients.log_collector.strip_attempt_suffix(logs_run_uid)
            ].append(logs_run_uid)
        if not logs_run_uids_by_uid:
            return 0

        async with framework.db.session.get_db_session_async() as db_session:
            states_and_update_times = await mlrun.utils.run_in_threadpool(
                get_db().list_runs_state_and_update_time,
                db_session,
                project_name,
                list(logs_run_uids_by_uid),
            )

        # the DB holds the update time as naive UTC
        last_update_time_to = datetime.datetime.now(datetime.UTC) - datetime.timedelta(
            seconds=grace_period_seconds
        )
        finished_states = (
            mlrun.common.runtimes.constants.RunStates.terminal_states()
            + [mlrun.common.runtimes.constants.RunStates.unknown]
        )
        uids_to_release = []
        finished_uids = set()
        for uid in logs_run_uids_by_uid:
            if uid not in states_and_update_times:
                uids_to_release.append(uid)
                continue
            state, updated = states_and_update_times[uid]
            if updated is None:
                continue
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=datetime.UTC)
            if state in finished_states and updated <= last_update_time_to:
                uids_to_release.append(uid)
                finished_uids.add(uid)

        if not uids_to_release:
            # stop logs request without run uids stops the logs of the entire project
            return 0

        released_runs_count = 0
        log_collector_client = (
            framework.utils.clients.log_collector.LogCollectorClient()
        )
        # if we won't chunk the run uids, the grpc message might include many uids which will overflow
        # the max message size.
        for chunked_uids in mlrun.utils.helpers.iterate_list_by_chunks(
            uids_to_release, chunk_size
        ):
            try:
                await log_collector_client.stop_logs(
                    project_name,
                    [
                        logs_run_uid
                        for uid in chunked_uids
                        for logs_run_uid in logs_run_uids_by_uid[uid]
                    ],
                )
            except Exception as exc:
                self._logger.warning(
                    "Failed stopping logs for runs. Ignoring",
                    exc=err_to_str(exc),
                    project=project_name,
                    run_uids=chunked_uids,
                )
                continue

            released_runs_count += len(chunked_uids)
            uids_to_mark = [uid for uid in chunked_uids if uid in finished_uids]
            if uids_to_mark:
                try:
                    # keep the last update time as is
                    async with (
                        framework.db.session.get_db_session_async() as db_session
                    ):
                        await mlrun.utils.run_in_threadpool(
                            get_db().update_runs_requested_logs,
                            db_session,
                            uids_to_mark,
                            requested_logs=True,
                            update_last_update_time=False,
                        )
                except Exception as exc:
                    self._logger.warning(
                        "Failed updating requested logs for runs. Ignoring",
                        exc=err_to_str(exc),
                        project=project_name,
                        run_uids=uids_to_mark,
                    )

        return released_runs_count

    async def _stop_logs_for_runs(self, runs: list, chunk_size: int = 10):
        project_to_run_uids = collections.defaultdict(list)
        for run in runs:
            project_name = run.get("metadata", {}).get("project", None)
            run_uid = run.get("metadata", {}).get("uid", None)
            project_to_run_uids[project_name].append(run_uid)

        for project_name, run_uids in project_to_run_uids.items():
            if not run_uids:
                self._logger.debug("No runs to stop logs for", project=project_name)
                continue

            # if we won't chunk the run uids, the grpc message might include many uids which will overflow
            # the max message size.
            for chunked_run_uids in mlrun.utils.helpers.iterate_list_by_chunks(
                run_uids, chunk_size
            ):
                try:
                    await framework.utils.clients.log_collector.LogCollectorClient().stop_logs(
                        project_name, chunked_run_uids
                    )
                except Exception as exc:
                    self._logger.warning(
                        "Failed stopping logs for runs. Ignoring",
                        exc=err_to_str(exc),
                        project=project_name,
                        chunked_run_uids=chunked_run_uids,
                    )

    async def _retry_jobs(self):
        """
        Retry jobs that are in a failed state and have a retry policy configured.
        This function is called periodically to retry jobs that have failed and can be retried.
        """
        fetch_runs_limit = int(mlconf.monitoring.runs.retry.fetch_runs_limit)
        stale_after = mlconf.get_run_retry_staleness_threshold_timedelta()
        now = datetime.datetime.now(datetime.UTC)
        try:
            offset = 0
            while runs := await mlrun.utils.run_in_threadpool(
                framework.db.session.run_function_with_new_db_session,
                get_db().list_runs,
                project="*",
                states=[mlrun.common.runtimes.constants.RunStates.pending_retry],
                limit=fetch_runs_limit,
                offset=offset,
            ):
                self._logger.debug(
                    "Found runs to retry", runs_count=len(runs), offset=offset
                )
                offset = offset + len(runs)

                futures = []
                for run_dict in runs:
                    run = mlrun.RunObject.from_dict(run_dict)
                    if run.metadata.uid in self._retry_in_progress_run_uids:
                        first_retry_time = self._retry_in_progress_run_uids[
                            run.metadata.uid
                        ]
                        if now - first_retry_time > stale_after:
                            self._logger.warning(
                                "Run is stale, aborting retry",
                                run_uid=run.metadata.uid,
                                first_retry_time=first_retry_time,
                                now=now,
                            )
                            futures.append(
                                mlrun.utils.run_in_threadpool(
                                    framework.db.session.run_function_with_new_db_session,
                                    services.api.crud.Runs().abort_run,
                                    project=run.metadata.project,
                                    uid=run.metadata.uid,
                                    run_updates={
                                        "status.status_text": "Retry aborted: run was pending retry for more than "
                                        f"{mlrun.mlconf.monitoring.runs.retry.staleness_threshold} minutes",
                                    },
                                    run=run_dict,
                                )
                            )
                        else:
                            self._logger.debug(
                                "Run is already being retried, skipping",
                                run_uid=run.metadata.uid,
                            )
                        continue

                    # retry_count may be None on the first attempt
                    run.status.retry_count = run.status.retry_count or 0
                    # sanity - if run retry was exhausted, the run should not be in pending_retry state
                    if not run.status.retry_count < run.spec.retry.count:
                        self._logger.warn(
                            "Run has reached max retry count, skipping",
                            run_uid=run.metadata.uid,
                            retry_count=run.status.retry_count,
                            max_retry_count=run.spec.retry.count,
                        )
                        futures.append(
                            mlrun.utils.run_in_threadpool(
                                framework.db.session.run_function_with_new_db_session,
                                get_db().update_run,
                                updates={
                                    "status.state": mlrun.common.runtimes.constants.RunStates.error,
                                    "status.status_text": "Run retries exhausted",
                                },
                                uid=run.metadata.uid,
                                project=run.metadata.project,
                            )
                        )
                        continue

                    try:
                        self._submit_run_for_retry(run)
                    except Exception as exc:
                        self._logger.warning(
                            "Failed retrying run",
                            run_uid=run.metadata.uid,
                            exc=err_to_str(exc),
                            traceback=traceback.format_exc(),
                        )

                if futures:
                    exceptions = await asyncio.gather(*futures, return_exceptions=True)
                    for exception in exceptions:
                        if isinstance(exception, Exception):
                            self._logger.warning(
                                "Failed task in retry job",
                                exc=err_to_str(exception),
                            )

        except Exception as exc:
            self._logger.warning(
                "Failed retrying jobs",
                exc=err_to_str(exc),
                traceback=traceback.format_exc(),
            )

    def _submit_run_for_retry(self, run: mlrun.RunObject):
        self._retry_in_progress_run_uids[run.metadata.uid] = datetime.datetime.now(
            datetime.UTC
        )
        loop = asyncio.get_running_loop()

        # Calculate the delay based on the retry policy
        delay = framework.utils.helpers.time_string_to_seconds(
            run.spec.retry.backoff.base_delay,
            mlrun.mlconf.function.spec.retry.backoff.min_base_delay,
        ) * (run.status.retry_count + 1)
        delta = (
            datetime.datetime.fromisoformat(run.status.end_time)
            + datetime.timedelta(seconds=delay)
            - datetime.datetime.now(datetime.UTC)
        )
        call_after_seconds = max(delta.total_seconds(), 0)

        # Submit the job with the calculated delay
        self._logger.debug(
            "Submitting run for retry",
            run_uid=run.metadata.uid,
            delay=call_after_seconds,
            retry_count=run.status.retry_count,
            max_retry_count=run.spec.retry.count,
        )
        loop.call_later(
            call_after_seconds,
            self._submit_retry_wrapper,
            run,
        )

    def _submit_retry_wrapper(self, run: mlrun.RunObject):
        try:
            submit_job_body = {
                "task": run.to_dict(),
            }
            user_id = (run.spec.auth or {}).get("user_id") if run.spec.auth else None
            framework.db.session.run_function_with_new_db_session(
                framework.api.utils.submit_run_from_body,
                mlrun.common.schemas.AuthInfo(user_id=user_id),
                # TODO: pass values for param_file_secrets ?
                submit_job_body,
            )

        finally:
            self._retry_in_progress_run_uids.pop(run.metadata.uid)


if __name__ == "__main__":
    # this is for running the api server as part of
    # __main__.py on mlrun client and mlrun integration tests.
    # mlrun container image will run the server using uvicorn directly.
    # see /dockerfiles/mlrun-api/Dockerfile for more details.
    import framework.utils.mlrunuvicorn as uvicorn

    uvicorn.run(httpdb_config=mlconf.httpdb, service_name="api")

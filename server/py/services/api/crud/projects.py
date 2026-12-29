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
import datetime
import time
import typing
import uuid

import fastapi.concurrency
import humanfriendly
import requests.exceptions
import sqlalchemy.orm

import mlrun.common.constants as mlrun_constants
import mlrun.common.formatters
import mlrun.common.schemas
import mlrun.errors
import mlrun.runtimes.constants
import mlrun.utils.orca_projects
import mlrun.utils.singleton
import mlrun_pipelines.client
from mlrun.utils import logger, retry_until_successful

import framework.db.session
import framework.utils.auth.verifier
import framework.utils.background_tasks
import framework.utils.clients.messaging
import framework.utils.clients.nuclio
import framework.utils.clients.service_account_token as service_account_token
import framework.utils.project_formats
import framework.utils.projects.follower_contract as follower_contract
import framework.utils.projects.remotes.follower as project_follower
import framework.utils.singletons.db
import framework.utils.singletons.project_member
import services.alerts.crud
import services.api.crud
import services.api.crud.model_monitoring
import services.api.utils.events.events_factory as events_factory
import services.api.utils.singletons.scheduler
import services.api.utils.telemetry.inventory as telemetry_inventory
from framework.utils.singletons.k8s import get_k8s_helper

# Persistable function kinds, zero-filled per project in ``mlrun_functions``.
_FUNCTION_INVENTORY_KINDS = mlrun.runtimes.constants.RuntimeKinds.all()

# Sort/cursor floor for list_project_states() when a project has no updated_at yet.
_PROJECT_STATES_EPOCH = datetime.datetime.min.replace(tzinfo=datetime.UTC)
# The desired states the leader may set on a follower update; `offline` is a valid
# ProjectDesiredState but not a state the follower contract allows an update from.
_FOLLOWER_DESIRED_STATES = (
    mlrun.common.schemas.ProjectDesiredState.online,
    mlrun.common.schemas.ProjectDesiredState.archived,
)


class Projects(
    project_follower.Member,
    metaclass=mlrun.utils.singleton.AbstractSingleton,
):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._service_account_token_client = service_account_token.Client()
        # Inventory telemetry — cached at construction so live edits to
        # mlconf.telemetry.* require a chief restart, matching the OTel
        # exporter's interval (locked in at SDK init).
        self._inventory_telemetry_enabled: bool = telemetry_inventory.is_enabled()
        self._inventory_refresh_count: int = 0
        self._inventory_emit_multiplier: int = max(
            1, int(mlrun.mlconf.telemetry.system_counters.export_interval_multiplier)
        )

    def create_project(
        self,
        session: sqlalchemy.orm.Session,
        project: mlrun.common.schemas.Project,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        emit_lifecycle_event: bool = True,
    ):
        logger.debug(
            "Creating project",
            name=project.metadata.name,
            owner=project.spec.owner,
            created_time=project.metadata.created,
            desired_state=project.spec.desired_state,
            state=project.status.state,
            function_amount=len(project.spec.functions or []),
            artifact_amount=len(project.spec.artifacts or []),
            workflows_amount=len(project.spec.workflows or []),
        )
        try:
            framework.utils.singletons.db.get_db().create_project(
                session, project, auth_info
            )
        except Exception as exc:
            if emit_lifecycle_event:
                self._emit_project_lifecycle_event(
                    action=mlrun.common.schemas.ProjectLifecycleEventActions.creation_failed,
                    project_name=project.metadata.name,
                    actor=auth_info.username,
                    error=exc,
                )
            raise
        if emit_lifecycle_event:
            self._emit_project_lifecycle_event(
                action=mlrun.common.schemas.ProjectLifecycleEventActions.creation_succeeded,
                project_name=project.metadata.name,
                actor=auth_info.username,
            )

    def store_project(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        project: mlrun.common.schemas.Project,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ):
        logger.debug(
            "Storing project",
            name=project.metadata.name,
            owner=project.spec.owner,
            created_time=project.metadata.created,
            desired_state=project.spec.desired_state,
            state=project.status.state,
            function_amount=len(project.spec.functions or []),
            artifact_amount=len(project.spec.artifacts or []),
            workflows_amount=len(project.spec.workflows or []),
        )
        framework.utils.singletons.db.get_db().store_project(
            session, name, project, auth_info
        )

    def patch_project(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        project: dict,
        patch_mode: mlrun.common.schemas.PatchMode = mlrun.common.schemas.PatchMode.replace,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ):
        logger.debug(
            "Patching project", name=name, project=project, patch_mode=patch_mode
        )
        framework.utils.singletons.db.get_db().patch_project(
            session, name, project, patch_mode
        )

    def delete_project(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        deletion_strategy: mlrun.common.schemas.DeletionStrategy = mlrun.common.schemas.DeletionStrategy.default(),
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        background_task_name: str | None = None,
        model_monitoring_access_key: str | None = None,
        emit_lifecycle_event: bool = True,
    ):
        logger.debug("Deleting project", name=name, deletion_strategy=deletion_strategy)
        self._enrich_project_with_deletion_background_task_name(
            session, name, background_task_name
        )
        if (
            deletion_strategy.is_restricted()
            or deletion_strategy == mlrun.common.schemas.DeletionStrategy.check
        ):
            if not framework.utils.singletons.db.get_db().is_project_exists(
                session, name
            ):
                return
            # although we verify the project is empty before spawning the delete project background task, we still
            # need to verify it here, if someone used this method directly with the restricted strategy.
            # if the flow arrived here via the delete project background task, the project is already verified to be
            # empty and the strategy was switched to 'cascading' so we won't arrive at this decision tree.
            self.verify_project_is_empty(session, name, auth_info)
            if deletion_strategy == mlrun.common.schemas.DeletionStrategy.check:
                return
        elif deletion_strategy.is_cascading():
            self.delete_project_resources(
                session,
                name,
                auth_info=auth_info,
                model_monitoring_access_key=model_monitoring_access_key,
            )
        else:
            raise mlrun.errors.MLRunInvalidArgumentError(
                f"Unknown deletion strategy: {deletion_strategy}"
            )
        try:
            framework.utils.singletons.db.get_db().delete_project(
                session, name, deletion_strategy
            )
        except Exception as exc:
            if emit_lifecycle_event:
                self._emit_project_lifecycle_event(
                    action=mlrun.common.schemas.ProjectLifecycleEventActions.deletion_failed,
                    project_name=name,
                    actor=auth_info.username,
                    error=exc,
                )
            raise
        if emit_lifecycle_event:
            self._emit_project_lifecycle_event(
                action=mlrun.common.schemas.ProjectLifecycleEventActions.deletion_succeeded,
                project_name=name,
                actor=auth_info.username,
            )

    def verify_project_is_empty(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ):
        framework.utils.singletons.db.get_db().verify_project_has_no_related_resources(
            session, name
        )
        self._verify_project_has_no_external_resources(session, name, auth_info)

    def delete_project_resources(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        model_monitoring_access_key: str | None = None,
    ):
        logger.debug(
            "Deleting project resources",
            project_name=name,
        )

        # Delete schedules before runtime resources - otherwise they will keep getting created
        # We skip notification secrets because, the entire project secret will be deleted later
        # so there's no need to delete individual entries from the secret.
        services.api.utils.singletons.scheduler.get_scheduler().delete_schedules(
            session,
            name,
            skip_notification_secrets=True,
        )

        # Same for pipelines - delete the runs so that the pipelines will stop creating pods
        if mlrun.mlconf.kfp_url:
            logger.debug("Removing KFP pipelines project resources", project_name=name)
            services.api.crud.pipelines.Pipelines().delete_pipelines_runs(
                db_session=session, project_name=name
            )

        logger.debug(
            "Deleting project runtime resources",
            project_name=name,
        )
        # delete runtime resources
        services.api.crud.RuntimeResources().delete_runtime_resources(
            session,
            label_selector=f"{mlrun_constants.MLRunInternalLabels.project}={name}",
            force=True,
            # immediate deletion of resources
            grace_period=0,
        )

        # log collector service will delete the logs, so we don't need to do it here
        if (
            mlrun.mlconf.log_collector.mode
            == mlrun.common.schemas.LogsCollectorMode.legacy
        ):
            services.api.crud.Logs().delete_project_logs_legacy(name)

        logger.debug(
            "Deleting project alert events",
            project_name=name,
        )

        # TODO: This should be refactored once we have a proper hydra implementation
        # Delete alert's service resources
        # When running in Hydra, alerts is part of the current running service, so we can delete the resources directly
        # Otherwise, we need to send a message to the alerts service to delete the resources
        if mlrun.mlconf.services.hydra.services == "*":
            services.alerts.crud.Alerts().delete_alerts(session=session, project=name)
        else:
            messaging_client = framework.utils.clients.messaging.Client()
            request_headers = auth_info.request_headers

            if mlrun.mlconf.is_orca_mode():
                # In IG4 as the project has already been deleted, it will no longer exist in the permission manifest at
                # all, so we must escalate the request to have permissions to delete all project resources
                request_headers = (
                    self._service_account_token_client.escalate_request_headers(
                        auth_info.request_headers
                    )
                )

            messaging_client.delete(
                path=f"projects/{name}/alerts",
                headers=request_headers,
                raise_on_failure=True,
            )

        # Initialize the MM deleter with data from the DB, before the relevant DB data is deleted
        model_monitoring_deleter = (
            services.api.crud.model_monitoring.ModelMonitoringResourcesDeleter(
                project=name,
                db_session=session,
                auth_info=auth_info,
                model_monitoring_access_key=model_monitoring_access_key,
            )
        )

        # delete db resources
        logger.debug("Deleting project related resources", project_name=name)
        framework.utils.singletons.db.get_db().delete_project_related_resources(
            session, name
        )

        # wait for nuclio to delete the project as well, so it won't create new resources after we delete them
        logger.debug(
            "Waiting for nuclio project deletion",
            project_name=name,
        )
        self._wait_for_nuclio_project_deletion(name, session, auth_info)

        # Delete MM resources
        model_monitoring_deleter.delete()

        if mlrun.mlconf.is_api_running_on_k8s():
            logger.debug(
                "Deleting project secrets",
                project_name=name,
            )
            self._delete_project_secrets(name, auth_info=auth_info)
            logger.debug(
                "Deleting project configmaps",
                project_name=name,
            )
            self._delete_project_configmaps(name)

    def get_project(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ) -> mlrun.common.schemas.ProjectOut:
        return framework.utils.singletons.db.get_db().get_project(session, name)

    def list_projects(
        self,
        session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        owner: str | None = None,
        format_: framework.utils.project_formats.ProjectFormatType = mlrun.common.formatters.ProjectFormat.full,
        labels: list[str] | None = None,
        state: mlrun.common.schemas.ProjectState = None,
        names: list[str] | None = None,
        updated_after: datetime.datetime | None = None,
    ) -> mlrun.common.schemas.ProjectsOutput:
        return framework.utils.singletons.db.get_db().list_projects(
            session, owner, format_, labels, state, names, updated_after
        )

    async def list_allowed_project_names(
        self,
        session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo,
        action: mlrun.common.schemas.AuthorizationAction = mlrun.common.schemas.AuthorizationAction.read,
        project: str | None = None,
        **project_filters,
    ) -> list[str]:
        if project != "*":
            await (
                framework.utils.auth.verifier.AuthVerifier().query_project_permissions(
                    project,
                    mlrun.common.schemas.AuthorizationAction.read,
                    auth_info,
                )
            )
            return [project]

        projects_output = self.list_projects(
            session,
            auth_info,
            format_=mlrun.common.formatters.ProjectFormat.name_only,
            **project_filters,
        )
        return await framework.utils.auth.verifier.AuthVerifier().filter_projects_by_permissions(
            projects_output.projects,
            auth_info,
            action=action,
        )

    async def list_allowed_project_names_with_creation_time(
        self,
        session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo,
        action: mlrun.common.schemas.AuthorizationAction = mlrun.common.schemas.AuthorizationAction.read,
        project: str | None = None,
        **project_filters,
    ) -> list[tuple[str, datetime.datetime]]:
        if project != "*":
            await (
                framework.utils.auth.verifier.AuthVerifier().query_project_permissions(
                    project,
                    mlrun.common.schemas.AuthorizationAction.read,
                    auth_info,
                )
            )
            project_obj = self.get_project(
                session,
                name=project,
            )
            return [(project, project_obj.metadata.created)]

        projects_output = self.list_projects(
            session,
            format_=mlrun.common.formatters.ProjectFormat.name_and_creation_time,
            **project_filters,
        )

        # Use a set to improve performance during filtering below
        allowed_project_names = set(
            await framework.utils.auth.verifier.AuthVerifier().filter_projects_by_permissions(
                [project[0] for project in projects_output.projects],
                auth_info,
                action=action,
            )
        )

        # Filter the original list based on allowed names
        # we need to return list of project objects (not project names)
        return [
            project
            for project in projects_output.projects
            if project[0] in allowed_project_names
        ]

    async def list_project_summaries(
        self,
        session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        owner: str | None = None,
        labels: list[str] | None = None,
        state: mlrun.common.schemas.ProjectState = None,
        names: list[str] | None = None,
    ) -> mlrun.common.schemas.ProjectSummariesOutput:
        project_summaries = await fastapi.concurrency.run_in_threadpool(
            framework.utils.singletons.db.get_db().list_project_summaries,
            session,
            owner,
            labels,
            state,
            names,
        )

        return mlrun.common.schemas.ProjectSummariesOutput(
            project_summaries=project_summaries
        )

    async def get_project_summary(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ) -> mlrun.common.schemas.ProjectSummary:
        # Call get project so we'll explode if project doesn't exists
        await fastapi.concurrency.run_in_threadpool(self.get_project, session, name)
        return await fastapi.concurrency.run_in_threadpool(
            framework.utils.singletons.db.get_db().get_project_summary,
            session,
            project=name,
        )

    def list_project_states(
        self,
        session: sqlalchemy.orm.Session,
        updated_after: datetime.datetime | None = None,
        cursor: str | None = None,
        page_size: int = 200,
    ) -> tuple[list[mlrun.common.schemas.Project], str | None]:
        """
        Slim (name, op_id, state, updated_at) projection for follower reconciliation —
        the "list states" op of the follower contract. Both `updated_after` and
        the keyset cursor/page-size are pushed down to the DB query (via `list_projects`'s
        opt-in `keyset_after`/`limit` params) rather than loading the full result set into
        memory, since a follower reconnecting after a long gap, or doing its very first
        sync with no `updated_after` at all, needs to page through every project.
        """
        keyset_after = self._decode_project_states_cursor(cursor) if cursor else None
        projects_output = framework.utils.singletons.db.get_db().list_projects(
            session,
            format_=framework.utils.project_formats.ProjectFormatCustomSelection(
                [
                    framework.utils.project_formats.ProjectFormatCustom.name,
                    framework.utils.project_formats.ProjectFormatCustom.op_id,
                    framework.utils.project_formats.ProjectFormatCustom.state,
                    framework.utils.project_formats.ProjectFormatCustom.updated_at,
                ]
            ),
            updated_after=updated_after,
            keyset_after=keyset_after,
            # fetch one extra row to know whether a further page follows
            limit=page_size + 1,
        )
        projects = projects_output.projects
        next_cursor = None
        if len(projects) > page_size:
            next_cursor = self._encode_project_states_cursor(
                self._project_states_sort_key(projects[page_size - 1])
            )
            projects = projects[:page_size]
        return projects, next_cursor

    def _emit_project_lifecycle_event(
        self,
        action: mlrun.common.schemas.ProjectLifecycleEventActions,
        project_name: str,
        actor: str | None,
        error: BaseException | str | None = None,
    ) -> None:
        """Best-effort emit of a project lifecycle event; never raises."""
        try:
            client = events_factory.EventsFactory.get_events_client()
            event = client.generate_project_lifecycle_event(
                action=action,
                project_name=project_name,
                actor=actor,
                error=error,
            )
            if event is None:
                return
            client.emit(event)
        except Exception as publish_exc:
            logger.warning(
                "Failed to publish project lifecycle event",
                action=action,
                project=project_name,
                exc=mlrun.errors.err_to_str(publish_exc),
            )

    def _verify_project_has_no_external_resources(
        self,
        session: sqlalchemy.orm.Session,
        project: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ):
        # Note: this check lists also internal secrets. The assumption is that any internal secret that relate to
        # an MLRun resource (such as model-endpoints) was already verified in previous checks. Therefore, any internal
        # secret existing here is something that the user needs to be notified about, as MLRun didn't generate it.
        # Therefore, this check should remain at the end of the verification flow.
        if (
            mlrun.mlconf.is_api_running_on_k8s()
            and get_k8s_helper().get_project_secret_keys(project)
        ):
            raise mlrun.errors.MLRunPreconditionFailedError(
                f"Project {project} can not be deleted since related resources found: project secrets"
            )

        # verify project can be deleted in nuclio
        if mlrun.mlconf.nuclio_dashboard_url:
            nuclio_client = framework.utils.clients.nuclio.Client()
            try:
                nuclio_client.delete_project(
                    session,
                    project,
                    deletion_strategy=mlrun.common.schemas.DeletionStrategy.check,
                    auth_info=auth_info,
                )
            except requests.exceptions.ConnectionError as exc:
                logger.warning(
                    "Could not reach Nuclio during the project deletion check",
                    project=project,
                    exc=mlrun.errors.err_to_str(exc),
                )

    @staticmethod
    def _failed_statuses():
        return [
            mlrun.run.RunStatuses.failed,
            mlrun.run.RunStatuses.error,
            mlrun.run.RunStatuses.canceled,
        ]

    async def refresh_project_resources_counters_cache(
        self, session: sqlalchemy.orm.Session
    ):
        # Threshold (seconds) above which a single counters computation is
        # considered slow enough to warn — it both starves the summaries refresh
        # and, once it stalls entirely, silently stops all `mlrun_*` inventory
        # telemetry (emission is downstream of this await). Surfacing it here is
        # the cheapest early warning before the query fully wedges.
        slow_counters_warn_threshold_seconds = 60

        projects_output = await fastapi.concurrency.run_in_threadpool(
            framework.db.session.run_function_with_new_db_session,
            self.list_projects,
            format_=mlrun.common.formatters.ProjectFormat.name_and_creation_time,
        )

        counters_start_time = time.monotonic()
        project_counters, pipeline_counters = await asyncio.gather(
            framework.utils.singletons.db.get_db().get_project_resources_counters(
                projects_output.projects
            ),
            self._calculate_pipelines_counters(),
        )
        counters_elapsed_seconds = time.monotonic() - counters_start_time
        log_counters = (
            logger.warning
            if counters_elapsed_seconds >= slow_counters_warn_threshold_seconds
            else logger.debug
        )
        log_counters(
            "Computed project resources counters",
            projects=len(projects_output.projects),
            elapsed_seconds=round(counters_elapsed_seconds, 2),
        )
        (
            project_to_files_count,
            project_to_schedule_count,
            project_to_schedule_pending_jobs_count,
            project_to_schedule_pending_workflows_count,
            project_to_feature_set_count,
            project_to_models_count,
            project_to_recent_completed_runs_count,
            project_to_recent_failed_runs_count,
            project_to_running_runs_count,
            project_to_endpoint_alerts_count,
            project_to_job_alerts_count,
            project_to_application_alerts_count,
            project_to_infra_alerts_count,
            project_to_datasets_count,
            project_to_documents_count,
            project_to_llm_prompts_count,
            project_to_running_mm_functions,
            project_to_failed_mm_functions_count,
            project_to_real_time_mep_count,
            project_to_batch_mep_count,
            _project_to_function_kind_counts,
            _project_to_alert_config_count,
            _project_to_workflow_count,
        ) = project_counters
        (
            project_to_recent_completed_pipelines_count,
            project_to_recent_failed_pipelines_count,
            project_to_running_pipelines_count,
        ) = pipeline_counters

        project_summaries = []
        for project_data in projects_output.projects:
            project_name = project_data[0]
            project_summaries.append(
                mlrun.common.schemas.ProjectSummary(
                    name=project_name,
                    files_count=project_to_files_count.get(project_name, 0),
                    distinct_schedules_count=project_to_schedule_count.get(
                        project_name, 0
                    ),
                    feature_sets_count=project_to_feature_set_count.get(
                        project_name, 0
                    ),
                    models_count=project_to_models_count.get(project_name, 0),
                    runs_completed_recent_count=project_to_recent_completed_runs_count.get(
                        project_name, 0
                    ),
                    runs_failed_recent_count=project_to_recent_failed_runs_count.get(
                        project_name, 0
                    ),
                    runs_running_count=project_to_running_runs_count.get(
                        project_name, 0
                    ),
                    # the following are defaultdict so it will return None if using dict.get()
                    # and the key wasn't set yet, so we need to use the [] operator to get the default value of the dict
                    pipelines_completed_recent_count=project_to_recent_completed_pipelines_count[
                        project_name
                    ],
                    pipelines_failed_recent_count=project_to_recent_failed_pipelines_count[
                        project_name
                    ],
                    pipelines_running_count=project_to_running_pipelines_count[
                        project_name
                    ],
                    distinct_scheduled_jobs_pending_count=project_to_schedule_pending_jobs_count[
                        project_name
                    ],
                    distinct_scheduled_pipelines_pending_count=project_to_schedule_pending_workflows_count[
                        project_name
                    ],
                    endpoint_alerts_count=project_to_endpoint_alerts_count.get(
                        project_name, 0
                    ),
                    job_alerts_count=project_to_job_alerts_count.get(project_name, 0),
                    application_alerts_count=project_to_application_alerts_count.get(
                        project_name, 0
                    ),
                    infra_alerts_count=project_to_infra_alerts_count.get(
                        project_name, 0
                    ),
                    datasets_count=project_to_datasets_count.get(project_name, 0),
                    documents_count=project_to_documents_count.get(project_name, 0),
                    llm_prompts_count=project_to_llm_prompts_count.get(project_name, 0),
                    running_model_monitoring_functions=project_to_running_mm_functions.get(
                        project_name, 0
                    ),
                    failed_model_monitoring_functions=project_to_failed_mm_functions_count.get(
                        project_name, 0
                    ),
                    real_time_model_endpoint_count=project_to_real_time_mep_count.get(
                        project_name, 0
                    ),
                    batch_model_endpoint_count=project_to_batch_mep_count.get(
                        project_name, 0
                    ),
                )
            )
        await fastapi.concurrency.run_in_threadpool(
            framework.db.session.run_function_with_new_db_session,
            framework.utils.singletons.db.get_db().refresh_project_summaries,
            project_summaries,
        )

        if self._inventory_telemetry_enabled:
            if self._inventory_refresh_count % self._inventory_emit_multiplier == 0:
                self._emit_inventory_telemetry(
                    projects_output, project_counters, pipeline_counters
                )
            self._inventory_refresh_count += 1

    @staticmethod
    def _emit_inventory_telemetry(
        projects_output: mlrun.common.schemas.ProjectsOutput,
        project_counters: tuple[dict[str, int], ...],
        pipeline_counters: tuple[dict[str, int], ...],
    ) -> None:
        """Emit periodic-snapshot inventory gauges to OTel.

        Mirrors the cache fields produced by
        ``refresh_project_resources_counters_cache``. No-op when telemetry is
        disabled at startup; individual emission failures are swallowed and
        logged by ``telemetry_inventory.set_count``.
        """
        (
            project_to_files_count,
            project_to_schedule_count,
            project_to_schedule_pending_jobs_count,
            project_to_schedule_pending_workflows_count,
            project_to_feature_set_count,
            project_to_models_count,
            project_to_recent_completed_runs_count,
            project_to_recent_failed_runs_count,
            project_to_running_runs_count,
            project_to_endpoint_alerts_count,
            project_to_job_alerts_count,
            project_to_application_alerts_count,
            project_to_infra_alerts_count,
            project_to_datasets_count,
            project_to_documents_count,
            project_to_llm_prompts_count,
            project_to_running_mm_functions,
            project_to_failed_mm_functions_count,
            project_to_real_time_mep_count,
            project_to_batch_mep_count,
            project_to_function_kind_counts,
            project_to_alert_config_count,
            project_to_workflow_count,
        ) = project_counters
        (
            project_to_recent_completed_pipelines_count,
            project_to_recent_failed_pipelines_count,
            project_to_running_pipelines_count,
        ) = pipeline_counters

        telemetry_inventory.set_count("mlrun_projects", len(projects_output.projects))
        for project_data in projects_output.projects:
            project_name = project_data[0]

            for kind, by_project in (
                ("model", project_to_models_count),
                ("dataset", project_to_datasets_count),
                ("document", project_to_documents_count),
                ("llm_prompt", project_to_llm_prompts_count),
                ("other", project_to_files_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_artifacts",
                    by_project.get(project_name, 0),
                    project=project_name,
                    kind=kind,
                )

            telemetry_inventory.set_count(
                "mlrun_feature_sets",
                project_to_feature_set_count.get(project_name, 0),
                project=project_name,
            )

            # Zero-fill every known function kind so a project/kind with no
            # functions reports 0 (and a kind that drops to zero resets to 0
            # rather than going absent), matching the other per-kind inventory
            # metrics. The DB only returns kinds the project actually has, so
            # absent kinds fall back to 0.
            fn_counts_by_kind = dict(
                project_to_function_kind_counts.get(project_name, ())
            )
            for fn_kind in _FUNCTION_INVENTORY_KINDS:
                telemetry_inventory.set_count(
                    "mlrun_functions",
                    fn_counts_by_kind.get(fn_kind, 0),
                    project=project_name,
                    kind=fn_kind,
                )
            telemetry_inventory.set_count(
                "mlrun_schedules",
                project_to_schedule_count.get(project_name, 0),
                project=project_name,
            )
            # schedule-pending counters are defaultdict → index, do not .get()
            for kind, by_project in (
                ("job", project_to_schedule_pending_jobs_count),
                ("workflow", project_to_schedule_pending_workflows_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_schedules_pending",
                    by_project[project_name],
                    project=project_name,
                    kind=kind,
                )

            telemetry_inventory.set_count(
                "mlrun_workflows",
                project_to_workflow_count.get(project_name, 0),
                project=project_name,
            )

            # Distinct from `mlrun_alert_activations` below, which counts
            # recent activations rather than configured alerts.
            telemetry_inventory.set_count(
                "mlrun_alerts",
                project_to_alert_config_count.get(project_name, 0),
                project=project_name,
            )

            for state, by_project in (
                ("completed", project_to_recent_completed_runs_count),
                ("failed", project_to_recent_failed_runs_count),
                ("running", project_to_running_runs_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_runs",
                    by_project.get(project_name, 0),
                    project=project_name,
                    state=state,
                )

            # pipeline counters are defaultdict → index, do not .get()
            for state, by_project in (
                ("completed", project_to_recent_completed_pipelines_count),
                ("failed", project_to_recent_failed_pipelines_count),
                ("running", project_to_running_pipelines_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_pipeline_executions",
                    by_project[project_name],
                    project=project_name,
                    state=state,
                )

            for kind, by_project in (
                ("endpoint", project_to_endpoint_alerts_count),
                ("job", project_to_job_alerts_count),
                ("application", project_to_application_alerts_count),
                ("infra", project_to_infra_alerts_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_alert_activations",
                    by_project.get(project_name, 0),
                    project=project_name,
                    kind=kind,
                )

            for kind, by_project in (
                ("real_time", project_to_real_time_mep_count),
                ("batch", project_to_batch_mep_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_model_endpoints",
                    by_project.get(project_name, 0),
                    project=project_name,
                    kind=kind,
                )

            for state, by_project in (
                ("running", project_to_running_mm_functions),
                ("failed", project_to_failed_mm_functions_count),
            ):
                telemetry_inventory.set_count(
                    "mlrun_model_monitoring_functions",
                    by_project.get(project_name, 0),
                    project=project_name,
                    state=state,
                )

    @staticmethod
    def _list_pipelines(
        session,
        format_: mlrun.common.formatters.PipelineFormat = mlrun.common.formatters.PipelineFormat.metadata_only,
        page_token: str = "",
        filter_: str = "",
    ):
        return services.api.crud.Pipelines().list_pipelines(
            session,
            "*",
            format_=format_,
            page_token=page_token,
            filter_json=filter_,
        )

    async def _calculate_pipelines_counters(
        self,
    ) -> tuple[dict[str, int | None], dict[str, int | None], dict[str, int | None]]:
        # creating defaultdict instead of a regular dict, because it possible that not all projects have pipelines
        # and we want to return 0 for those projects, or None if we failed to get the information
        project_to_running_pipelines_count = collections.defaultdict(lambda: 0)
        project_to_recent_completed_pipelines_count = collections.defaultdict(lambda: 0)
        project_to_recent_failed_pipelines_count = collections.defaultdict(lambda: 0)
        if not mlrun.mlconf.kfp_url:
            # If KFP is not configured, return dict with 0 counters (no running pipelines)
            return (
                project_to_recent_completed_pipelines_count,
                project_to_recent_failed_pipelines_count,
                project_to_running_pipelines_count,
            )

        # include pipelines created in the past x days.
        start_date = mlrun.utils.validate_and_convert_date(
            str(
                datetime.datetime.now()
                - datetime.timedelta(
                    days=mlrun.mlconf.httpdb.projects.summaries.list_pipelines_time_period_in_days
                )
            )
        )
        try:
            next_page_token = ""
            while True:
                (
                    _,
                    next_page_token,
                    pipelines,
                ) = await fastapi.concurrency.run_in_threadpool(
                    framework.db.session.run_function_with_new_db_session,
                    self._list_pipelines,
                    page_token=next_page_token,
                    filter_=mlrun_pipelines.client.create_list_runs_filter(
                        start_date=start_date
                    ),
                )

                for pipeline in pipelines:
                    if (
                        pipeline["status"]
                        not in mlrun.run.RunStatuses.stable_statuses()
                    ):
                        project_to_running_pipelines_count[pipeline["project"]] += 1
                    elif "finished_at" in pipeline:
                        finished_at = datetime.datetime.strptime(
                            pipeline["finished_at"], "%Y-%m-%d %H:%M:%S%z"
                        )
                        if finished_at > datetime.datetime.now().astimezone(
                            tz=datetime.UTC
                        ) - datetime.timedelta(days=1):
                            if pipeline["status"] in mlrun.run.RunStatuses.succeeded:
                                project_to_recent_completed_pipelines_count[
                                    pipeline["project"]
                                ] += 1
                            elif pipeline["status"] in self._failed_statuses():
                                project_to_recent_failed_pipelines_count[
                                    pipeline["project"]
                                ] += 1
                if not next_page_token:
                    break

        except Exception as exc:
            # If list pipelines failed, set counters to None (unknown) to indicate that we failed to get the information
            logger.warning(
                "Failed to list pipelines. Pipelines counters will be set to None",
                exc=mlrun.errors.err_to_str(exc),
            )
            # this function should return project_to_recent_completed_pipelines_count,
            # project_to_recent_failed_pipelines_count, project_to_running_pipelines_count,
            # in case of exception we want to return 3 * defaultdict because this function
            # returns 3 values
            return [collections.defaultdict(lambda: 0)] * 3

        return (
            project_to_recent_completed_pipelines_count,
            project_to_recent_failed_pipelines_count,
            project_to_running_pipelines_count,
        )

    @staticmethod
    def _delete_project_secrets(
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo | None = None,
    ):
        # Passing None will delete all secrets
        secrets = None
        (
            secret_name,
            action,
        ) = get_k8s_helper().delete_project_secrets(name, secrets)
        if action:
            events_client = events_factory.EventsFactory().get_events_client()
            events_client.emit(
                events_client.generate_project_secret_event(
                    name,
                    secret_name,
                    action=action,
                    initiator=auth_info.username if auth_info else None,
                )
            )

        else:
            logger.debug(
                "No project secrets to delete",
                action=action,
                secret_name=secret_name,
            )

    @staticmethod
    def _delete_project_configmaps(name: str):
        k8s_helper = get_k8s_helper()
        label_selector = f"{mlrun_constants.MLRunInternalLabels.project}={name}"
        config_maps = k8s_helper.v1api.list_namespaced_config_map(
            k8s_helper.namespace, label_selector=label_selector
        )
        for config_map in config_maps.items:
            k8s_helper.delete_configmap(config_map.metadata.name)

    def _wait_for_nuclio_project_deletion(
        self,
        project_name: str,
        session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ):
        if not mlrun.mlconf.nuclio_dashboard_url:
            return

        nuclio_client = framework.utils.clients.nuclio.Client()

        # The background task may outlive the user's token, so poll with the
        # service account token instead (the deletion is already authorized).
        nuclio_auth_info = auth_info
        if mlrun.mlconf.is_orca_mode():
            nuclio_auth_info = auth_info.copy(
                update={
                    "request_headers": self._service_account_token_client.escalate_request_headers(
                        auth_info.request_headers
                    )
                }
            )

        def _check_nuclio_project_deletion():
            try:
                nuclio_client.get_project(
                    session, project_name, auth_info=nuclio_auth_info
                )
            except mlrun.errors.MLRunNotFoundError:
                logger.debug(
                    "Nuclio project deleted",
                    project_name=project_name,
                )
            else:
                raise Exception(
                    f"Project not deleted in nuclio yet. Project: {project_name}"
                )

        def _verify_no_project_function_pods():
            project_function_pods = framework.utils.singletons.k8s.get_k8s_helper().list_pods(
                selector=f"{mlrun_constants.MLRunInternalLabels.nuclio_project_name}={project_name},"
                f"{mlrun_constants.MLRunInternalLabels.nuclio_class}=function"
            )
            if not project_function_pods:
                logger.debug(
                    "No function pods found for project",
                    project_name=project_name,
                )
                return
            pod_names = [pod.metadata.name for pod in project_function_pods]
            first_three_pods = ", ".join(pod_names[:3])
            raise Exception(
                f"Project {project_name} still has '{len(pod_names)}' function pods; first 3: {first_three_pods}"
            )

        timeout = int(
            humanfriendly.parse_timespan(
                mlrun.mlconf.httpdb.projects.nuclio_project_deletion_verification_timeout
            )
        )
        interval = int(
            humanfriendly.parse_timespan(
                mlrun.mlconf.httpdb.projects.nuclio_project_deletion_verification_interval
            )
        )

        # ensure nuclio project CRD is deleted
        retry_until_successful(
            interval,
            timeout,
            logger,
            False,
            _check_nuclio_project_deletion,
        )

        # ensure no function pods are running
        # this is a bit hacky but should do the job
        # the reason we need it is that nuclio first delete the project CRD, and then
        # nuclio-controller deletes the function crds, and only then the function pods
        # to ensure that nuclio resources (read: functions) are completely deleted
        # we need to wait for the function pods to be deleted as well.
        retry_until_successful(
            interval,
            timeout,
            logger,
            False,
            _verify_no_project_function_pods,
        )

    @staticmethod
    def _enrich_project_with_deletion_background_task_name(
        session: sqlalchemy.orm.Session, name: str, background_task_name: str
    ):
        if not background_task_name:
            return

        project_patch = {
            "status": {"deletion_background_task_name": background_task_name}
        }

        framework.utils.singletons.db.get_db().patch_project(
            session, name, project_patch
        )

    # ----- 2PC follower hooks -------------------------------------------
    # Leader -> MLRun-as-follower calls, reachable only through the SA-gated
    # /follower/projects surface (enterprise, leader=orca). In CE there is no Orca to
    # call these, so this code path is unreached there. Each hook validates the call
    # against follower_contract's CAS/ordering/state-machine rules before mutating.

    def prepare_create_project(
        self,
        project: mlrun.common.schemas.Project,
        op_id: uuid.UUID,
    ) -> mlrun.common.schemas.Project:
        session = framework.db.session.create_session()
        try:
            name = project.metadata.name
            existing = self.get_follower_project_snapshot(
                session, name, for_update=True
            )
            outcome = follower_contract.validate_call(
                follower_contract.FollowerOp.prepare_create,
                current_state=existing.status.state if existing else None,
                stored_op_id=existing.status.op_id if existing else None,
                incoming_op_id=op_id,
            )
            if outcome == follower_contract.ReplayOutcome.replay:
                # Ordering only replays against a stored op_id, so a project must
                # already exist to reach this branch.
                return existing
            project = project.copy(deep=True)
            project.status.state = mlrun.common.schemas.ProjectState.creating
            project.status.op_id = op_id
            # Not on the wire for this op (Orca's request has no updated_at field at
            # all) — MLRun stamps its own local time for when it applied the change.
            project.status.updated_at = datetime.datetime.now(datetime.UTC)
            if existing:
                self.store_project(session, name, project)
            else:
                # Orca decides the create's outcome and publishes the event for it;
                # this only stages the project as `creating`.
                self.create_project(session, project, emit_lifecycle_event=False)
            return project
        finally:
            framework.db.session.close_session(session)

    def commit_create_project(
        self,
        name: str,
        op_id: uuid.UUID,
    ) -> mlrun.common.schemas.Project:
        session = framework.db.session.create_session()
        try:
            existing = self.get_follower_project_snapshot(
                session, name, for_update=True
            )
            # check_same_op (used for commit_create/commit_delete) never returns
            # ReplayOutcome.replay — a matching op_id always means "apply", since
            # re-running these two mutations on a retry is a safe no-op either way.
            # It also requires a stored op_id to match against, so existing is
            # guaranteed non-None once validation passes.
            follower_contract.validate_call(
                follower_contract.FollowerOp.commit_create,
                current_state=existing.status.state if existing else None,
                stored_op_id=existing.status.op_id if existing else None,
                incoming_op_id=op_id,
            )
            # No project payload on this call, and updated_at isn't on the wire at
            # all — MLRun stamps its own local time for when it applied the change.
            updated_at = datetime.datetime.now(datetime.UTC)
            self.patch_project(
                session,
                name,
                {
                    "status": {
                        "state": mlrun.common.schemas.ProjectState.online,
                        "updated_at": updated_at,
                    }
                },
            )
            existing.status.state = mlrun.common.schemas.ProjectState.online
            existing.status.updated_at = updated_at
            return existing
        finally:
            framework.db.session.close_session(session)

    def prepare_delete_project(
        self,
        name: str,
        op_id: uuid.UUID,
        prev_op_id: uuid.UUID | None = None,
    ) -> mlrun.common.schemas.Project | None:
        session = framework.db.session.create_session()
        try:
            existing = self.get_follower_project_snapshot(
                session, name, for_update=True
            )
            if existing is None:
                return None  # absent project: no-op per the contract
            outcome = follower_contract.validate_call(
                follower_contract.FollowerOp.prepare_delete,
                current_state=existing.status.state,
                stored_op_id=existing.status.op_id,
                incoming_op_id=op_id,
                prev_op_id=prev_op_id,
            )
            if outcome == follower_contract.ReplayOutcome.replay:
                return existing
            # No project payload on this call, and updated_at isn't on the wire at
            # all — MLRun stamps its own local time for when it applied the change.
            updated_at = datetime.datetime.now(datetime.UTC)
            self.patch_project(
                session,
                name,
                {
                    "status": {
                        "state": mlrun.common.schemas.ProjectState.deleting,
                        "op_id": op_id,
                        "updated_at": updated_at,
                    }
                },
            )
            existing.status.state = mlrun.common.schemas.ProjectState.deleting
            existing.status.op_id = op_id
            existing.status.updated_at = updated_at
            return existing
        finally:
            framework.db.session.close_session(session)

    def commit_delete_project(
        self,
        name: str,
        op_id: uuid.UUID,
    ) -> tuple[typing.Callable | None, str] | None:
        """
        Validates and, if valid, schedules (or reuses) this project's resource-deletion
        background task rather than purging inline — the row stays (`state=deleting`)
        until the task's own cascading `delete_project` call finishes and removes it.
        Returns `None` if the project is already gone (no-op per the contract);
        otherwise the `(callable, task_name)` pair for the endpoint to schedule via
        FastAPI's `BackgroundTasks` (`callable` is `None` when an active task for this
        project already exists and is simply reused — same dedup as a same-`op_id` retry
        while the task is still running).

        Deliberately does not reuse `framework.api.utils.get_or_create_project_deletion_background_task`:
        that helper's actual deletion step goes through
        `framework.utils.singletons.project_member.get_project_member()`, which exists for
        MLRun's own leader/follower selection (local delete vs. forward-to-leader over
        HTTP) and would forward to Orca again here — wrong, since Orca has already
        decided by the time it calls this hook, so MLRun must always purge locally.

        The active-task check and creation happen under the same row lock as the CAS
        check above (released only in `finally`), so two concurrent calls for the same
        project can't race to create the task: the second call always sees the first
        call's finished result (task registered, or already gone) rather than an
        in-between state.
        """
        session = framework.db.session.create_session()
        try:
            existing = self.get_follower_project_snapshot(
                session, name, for_update=True
            )
            if existing is None:
                return None  # already fully removed: no-op per the contract
            # check_same_op (used for commit_create/commit_delete) never returns
            # ReplayOutcome.replay — a matching op_id always means "apply".
            follower_contract.validate_call(
                follower_contract.FollowerOp.commit_delete,
                current_state=existing.status.state,
                stored_op_id=existing.status.op_id,
                incoming_op_id=op_id,
            )

            handler = framework.utils.background_tasks.InternalBackgroundTasksHandler()
            kind = framework.utils.background_tasks.BackgroundTaskKinds.project_deletion.format(
                name
            )
            try:
                task = handler.get_active_background_task_by_kind(
                    kind, raise_on_not_found=True
                )
                return None, task.metadata.name
            except mlrun.errors.MLRunNotFoundError:
                logger.debug(
                    "Existing project-deletion background task not found, creating new one",
                    project=name,
                )

            return handler.create_background_task(
                kind,
                mlrun.mlconf.background_tasks.default_timeouts.operations.delete_project,
                self._purge_follower_project_resources,
                str(uuid.uuid4()),
                project=existing,
            )
        finally:
            framework.db.session.close_session(session)

    async def _purge_follower_project_resources(
        self, project: mlrun.common.schemas.Project
    ) -> None:
        """
        Background-task body for `commit_delete_project`: deletes the project on its own
        DB session (the request-scoped session it validated against is already closed by
        the time this executes), then cleans up the project's logs.
        """
        await fastapi.concurrency.run_in_threadpool(
            self._delete_follower_project, project.metadata.name
        )
        await framework.utils.singletons.project_member.get_project_member().post_delete_project(
            project.metadata.name
        )

    def _delete_follower_project(self, name: str) -> None:
        session = framework.db.session.create_session()
        try:
            # Orca already decided this delete and publishes the event for it.
            self.delete_project(
                session,
                name,
                deletion_strategy=mlrun.common.schemas.DeletionStrategy.cascading,
                emit_lifecycle_event=False,
            )
        finally:
            framework.db.session.close_session(session)

    def update_project_follower(
        self,
        name: str,
        project: mlrun.common.schemas.Project,
        op_id: uuid.UUID,
        prev_op_id: uuid.UUID | None = None,
    ) -> mlrun.common.schemas.Project:
        session = framework.db.session.create_session()
        try:
            existing = self.get_follower_project_snapshot(
                session, name, for_update=True
            )
            if existing is None:
                # Unlike prepare_delete/commit_delete, "absent" isn't a no-op for update
                # — there's nothing to CAS against, and the contract calls for 404 here.
                raise mlrun.errors.MLRunNotFoundError(f"Project {name} not found")
            outcome = follower_contract.validate_call(
                follower_contract.FollowerOp.update,
                current_state=existing.status.state,
                stored_op_id=existing.status.op_id,
                incoming_op_id=op_id,
                prev_op_id=prev_op_id,
            )
            if outcome == follower_contract.ReplayOutcome.replay:
                return existing
            # No updated_at on the wire for this op either — MLRun stamps its own
            # local time for when it applied the change.
            updated_at = datetime.datetime.now(datetime.UTC)
            # Start from the stored project to keep the MLRun-specific spec the leader
            # never sends; only the common set (labels/annotations/owner/description)
            # and the desired state are overwritten.
            stored = self.get_project(session, name)
            updated = mlrun.common.schemas.Project(**stored.dict())
            # The leader sends its full label/annotation sets, so a sent dict (even {})
            # replaces the stored one; an absent or null field leaves it as is.
            sent_fields = project.metadata.model_fields_set
            if "labels" in sent_fields and project.metadata.labels is not None:
                updated.metadata.labels = project.metadata.labels
            if (
                "annotations" in sent_fields
                and project.metadata.annotations is not None
            ):
                updated.metadata.annotations = project.metadata.annotations
            updated.spec.owner = project.spec.owner
            updated.spec.description = project.spec.description
            # spec.desired_state defaults to online, so only a value the leader actually
            # sent counts: an absent or null field must not un-archive the project.
            if (
                "desired_state" in project.spec.model_fields_set
                and project.spec.desired_state is not None
            ):
                desired_state = project.spec.desired_state
                if desired_state not in _FOLLOWER_DESIRED_STATES:
                    raise mlrun.errors.MLRunBadRequestError(
                        f"Unsupported desired_state '{desired_state.value}' for project "
                        f"{name}; a follower accepts only "
                        f"{[state.value for state in _FOLLOWER_DESIRED_STATES]}"
                    )
                # Same mapping the leader's _enrich_project applies on the native path.
                updated.spec.desired_state = desired_state
                updated.status.state = mlrun.common.schemas.ProjectState(
                    desired_state.value
                )
            updated.status.op_id = op_id
            updated.status.updated_at = updated_at
            self.store_project(session, name, updated)
            existing.status.state = updated.status.state
            existing.status.op_id = op_id
            existing.status.updated_at = updated_at
            return existing
        finally:
            framework.db.session.close_session(session)

    def store_project_mlrun_fields(
        self,
        name: str,
        project: mlrun.common.schemas.Project,
        allow_creating: bool = False,
    ) -> None:
        """
        Store the MLRun-only fields of ``project`` locally, for when Orca is the leader. The fields
        Orca owns (labels, annotations, owner, description, desired state) and the status always
        come from the stored row. The MLRun-only fields are replaced as a whole, so a key removed
        from e.g. ``params`` is removed.

        Takes the same row lock as :meth:`update_project_follower`, so a concurrent update from
        Orca can't be overwritten with stale common fields. Concurrent writes of the MLRun-only
        fields are still last-write-wins. ``status.updated_at`` isn't stamped, since it tracks
        what MLRun applied from Orca.

        :param allow_creating: Also store while the project is still creating, for the fields a
            create carried: Orca's create sends only the common fields, and nothing else can write
            to the project until it is online.

        :raises mlrun.errors.MLRunPreconditionFailedError: The project isn't online or archived
            (or creating, with ``allow_creating``).
        """
        session = framework.db.session.create_session()
        try:
            existing = self.get_follower_project_snapshot(
                session, name, for_update=True
            )
            if existing is None:
                raise mlrun.errors.MLRunNotFoundError(f"Project {name} not found")
            allowed_states = {
                mlrun.common.schemas.ProjectState.online,
                mlrun.common.schemas.ProjectState.archived,
            }
            if allow_creating:
                allowed_states.add(mlrun.common.schemas.ProjectState.creating)
            if existing.status.state not in allowed_states:
                raise mlrun.errors.MLRunPreconditionFailedError(
                    f"Project {name} is {existing.status.state}, its MLRun settings can't be "
                    "stored in this state"
                )
            stored = self.get_project(session, name)
            updated = project.model_copy(deep=True)
            updated.metadata.labels = stored.metadata.labels
            updated.metadata.annotations = stored.metadata.annotations
            updated.spec.owner = stored.spec.owner
            updated.spec.description = stored.spec.description
            updated.spec.desired_state = stored.spec.desired_state
            updated.status = stored.status
            self.store_project(session, name, updated)
        finally:
            framework.db.session.close_session(session)

    def store_new_project_mlrun_fields(
        self,
        name: str,
        project: mlrun.common.schemas.Project,
    ) -> None:
        """
        Store the MLRun-only fields of a project whose create didn't wait for Orca, as soon as
        MLRun holds the project (creating or online). Used as a background task, retrying for up
        to ``httpdb.projects.iguazio_project_states_poll_timeout`` while the project isn't there
        yet.

        :raises mlrun.errors.MLRunRetryExhaustedError: MLRun didn't hold the project in time, or
            the project is being deleted (which ends the retries at once).
        """
        try:
            retry_until_successful(
                humanfriendly.parse_timespan(
                    mlrun.mlconf.httpdb.projects.iguazio_project_states_poll_interval
                ),
                humanfriendly.parse_timespan(
                    mlrun.mlconf.httpdb.projects.iguazio_project_states_poll_timeout
                ),
                logger,
                False,
                self.store_project_mlrun_fields,
                name,
                project,
                fatal_exceptions=(mlrun.errors.MLRunPreconditionFailedError,),
                allow_creating=True,
            )
        except mlrun.errors.MLRunRetryExhaustedError as exc:
            logger.warning(
                "Failed to store the MLRun-specific fields of a created project, they were NOT "
                "saved. If the project comes online, run project.save() to save them",
                project=name,
                not_saved_fields=mlrun.utils.orca_projects.changed_mlrun_fields(
                    project.dict()["spec"], None
                ),
                exc=mlrun.errors.err_to_str(exc),
            )
            raise
        logger.info(
            "Stored the MLRun-specific fields of a created project", project=name
        )

    def get_follower_project_snapshot(
        self,
        session: sqlalchemy.orm.Session,
        name: str,
        for_update: bool = False,
    ) -> mlrun.common.schemas.Project | None:
        """
        (name, op_id, state) snapshot used by the 2PC hooks' CAS/ordering checks.

        :param for_update: locks the row (``SELECT ... FOR UPDATE``) for the
            caller's transaction, so a concurrent read-decide-write for the same
            project blocks instead of both sides racing on the same stale read.
            Pass this from a mutating hook's own pre-check; leave it off for a
            plain read that has no write of its own to protect.

        Goes straight to the DB layer rather than through ``self.list_projects``
        (the abstract-interface-facing passthrough every follower implementer
        provides) since ``for_update`` is specific to this CAS pre-check, not a
        general list_projects capability.
        """
        projects_output = framework.utils.singletons.db.get_db().list_projects(
            session,
            format_=framework.utils.project_formats.ProjectFormatCustomSelection(
                [
                    framework.utils.project_formats.ProjectFormatCustom.name,
                    framework.utils.project_formats.ProjectFormatCustom.op_id,
                    framework.utils.project_formats.ProjectFormatCustom.state,
                ]
            ),
            names=[name],
            for_update=for_update,
        )
        return projects_output.projects[0] if projects_output.projects else None

    @staticmethod
    def _project_states_sort_key(
        project: mlrun.common.schemas.Project,
    ) -> tuple[datetime.datetime, str]:
        updated_at = project.status.updated_at or _PROJECT_STATES_EPOCH
        return updated_at, project.metadata.name

    @staticmethod
    def _encode_project_states_cursor(key: tuple[datetime.datetime, str]) -> str:
        # `|` is a safe delimiter even though the name isn't constrained against it:
        # decode only splits on the *first* `|` (str.partition), so everything after
        # it — the whole name, `|` or not — comes back intact. What actually matters
        # is that datetime.isoformat() never produces a `|` itself.
        updated_at, name = key
        return f"{updated_at.isoformat()}|{name}"

    @staticmethod
    def _decode_project_states_cursor(cursor: str) -> tuple[datetime.datetime, str]:
        updated_at_str, _, name = cursor.partition("|")
        try:
            updated_at = datetime.datetime.fromisoformat(updated_at_str)
        except ValueError as exc:
            raise mlrun.errors.MLRunBadRequestError(
                f"Invalid list-states cursor: {cursor}"
            ) from exc
        return updated_at, name

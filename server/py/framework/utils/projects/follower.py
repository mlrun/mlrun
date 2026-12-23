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

import datetime
import threading
import traceback
import typing

import humanfriendly
import mergedeep
import pytz
import sqlalchemy.orm

import mlrun.common.formatters
import mlrun.common.schemas
import mlrun.config
import mlrun.errors
import mlrun.utils
import mlrun.utils.helpers
import mlrun.utils.orca_projects
import mlrun.utils.regex
import mlrun.utils.singleton
from mlrun.errors import err_to_str
from mlrun.utils import logger

import framework.db.session
import framework.utils.auth.verifier
import framework.utils.background_tasks
import framework.utils.clients.chief
import framework.utils.clients.iguazio.v3
import framework.utils.clients.orca.v1
import framework.utils.helpers
import framework.utils.periodic
import framework.utils.project_formats
import framework.utils.projects.member as project_member
import framework.utils.projects.remotes.leader
import framework.utils.projects.remotes.nop_leader
import services.api.crud


class Member(
    project_member.Member,
    metaclass=mlrun.utils.singleton.AbstractSingleton,
):
    def initialize(self):
        self._leader_name = mlrun.mlconf.httpdb.projects.leader
        logger.info("Initializing projects follower", leader=self._leader_name)
        self._should_sync = (
            mlrun.mlconf.httpdb.clusterization.role
            == mlrun.common.schemas.ClusterizationRole.chief
            and mlrun.mlconf.httpdb.clusterization.chief.feature_gates.project_sync
            == "enabled"
        )
        self._sync_session = None
        # Set immediately for every leader kind except orca, which has its own leader-driven
        # startup sweep (Follower Contract HLD checklist item 10) that this event gates on.
        self._followers_sync_ready = threading.Event()
        self._leader_client: framework.utils.projects.remotes.leader.Member
        if self._leader_name == "iguazio":
            self._leader_client = framework.utils.clients.iguazio.v3.Client()
            if not mlrun.mlconf.httpdb.projects.iguazio_access_key:
                raise mlrun.errors.MLRunInvalidArgumentError(
                    "Iguazio access key must be configured when the leader is Iguazio"
                )
            self._sync_session = mlrun.mlconf.httpdb.projects.iguazio_access_key
        elif self._leader_name == "nop":
            self._leader_client = framework.utils.projects.remotes.nop_leader.Member()
        elif self._leader_name == "orca":
            # Orca is the IG4 API service - reads orca_api_url
            if not mlrun.mlconf.orca_api_url:
                raise mlrun.errors.MLRunInvalidArgumentError(
                    "Iguazio API URL must be configured when the leader is Orca"
                )
            self._leader_client = framework.utils.clients.orca.v1.Client()
        else:
            raise NotImplementedError("Unsupported project leader")
        self._periodic_sync_interval_seconds = humanfriendly.parse_timespan(
            mlrun.mlconf.httpdb.projects.periodic_sync_interval
        )
        self._synced_until_datetime = None
        if self._leader_name != "orca":
            self._followers_sync_ready.set()
        # run one sync to start off on the right foot and fill out the cache but don't fail initialization on it
        if self._should_sync:
            try:
                # full_sync=True was a temporary measure to handle the move of mlrun from single instance to
                # chief-worker model. Now it is possible to delete projects that are not in the leader therefore
                # we don't necessarily need to archive projects that are not in the leader.
                # A full sync occurs only during initialization (and not during the periodic task) to avoid issues where
                # a bug in Iguazio might return an empty list of projects. During a full sync, if projects exist in
                # MLRun but are not found in Iguazio, they could be archived, which might result in their deletion
                # if a delete request is subsequently received.
                # TODO: Discuss maybe removing full_sync=True in 1.8.0
                self._sync_projects(full_sync=True)
            except Exception as exc:
                logger.warning(
                    "Initial projects sync failed",
                    exc=err_to_str(exc),
                    traceback=traceback.format_exc(),
                )

    def start(self):
        if self._leader_name == "orca":
            # Only the chief actually triggers Orca's sweep - one trigger per boot event, not
            # one per replica. Workers converge on the same readiness signal by asking the
            # chief (see _start_periodic_followers_sync_wait_for_chief) instead of each
            # independently triggering their own, redundant sweep against Orca.
            if (
                mlrun.mlconf.httpdb.clusterization.role
                == mlrun.common.schemas.ClusterizationRole.chief
            ):
                self._start_periodic_followers_sync_trigger()
            else:
                self._start_periodic_followers_sync_wait_for_chief()
        if self._should_sync:
            self._start_periodic_sync()

    def shutdown(self):
        logger.info("Shutting down projects leader")
        if self._should_sync:
            self._stop_periodic_sync()

    def is_followers_sync_ready(self) -> bool:
        return self._followers_sync_ready.is_set()

    def create_project(
        self,
        db_session: sqlalchemy.orm.Session,
        project: mlrun.common.schemas.Project,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        wait_for_completion: bool = True,
        commit_before_get: bool = False,
    ) -> tuple[mlrun.common.schemas.Project | None, bool]:
        self._validate_project(project)
        if framework.utils.helpers.is_request_from_leader(
            auth_info.projects_role, leader_name=self._leader_name
        ):
            services.api.crud.Projects().create_project(db_session, project)
            return project, False
        else:
            is_running_in_background = self._create_in_leader(
                project,
                wait_for_completion,
                lambda: self._leader_client.create_project(
                    auth_info.session, project, auth_info, wait_for_completion
                ),
            )
            created_project = None
            if not is_running_in_background:
                if self._leader_name == "orca":
                    self._store_created_project_mlrun_fields(project)
                # not running in background means long-project creation operation might stale
                # its db session, so we need to create a new one (ML-5764)
                created_project = framework.db.session.run_function_with_new_db_session(
                    self.get_project, project.metadata.name, auth_info
                )
            return created_project, is_running_in_background

    def store_project(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        project: mlrun.common.schemas.Project,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        wait_for_completion: bool = True,
        mlrun_fields_only: bool = False,
    ) -> tuple[mlrun.common.schemas.Project | None, bool]:
        self._validate_project(project)
        if framework.utils.helpers.is_request_from_leader(
            auth_info.projects_role, leader_name=self._leader_name
        ):
            services.api.crud.Projects().store_project(db_session, name, project)
            return project, False
        elif self._leader_name == "orca":
            if mlrun_fields_only:
                # The caller already updated the fields Orca owns in Orca
                services.api.crud.Projects().store_project_mlrun_fields(name, project)
                return framework.db.session.run_function_with_new_db_session(
                    self.get_project, name, auth_info
                ), False
            try:
                stored_project = self.get_project(db_session, name, auth_info)
            except mlrun.errors.MLRunNotFoundError:
                stored_project = None
            if (
                stored_project is not None
                and stored_project.status.state
                != mlrun.common.schemas.ProjectState.creating
            ):
                return self._store_project_with_orca_leader(
                    name=name,
                    project=project,
                    stored_project=stored_project,
                    auth_info=auth_info,
                )
            # MLRun's own prepare-create may have written the project locally while Orca still
            # holds it creating, so the local DB can't tell create from update - Orca decides.
            is_running_in_background = self._create_in_leader(
                project,
                wait_for_completion,
                lambda: self._leader_client.store_project(
                    session=auth_info.session,
                    name=name,
                    project=project,
                    auth_info=auth_info,
                    wait_for_completion=wait_for_completion,
                ),
            )
            if is_running_in_background:
                return None, True
            self._store_created_project_mlrun_fields(project)
            return framework.db.session.run_function_with_new_db_session(
                self.get_project, name, auth_info
            ), False
        else:
            try:
                self.get_project(db_session, name, auth_info)
            except mlrun.errors.MLRunNotFoundError:
                return self.create_project(
                    db_session,
                    project,
                    auth_info,
                    wait_for_completion,
                    commit_before_get=True,
                )
            else:
                return self._update_project_in_leader(
                    name=name, project=project, auth_info=auth_info
                )

    def patch_project(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        project: dict,
        patch_mode: mlrun.common.schemas.PatchMode = mlrun.common.schemas.PatchMode.replace,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        wait_for_completion: bool = True,
    ) -> tuple[mlrun.common.schemas.Project | None, bool]:
        if framework.utils.helpers.is_request_from_leader(
            auth_info.projects_role, leader_name=self._leader_name
        ):
            # No real scenario for this to be useful currently - in iguazio patch is transformed to store request
            raise NotImplementedError("Patch operation not supported from leader")
        else:
            current_project = self.get_project(db_session, name, auth_info)
            strategy = patch_mode.to_mergedeep_strategy()
            current_project_dict = current_project.dict(exclude_unset=True)
            mergedeep.merge(current_project_dict, project, strategy=strategy)
            if self._leader_name == "orca":
                _apply_cleared_orca_fields(current_project_dict, project, patch_mode)
            patched_project = mlrun.common.schemas.Project(**current_project_dict)
            if self._leader_name == "orca":
                # A patch only ever updates - it must not (re-)create a project Orca holds
                # creating. The merge above isn't under the row lock, so concurrent MLRun-only
                # writes are last-write-wins.
                self._validate_project(patched_project)
                return self._store_project_with_orca_leader(
                    name=name,
                    project=patched_project,
                    stored_project=current_project,
                    auth_info=auth_info,
                )
            return self.store_project(
                db_session,
                name,
                patched_project,
                auth_info,
                wait_for_completion,
            )

    def delete_project(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        deletion_strategy: mlrun.common.schemas.DeletionStrategy = mlrun.common.schemas.DeletionStrategy.default(),
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        wait_for_completion: bool = True,
        background_task_name: str | None = None,
        model_monitoring_access_key: str | None = None,
    ) -> bool:
        if framework.utils.helpers.is_request_from_leader(
            auth_info.projects_role, leader_name=self._leader_name
        ):
            services.api.crud.Projects().delete_project(
                session=db_session,
                name=name,
                deletion_strategy=deletion_strategy,
                auth_info=auth_info,
                background_task_name=background_task_name,
                model_monitoring_access_key=model_monitoring_access_key,
            )
        else:
            return self._leader_client.delete_project(
                session=auth_info.session,
                name=name,
                auth_info=auth_info,
                deletion_strategy=deletion_strategy,
                wait_for_completion=wait_for_completion,
            )
        return False

    def get_project(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        from_leader: bool = False,
        format_: framework.utils.project_formats.ProjectFormatType = mlrun.common.formatters.ProjectFormat.full,
    ) -> mlrun.common.schemas.ProjectOutput:
        # by default, get project will use mlrun db to get/list the project.
        # from leader is relevant for cases where we want to get the project from the leader
        if from_leader:
            return self._leader_client.get_project(auth_info.session, name, auth_info)

        # format_ is relevant for cases where we want to get the project from mlrun db
        projects = self.list_projects(
            db_session, auth_info=auth_info, format_=format_, names=[name]
        ).projects
        if not projects:
            raise mlrun.errors.MLRunNotFoundError(f"Project {name} not found")
        return projects[0]

    def ensure_project_open_for_resource_creation(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ) -> None:
        # Block new logical resource creation until this follower's own leader-driven startup
        # sweep (orca only) reaches a terminal state.
        if not self.is_followers_sync_ready():
            raise mlrun.errors.MLRunPreconditionFailedError(
                "MLRun is still syncing project state with the leader on startup; new "
                "resource creation is temporarily blocked, retry shortly"
            )
        # Block new logical resource creation while this project's own sync-status isn't
        # online. A project with no recorded state yet (pre-dates the 2PC follower interface)
        # is treated as online, not blocked.
        project = self.get_project(
            db_session,
            name,
            auth_info=auth_info,
            format_=framework.utils.project_formats.ProjectFormatCustomSelection(
                [
                    framework.utils.project_formats.ProjectFormatCustom.name,
                    framework.utils.project_formats.ProjectFormatCustom.state,
                ]
            ),
        )
        if project.status.state in (
            mlrun.common.schemas.ProjectState.creating,
            mlrun.common.schemas.ProjectState.deleting,
        ):
            raise mlrun.errors.MLRunPreconditionFailedError(
                f"Project {name} is {project.status.state.value}; new resource creation is "
                "blocked until it reaches state 'online'"
            )

    def get_project_owner(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ) -> mlrun.common.schemas.ProjectOwner:
        return self._leader_client.get_project_owner(self._sync_session, name)

    def list_projects(
        self,
        db_session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        owner: str | None = None,
        format_: framework.utils.project_formats.ProjectFormatType = mlrun.common.formatters.ProjectFormat.full,
        labels: list[str] | None = None,
        state: mlrun.common.schemas.ProjectState = None,
        names: list[str] | None = None,
        updated_after: datetime.datetime | None = None,
    ) -> mlrun.common.schemas.ProjectsOutput:
        if (
            format_ == mlrun.common.formatters.ProjectFormat.leader
            and not framework.utils.helpers.is_request_from_leader(
                auth_info.projects_role, leader_name=self._leader_name
            )
        ):
            raise mlrun.errors.MLRunAccessDeniedError(
                "Leader format is allowed only to the leader"
            )

        projects_output = services.api.crud.Projects().list_projects(
            db_session, auth_info, owner, format_, labels, state, names, updated_after
        )
        if format_ == mlrun.common.formatters.ProjectFormat.leader:
            leader_projects = [
                self._leader_client.format_as_leader_project(project)
                for project in projects_output.projects
            ]
            projects_output.projects = leader_projects
        return projects_output

    async def list_project_summaries(
        self,
        db_session: sqlalchemy.orm.Session,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
        owner: str | None = None,
        labels: list[str] | None = None,
        state: mlrun.common.schemas.ProjectState = None,
        names: list[str] | None = None,
    ) -> mlrun.common.schemas.ProjectSummariesOutput:
        return await services.api.crud.Projects().list_project_summaries(
            db_session, auth_info, owner, labels, state, names
        )

    async def get_project_summary(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        auth_info: mlrun.common.schemas.AuthInfo = mlrun.common.schemas.AuthInfo(),
    ) -> mlrun.common.schemas.ProjectSummary:
        return await services.api.crud.Projects().get_project_summary(
            db_session, name, auth_info
        )

    def _update_project_in_leader(
        self,
        name: str,
        project: mlrun.common.schemas.Project,
        auth_info: mlrun.common.schemas.AuthInfo,
    ) -> tuple[mlrun.common.schemas.Project | None, bool]:
        self._leader_client.update_project(auth_info.session, name, project, auth_info)
        return framework.db.session.run_function_with_new_db_session(
            self.get_project, name, auth_info
        ), False

    def _store_project_with_orca_leader(
        self,
        name: str,
        project: mlrun.common.schemas.Project,
        stored_project: mlrun.common.schemas.Project,
        auth_info: mlrun.common.schemas.AuthInfo,
    ) -> tuple[mlrun.common.schemas.Project | None, bool]:
        if not project.spec.owner:
            # Orca requires the owner on an update, so a project without one keeps the stored owner
            project = project.model_copy(deep=True)
            project.spec.owner = stored_project.spec.owner
        # Orca owns only the common fields, so it's updated only when they changed. The
        # MLRun-only fields are stored locally either way.
        saved_fields = mlrun.utils.orca_projects.changed_orca_fields(
            project, stored_project
        )
        if saved_fields:
            self._leader_client.update_project(
                auth_info.session,
                name,
                project,
                auth_info,
                cleared_fields=_cleared_orca_fields(project, stored_project),
            )
        try:
            services.api.crud.Projects().store_project_mlrun_fields(name, project)
        except Exception as exc:
            if not saved_fields:
                raise
            raise mlrun.errors.MLRunProjectPartialSaveError(
                project_name=name,
                saved_fields=saved_fields,
                not_saved_fields=mlrun.utils.orca_projects.changed_mlrun_fields(
                    project.dict()["spec"], stored_project.dict()["spec"]
                ),
                cause=exc,
            ) from exc
        return framework.db.session.run_function_with_new_db_session(
            self.get_project, name, auth_info
        ), False

    def _create_in_leader(
        self,
        project: mlrun.common.schemas.Project,
        wait_for_completion: bool,
        create: typing.Callable[[], bool],
    ) -> bool:
        # With Orca, a create the caller waited for but that didn't complete (timed out, or the
        # action failed and Orca keeps the project creating) raises an error rather than an empty
        # "still running" answer, saying whether the MLRun-only fields were stored anyway
        if self._leader_name != "orca":
            return create()
        try:
            is_running_in_background = create()
        except mlrun.errors.MLRunRetryExhaustedError as exc:
            raise self._incomplete_create_error(project, exc) from exc
        if is_running_in_background and wait_for_completion:
            cause = mlrun.errors.MLRunRuntimeError(
                "Orca's create action failed and the project is still creating"
            )
            raise self._incomplete_create_error(project, cause) from cause
        return is_running_in_background

    def _incomplete_create_error(
        self,
        project: mlrun.common.schemas.Project,
        cause: Exception,
    ) -> mlrun.errors.MLRunProjectPartialSaveError:
        # Orca keeps an incomplete create creating and resumes it under the same op_id, so the
        # MLRun-only fields stored on MLRun's row survive until it commits. The caller still
        # gets the error, since the project isn't online yet.
        try:
            services.api.crud.Projects().store_project_mlrun_fields(
                project.metadata.name, project, allow_creating=True
            )
        except Exception as store_exc:
            logger.warning(
                "Failed to store the MLRun-specific fields of an incomplete create",
                project=project.metadata.name,
                exc=mlrun.errors.err_to_str(store_exc),
            )
            return self._created_project_partial_save_error(project, cause)
        return self._created_project_partial_save_error(
            project, cause, mlrun_fields_saved=True
        )

    def _store_created_project_mlrun_fields(
        self,
        project: mlrun.common.schemas.Project,
    ) -> None:
        # Orca's create carries only the common fields, so the MLRun-only fields are stored
        # locally once the create settled
        try:
            services.api.crud.Projects().store_project_mlrun_fields(
                project.metadata.name, project
            )
        except Exception as exc:
            raise self._created_project_partial_save_error(project, exc) from exc

    @staticmethod
    def _created_project_partial_save_error(
        project: mlrun.common.schemas.Project,
        cause: Exception,
        mlrun_fields_saved: bool = False,
    ) -> mlrun.errors.MLRunProjectPartialSaveError:
        mlrun_fields = mlrun.utils.orca_projects.changed_mlrun_fields(
            project.dict()["spec"], None
        )
        return mlrun.errors.MLRunProjectPartialSaveError(
            project_name=project.metadata.name,
            not_saved_fields=[] if mlrun_fields_saved else mlrun_fields,
            saved_fields=mlrun_fields if mlrun_fields_saved else None,
            cause=cause,
            created=True,
        )

    @framework.utils.helpers.ensure_running_on_chief
    def _start_periodic_followers_sync_trigger(self):
        # One trigger per boot event against the leader, not one per replica. Workers
        # converge on the resulting readiness via
        # _start_periodic_followers_sync_wait_for_chief instead of triggering their own,
        # independent sweep. Reuses the same periodic-function infra as _start_periodic_sync:
        # backoff-with-logging on failure comes for free from run_function_periodically's
        # wrapper, and the function cancels its own periodic slot once it succeeds.
        # Floored so a `periodic_sync_interval` of 0 (used elsewhere to disable the unrelated
        # legacy periodic sync) can't turn this into a tight retry loop against the leader.
        framework.utils.periodic.run_function_periodically(
            max(self._periodic_sync_interval_seconds, 5),
            self._trigger_followers_sync.__name__,
            False,
            self._trigger_followers_sync,
        )

    def _trigger_followers_sync(self):
        self._leader_client.trigger_followers_sync()
        self._followers_sync_ready.set()
        framework.utils.periodic.cancel_periodic_function(
            self._trigger_followers_sync.__name__
        )

    def _start_periodic_followers_sync_wait_for_chief(self):
        # Worker-only (see the call site in start()): asks the chief whether its trigger has
        # completed instead of independently triggering Orca.
        framework.utils.periodic.run_function_periodically(
            max(self._periodic_sync_interval_seconds, 5),
            self._wait_for_chief_followers_sync.__name__,
            False,
            self._wait_for_chief_followers_sync,
        )

    async def _wait_for_chief_followers_sync(self):
        # Once the chief says ready, stop asking - readiness is monotonic, so there's nothing
        # to re-check later.
        if await framework.utils.clients.chief.Client().is_followers_sync_ready():
            self._followers_sync_ready.set()
            framework.utils.periodic.cancel_periodic_function(
                self._wait_for_chief_followers_sync.__name__
            )

    @framework.utils.helpers.ensure_running_on_chief
    def _start_periodic_sync(self):
        # the > 0 condition is to allow ourselves to disable the sync from configuration
        if self._periodic_sync_interval_seconds > 0:
            logger.info(
                "Starting periodic projects sync",
                interval=self._periodic_sync_interval_seconds,
            )
            framework.utils.periodic.run_function_periodically(
                self._periodic_sync_interval_seconds,
                self._sync_projects.__name__,
                False,
                self._sync_projects,
            )

    @framework.utils.helpers.ensure_running_on_chief
    def _stop_periodic_sync(self):
        framework.utils.periodic.cancel_periodic_function(self._sync_projects.__name__)

    @framework.utils.helpers.ensure_running_on_chief
    def _sync_projects(self, full_sync=False):
        """
        :param full_sync: when set to true, in addition to syncing project creation/updates from the leader, we will
        also sync deletions that may occur without updating us the follower
        """
        db_session = framework.db.session.create_session()

        try:
            leader_projects, latest_updated_at = self._list_projects_from_leader()
            db_projects = services.api.crud.Projects().list_projects(db_session)

            self._store_projects_from_leader(db_session, db_projects, leader_projects)

            if full_sync:
                self._archive_projects_missing_from_leader(
                    db_session, db_projects, leader_projects
                )

            self._update_latest_synced_datetime(latest_updated_at)
        finally:
            framework.db.session.close_session(db_session)

    def _list_projects_from_leader(self):
        try:
            leader_projects, latest_updated_at = self._leader_client.list_projects(
                self._sync_session, self._synced_until_datetime
            )
        except Exception:
            # if we failed to get projects from the leader, we'll try get all the
            # projects without the updated_at filter
            leader_projects, latest_updated_at = self._leader_client.list_projects(
                self._sync_session
            )
        return leader_projects, latest_updated_at

    def _store_projects_from_leader(self, db_session, db_projects, leader_projects):
        db_projects_names = [project.metadata.name for project in db_projects.projects]

        # Don't add projects in non-terminal state if they didn't exist before, or projects that are currently being
        # deleted to prevent race conditions
        filtered_projects = []
        for leader_project in leader_projects:
            if (
                leader_project.status.state
                not in mlrun.common.schemas.ProjectState.terminal_states()
                and leader_project.metadata.name not in db_projects_names
            ) or self._project_deletion_background_task_exists(
                leader_project.metadata.name
            ):
                continue
            filtered_projects.append(leader_project)

        for project in filtered_projects:
            # if a project was previously archived, it's state will be overriden by the leader
            # and returned to normal here.
            services.api.crud.Projects().store_project(
                db_session, project.metadata.name, project
            )

    @staticmethod
    def _project_deletion_background_task_exists(project_name):
        background_task_kinds = [
            task_format.format(project_name)
            for task_format in [
                framework.utils.background_tasks.BackgroundTaskKinds.project_deletion_wrapper,
                framework.utils.background_tasks.BackgroundTaskKinds.project_deletion,
            ]
        ]
        return any(
            [
                framework.utils.background_tasks.InternalBackgroundTasksHandler().get_active_background_task_by_kind(
                    background_task_kind,
                    raise_on_not_found=False,
                )
                for background_task_kind in background_task_kinds
            ]
        )

    def _archive_projects_missing_from_leader(
        self, db_session, db_projects, leader_projects
    ):
        logger.info("Performing full sync")
        leader_project_names = [project.metadata.name for project in leader_projects]
        projects_to_archive = {
            project.metadata.name: project for project in db_projects.projects
        }
        for project_name in leader_project_names:
            if project_name in projects_to_archive:
                del projects_to_archive[project_name]

        for project_to_archive in projects_to_archive:
            logger.info(
                "Found project in the DB that is not in leader. Archiving...",
                name=project_to_archive,
            )
            try:
                projects_to_archive[
                    project_to_archive
                ].status.state = mlrun.common.schemas.ProjectState.archived
                services.api.crud.Projects().patch_project(
                    db_session,
                    project_to_archive,
                    projects_to_archive[project_to_archive].dict(),
                )
            except Exception as exc:
                logger.warning(
                    "Failed to archive project from DB, continuing...",
                    name=project_to_archive,
                    exc=err_to_str(exc),
                )

    def _update_latest_synced_datetime(self, latest_updated_at):
        if latest_updated_at:
            # sanity and defensive programming - if the leader returned the latest_updated_at that is older
            # than the epoch, we'll set it to the epoch
            epoch = pytz.UTC.localize(datetime.datetime.utcfromtimestamp(0))
            if latest_updated_at < epoch:
                latest_updated_at = epoch
            self._synced_until_datetime = latest_updated_at


def _cleared_orca_fields(
    project: mlrun.common.schemas.Project, stored_project: mlrun.common.schemas.Project
) -> list[str]:
    # A field the request left out isn't cleared, even though the schema defaults it to empty
    return [
        field
        for field in mlrun.utils.orca_projects.cleared_orca_fields(
            project, stored_project
        )
        if field
        in (
            project.metadata
            if field in mlrun.utils.orca_projects.ORCA_METADATA_FIELDS
            else project.spec
        ).model_fields_set
    ]


def _apply_cleared_orca_fields(
    patched_project: dict,
    patch: dict,
    patch_mode: mlrun.common.schemas.PatchMode,
) -> None:
    # Merging an empty map changes nothing, so an explicit {} (or a None) for labels or
    # annotations that replaces clears them. A key the patch leaves out keeps its value.
    if patch_mode != mlrun.common.schemas.PatchMode.replace:
        return
    metadata = patch.get("metadata")
    if not isinstance(metadata, dict):
        return
    for field in mlrun.utils.orca_projects.ORCA_METADATA_FIELDS:
        if field in metadata and not metadata[field]:
            patched_project.setdefault("metadata", {})[field] = {}

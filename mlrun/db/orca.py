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
import types
import typing
import uuid

import humanfriendly
import requests

import mlrun.common.schemas
import mlrun.errors
import mlrun.projects
import mlrun.utils
import mlrun.utils.orca_client as orca_client
import mlrun.utils.orca_projects as orca_projects

if typing.TYPE_CHECKING:
    import mlrun.db.httpdb

# The three shapes MLRun's own project CUD API already accepts interchangeably (see
# HTTPRunDB.create_project/store_project/patch_project) - before normalization to
# orca_projects.ProjectLike via as_project_like().
ProjectInput = typing.Union[
    dict, "mlrun.projects.MlrunProject", "mlrun.common.schemas.Project"
]


class OrcaProjectsClient:
    """Talks to Orca's user-facing project endpoints directly, using the credentials of the
    :class:`~mlrun.db.httpdb.HTTPRunDB` instance it is attached to - the same credentials that
    instance uses to talk to the MLRun API, since Orca and the MLRun API trust the same IG4
    session/token.
    """

    def __init__(self, run_db: "mlrun.db.httpdb.HTTPRunDB"):
        self._run_db = run_db
        self._session = mlrun.utils.HTTPSessionWithRetry(
            retry_on_exception=(
                mlrun.mlconf.httpdb.projects.retry_leader_request_on_exception
                == mlrun.common.schemas.HTTPSessionRetryMode.enabled.value
            ),
            # POST (create) is normally unsafe to retry blindly, but Orca's project name is a
            # unique key - a retry after the original request actually succeeded hits a 409
            # instead of creating a second project, so there's no duplicate-resource risk here.
            retry_on_post=True,
            verbose=True,
        )
        self._orchestrator = orca_client.ProjectsOrchestrator(
            self._send_request,
            mlrun.utils.logger,
            poll_interval_seconds=humanfriendly.parse_timespan(
                mlrun.mlconf.httpdb.projects.orca_project_states_poll_interval
            ),
            poll_timeout_seconds=humanfriendly.parse_timespan(
                mlrun.mlconf.httpdb.projects.orca_project_states_poll_timeout
            ),
        )

    @typing.overload
    def create_project(
        self, project: ProjectInput, wait_for_completion: typing.Literal[True] = True
    ) -> "mlrun.projects.MlrunProject": ...
    @typing.overload
    def create_project(
        self, project: ProjectInput, wait_for_completion: typing.Literal[False]
    ) -> uuid.UUID: ...
    def create_project(
        self, project: ProjectInput, wait_for_completion: bool = True
    ) -> typing.Union["mlrun.projects.MlrunProject", uuid.UUID]:
        """Create a project directly in Orca.

        :param project: The project to create - a :class:`~mlrun.projects.MlrunProject`,
            :class:`mlrun.common.schemas.Project`, or an equivalent dict.
        :param wait_for_completion: Block until Orca's create operation reaches a terminal state
            and return the resulting project. If ``False``, return the operation's ``op_id``
            immediately instead.
        :return: The created project, or the operation's ``op_id`` if ``wait_for_completion`` is
            ``False``.
        """
        project_like = as_project_like(project)
        response, op_id = self._orchestrator.create(project_like)
        if not wait_for_completion:
            return op_id
        return self._to_mlrun_project(
            self._orchestrator.settle(
                project_like.metadata.name,
                response,
                op_id,
                wait_for_completion=True,
                tolerate_failed_fan_out=False,
            )
        )

    @typing.overload
    def update_project(
        self,
        name: str,
        project: ProjectInput,
        wait_for_completion: typing.Literal[True] = True,
        cleared_fields: typing.Collection[str] = (),
    ) -> "mlrun.projects.MlrunProject": ...
    @typing.overload
    def update_project(
        self,
        name: str,
        project: ProjectInput,
        wait_for_completion: typing.Literal[False],
        cleared_fields: typing.Collection[str] = (),
    ) -> uuid.UUID: ...
    def update_project(
        self,
        name: str,
        project: ProjectInput,
        wait_for_completion: bool = True,
        cleared_fields: typing.Collection[str] = (),
    ) -> typing.Union["mlrun.projects.MlrunProject", uuid.UUID]:
        """Update (``PUT``) a project directly in Orca.

        :param name: Name of the project to update.
        :param project: The project's desired state - a :class:`~mlrun.projects.MlrunProject`,
            :class:`mlrun.common.schemas.Project`, or an equivalent dict.
        :param wait_for_completion: Block until Orca's update operation reaches a terminal state
            and return the resulting project. If ``False``, return the operation's ``op_id``
            immediately instead.
        :param cleared_fields: Fields to send as explicitly empty, so Orca clears them, see
            :func:`mlrun.utils.orca_projects.cleared_orca_fields`.
        :return: The updated project, or the operation's ``op_id`` if ``wait_for_completion`` is
            ``False``.
        """
        project_like = as_project_like(project)
        response, op_id = self._orchestrator.update(
            name, project_like, cleared_fields=cleared_fields
        )
        if not wait_for_completion:
            return op_id
        # Orca may turn a PUT into a create, which must stay strict
        return self._to_mlrun_project(
            self._orchestrator.settle(
                name,
                response,
                op_id,
                wait_for_completion=True,
                tolerate_failed_fan_out=orca_projects.is_update_of_existing_project(
                    response.json()
                ),
            )
        )

    @typing.overload
    def patch_project(
        self,
        name: str,
        project: ProjectInput,
        patch_mode: mlrun.common.schemas.PatchMode = mlrun.common.schemas.PatchMode.replace,
        wait_for_completion: typing.Literal[True] = True,
    ) -> "mlrun.projects.MlrunProject": ...
    @typing.overload
    def patch_project(
        self,
        name: str,
        project: ProjectInput,
        patch_mode: mlrun.common.schemas.PatchMode = mlrun.common.schemas.PatchMode.replace,
        *,
        wait_for_completion: typing.Literal[False],
    ) -> uuid.UUID: ...
    def patch_project(
        self,
        name: str,
        project: ProjectInput,
        patch_mode: mlrun.common.schemas.PatchMode = mlrun.common.schemas.PatchMode.replace,
        wait_for_completion: bool = True,
    ) -> typing.Union["mlrun.projects.MlrunProject", uuid.UUID]:
        """Patch (partial update) a project directly in Orca.

        Orca's ``PATCH`` is full-replace, not merge (same required fields, same semantics as its
        ``PUT``), unlike MLRun's own ``patch_project``, which merges only
        the given fields into the existing stored project. To preserve that partial-patch
        contract, this reads the project's current common-set fields from Orca first, merges
        ``project``'s changes into them the same way MLRun's own server does
        (:mod:`mergedeep`, keyed by ``patch_mode``), and sends the merged result to Orca's
        ``PATCH`` as a full object.

        :param name: Name of the project to patch.
        :param project: The changes to apply - only the fields present are merged in.
        :param patch_mode: The strategy :mod:`mergedeep` uses where a field exists in both the
            current and the incoming state: ``replace`` overwrites it outright; ``additive``
            extends it instead, for collection-typed values (``list``/``set``/``tuple``). Orca's
            own common-set fields merged here (``labels``/``annotations``/``owner``/
            ``description``/``desired_state``) are all plain strings or string-keyed dicts, not
            collections, so in practice the two modes currently behave the same for this call -
            the same parameter as MLRun's own ``patch_project``, which does merge
            collection-typed fields, is kept here for a consistent API surface.
        :param wait_for_completion: Block until Orca's patch operation reaches a terminal state
            and return the resulting project. If ``False``, return the operation's ``op_id``
            immediately instead.
        :return: The patched project, or the operation's ``op_id`` if ``wait_for_completion`` is
            ``False``.
        """
        project_like = as_project_like(project)
        response, op_id = self._orchestrator.patch(name, project_like, patch_mode)
        if not wait_for_completion:
            return op_id
        # Orca's PATCH 404s on a missing project, so this is always an update
        return self._to_mlrun_project(
            self._orchestrator.settle(
                name,
                response,
                op_id,
                wait_for_completion=True,
                tolerate_failed_fan_out=True,
            )
        )

    @typing.overload
    def delete_project(
        self, name: str, wait_for_completion: typing.Literal[True] = True
    ) -> None: ...
    @typing.overload
    def delete_project(
        self, name: str, wait_for_completion: typing.Literal[False]
    ) -> uuid.UUID | None: ...
    def delete_project(
        self, name: str, wait_for_completion: bool = True
    ) -> uuid.UUID | None:
        """Delete a project directly in Orca.

        :param name: Name of the project to delete.
        :param wait_for_completion: Block until Orca's delete operation reaches a terminal state.
        :return: The operation's ``op_id`` if the delete is still converging and
            ``wait_for_completion`` is ``False``, otherwise ``None``.
        """
        response = self._orchestrator.delete(name)
        if response.status_code != requests.codes.accepted:
            return None
        # Orca's delete is idempotent: a project that's already gone still gets a 202, just with
        # no opId (nothing minted, nothing to converge on) rather than an error - extract_op_id
        # would KeyError on that shape, so this checks for it explicitly rather than assuming
        # every 202 carries one.
        op_id = response.json().get("status", {}).get("opId")
        if not op_id:
            return None
        if not wait_for_completion:
            return op_id
        self._orchestrator.wait_for_op(name, op_id)
        return None

    def get_project(self, name: str) -> "mlrun.projects.MlrunProject":
        """Get a project directly from Orca.

        :param name: Name of the project to get.
        :return: The project.
        """
        return self._to_mlrun_project(self._orchestrator.get(name))

    @staticmethod
    def _to_mlrun_project(
        project: "mlrun.common.schemas.Project",
    ) -> "mlrun.projects.MlrunProject":
        return mlrun.projects.MlrunProject.from_dict(project.dict())

    def _send_request(
        self, method: str, path: str, error_message: str, **kwargs
    ) -> requests.Response:
        url = f"{mlrun.mlconf.orca_api_url}/api/{path}"
        kwargs.update(self._run_db._auth_request_kwargs(kwargs.pop("headers", None)))
        try:
            response = self._session.request(
                method,
                url,
                timeout=humanfriendly.parse_timespan(
                    mlrun.mlconf.httpdb.projects.orca_request_timeout
                ),
                verify=mlrun.mlconf.orca_api_ssl_verify,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise mlrun.errors.MLRunRuntimeError(
                f"{mlrun.errors.err_to_str(exc)}: {error_message}"
            ) from exc
        if not response.ok:
            try:
                orca_error_message, ctx = orca_projects.extract_error_details(
                    response.json()
                )
            except Exception:
                orca_error_message, ctx = None, None
            mlrun.utils.logger.warning(
                error_message,
                status_code=response.status_code,
                orca_error_message=orca_error_message,
                ctx=ctx,
            )
            error_message = f"{error_message}: {orca_error_message}, ctx={ctx}"
        mlrun.errors.raise_for_status(response, error_message)
        return response


def as_project_like(project: ProjectInput) -> orca_projects.ProjectLike:
    """Normalize ``project`` into something with ``.metadata``/``.spec`` attribute access - the
    shape :func:`mlrun.utils.orca_projects.resolve_project_body` expects.

    A dict input may be partial (``patch_project``'s body only carries the changed fields, and
    never ``metadata.name`` - that comes from the separate ``name`` argument), so missing fields
    become ``None`` rather than raising - matching that function's own
    ``if project.spec.owner:``-style optional-field handling.
    """
    if not isinstance(project, dict):
        return project
    metadata = project.get("metadata") or {}
    spec = project.get("spec") or {}
    status = project.get("status") or {}
    return types.SimpleNamespace(
        metadata=types.SimpleNamespace(
            name=metadata.get("name"),
            labels=metadata.get("labels"),
            annotations=metadata.get("annotations"),
        ),
        spec=types.SimpleNamespace(
            owner=spec.get("owner"),
            description=spec.get("description"),
            desired_state=spec.get("desired_state"),
        ),
        status=types.SimpleNamespace(op_id=status.get("op_id") or status.get("opId")),
    )

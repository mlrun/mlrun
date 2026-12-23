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
"""Orca projects wire protocol, shared between MLRun's server-side Orca leader-proxy
(server/py/framework/utils/clients/orca/v1.py) and MLRun's SDK-direct-to-Orca project client
(mlrun/db/orca.py). Kept here rather than in either caller so neither implementation can drift
from Orca's actual contract.
"""

import types
import typing
import uuid

import mlrun.common.schemas
import mlrun.common.types
import mlrun.errors

# Orca's project endpoints - reached via the same orca_api_url used for auth/token operations. The
# path is doubled ("projects/projects") because Orca's route registry combines the "projects"
# subdomain with that subdomain's own "/projects" resource path.
PROJECTS_ENDPOINT = "v1/projects/projects"
PROJECT_ENDPOINT_TEMPLATE = "v1/projects/projects/{name}"
ACTION_EXECUTIONS_ENDPOINT = "v1/trackable-actions/executions"

# The project-sync driver publishes a "sync-project" trackable action, keyed by op_id as its
# correlation_id, on the "projects" subdomain's ActionRunner.
PROJECT_SYNC_ACTION_TYPE = "sync-project"
PROJECT_SYNC_SUBDOMAIN = "projects"

# The observed Orca states that are also valid desired states - creating/deleting are transient
# and system-managed.
_SETTLED_ORCA_STATES = (
    mlrun.common.schemas.ProjectState.online,
    mlrun.common.schemas.ProjectState.archived,
)

# The fields Orca owns (its "common set"). Every other project field is MLRun's own.
ORCA_METADATA_FIELDS = ("labels", "annotations")
ORCA_SPEC_FIELDS = ("owner", "description", "desired_state")
_ORCA_FIELDS_BY_SECTION = {
    "metadata": ORCA_METADATA_FIELDS,
    "spec": ORCA_SPEC_FIELDS,
}
# The type of the explicit empty value that clears each field in an Orca update. Orca keeps the stored value
# of a field the request leaves out.
_CLEARED_VALUES = {"description": str, "labels": dict, "annotations": dict}
_BODY_KEY_TO_FIELD = {
    "owner": "owner",
    "description": "description",
    "desiredState": "desired_state",
    "labels": "labels",
    "annotations": "annotations",
}


class ActionExecutionState(mlrun.common.types.StrEnum):
    """Lifecycle state of one Orca Trackable Action execution - mirrors Orca's own
    ``ActionExecutionState`` (``backend/subdomains/trackableactions/types/actionexecution.go``).
    """

    created = "created"
    dispatched = "dispatched"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class OrcaActionFailedError(Exception):
    """Raised when the sync-project trackable action for an op_id reaches a terminal 'failed' state."""


class ProjectMetadataLike(typing.Protocol):
    """Structural shape of a project's ``metadata`` :func:`resolve_project_body` needs."""

    name: str | None
    labels: dict | None
    annotations: dict | None


class ProjectSpecLike(typing.Protocol):
    """Structural shape of a project's ``spec`` :func:`resolve_project_body` needs."""

    owner: str | None
    description: str | None
    desired_state: str | None


class ProjectStatusLike(typing.Protocol):
    """Structural shape of a project's ``status`` that
    :meth:`~mlrun.utils.orca_client.ProjectsOrchestrator.resolve_prev_op_id` needs.
    """

    op_id: uuid.UUID | str | None


class ProjectLike(typing.Protocol):
    """Structural shape this package's Orca project-sync code needs. Satisfied by
    :class:`~mlrun.projects.MlrunProject`, :class:`mlrun.common.schemas.Project`, and the
    ``types.SimpleNamespace`` :func:`mlrun.db.orca.as_project_like` builds from a dict - the
    three shapes MLRun's own project CUD API already accepts interchangeably.

    Deliberately duck-typed rather than always coercing to a real
    :class:`mlrun.common.schemas.Project` (e.g. via pydantic's validation-skipping
    ``Model.construct()``): this package binds the pydantic-v1 face of that schema in the SDK
    but the API server binds native pydantic-v2 (see ``mlrun.common.schemas._dispatch``) - CI
    guarantees the two faces have the same fields, but not that every pydantic-version-specific
    API behaves identically across them, so this avoids leaning on one at all.

    ``status`` is optional - :func:`resolve_project_body` never reads it (a create has no CAS
    witness yet); only :meth:`~mlrun.utils.orca_client.ProjectsOrchestrator.resolve_prev_op_id`
    does, for a caller that already observed one.
    """

    metadata: ProjectMetadataLike
    spec: ProjectSpecLike
    status: ProjectStatusLike | None


# Sentinel distinguishing "no prev_op_id argument given" (the create shape) from an explicit
# prev_op_id=None (the update/patch shape's valid CAS witness for a project that doesn't exist
# yet) - resolve_project_body() can't use None for both without losing that distinction.
_NO_PREV_OP_ID = object()


def resolve_project_body(
    project: ProjectLike,
    prev_op_id: uuid.UUID | str | None = _NO_PREV_OP_ID,
    cleared_fields: typing.Collection[str] = (),
) -> dict:
    """Build the flat request body Orca's create/update/patch endpoints expect.

    Create (``POST``) has no CAS concept: only ``name`` is required, everything else - owner
    included, Orca derives it from the authenticated caller when omitted - is optional. Update/
    patch (``PUT``/``PATCH``) drop ``name`` (it's in the URL) but require ``prevOpId``/``owner``,
    so a missing value is sent through as-is and surfaces as a real validation error from Orca -
    ``None`` is still a valid witness there, for a PUT that upserts a project that doesn't exist
    yet.

    Only the update/patch shape carries ``desiredState`` - Orca's create has none, since a project
    always starts out online. Orca reads an omitted ``desiredState`` as ``online``, so ``None`` and
    MLRun's ``offline`` (no Orca equivalent) are left out; any other value goes through as-is, so
    Orca rejects an invalid one instead of the SDK silently dropping it.

    Pass ``prev_op_id`` (even ``None``) to get the update/patch shape; omit it entirely to get the
    create shape. For example, for an archived project ``resolve_project_body(project)`` returns
    ``{"name": "p1", "owner": "u1"}``, while ``resolve_project_body(project, op_id)`` returns
    ``{"prevOpId": "...", "owner": "u1", "desiredState": "archived"}``.

    :param project: The project's desired state.
    :param prev_op_id: The CAS witness for an update/patch - the ``op_id`` last observed by the
        caller. Omit for a create.
    :param cleared_fields: Fields the caller cleared (see :func:`cleared_orca_fields`). Empty
        values are left out of the body, which makes Orca keep the stored value, so these are
        sent as an explicit ``""`` or ``{}`` instead. Only for an update/patch.
    :return: The JSON-serializable request body.
    """
    if prev_op_id is _NO_PREV_OP_ID:
        body = {"name": project.metadata.name}
        if project.spec.owner:
            body["owner"] = project.spec.owner
    else:
        body = {
            "prevOpId": str(prev_op_id) if prev_op_id else None,
            "owner": project.spec.owner,
        }
        if project.spec.desired_state not in (
            None,
            mlrun.common.schemas.ProjectDesiredState.offline,
        ):
            body["desiredState"] = str(project.spec.desired_state)
    if project.spec.description:
        body["description"] = project.spec.description
    if project.metadata.labels:
        body["labels"] = project.metadata.labels
    if project.metadata.annotations:
        body["annotations"] = project.metadata.annotations
    for field in cleared_fields:
        body.setdefault(field, _CLEARED_VALUES[field]())
    return body


def changed_orca_fields(
    project: ProjectLike, baseline: ProjectLike | None
) -> list[str]:
    """List the fields Orca owns (owner, description, labels, annotations, desired state) that
    saving ``project`` changes, compared with ``baseline``.

    Both sides are normalised with :func:`resolve_project_body`, so empty and missing values are
    equal. ``prevOpId`` is ignored. An owner of ``None`` means "keep the stored owner", so it
    counts as unchanged. ``desired_state`` is compared with the baseline's ``status.state``, since
    that is what Orca applied; a missing one means ``online``. Without a baseline every field
    counts as changed.

    :param project: The project being saved.
    :param baseline: MLRun's stored project, or ``None`` if there is none.
    :return: The names of the changed fields, sorted.
    """
    desired = _comparable_orca_fields(project)
    if baseline is None:
        return sorted(desired)
    baseline_status = getattr(baseline, "status", None)
    current = _comparable_orca_fields(
        types.SimpleNamespace(
            metadata=baseline.metadata,
            spec=types.SimpleNamespace(
                owner=baseline.spec.owner,
                description=baseline.spec.description,
                desired_state=baseline_status.state if baseline_status else None,
            ),
        )
    )
    if project.spec.owner is None:
        desired.pop("owner")
        current.pop("owner")
    return sorted(
        field
        for field in desired.keys() | current.keys()
        if desired.get(field) != current.get(field)
    )


def cleared_orca_fields(
    project: ProjectLike, baseline: ProjectLike | None
) -> list[str]:
    """List the fields Orca owns that saving ``project`` clears: description, labels or
    annotations that are empty (or ``None``) in ``project`` but not in ``baseline``. A field that
    is empty on both sides isn't cleared, so it is still left out of Orca's request.

    :param project: The project being saved.
    :param baseline: MLRun's stored project, or ``None`` if there is none.
    :return: The names of the cleared fields, sorted.
    """
    desired = _comparable_orca_fields(project)
    return [
        field
        for field in changed_orca_fields(project, baseline)
        if field in _CLEARED_VALUES and field not in desired
    ]


def changed_mlrun_fields(project_spec: dict, baseline_spec: dict | None) -> list[str]:
    """List the MLRun-only spec fields (everything but the ones Orca owns) that differ between
    two project spec dicts. Empty and missing values are equal, and so are dicts that differ only
    in ``None`` entries.

    :param project_spec: The spec being saved.
    :param baseline_spec: The stored spec, or ``None`` if there is none. Without one, the
        defaults of a new project (e.g. ``model_monitoring``) count as unchanged.
    :return: The names of the changed fields, sorted.
    """
    fields = project_spec.keys()
    if baseline_spec is None:
        # A field the spec leaves out gets its default
        baseline_spec = mlrun.common.schemas.ProjectSpec().dict()
    else:
        fields |= baseline_spec.keys()
    return sorted(
        field
        for field in fields
        if field not in ORCA_SPEC_FIELDS
        and _comparable_mlrun_value(project_spec.get(field))
        != _comparable_mlrun_value(baseline_spec.get(field))
    )


def split_patch(patch: dict) -> tuple[dict, dict]:
    """Split a ``patch_project`` body into the part Orca owns and the part MLRun owns.

    For example, ``{"metadata": {"labels": {"a": "b"}}, "spec": {"params": {"x": 1}}}`` splits
    into ``{"metadata": {"labels": {"a": "b"}}}`` and ``{"spec": {"params": {"x": 1}}}``.

    :param patch: The patch body.
    :return: ``(orca_patch, mlrun_patch)``, either empty if the patch has no such fields.
    """
    orca_patch, mlrun_patch = {}, {}
    for section, value in patch.items():
        orca_fields = _ORCA_FIELDS_BY_SECTION.get(section)
        if not orca_fields or not isinstance(value, dict):
            mlrun_patch[section] = value
            continue
        orca_part = {k: v for k, v in value.items() if k in orca_fields}
        # the name is already in the request path
        mlrun_part = {
            k: v
            for k, v in value.items()
            if k not in orca_fields and (section, k) != ("metadata", "name")
        }
        if orca_part:
            orca_patch[section] = orca_part
        if mlrun_part:
            mlrun_patch[section] = mlrun_part
    return orca_patch, mlrun_patch


def _comparable_mlrun_value(value):
    if isinstance(value, dict):
        value = {key: item for key, item in value.items() if item is not None}
    return value or None


def _comparable_orca_fields(project: ProjectLike) -> dict:
    body = resolve_project_body(project, prev_op_id=None)
    body.pop("prevOpId")
    body.setdefault("desiredState", str(mlrun.common.schemas.ProjectState.online))
    return {_BODY_KEY_TO_FIELD[key]: value for key, value in body.items()}


def extract_op_id(body: dict) -> uuid.UUID | str:
    """Pull the ``op_id`` a create/update/patch/delete response minted, from its parsed body.

    :param body: The parsed JSON body of an Orca create/update/patch/delete response.
    :return: The op_id.
    """
    return body["status"]["opId"]


def is_update_of_existing_project(body: dict) -> bool:
    """Whether a ``PUT`` response describes a CAS update of an existing project, rather than an
    upsert Orca turned into a create. Orca decides that from its own read, ignoring the
    ``prevOpId`` sent, so the caller can't know it up front. A create has no stored state yet
    (``creating`` is the proto default, so it's omitted from the JSON).

    :param body: The parsed JSON body of an Orca ``PUT`` response.
    :return: Whether the response is for an update of an existing project.
    """
    return body["status"].get("state") in (
        mlrun.common.schemas.ProjectState.online,
        mlrun.common.schemas.ProjectState.archived,
    )


def extract_error_details(body: dict) -> tuple[str | None, str | None]:
    """Pull ``errorMessage``/``ctx`` out of an Orca error response body's ``status`` envelope -
    shared by every caller that talks to Orca (not just the projects ones), since it's Orca's
    own generic error envelope (``BaseStatus`` in ``v1/common/message.proto``), not something
    specific to the projects wire protocol.

    :param body: The parsed JSON body of an error response.
    :return: ``(error_message, ctx)``, either ``None`` if not present.
    """
    status = body.get("status", {})
    return status.get("errorMessage"), status.get("ctx")


def to_mlproject(body: dict) -> mlrun.common.schemas.Project:
    """Parse an Orca project response body. Orca's wire format is camelCase (the SDK schemas
    camelize every field), so this can't just pydantic-validate the body directly - op_id/updated_at
    need explicit remapping.

    Orca's responses have no ``spec.desiredState``, so this takes ``spec.desired_state`` from
    ``status.state`` when it's ``online``/``archived``, and leaves the ``online`` default while the
    project is still ``creating``/``deleting``.

    :param body: The parsed JSON body of an Orca project response.
    :return: The equivalent :class:`mlrun.common.schemas.Project`.
    """
    metadata = body.get("metadata", {})
    spec = body.get("spec", {})
    status = body.get("status", {})
    # creating is the proto default, so Orca omits it from the JSON
    state = status.get("state", mlrun.common.schemas.ProjectState.creating)
    desired_state = (
        state
        if state in _SETTLED_ORCA_STATES
        else mlrun.common.schemas.ProjectDesiredState.online
    )
    return mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(
            name=metadata["name"],
            labels=metadata.get("labels") or {},
            annotations=metadata.get("annotations") or {},
        ),
        spec=mlrun.common.schemas.ProjectSpec(
            owner=spec.get("owner"),
            description=spec.get("description"),
            desired_state=desired_state,
        ),
        status=mlrun.common.schemas.ProjectStatus(
            state=state,
            op_id=status.get("opId"),
            updated_at=status.get("updatedAt"),
        ),
    )


def action_execution_query_params(op_id: uuid.UUID | str) -> dict:
    """Query params for ``GET .../trackable-actions/executions`` to find the sync-project action for
    ``op_id``.

    :param op_id: The operation id to filter the trackable-action execution by.
    :return: The query params for the request.
    """
    return {
        "correlationId": str(op_id),
        "actionType": PROJECT_SYNC_ACTION_TYPE,
        "subdomain": PROJECT_SYNC_SUBDOMAIN,
        "limit": 1,
    }


def verify_action_execution_terminal(
    body: dict, name: str, op_id: uuid.UUID | str
) -> None:
    """Interpret a trackable-action executions response body for one sync-project op_id.

    Raises :class:`OrcaActionFailedError` if the action failed. Raises
    :class:`mlrun.errors.MLRunRuntimeError` if it hasn't reached a terminal state yet (including "not
    observed yet") - callers drive the retry/poll loop and treat that as still-in-progress, not
    failure.

    :param body: The parsed JSON body of a ``GET .../trackable-actions/executions`` response.
    :param name: The project name, for error messages only.
    :param op_id: The operation id being awaited, for error messages only.
    """
    items = body.get("items", [])
    if not items:
        raise mlrun.errors.MLRunRuntimeError(
            f"No Orca sync-project action observed yet for project {name} (op_id={op_id})"
        )
    status = items[0].get("status", {})
    state = status.get("state")
    if state == ActionExecutionState.failed:
        message = f"Orca sync-project action for project {name} (op_id={op_id}) failed"
        if last_error := status.get("lastError"):
            message = f"{message}: {last_error}"
        raise OrcaActionFailedError(message)
    if state != ActionExecutionState.succeeded:
        raise mlrun.errors.MLRunRuntimeError(
            f"Orca sync-project action for project {name} (op_id={op_id}) is still in "
            f"progress (state={state})"
        )

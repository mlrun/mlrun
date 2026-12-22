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
import uuid

import pytest

import mlrun.common.schemas
import mlrun.errors
import mlrun.projects.project
import mlrun.utils.orca_projects as orca_projects


def _project(
    owner=None,
    description=None,
    labels=None,
    annotations=None,
    desired_state=mlrun.common.schemas.ProjectDesiredState.online,
):
    return mlrun.common.schemas.Project(
        metadata=mlrun.common.schemas.ProjectMetadata(
            name="p1", labels=labels, annotations=annotations
        ),
        spec=mlrun.common.schemas.ProjectSpec(
            owner=owner, description=description, desired_state=desired_state
        ),
    )


def test_resolve_project_body_create_minimal():
    assert orca_projects.resolve_project_body(_project()) == {"name": "p1"}


def test_resolve_project_body_create_does_not_leak_mlrun_only_spec_fields():
    # a real MlrunProject carries ~20 MLRun-specific spec fields (functions, artifacts,
    # workflows, build, ...) that aren't part of Orca's contract (the common set only:
    # name/labels/annotations/owner/description/desired_state). resolve_project_body only ever
    # reads the common-set attributes by name, so passing the richer MlrunProject object directly
    # (as mlrun/db/orca.py does) must never leak those extra fields onto the wire.
    project = mlrun.projects.project.MlrunProject(
        metadata=mlrun.projects.project.ProjectMetadata(name="p1"),
        spec=mlrun.projects.project.ProjectSpec(
            owner="jsmith",
            goals="win",
            params={"a": "b"},
            source="git://example.com/repo.git",
        ),
    )
    wire = orca_projects.resolve_project_body(project)
    assert wire == {"name": "p1", "owner": "jsmith"}


def test_resolve_project_body_create_full():
    project = _project(
        owner="jsmith",
        description="desc",
        labels={"a": "b"},
        annotations={"c": "d"},
    )
    assert orca_projects.resolve_project_body(project) == {
        "name": "p1",
        "owner": "jsmith",
        "description": "desc",
        "labels": {"a": "b"},
        "annotations": {"c": "d"},
    }


@pytest.mark.parametrize("prev_op_id", [uuid.uuid4(), None])
def test_resolve_project_body_update_prev_op_id(prev_op_id):
    project = _project(owner="jsmith")
    wire = orca_projects.resolve_project_body(project, prev_op_id)
    assert wire["prevOpId"] == (str(prev_op_id) if prev_op_id else None)
    assert wire["owner"] == "jsmith"


@pytest.mark.parametrize(
    "desired_state",
    [
        mlrun.common.schemas.ProjectDesiredState.archived,
        mlrun.common.schemas.ProjectDesiredState.online,
        "archived",
    ],
)
def test_resolve_project_body_update_sends_desired_state(desired_state):
    wire = orca_projects.resolve_project_body(
        _project(desired_state=desired_state), uuid.uuid4()
    )
    assert wire["desiredState"] == str(desired_state)


@pytest.mark.parametrize(
    "desired_state", [mlrun.common.schemas.ProjectDesiredState.offline, None]
)
def test_resolve_project_body_update_omits_desired_state_orca_lacks(desired_state):
    # Orca has no offline, and an omitted desiredState means online to it
    wire = orca_projects.resolve_project_body(
        _project(desired_state=desired_state), uuid.uuid4()
    )
    assert "desiredState" not in wire


def test_resolve_project_body_update_passes_invalid_desired_state_through():
    # an invalid value must reach Orca and fail its validation, not be dropped - dropping it
    # would silently leave the project online, which is exactly the ORIS-4813 failure mode
    project = types.SimpleNamespace(
        metadata=types.SimpleNamespace(name="p1", labels=None, annotations=None),
        spec=types.SimpleNamespace(
            owner="jsmith", description=None, desired_state="archive"
        ),
    )
    wire = orca_projects.resolve_project_body(project, uuid.uuid4())
    assert wire["desiredState"] == "archive"


def test_resolve_project_body_create_never_sends_desired_state():
    project = _project(desired_state=mlrun.common.schemas.ProjectDesiredState.archived)
    assert orca_projects.resolve_project_body(project) == {"name": "p1"}


def test_extract_op_id():
    op_id = str(uuid.uuid4())
    assert orca_projects.extract_op_id({"status": {"opId": op_id}}) == op_id


def test_extract_error_details():
    assert orca_projects.extract_error_details(
        {"status": {"errorMessage": "boom", "ctx": "abc123"}}
    ) == ("boom", "abc123")


def test_extract_error_details_missing_fields():
    assert orca_projects.extract_error_details({"status": {}}) == (None, None)


def test_to_mlproject_round_trip():
    op_id = uuid.uuid4()
    body = {
        "metadata": {"name": "p1", "labels": {"a": "b"}, "annotations": {"c": "d"}},
        "spec": {"owner": "jsmith", "description": "desc"},
        "status": {"state": "online", "opId": str(op_id), "updatedAt": None},
    }
    project = orca_projects.to_mlproject(body)
    assert project.metadata.name == "p1"
    assert project.metadata.labels == {"a": "b"}
    assert project.metadata.annotations == {"c": "d"}
    assert project.spec.owner == "jsmith"
    assert project.spec.description == "desc"
    assert project.status.state == "online"
    assert project.status.op_id == op_id


def test_to_mlproject_missing_state_is_creating():
    # creating is the proto default, so Orca omits it from the JSON
    body = {"metadata": {"name": "p1"}, "status": {"opId": str(uuid.uuid4())}}
    project = orca_projects.to_mlproject(body)
    assert project.status.state == mlrun.common.schemas.ProjectState.creating
    assert project.spec.desired_state == mlrun.common.schemas.ProjectDesiredState.online


@pytest.mark.parametrize(
    "state, expected_desired_state",
    [
        ("archived", "archived"),
        ("online", "online"),
        # transient, system-managed states aren't valid desired states - keep the default
        ("creating", "online"),
        ("deleting", "online"),
        (None, "online"),
    ],
)
def test_to_mlproject_desired_state_from_status(state, expected_desired_state):
    body = {
        "metadata": {"name": "p1"},
        "spec": {"owner": "jsmith"},
        "status": {"state": state, "opId": str(uuid.uuid4())},
    }
    project = orca_projects.to_mlproject(body)
    assert project.spec.desired_state == expected_desired_state
    assert project.status.state == state


def test_action_execution_query_params():
    op_id = uuid.uuid4()
    assert orca_projects.action_execution_query_params(op_id) == {
        "correlationId": str(op_id),
        "actionType": "sync-project",
        "subdomain": "projects",
        "limit": 1,
    }


def test_verify_action_execution_terminal_succeeded():
    # no exception raised
    orca_projects.verify_action_execution_terminal(
        {"items": [{"status": {"state": "succeeded"}}]}, "p1", "op-id"
    )


def test_verify_action_execution_terminal_failed_raises_fatal():
    with pytest.raises(orca_projects.OrcaActionFailedError):
        orca_projects.verify_action_execution_terminal(
            {"items": [{"status": {"state": "failed"}}]}, "p1", "op-id"
        )


def test_verify_action_execution_terminal_failed_includes_last_error():
    body = {
        "items": [
            {
                "status": {
                    "state": "failed",
                    "lastError": "dial tcp nuclio-dashboard: connection refused",
                }
            }
        ]
    }
    with pytest.raises(
        orca_projects.OrcaActionFailedError,
        match="failed: dial tcp.*connection refused",
    ):
        orca_projects.verify_action_execution_terminal(body, "p1", "op-id")


@pytest.mark.parametrize(
    "status, expected",
    [
        ({"opId": "op-id", "state": "online"}, True),
        ({"opId": "op-id", "state": "archived"}, True),
        # a create (or an upsert Orca turned into one) omits the proto-default "creating" state
        ({"opId": "op-id"}, False),
        ({"opId": "op-id", "state": "creating"}, False),
        ({"opId": "op-id", "state": "deleting"}, False),
    ],
)
def test_is_update_of_existing_project(status, expected):
    assert orca_projects.is_update_of_existing_project({"status": status}) is expected


@pytest.mark.parametrize(
    "body",
    [
        {"items": [{"status": {"state": "running"}}]},
        {"items": []},
    ],
)
def test_verify_action_execution_terminal_not_yet_terminal_raises_retryable(body):
    # not-observed-yet and still-in-progress are both retryable (not fatal like "failed"),
    # so callers driving a poll loop must be able to distinguish them from OrcaActionFailedError.
    with pytest.raises(mlrun.errors.MLRunRuntimeError):
        orca_projects.verify_action_execution_terminal(body, "p1", "op-id")


def _stored(
    owner="jsmith",
    description="desc",
    labels=None,
    annotations=None,
    state=mlrun.common.schemas.ProjectState.online,
):
    project = _project(
        owner=owner, description=description, labels=labels, annotations=annotations
    )
    project.status = mlrun.common.schemas.ProjectStatus(
        state=state, op_id=uuid.UUID(int=1)
    )
    return project


@pytest.mark.parametrize(
    "project, expected",
    [
        (_project(owner="jsmith", description="desc"), []),
        # empty and missing values normalise the same way
        (_project(owner="jsmith", description="desc", labels={}, annotations={}), []),
        # owner=None keeps the stored owner
        (_project(description="desc"), []),
        (_project(owner="other", description="desc"), ["owner"]),
        (_project(owner="jsmith", description="new"), ["description"]),
        (_project(owner="jsmith", description="desc", labels={"a": "b"}), ["labels"]),
        (
            _project(owner="jsmith", description="desc", annotations={"a": "b"}),
            ["annotations"],
        ),
        (
            _project(
                owner="jsmith",
                description="desc",
                desired_state=mlrun.common.schemas.ProjectDesiredState.archived,
            ),
            ["desired_state"],
        ),
        (
            _project(owner="other", description="new", labels={"a": "b"}),
            ["description", "labels", "owner"],
        ),
    ],
)
def test_changed_orca_fields(project, expected):
    assert orca_projects.changed_orca_fields(project, _stored()) == expected


def test_changed_orca_fields_compares_desired_state_with_stored_state():
    stored = _stored(state=mlrun.common.schemas.ProjectState.archived)
    archived = _project(
        owner="jsmith",
        description="desc",
        desired_state=mlrun.common.schemas.ProjectDesiredState.archived,
    )
    assert orca_projects.changed_orca_fields(archived, stored) == []
    assert orca_projects.changed_orca_fields(
        _project(owner="jsmith", description="desc"), stored
    ) == ["desired_state"]


def test_changed_orca_fields_ignores_op_id_and_mlrun_fields():
    project = _project(owner="jsmith", description="desc")
    project.spec.params = {"lr": "0.1"}
    project.status = mlrun.common.schemas.ProjectStatus(op_id=uuid.UUID(int=2))
    assert orca_projects.changed_orca_fields(project, _stored()) == []


def test_changed_orca_fields_without_baseline_is_changed():
    assert orca_projects.changed_orca_fields(_project(owner="jsmith"), None) == [
        "desired_state",
        "owner",
    ]


def test_changed_mlrun_fields():
    assert orca_projects.changed_mlrun_fields(
        {"params": {"a": 1}, "source": "", "owner": "new", "goals": "g"},
        {"params": {"a": 2}, "source": None, "owner": "old", "goals": "g"},
    ) == ["params"]
    assert orca_projects.changed_mlrun_fields({"params": {"a": 1}}, None) == ["params"]


def test_split_patch():
    orca_patch, mlrun_patch = orca_projects.split_patch(
        {
            "metadata": {"labels": {"a": "b"}, "name": "p1", "created": "c"},
            "spec": {"owner": "jsmith", "params": {"x": 1}},
            "status": {"state": "online"},
        }
    )
    assert orca_patch == {
        "metadata": {"labels": {"a": "b"}},
        "spec": {"owner": "jsmith"},
    }
    assert mlrun_patch == {
        "metadata": {"created": "c"},
        "spec": {"params": {"x": 1}},
        "status": {"state": "online"},
    }


@pytest.mark.parametrize(
    "project, expected",
    [
        (
            _project(owner="jsmith", description="", labels={}, annotations={}),
            ["annotations", "description", "labels"],
        ),
        # None after the stored project had a value is a clear too
        (_project(owner="jsmith", labels={"a": "b"}), ["annotations", "description"]),
        # a changed non-empty value isn't a clear
        (
            _project(
                owner="jsmith",
                description="new",
                labels={"a": "c"},
                annotations={"a": "c"},
            ),
            [],
        ),
    ],
)
def test_cleared_orca_fields(project, expected):
    stored = _stored(labels={"a": "b"}, annotations={"a": "b"})
    assert orca_projects.cleared_orca_fields(project, stored) == expected


def test_cleared_orca_fields_empty_to_empty_is_not_a_change():
    project = _project(owner="jsmith", description="", labels={}, annotations={})
    stored = _stored(description=None)
    assert orca_projects.changed_orca_fields(project, stored) == []
    assert orca_projects.cleared_orca_fields(project, stored) == []
    assert orca_projects.cleared_orca_fields(project, None) == []


def test_resolve_project_body_sends_cleared_fields_as_empty():
    project = _project(owner="jsmith", labels={"keep": "1"})
    body = orca_projects.resolve_project_body(
        project, "op-1", cleared_fields=["description", "annotations"]
    )
    assert body["description"] == ""
    assert body["annotations"] == {}
    # not cleared, so the value goes through
    assert body["labels"] == {"keep": "1"}
    # without cleared fields an empty value is left out, so Orca keeps the stored one
    assert "description" not in orca_projects.resolve_project_body(project, "op-1")


def test_changed_mlrun_fields_without_baseline_ignores_new_project_defaults():
    sdk_spec = mlrun.projects.project.MlrunProject.from_dict(
        {"metadata": {"name": "p1"}, "spec": {"params": {"lr": "0.1"}}}
    ).to_dict()["spec"]
    server_spec = mlrun.common.schemas.ProjectSpec(params={"lr": "0.1"}).dict()

    for spec in (sdk_spec, server_spec):
        assert orca_projects.changed_mlrun_fields(spec, None) == ["params"]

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
import json
import unittest.mock
import uuid

import pytest

import mlrun.common.schemas
import mlrun.db.httpdb
import mlrun.db.orca
import mlrun.errors
import mlrun.projects.project
import mlrun.utils.orca_client
import mlrun.utils.orca_projects

ORCA_API_URL = "https://igz-api.example.com"


def _project_wire_body(name: str, op_id: str, state: str) -> dict:
    return {
        "metadata": {"name": name, "labels": {}, "annotations": {}},
        "spec": {"owner": "jsmith", "description": "desc"},
        "status": {"state": state, "opId": op_id, "updatedAt": None},
    }


def _mlrun_project(name: str, owner: str | None = None) -> mlrun.projects.MlrunProject:
    return mlrun.projects.MlrunProject(
        metadata=mlrun.projects.project.ProjectMetadata(name=name),
        spec=mlrun.projects.project.ProjectSpec(owner=owner),
    )


@pytest.fixture
def orca_client() -> mlrun.db.orca.OrcaProjectsClient:
    mlrun.mlconf.orca_api_url = ORCA_API_URL
    db = mlrun.db.httpdb.HTTPRunDB("https://fake-mlrun-url")
    client = mlrun.db.orca.OrcaProjectsClient(db)
    # keep polling fast in tests
    client._orchestrator._poll_interval_seconds = 0.01
    client._orchestrator._poll_timeout_seconds = 1
    return client


class TestOrcaProjectsClient:
    def test_create_project_waits_for_completion(self, requests_mock, orca_client):
        op_id = str(uuid.uuid4())
        requests_mock.post(
            f"{ORCA_API_URL}/api/v1/projects/projects",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p1",
            json=_project_wire_body("p1", op_id, "online"),
        )

        project = _mlrun_project("p1", owner="jsmith")
        result = orca_client.create_project(project)

        # regression guard: the public contract must return mlrun.projects.MlrunProject
        # (matching the legacy MLRun-API path), not the internal wire-schema type - and must
        # still carry status.op_id, so a later save() can send it back as the CAS witness.
        assert isinstance(result, mlrun.projects.MlrunProject)
        assert result.metadata.name == "p1"
        assert str(result.status.op_id) == op_id

        create_request = requests_mock.request_history[0]
        assert create_request.json() == {"name": "p1", "owner": "jsmith"}

    def test_create_project_async_returns_op_id_without_polling(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        requests_mock.post(
            f"{ORCA_API_URL}/api/v1/projects/projects",
            json={"status": {"opId": op_id}},
            status_code=202,
        )

        result = orca_client.create_project(
            _mlrun_project("p2"), wait_for_completion=False
        )

        assert result == op_id
        assert len(requests_mock.request_history) == 1

    def test_update_project_uses_prev_op_id_from_status(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        prev_op_id = uuid.uuid4()
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p3",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p3",
            json=_project_wire_body("p3", op_id, "online"),
        )

        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="p3"),
            spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
            status=mlrun.common.schemas.ProjectStatus(op_id=prev_op_id),
        )
        orca_client.update_project("p3", project)

        put_request = [r for r in requests_mock.request_history if r.method == "PUT"][0]
        assert put_request.json()["prevOpId"] == str(prev_op_id)

    def test_update_project_resolves_prev_op_id_via_get_when_missing(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p4",
            json=_project_wire_body("p4", op_id, "online"),
        )
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p4",
            json=_project_wire_body("p4", op_id, "online"),
            status_code=200,
        )

        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="p4"),
            spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
        )
        orca_client.update_project("p4", project)

        put_request = [r for r in requests_mock.request_history if r.method == "PUT"][0]
        assert put_request.json()["prevOpId"] == op_id

    def test_update_project_round_trip_preserves_op_id_from_get(
        self, requests_mock, orca_client
    ):
        # regression guard: MlrunProject.status must round-trip op_id through
        # get_project() -> mutate -> save(), so update_project sends the CAS witness the caller
        # actually observed at fetch time - not one freshly re-resolved from Orca right before
        # the write, which would defeat conflict detection entirely.
        fetched_op_id = str(uuid.uuid4())
        new_op_id = str(uuid.uuid4())
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p3b",
            json=_project_wire_body("p3b", fetched_op_id, "online"),
        )
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p3b",
            json={"status": {"opId": new_op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )

        project = orca_client.get_project("p3b")
        assert isinstance(project, mlrun.projects.MlrunProject)
        assert str(project.status.op_id) == fetched_op_id
        project.spec.description = "updated"

        orca_client.update_project("p3b", project.to_dict())

        history = requests_mock.request_history
        put_index = next(i for i, r in enumerate(history) if r.method == "PUT")
        gets_before_put = [
            r
            for r in history[:put_index]
            if r.method == "GET" and "trackable-actions" not in r.url
        ]
        # exactly the original get_project() GET - resolve_prev_op_id must not need another one,
        # since the mutated project already carried the op_id it observed
        assert len(gets_before_put) == 1
        put_request = history[put_index]
        assert put_request.json()["prevOpId"] == fetched_op_id

    def test_update_project_synchronous_200_does_not_poll(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p5",
            json=_project_wire_body("p5", op_id, "online"),
            status_code=200,
        )

        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="p5"),
            spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
            status=mlrun.common.schemas.ProjectStatus(op_id=uuid.uuid4()),
        )
        result = orca_client.update_project("p5", project)

        assert isinstance(result, mlrun.projects.MlrunProject)
        poll_requests = [
            r for r in requests_mock.request_history if "trackable-actions" in r.url
        ]
        assert not poll_requests, "a synchronous 200 has nothing to poll for"

    def test_update_project_async_returns_op_id_even_if_settled_synchronously(
        self, requests_mock, orca_client
    ):
        # regression guard: wait_for_completion=False must always return an op_id, never the
        # project object - even when Orca happens to answer with a synchronous 200 (e.g. all
        # followers acked within the request). The return type must depend only on the caller's
        # wait_for_completion flag, never on a response detail the caller can't predict; a caller
        # relying on getting back an identifier to poll on later must not silently receive a
        # project object instead.
        op_id = str(uuid.uuid4())
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p5b",
            json=_project_wire_body("p5b", op_id, "online"),
            status_code=200,
        )

        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="p5b"),
            spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
            status=mlrun.common.schemas.ProjectStatus(op_id=uuid.uuid4()),
        )
        result = orca_client.update_project("p5b", project, wait_for_completion=False)

        assert result == op_id

    def test_patch_project_merges_with_current_state(self, requests_mock, orca_client):
        op_id = str(uuid.uuid4())
        current_body = {
            "metadata": {
                "name": "p6",
                "labels": {"team": "ds"},
                "annotations": {"note": "x"},
            },
            "spec": {"owner": "jsmith", "description": "old desc"},
            "status": {"state": "online", "opId": op_id, "updatedAt": None},
        }
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p6", json=current_body
        )
        requests_mock.patch(
            f"{ORCA_API_URL}/api/v1/projects/projects/p6",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )

        # only touches description and adds one label - owner, annotations, and the existing
        # "team" label must survive the merge untouched (Orca's PATCH is full-replace, not
        # merge, so a naive pass-through of this partial patch would wipe them).
        patch_body = {
            "metadata": {"labels": {"env": "prod"}},
            "spec": {"description": "new desc"},
        }
        orca_client.patch_project("p6", patch_body)

        patch_request = [
            r for r in requests_mock.request_history if r.method == "PATCH"
        ][0]
        sent = patch_request.json()
        assert sent["owner"] == "jsmith"
        assert sent["description"] == "new desc"
        assert sent["labels"] == {"team": "ds", "env": "prod"}
        assert sent["annotations"] == {"note": "x"}
        assert sent["prevOpId"] == op_id
        assert sent["desiredState"] == "online"

    @pytest.mark.parametrize(
        "patch_body, expected_sent",
        [
            # explicit empty values clear
            (
                {
                    "metadata": {"labels": {}, "annotations": {}},
                    "spec": {"description": ""},
                },
                {"labels": {}, "annotations": {}, "description": ""},
            ),
            # omitted fields keep Orca's values
            (
                {"spec": {"owner": "jsmith"}},
                {
                    "labels": {"team": "ds"},
                    "annotations": {"note": "x"},
                    "description": "old desc",
                },
            ),
        ],
        ids=["clear", "omitted"],
    )
    def test_patch_project_clears_only_explicit_empty_fields(
        self, requests_mock, orca_client, patch_body, expected_sent
    ):
        op_id = str(uuid.uuid4())
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p6",
            json={
                "metadata": {
                    "name": "p6",
                    "labels": {"team": "ds"},
                    "annotations": {"note": "x"},
                },
                "spec": {"owner": "jsmith", "description": "old desc"},
                "status": {"state": "online", "opId": op_id, "updatedAt": None},
            },
        )
        requests_mock.patch(
            f"{ORCA_API_URL}/api/v1/projects/projects/p6",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )

        orca_client.patch_project("p6", patch_body)

        (patch_request,) = [
            r for r in requests_mock.request_history if r.method == "PATCH"
        ]
        sent = patch_request.json()
        assert {key: sent.get(key) for key in expected_sent} == expected_sent

    def test_update_project_sends_cleared_fields_as_empty(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p1",
            json=_project_wire_body("p1", op_id, "online"),
            status_code=200,
        )
        project = _mlrun_project("p1", owner="jsmith")
        project.status.op_id = op_id

        orca_client.update_project(
            "p1", project, cleared_fields=["description", "labels"]
        )

        sent = requests_mock.request_history[-1].json()
        assert sent["description"] == ""
        assert sent["labels"] == {}
        assert "annotations" not in sent

    def test_update_project_archives_from_mlrun_project_dict(
        self, requests_mock, orca_client
    ):
        # ORIS-4813 regression: MlrunProject.save() hands store_project its to_dict(), and the
        # archive must survive that dict path onto the wire and back onto the returned project.
        prev_op_id = str(uuid.uuid4())
        op_id = str(uuid.uuid4())
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p11",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p11",
            json=_project_wire_body("p11", op_id, "archived"),
        )

        project = _mlrun_project("p11", owner="jsmith")
        project.spec.desired_state = "archived"
        project.status.op_id = prev_op_id
        result = orca_client.update_project("p11", project.to_dict())

        put_request = [r for r in requests_mock.request_history if r.method == "PUT"][0]
        assert put_request.json()["desiredState"] == "archived"
        assert result.spec.desired_state == "archived"

    def test_get_project_reports_archived_desired_state(
        self, requests_mock, orca_client
    ):
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p12",
            json=_project_wire_body("p12", str(uuid.uuid4()), "archived"),
        )

        assert orca_client.get_project("p12").spec.desired_state == "archived"

    @pytest.mark.parametrize(
        "patch_body, expected_desired_state",
        [
            # a partial patch that doesn't touch the state must not un-archive the project
            ({"spec": {"description": "new desc"}}, "archived"),
            ({"spec": {"desired_state": "online"}}, "online"),
        ],
    )
    def test_patch_project_desired_state(
        self, requests_mock, orca_client, patch_body, expected_desired_state
    ):
        op_id = str(uuid.uuid4())
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p13",
            json=_project_wire_body("p13", op_id, "archived"),
        )
        requests_mock.patch(
            f"{ORCA_API_URL}/api/v1/projects/projects/p13",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )

        orca_client.patch_project("p13", patch_body)

        patch_request = [
            r for r in requests_mock.request_history if r.method == "PATCH"
        ][0]
        assert patch_request.json()["desiredState"] == expected_desired_state

    def test_delete_project_waits_for_completion(self, requests_mock, orca_client):
        op_id = str(uuid.uuid4())
        requests_mock.delete(
            f"{ORCA_API_URL}/api/v1/projects/projects/p7",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "succeeded"}}]},
        )

        assert orca_client.delete_project("p7") is None

    def test_delete_project_already_gone_is_idempotent(
        self, requests_mock, orca_client
    ):
        # Orca's own delete is idempotent: a project that's already gone still gets a 202, just
        # with no opId in the body (nothing minted, nothing to converge on) - not a 404.
        requests_mock.delete(
            f"{ORCA_API_URL}/api/v1/projects/projects/p7b",
            json={"status": {}},
            status_code=202,
        )

        assert orca_client.delete_project("p7b") is None
        assert len(requests_mock.request_history) == 1, (
            "no opId means nothing to poll for"
        )

    def test_delete_project_other_error_still_raises(self, requests_mock, orca_client):
        requests_mock.delete(
            f"{ORCA_API_URL}/api/v1/projects/projects/p7c",
            json={"status": {"errorMessage": "boom", "ctx": "abc123"}},
            status_code=500,
        )

        with pytest.raises(mlrun.errors.MLRunInternalServerError, match="boom"):
            orca_client.delete_project("p7c")

    def test_delete_project_action_failed_raises_without_retrying(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        requests_mock.delete(
            f"{ORCA_API_URL}/api/v1/projects/projects/p8",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "failed"}}]},
        )

        # a failed action is fatal - it should stop polling immediately, not retry until
        # timeout: ProjectsOrchestrator.wait_for_op passes OrcaActionFailedError as a
        # fatal_exception, so retry_until_successful wraps it in MLRunRetryExhaustedError
        # instead of retrying.
        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError):
            orca_client.delete_project("p8")

        poll_requests = [
            r for r in requests_mock.request_history if "trackable-actions" in r.url
        ]
        assert len(poll_requests) == 1

    def test_patch_project_failed_fan_out_returns_stored_project(
        self, requests_mock, orca_client
    ):
        # ORIS-4791: Orca stores an update before fanning it out, so a follower being down must
        # not turn a stored patch into an error - and must not make the caller re-send it.
        prev_op_id = str(uuid.uuid4())
        op_id = str(uuid.uuid4())
        stored = _project_wire_body("p9", op_id, "online")
        stored["spec"]["description"] = "new desc"
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p9",
            [
                {"json": _project_wire_body("p9", prev_op_id, "online")},
                {"json": stored},
            ],
        )
        requests_mock.patch(
            f"{ORCA_API_URL}/api/v1/projects/projects/p9",
            json=stored,
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={
                "items": [
                    {"status": {"state": "failed", "lastError": "connection refused"}}
                ]
            },
        )
        orca_client._orchestrator._logger = unittest.mock.Mock()

        result = orca_client.patch_project("p9", {"spec": {"description": "new desc"}})

        assert result.spec.description == "new desc"
        assert str(result.status.op_id) == op_id
        history = requests_mock.request_history
        assert len([r for r in history if r.method == "PATCH"]) == 1
        assert len([r for r in history if "trackable-actions" in r.url]) == 1
        orca_client._orchestrator._logger.warning.assert_called_once()
        assert (
            orca_client._orchestrator._logger.warning.call_args.kwargs["op_id"] == op_id
        )

    @pytest.mark.parametrize("state", ["online", "archived"])
    def test_update_project_failed_fan_out_returns_stored_project(
        self, requests_mock, orca_client, state
    ):
        op_id = str(uuid.uuid4())
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p10",
            json=_project_wire_body("p10", op_id, state),
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "failed"}}]},
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p10",
            json=_project_wire_body("p10", op_id, state),
        )

        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="p10"),
            spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
            status=mlrun.common.schemas.ProjectStatus(op_id=uuid.uuid4()),
        )
        result = orca_client.update_project("p10", project)

        assert str(result.status.op_id) == op_id

    def test_update_project_upsert_create_failed_fan_out_raises(
        self, requests_mock, orca_client
    ):
        # a PUT on a missing project is a 2PC create inside Orca - its response carries no
        # stored state, and a follower being down blocks it
        op_id = str(uuid.uuid4())
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p11",
            status_code=404,
        )
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p11",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "failed"}}]},
        )

        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError):
            orca_client.update_project("p11", _mlrun_project("p11", owner="jsmith"))

    def test_update_project_poll_timeout_still_raises(self, requests_mock, orca_client):
        # only a terminal "failed" is tolerated for an update - an unknown outcome is not
        op_id = str(uuid.uuid4())
        requests_mock.put(
            f"{ORCA_API_URL}/api/v1/projects/projects/p12",
            json=_project_wire_body("p12", op_id, "online"),
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "running"}}]},
        )
        orca_client._orchestrator._poll_timeout_seconds = 0.1

        project = mlrun.common.schemas.Project(
            metadata=mlrun.common.schemas.ProjectMetadata(name="p12"),
            spec=mlrun.common.schemas.ProjectSpec(owner="jsmith"),
            status=mlrun.common.schemas.ProjectStatus(op_id=uuid.uuid4()),
        )
        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError, match="still in"):
            orca_client.update_project("p12", project)

    def test_create_project_failed_fan_out_raises(self, requests_mock, orca_client):
        op_id = str(uuid.uuid4())
        requests_mock.post(
            f"{ORCA_API_URL}/api/v1/projects/projects",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "failed"}}]},
        )

        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError):
            orca_client.create_project(_mlrun_project("p13", owner="jsmith"))

    def test_create_project_poll_timeout_is_not_treated_as_failure(
        self, requests_mock, orca_client
    ):
        op_id = str(uuid.uuid4())
        requests_mock.post(
            f"{ORCA_API_URL}/api/v1/projects/projects",
            json={"status": {"opId": op_id}},
            status_code=202,
        )
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/trackable-actions/executions",
            json={"items": [{"status": {"state": "running"}}]},
        )

        with pytest.raises(mlrun.errors.MLRunRetryExhaustedError) as exc_info:
            orca_client.create_project(_mlrun_project("p9"))
        assert "still in" in str(exc_info.value)

    def test_send_request_uses_configured_timeout(self, requests_mock, orca_client):
        mlrun.mlconf.httpdb.projects.orca_request_timeout = "5 seconds"
        requests_mock.get(
            f"{ORCA_API_URL}/api/v1/projects/projects/p10",
            json=_project_wire_body("p10", str(uuid.uuid4()), "online"),
        )

        with unittest.mock.patch.object(
            orca_client._session, "request", wraps=orca_client._session.request
        ) as mock_request:
            orca_client.get_project("p10")

        assert mock_request.call_args.kwargs["timeout"] == 5

    def test_session_retries_post(self, orca_client):
        # Orca's project name is a unique key - a retry after the original create actually
        # succeeded hits a 409 instead of creating a second project, so POST is safe to retry
        # here (unlike the default-off session policy for arbitrary POSTs).
        assert "POST" in orca_client._session._retry_methods


class TestHTTPRunDBOrcaGate:
    """HTTPRunDB.create_project/store_project/patch_project/delete_project resolve a projects
    client via _resolve_projects_client() and delegate to it - or fall through to the legacy
    MLRun-API path unchanged when it returns None.
    """

    @pytest.fixture
    def db(self) -> mlrun.db.httpdb.HTTPRunDB:
        return mlrun.db.httpdb.HTTPRunDB("https://fake-mlrun-url")

    def test_ce_mode_falls_through_to_api_call(self, db):
        mlrun.mlconf.httpdb.authentication.mode = "none"
        mlrun.mlconf.orca_api_url = ""
        mlrun.mlconf.httpdb.projects.leader = "mlrun"
        assert db._resolve_projects_client() is None

        with unittest.mock.patch.object(db, "api_call") as mock_api_call:
            mock_api_call.return_value.status_code = 200
            mock_api_call.return_value.json.return_value = _mlrun_project(
                "gated"
            ).to_dict()
            db.create_project(_mlrun_project("gated"))
            assert mock_api_call.called

    def test_resolve_projects_client_without_configured_url_falls_through(self, db):
        mlrun.mlconf.httpdb.authentication.mode = "iguazio-v4"
        mlrun.mlconf.orca_api_url = ""
        mlrun.mlconf.httpdb.projects.leader = "orca"
        assert db._resolve_projects_client() is None

    def test_resolve_projects_client_requires_leader_orca(self, db):
        # is_orca_mode()/orca_api_url alone aren't enough - both are also true for a
        # v4-auth deployment that hasn't cut project-sync leadership over to Orca yet (they're
        # already used for e.g. oauth token endpoints regardless of leader). Only the server's
        # own httpdb.projects.leader, synced via connect()'s client-spec, can confirm that.
        mlrun.mlconf.httpdb.authentication.mode = "iguazio-v4"
        mlrun.mlconf.orca_api_url = ORCA_API_URL
        mlrun.mlconf.httpdb.projects.leader = "mlrun"
        assert db._resolve_projects_client() is None

    @pytest.mark.parametrize(
        "method_name,args,orca_method_name,orca_args",
        [
            ("delete_project", ("gated",), "delete_project", ("gated",)),
        ],
    )
    def test_resolve_projects_client_delegates_and_skips_api_call(
        self, db, method_name, args, orca_method_name, orca_args
    ):
        mlrun.mlconf.httpdb.authentication.mode = "iguazio-v4"
        mlrun.mlconf.orca_api_url = ORCA_API_URL
        mlrun.mlconf.httpdb.projects.leader = "orca"
        assert db._resolve_projects_client() is not None

        fake_client = unittest.mock.Mock()
        db._projects_client = fake_client

        project = _mlrun_project("gated")
        call_args = (
            (project,)
            if method_name in ("create_project",)
            else (
                *args,
                project,
            )
        )

        with unittest.mock.patch.object(db, "api_call") as mock_api_call:
            getattr(db, method_name)(*call_args)
            assert not mock_api_call.called

        # HTTPRunDB itself has no wait_for_completion knob - no known SDK caller needs async
        # project creation, and exposing it would only work in this one mode - so it always
        # asks the Orca client to block until the operation settles.
        orca_method = getattr(fake_client, orca_method_name)
        orca_method.assert_called_once()
        assert orca_method.call_args.kwargs["wait_for_completion"] is True

    def test_resolve_projects_client_patch_project_coerces_patch_mode(self, db):
        mlrun.mlconf.httpdb.authentication.mode = "iguazio-v4"
        mlrun.mlconf.orca_api_url = ORCA_API_URL
        mlrun.mlconf.httpdb.projects.leader = "orca"

        fake_client = unittest.mock.Mock()
        db._projects_client = fake_client

        with unittest.mock.patch.object(
            db, "get_project", return_value=_mlrun_project("gated")
        ):
            db.patch_project(
                "gated", {"spec": {"description": "d"}}, patch_mode="additive"
            )

        fake_client.patch_project.assert_called_once()
        assert (
            fake_client.patch_project.call_args.kwargs["patch_mode"]
            == mlrun.common.schemas.PatchMode.additive
        )

    def test_get_project_is_not_gated(self, db):
        # get_project is explicitly out of scope for this ticket (reads stay on the legacy
        # MLRun-API path) - it must not call _resolve_projects_client() at all.
        mlrun.mlconf.httpdb.authentication.mode = "iguazio-v4"
        mlrun.mlconf.orca_api_url = ORCA_API_URL
        mlrun.mlconf.httpdb.projects.leader = "orca"

        with unittest.mock.patch.object(db, "api_call") as mock_api_call:
            mock_api_call.return_value.json.return_value = _mlrun_project(
                "gated"
            ).to_dict()
            db.get_project("gated")
            assert mock_api_call.called


def _stored_project_dict(
    op_id: str, labels: dict | None = None, params: dict | None = None
) -> dict:
    return mlrun.projects.MlrunProject.from_dict(
        {
            "metadata": {"name": "p1", "labels": labels or {"team": "ds"}},
            "spec": {"owner": "jsmith", "description": "desc", "params": params},
            "status": {"state": "online", "op_id": op_id},
        }
    ).to_dict()


class TestHTTPRunDBOrcaProjectUpdate:
    """With Orca as the leader, store_project/patch_project send only common-field changes to
    Orca and always store the MLRun-only fields through the MLRun API.
    """

    @pytest.fixture
    def db(self) -> mlrun.db.httpdb.HTTPRunDB:
        mlrun.mlconf.httpdb.authentication.mode = "orca"
        mlrun.mlconf.orca_api_url = ORCA_API_URL
        mlrun.mlconf.httpdb.projects.leader = "orca"
        db = mlrun.db.httpdb.HTTPRunDB("https://fake-mlrun-url")
        db._projects_client = unittest.mock.Mock()
        return db

    @staticmethod
    def _mock_api(
        db, stored: dict | None, put_response: dict | Exception | None = None
    ):
        """Serve ``stored`` on GET and echo the PUT/PATCH body (or ``put_response``)."""

        def api_call(method, path, error_message, body=None, **kwargs):
            response = unittest.mock.Mock(status_code=200)
            if method == "GET":
                if stored is None:
                    raise mlrun.errors.MLRunNotFoundError("not found")
                response.json.return_value = stored
            elif isinstance(put_response, Exception):
                raise put_response
            else:
                response.json.return_value = put_response or json.loads(body)
            return response

        return unittest.mock.patch.object(db, "api_call", side_effect=api_call)

    @staticmethod
    def _calls(mock_api_call, method: str) -> list:
        return [c for c in mock_api_call.call_args_list if c.args[0] == method]

    def test_store_mlrun_fields_only_skips_orca(self, db):
        project = _stored_project_dict("op-a", params={"lr": "0.1"})
        with self._mock_api(db, _stored_project_dict("op-a")) as mock_api_call:
            stored = db.store_project("p1", project)

        db._projects_client.update_project.assert_not_called()
        (put,) = self._calls(mock_api_call, "PUT")
        assert put.kwargs["params"] == {"mlrun-fields-only": True}
        assert json.loads(put.kwargs["body"])["spec"]["params"] == {"lr": "0.1"}
        assert stored.spec.params == {"lr": "0.1"}

    def test_store_stale_object_with_unchanged_common_fields_saves_locally(self, db):
        # The object's op_id is older than the stored one, but no common field changed
        project = _stored_project_dict("op-old", params={"lr": "0.1"})
        with self._mock_api(
            db,
            _stored_project_dict("op-new"),
            put_response=_stored_project_dict("op-new"),
        ) as mock_api_call:
            stored = db.store_project("p1", project)

        db._projects_client.update_project.assert_not_called()
        assert len(self._calls(mock_api_call, "PUT")) == 1
        assert stored.status.op_id == "op-new"

    def test_store_without_owner_keeps_stored_owner(self, db):
        # e.g. load_project of a project.yaml without spec.owner into an existing project
        project = _stored_project_dict("op-a")
        project["spec"]["owner"] = None
        project["spec"]["description"] = "from git"
        db._projects_client.update_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(db, _stored_project_dict("op-a")):
            db.store_project("p1", project)

        sent = db._projects_client.update_project.call_args.args[1]
        assert sent["spec"]["owner"] == "jsmith"
        assert sent["spec"]["description"] == "from git"

    def test_store_common_field_change_uses_object_op_id_as_cas(self, db):
        project = _stored_project_dict("op-a", labels={"team": "ml"})
        db._projects_client.update_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(db, _stored_project_dict("op-z")) as mock_api_call:
            db.store_project("p1", project)

        sent = db._projects_client.update_project.call_args.args[1]
        assert sent["status"]["op_id"] == "op-a"
        (put,) = self._calls(mock_api_call, "PUT")
        # the server must not update Orca again
        assert put.kwargs["params"] == {"mlrun-fields-only": True}
        # a server without mlrun-fields-only forwards it again, so it needs Orca's new CAS token
        assert json.loads(put.kwargs["body"])["status"]["op_id"] == "op-b"

    @pytest.mark.parametrize(
        "project_overrides, expected_cleared",
        [
            ({"spec": {"description": ""}}, ["description"]),
            ({"metadata": {"labels": {}}}, ["labels"]),
            ({"metadata": {"annotations": {}}}, ["annotations"]),
            # a changed non-empty value is a regular update
            ({"metadata": {"labels": {"team": "ml"}}}, []),
        ],
        ids=["description", "labels", "annotations", "non-empty-change"],
    )
    def test_store_clears_common_fields_in_orca(
        self, db, project_overrides, expected_cleared
    ):
        stored = _stored_project_dict("op-a")
        stored["metadata"]["annotations"] = {"note": "x"}
        project = copy.deepcopy(stored)
        for section, values in project_overrides.items():
            project[section].update(values)
        db._projects_client.update_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(db, stored):
            db.store_project("p1", project)

        assert (
            db._projects_client.update_project.call_args.kwargs["cleared_fields"]
            == expected_cleared
        )

    def test_store_empty_common_fields_unchanged_skips_orca(self, db):
        stored = _stored_project_dict("op-a")
        stored["spec"].pop("description")
        project = copy.deepcopy(stored)
        project["spec"]["description"] = ""
        project["metadata"]["annotations"] = {}
        with self._mock_api(db, stored):
            db.store_project("p1", project)

        db._projects_client.update_project.assert_not_called()

    def test_store_without_baseline_updates_orca(self, db):
        # A new project: Orca's waited create leaves MLRun's row online, so the local store works
        db._projects_client.update_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(db, None) as mock_api_call:
            stored = db.store_project(
                "p1", _stored_project_dict(None, params={"lr": "0.1"})
            )

        db._projects_client.update_project.assert_called_once()
        (put,) = self._calls(mock_api_call, "PUT")
        assert put.kwargs["params"] == {"mlrun-fields-only": True}
        assert stored.spec.params == {"lr": "0.1"}

    @pytest.mark.parametrize(
        "server_op_id, expected_op_id, expected_labels",
        [
            # MLRun's row hasn't applied the SDK's Orca update (e.g. a failed fan-out): use
            # Orca's op_id and common fields
            ("op-a", "op-b", {"team": "ml"}),
            # MLRun applied a newer Orca update: keep what MLRun returned
            ("op-c", "op-c", {"team": "ds"}),
        ],
    )
    def test_store_op_id_rule(self, db, server_op_id, expected_op_id, expected_labels):
        db._projects_client.update_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(
                _stored_project_dict("op-b", labels={"team": "ml"})
            )
        )
        with self._mock_api(
            db,
            _stored_project_dict("op-a"),
            put_response=_stored_project_dict(server_op_id),
        ):
            stored = db.store_project(
                "p1", _stored_project_dict("op-a", labels={"team": "ml"})
            )

        assert stored.status.op_id == expected_op_id
        assert stored.metadata.labels == expected_labels

    def test_store_orca_conflict_skips_mlrun_write(self, db):
        db._projects_client.update_project.side_effect = (
            mlrun.errors.MLRunConflictError("stale")
        )
        with self._mock_api(db, _stored_project_dict("op-b")) as mock_api_call:
            with pytest.raises(mlrun.errors.MLRunConflictError):
                db.store_project(
                    "p1", _stored_project_dict("op-a", labels={"team": "ml"})
                )

        assert not self._calls(mock_api_call, "PUT")

    def test_save_partial_failure_keeps_unsaved_changes_and_retry_succeeds(self, db):
        project = mlrun.projects.MlrunProject.from_dict(
            _stored_project_dict("op-a", labels={"team": "ml"}, params={"lr": "0.1"})
        )
        db._projects_client.update_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(
                _stored_project_dict("op-b", labels={"team": "ml"})
            )
        )
        with (
            unittest.mock.patch.object(mlrun.db, "get_run_db", return_value=db),
            unittest.mock.patch.object(project, "export"),
        ):
            with self._mock_api(
                db,
                _stored_project_dict("op-a"),
                put_response=mlrun.errors.MLRunInternalServerError("db down"),
            ):
                with pytest.raises(mlrun.errors.MLRunProjectPartialSaveError) as exc:
                    project.save()

            assert str(exc.value) == (
                "Project 'p1': labels was saved. MLRun settings (params) were not saved: "
                "db down. Run project.save() again to apply them."
            )
            assert exc.value.op_id == "op-b"
            assert project.status.op_id == "op-b"
            assert project.spec.params == {"lr": "0.1"}

            # Orca's update reached MLRun's row, so the retry is a local write only
            db._projects_client.update_project.reset_mock()
            with self._mock_api(
                db, _stored_project_dict("op-b", labels={"team": "ml"})
            ) as mock_api_call:
                project.save()

        db._projects_client.update_project.assert_not_called()
        (put,) = self._calls(mock_api_call, "PUT")
        assert json.loads(put.kwargs["body"])["spec"]["params"] == {"lr": "0.1"}
        assert project.spec.params == {"lr": "0.1"}
        assert project.status.op_id == "op-b"

    def test_patch_mlrun_fields_only_skips_orca(self, db):
        with self._mock_api(db, None, put_response=_stored_project_dict("op-a")) as (
            mock_api_call
        ):
            db.patch_project("p1", {"spec": {"params": {"lr": "0.1"}}})

        db._projects_client.patch_project.assert_not_called()
        (patch,) = self._calls(mock_api_call, "PATCH")
        assert json.loads(patch.kwargs["body"]) == {"spec": {"params": {"lr": "0.1"}}}

    def test_patch_mixed_splits_between_orca_and_mlrun(self, db):
        db._projects_client.patch_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(
            db, _stored_project_dict("op-a"), put_response=_stored_project_dict("op-a")
        ) as mock_api_call:
            patched = db.patch_project(
                "p1",
                {
                    "metadata": {"labels": {"team": "ml"}},
                    "spec": {"description": "d2", "params": {"lr": "0.1"}},
                },
            )

        assert db._projects_client.patch_project.call_args.args[1] == {
            "metadata": {"labels": {"team": "ml"}},
            "spec": {"description": "d2"},
        }
        (patch,) = self._calls(mock_api_call, "PATCH")
        assert json.loads(patch.kwargs["body"]) == {"spec": {"params": {"lr": "0.1"}}}
        # MLRun's row hadn't applied Orca's patch yet
        assert patched.status.op_id == "op-b"

    def test_patch_orca_fields_only_returns_mlrun_project(self, db):
        db._projects_client.patch_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(
            db, _stored_project_dict("op-a", params={"lr": "0.1"})
        ) as mock_api_call:
            patched = db.patch_project("p1", {"metadata": {"labels": {"team": "ml"}}})

        assert not self._calls(mock_api_call, "PATCH")
        # Orca's project has no MLRun-only fields, so saving it back would drop them
        assert patched.spec.params == {"lr": "0.1"}
        assert patched.status.op_id == "op-b"

    @pytest.mark.parametrize(
        "reread_op_id, expected_op_id, expected_labels",
        [
            # MLRun's row hasn't applied the patch: use Orca's op_id and common fields
            ("op-a", "op-b", {"team": "ml"}),
            # MLRun applied a newer Orca update: keep what MLRun returned
            ("op-c", "op-c", {"team": "ds"}),
        ],
    )
    def test_patch_op_id_rule(self, db, reread_op_id, expected_op_id, expected_labels):
        db._projects_client.patch_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(
                _stored_project_dict("op-b", labels={"team": "ml"})
            )
        )
        responses = iter(
            [_stored_project_dict("op-a"), _stored_project_dict(reread_op_id)]
        )

        def api_call(method, path, error_message, **kwargs):
            response = unittest.mock.Mock(status_code=200)
            response.json.return_value = next(responses)
            return response

        with unittest.mock.patch.object(db, "api_call", side_effect=api_call):
            patched = db.patch_project("p1", {"metadata": {"labels": {"team": "ml"}}})

        assert patched.status.op_id == expected_op_id
        assert patched.metadata.labels == expected_labels

    def test_patch_partial_failure_raises(self, db):
        db._projects_client.patch_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-b"))
        )
        with self._mock_api(
            db, None, put_response=mlrun.errors.MLRunInternalServerError("db down")
        ):
            with pytest.raises(mlrun.errors.MLRunProjectPartialSaveError) as exc:
                db.patch_project(
                    "p1",
                    {
                        "metadata": {"labels": {"team": "ml"}},
                        "spec": {"params": {"lr": "0.1"}},
                    },
                )

        assert exc.value.op_id == "op-b"
        assert "labels was saved" in str(exc.value)
        assert "MLRun settings (params)" in str(exc.value)

    def test_create_stores_full_project_in_mlrun_after_orca_create(self, db):
        db._projects_client.create_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-a"))
        )
        project = _stored_project_dict(None, params={"lr": "0.1"})
        with self._mock_api(db, None) as mock_api_call:
            created = db.create_project(project)

        assert (
            db._projects_client.create_project.call_args.kwargs["wait_for_completion"]
            is True
        )
        (put,) = self._calls(mock_api_call, "PUT")
        assert put.args[1] == "projects/p1"
        # the server must not update Orca again
        assert put.kwargs["params"] == {"mlrun-fields-only": True}
        body = json.loads(put.kwargs["body"])
        assert body["spec"]["params"] == {"lr": "0.1"}
        assert body["status"]["op_id"] == "op-a"
        assert created.spec.params == {"lr": "0.1"}

    def test_create_mlrun_store_failure_raises_partial_save(self, db):
        db._projects_client.create_project.return_value = (
            mlrun.projects.MlrunProject.from_dict(_stored_project_dict("op-a"))
        )
        with self._mock_api(
            db, None, put_response=mlrun.errors.MLRunInternalServerError("db down")
        ):
            with pytest.raises(mlrun.errors.MLRunProjectPartialSaveError) as exc:
                db.create_project(_stored_project_dict(None, params={"lr": "0.1"}))

        assert str(exc.value) == (
            "Project 'p1' was accepted by Orca, but its MLRun-specific fields "
            "(params) were NOT saved: db down. If the project isn't online "
            "yet, Orca's reconciliation may still create it. To save these fields, wait until "
            "mlrun.get_run_db().get_project('p1').status.state == 'online', then run "
            "project.save()."
        )
        assert exc.value.op_id == "op-a"

    @pytest.mark.parametrize("action_failed", [True, False], ids=["failed", "timeout"])
    def test_create_orca_not_completed_raises_partial_save_and_skips_mlrun(
        self, db, action_failed: bool
    ):
        error = mlrun.errors.MLRunRetryExhaustedError("create failed")
        if action_failed:
            error.__cause__ = mlrun.utils.orca_projects.OrcaActionFailedError(
                "nuclio is down"
            )
        db._projects_client.create_project.side_effect = error
        with self._mock_api(db, None) as mock_api_call:
            with pytest.raises(mlrun.errors.MLRunProjectPartialSaveError) as exc:
                db.create_project(_stored_project_dict(None, params={"lr": "0.1"}))

        cause = (
            "create failed, caused by: nuclio is down"
            if action_failed
            else "create failed"
        )
        assert str(exc.value) == (
            "Project 'p1' was accepted by Orca, but its MLRun-specific fields "
            f"(params) were NOT saved: {cause}. If the project isn't "
            "online yet, Orca's reconciliation may still create it. To save these fields, "
            "wait until mlrun.get_run_db().get_project('p1').status.state == 'online', then "
            "run project.save()."
        )
        # the original error stays chained, still recognisable as a failed Orca action
        assert exc.value.__cause__ is error
        assert mlrun.utils.orca_client.is_action_failed(error) is action_failed
        # no CAS token to take, the create hasn't completed
        assert exc.value.op_id is None
        assert not self._calls(mock_api_call, "PUT")

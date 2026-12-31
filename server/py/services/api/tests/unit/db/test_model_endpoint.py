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
import json
import unittest.mock
import uuid
from datetime import datetime

import pytest
import sqlalchemy.exc
import sqlalchemy.orm

import mlrun
import mlrun.common.schemas
from mlrun.common.schemas import EndpointType, ModelMonitoringMode

import services.api.crud
from framework.db.sqldb.db import unversioned_tagged_object_uid_prefix
from framework.db.sqldb.models import ModelEndpoint
from framework.tests.unit.db.common_fixtures import TestDatabaseBase


class TestModelEndpoint(TestDatabaseBase):
    @staticmethod
    def _generate_function(
        function_name: str = "function_name_1",
        project: str = "project_name",
        tag: str = "latest",
    ):
        return mlrun.new_function(
            name=function_name,
            project=project,
            tag=tag,
        )

    def _store_function(
        self,
        function_name: str = "function-1",
        project: str = "project-1",
        tag: str | None = None,
    ) -> None:
        function = self._generate_function(
            function_name=function_name, project=project, tag=tag or "latest"
        )
        self._db.store_function(
            self._db_session,
            function.to_dict(),
            function.metadata.name,
            function.metadata.project,
            function.metadata.tag,
            versioned=False,
        )

    def _store_artifact(
        self, key: str, uid: str | None = None, status: dict | None = None
    ) -> str:
        artifact = {
            "metadata": {"tree": "artifact_tree", "tag": "latest"},
            "spec": {"src_path": "/some/path"},
            "kind": "model",
            "status": status or {"bla": "blabla"},
        }
        return self._db.store_artifact(
            self._db_session,
            key,
            artifact,
            tag="latest",
            project="project-1",
            uid=uid,
        )

    def _store_versioned_function(
        self,
        tag: str,
        description: str = "",
        name: str = "function-1",
        deployed: bool = True,
    ) -> str:
        function = self._generate_function(function_name=name, project="project-1")
        function.spec.description = description
        return self._db.store_function(
            self._db_session,
            function.to_dict(),
            name,
            "project-1",
            tag,
            versioned=True,
            relink_model_endpoints=deployed,
        )

    def _store_endpoint(
        self, name: str, function_tag: str | None, function_name: str = "function-1"
    ) -> str:
        return self._db.store_model_endpoint(
            self._db_session,
            mlrun.common.schemas.ModelEndpoint(
                metadata={"name": name, "project": "project-1"},
                spec={"function_name": function_name, "function_tag": function_tag},
                status={"monitoring_mode": "enabled"},
            ),
        )

    def _get_endpoint(self, name: str, function_tag: str):
        return self._db.get_model_endpoint(
            self._db_session,
            name=name,
            project="project-1",
            function_name="function-1",
            function_tag=function_tag,
        )

    def _list_endpoint_uids(self, name: str = "ep", **filters) -> set[str]:
        endpoints = self._db.list_model_endpoints(
            self._db_session, project="project-1", names=[name], **filters
        ).endpoints
        return {endpoint.metadata.uid for endpoint in endpoints}

    def _assert_endpoint_of_function_tag(
        self, function_tag: str, expected_uid: str, expected_tag: str
    ) -> None:
        """Check that all the lookups of endpoint "ep" by the function tag find only the expected endpoint."""
        endpoint = self._get_endpoint("ep", function_tag)
        assert endpoint.metadata.uid == expected_uid
        assert endpoint.spec.function_tag == expected_tag
        assert expected_uid == self._db.update_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            attributes={"state": "ready"},
            function_name="function-1",
            function_tag=function_tag,
        )
        for filters in (
            {"function_name": "function-1"},
            {},
            {"latest_only": True},
        ):
            assert self._list_endpoint_uids(function_tag=function_tag, **filters) == {
                expected_uid
            }
        # the deploy flow reuses endpoint uids (INPLACE) by this key, so it must hold the endpoint's own function tag
        assert self._db.list_model_endpoints(
            self._db_session,
            project="project-1",
            names=["ep"],
            function_name="function-1",
            function_tag=function_tag,
            latest_only=True,
            as_dict=True,
        ) == {f"project-1-function-1-{expected_tag}-ep": expected_uid}

    def test_latest_link_survives_redeploy(self) -> None:
        """Each deployment stores the function unversioned when it starts and versioned when it becomes ready. The
        endpoint must be found all along, and move to the new function version when it is ready."""
        self._store_function()
        uid = self._store_endpoint("ep", "latest")

        hash_key = f"{unversioned_tagged_object_uid_prefix}latest"
        for description in ("first deploy", "second deploy"):
            self._store_function()
            endpoint = self._get_endpoint("ep", "latest")
            assert endpoint.metadata.uid == uid
            assert endpoint.spec.function_uri == f"project-1/function-1@{hash_key}"

            hash_key = self._store_versioned_function("latest", description)
            endpoint = self._get_endpoint("ep", "latest")
            assert endpoint.metadata.uid == uid
            assert endpoint.spec.function_tag == "latest"
            assert endpoint.spec.function_uri == f"project-1/function-1@{hash_key}"

    @pytest.mark.parametrize("state", ["building", "unhealthy"])
    def test_state_follows_function_tag(self, state: str) -> None:
        """A function that is not ready is stored unversioned. Its endpoints stay linked to their function version, but
        show the current state of the function."""

        def store_function(tag: str, state: str, versioned: bool) -> str:
            function = self._generate_function(
                function_name="function-1", project="project-1", tag=tag
            ).to_dict()
            function["status"] = {"state": state}
            return self._db.store_function(
                self._db_session,
                function,
                "function-1",
                "project-1",
                tag,
                versioned=versioned,
                relink_model_endpoints=versioned,
            )

        hash_keys = {}
        for tag in ("latest", "v1"):
            hash_keys[tag] = store_function(tag, "ready", versioned=True)
            self._store_endpoint(f"ep-{tag}", tag)

        store_function("latest", state, versioned=False)

        listed = {
            endpoint.metadata.name: endpoint
            for endpoint in self._db.list_model_endpoints(
                self._db_session, project="project-1"
            ).endpoints
        }
        for tag, expected_state in (("latest", state), ("v1", "ready")):
            for endpoint in (self._get_endpoint(f"ep-{tag}", tag), listed[f"ep-{tag}"]):
                assert endpoint.status.state == expected_state
                assert endpoint.spec.function_uri == (
                    f"project-1/function-1@{hash_keys[tag]}"
                )

        store_function("latest", "ready", versioned=True)
        assert self._get_endpoint("ep-latest", "latest").status.state == "ready"

        self._store_versioned_function("latest", "saved", deployed=False)
        assert self._get_endpoint("ep-latest", "latest").status.state == "ready"

    # the endpoint tag object names of both "v1" and "function-1-v1" end with "-function-1-v1"
    @pytest.mark.parametrize("other_tag", ["latest", "function-1-v1"])
    def test_function_tag_move_relinks_only_endpoints_of_that_tag(
        self, other_tag: str
    ) -> None:
        shared_hash = self._store_versioned_function("v1")
        assert self._store_versioned_function(other_tag) == shared_hash
        self._store_endpoint("ep-v1", "v1")
        self._store_endpoint("ep-other", other_tag)

        new_hash = self._store_versioned_function("v1", "changed")

        for name, tag, hash_key in (
            ("ep-v1", "v1", new_hash),
            ("ep-other", other_tag, shared_hash),
        ):
            assert self._get_endpoint(name, tag).spec.function_uri == (
                f"project-1/function-1@{hash_key}"
            )

    @pytest.mark.parametrize("function_tag", [None, ""])
    def test_endpoint_without_function_tag_follows_latest(
        self, function_tag: str | None
    ) -> None:
        self._store_function()
        self._store_endpoint("ep-single", function_tag)
        self._db.store_model_endpoints(
            self._db_session,
            [
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": "ep-batch", "project": "project-1"},
                    spec={"function_name": "function-1"},
                    status={"monitoring_mode": "enabled"},
                )
            ],
            function_name="function-1",
            function_tag=function_tag,
            project="project-1",
        )

        hash_key = self._store_versioned_function("latest")

        for name in ("ep-single", "ep-batch"):
            assert self._get_endpoint(name, "latest").spec.function_uri == (
                f"project-1/function-1@{hash_key}"
            )

    @pytest.mark.parametrize("creation_order", [("v1", "latest"), ("latest", "v1")])
    def test_lookup_by_function_tag_on_shared_function_record(
        self, creation_order: tuple[str, str]
    ) -> None:
        """Identical content under two tags shares one function record, and each tag must find its own endpoint."""
        assert len({self._store_versioned_function(tag) for tag in creation_order}) == 1
        uids = {tag: self._store_endpoint("ep", tag) for tag in creation_order}

        for tag, uid in uids.items():
            self._assert_endpoint_of_function_tag(tag, uid, expected_tag=tag)

    @pytest.mark.parametrize("requested_tag", ["v1", "function-1-v1"])
    def test_lookup_by_function_tag_falls_back_to_endpoint_of_shared_function_record(
        self, requested_tag: str
    ) -> None:
        """A tag without an endpoint of its own finds the endpoint of another tag of the same function record."""
        for tag in ("latest", "v1", "function-1-v1"):
            self._store_versioned_function(tag)
        uid = self._store_endpoint("ep", "latest")
        # has the tag object name that "ep" would have under "function-1-v1", and must not be taken for it
        self._store_endpoint("ep-function-1", "v1")

        self._assert_endpoint_of_function_tag(requested_tag, uid, expected_tag="latest")

        self._db.delete_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            function_name="function-1",
            function_tag=requested_tag,
            uid="*",
        )
        assert self._list_endpoint_uids() == set()

    def test_function_tag_with_only_archived_endpoint_does_not_fall_back(self) -> None:
        """The function tags share one function record, and the newest endpoint of "v1" was deleted."""
        archived_uid, _ = self._deploy_with_archive("v1")
        newest_uid, _ = self._deploy_with_archive("v1")
        latest_uid, _ = self._deploy_with_archive("latest")
        assert len(set(self._get_linked_function_uids().values())) == 1
        self._db.delete_model_endpoint(
            self._db_session, project="project-1", name="ep", uid=newest_uid
        )

        filters = {"function_name": "function-1", "function_tag": "v1"}
        assert self._list_endpoint_uids(**filters) == {archived_uid}
        assert self._list_endpoint_uids(**filters, latest_only=True) == set()

        self._db.delete_model_endpoint(
            self._db_session, project="project-1", name="ep", uid="*", **filters
        )
        assert self._list_endpoint_uids() == {latest_uid}

    @pytest.mark.parametrize("function_name", ["function-1", None])
    def test_delete_by_function_tag_keeps_other_endpoints(
        self, function_name: str | None
    ) -> None:
        uids = {}
        for name, tag in (
            ("function-1", "v1"),
            ("function-1", "latest"),
            ("function-2", "v1"),
            ("function-3", "latest"),
        ):
            self._store_versioned_function(tag, name=name)
            uids[name, tag] = self._store_endpoint("ep", tag, function_name=name)

        self._db.delete_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            function_name=function_name,
            function_tag="v1",
            uid="*",
        )

        assert self._list_endpoint_uids() == {
            uid
            for (name, tag), uid in uids.items()
            if tag != "v1" or (function_name and name != function_name)
        }

    def _deploy_with_archive(
        self, function_tag: str, description: str = ""
    ) -> tuple[str, str]:
        """Store the function unversioned when the deployment starts, create a new endpoint "ep" (which archives the
        previous one), and store the function versioned when the deployment becomes ready.

        :return: The endpoint uid and the uid of the function version."""
        self._store_function(tag=function_tag)
        uid = self._store_endpoint("ep", function_tag)
        return uid, self._store_versioned_function(function_tag, description)

    def _get_linked_function_uids(self) -> dict[str, str]:
        self._db_session.expire_all()
        return {
            endpoint.uid: endpoint.function.uid
            for endpoint in self._db_session.query(ModelEndpoint)
        }

    @pytest.mark.parametrize("function_name", ["function-1", None])
    @pytest.mark.parametrize("function_tag", ["latest", "v1"])
    def test_archived_endpoints_stay_on_their_function_version(
        self, function_tag: str, function_name: str | None
    ) -> None:
        """Each archived endpoint stays linked to the function version it was deployed with, and is still listed and
        deleted by the function tag it was created under."""
        deployed = dict(
            self._deploy_with_archive(function_tag, description=f"deploy {i}")
            for i in range(3)
        )
        newest_uid = list(deployed)[-1]
        filters = {"function_name": function_name, "function_tag": function_tag}

        # also while the next deployment is not ready
        for _ in range(2):
            assert self._get_linked_function_uids() == deployed
            assert self._list_endpoint_uids(**filters) == set(deployed)
            assert self._list_endpoint_uids(latest_only=True, **filters) == {newest_uid}
            assert self._get_endpoint("ep", function_tag).metadata.uid == newest_uid
            self._store_function(tag=function_tag)

        self._db.delete_model_endpoint(
            self._db_session, project="project-1", name="ep", uid="*", **filters
        )
        assert self._list_endpoint_uids() == set()
        assert self._db_session.query(ModelEndpoint.Tag).count() == 0

    @pytest.mark.parametrize("deploy_order", [("v1", "latest"), ("latest", "v1")])
    def test_archived_endpoints_of_other_function_tag_are_kept(
        self, deploy_order: tuple[str, str]
    ) -> None:
        """Both function tags end up on one function version, and each must find only its own endpoints, including the
        archived ones."""
        uids = {
            tag: {self._deploy_with_archive(tag)[0] for _ in range(2)}
            for tag in deploy_order
        }
        assert len(set(self._get_linked_function_uids().values())) == 1
        for tag, expected_uids in uids.items():
            assert (
                self._list_endpoint_uids(function_name="function-1", function_tag=tag)
                == expected_uids
            )

        self._db.delete_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            function_name="function-1",
            function_tag="v1",
            uid="*",
        )
        assert self._list_endpoint_uids() == uids["latest"]

    def test_archived_endpoints_are_not_found_by_other_function_tag(self) -> None:
        """A function tag without an endpoint of its own finds the newest endpoint of the other function tag of the
        same function version, but not the archived ones."""
        newest_uid = [self._deploy_with_archive("latest")[0] for _ in range(2)][-1]
        self._store_versioned_function("v1")

        assert self._list_endpoint_uids(function_tag="v1") == {newest_uid}

    def test_saving_a_function_version_does_not_relink(self) -> None:
        """A version that is stored without being deployed (e.g. by a deployment step of a pipeline, before it deploys
        the function) does not take the endpoints of the version that was deployed."""
        uid, function_uid = self._deploy_with_archive("latest", "first")

        self._store_versioned_function("latest", "second", deployed=False)
        assert self._get_linked_function_uids() == {uid: function_uid}
        assert self._get_endpoint("ep", "latest").metadata.uid == uid

        new_uid, new_function_uid = self._deploy_with_archive("latest", "second")
        assert self._get_linked_function_uids() == {
            uid: function_uid,
            new_uid: new_function_uid,
        }

    @pytest.mark.parametrize("strategy", ["inplace", "overwrite", "archive"])
    def test_endpoints_of_batch_runs(self, strategy: str) -> None:
        """A batch run stores the function versioned and then creates or reuses the endpoints, without a deployment."""
        run_versions = {}
        for i in range(2):
            uid = next(iter(self._list_endpoint_uids(latest_only=True)), None)
            if strategy != "inplace" or not uid:
                uid = uuid.uuid4().hex
            run_versions[uid] = self._store_versioned_function(
                "latest", f"run {i}", deployed=False
            )
            self._create_endpoint(uid, strategy)

        if strategy == "overwrite":
            run_versions = {uid: run_versions[uid]}
        assert len(run_versions) == (2 if strategy == "archive" else 1)
        assert self._get_linked_function_uids() == run_versions

    def test_reused_endpoint_is_relinked_only_when_deployed(self) -> None:
        """The endpoints of a deployment are created or reused in the background, usually before it is ready."""
        uid, function_uid = self._deploy_with_archive("latest", "first")

        self._store_function()
        self._create_endpoint(uid, "inplace")
        assert self._get_linked_function_uids() == {uid: function_uid}

        function_uid = self._store_versioned_function("latest", "second")
        assert self._get_linked_function_uids() == {uid: function_uid}

    def test_store_existing_endpoint_uid_fails_without_retrying(self) -> None:
        self._store_function()
        uid = uuid.uuid4().hex
        self._create_endpoint(uid, "archive")

        with (
            unittest.mock.patch.object(
                self._db,
                "_get_mep_function",
                side_effect=self._db._get_mep_function,
            ) as get_function,
            pytest.raises(mlrun.errors.MLRunConflictError),
        ):
            self._create_endpoint(uid, "archive")
        get_function.assert_called_once()

        endpoint = self._db_session.query(ModelEndpoint).one()
        assert [tag.name for tag in endpoint.tags] == ["latest"]

    @pytest.mark.parametrize("has_previous_endpoint", [True, False])
    def test_batch_with_same_endpoint_name(self, has_previous_endpoint: bool) -> None:
        self._store_function()
        uids = [uuid.uuid4().hex for _ in range(3)]
        if has_previous_endpoint:
            self._create_endpoint(uids[0], "archive")
        else:
            uids.pop(0)
        self._db.store_model_endpoints(
            self._db_session,
            [
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": "ep", "project": "project-1", "uid": uid},
                    spec={"function_name": "function-1", "function_tag": "latest"},
                    status={"monitoring_mode": "disabled"},
                )
                for uid in uids[-2:]
            ],
            function_name="function-1",
            function_tag="latest",
            project="project-1",
        )
        self._store_versioned_function("latest")

        filters = {"function_name": "function-1", "function_tag": "latest"}
        assert self._list_endpoint_uids(**filters) == set(uids)
        assert self._list_endpoint_uids(**filters, latest_only=True) == {uids[-1]}
        assert {
            endpoint.uid: [tag.name for tag in endpoint.tags]
            for endpoint in self._db_session.query(ModelEndpoint)
        } == {uid: [f"archived-{uid}"] for uid in uids[:-1]} | {uids[-1]: ["latest"]}

    @pytest.mark.parametrize("location", ["route", "model_runner", "env", "env_map"])
    @pytest.mark.parametrize("ready_first", [True, False])
    def test_archived_endpoint_when_ready_before_endpoint_creation(
        self, ready_first: bool, location: str
    ) -> None:
        """The endpoints are created in the background, so the deployment can be ready before that."""
        first_uid, second_uid = uuid.uuid4().hex, uuid.uuid4().hex
        self._store_function_with_endpoint(first_uid, location, deployed=False)
        self._create_endpoint(first_uid, "archive")
        first_version = self._store_function_with_endpoint(first_uid, location)
        assert self._get_linked_function_uids() == {first_uid: first_version}

        self._store_function_with_endpoint(second_uid, location, deployed=False)
        if ready_first:
            second_version = self._store_function_with_endpoint(second_uid, location)
            self._create_endpoint(second_uid, "archive")
        else:
            self._create_endpoint(second_uid, "archive")
            second_version = self._store_function_with_endpoint(second_uid, location)

        assert self._get_linked_function_uids() == {
            first_uid: first_version,
            second_uid: second_version,
        }

    @pytest.mark.parametrize("location", ["route", "model_runner", "env", "env_map"])
    def test_endpoint_used_by_both_versions_moves(self, location: str) -> None:
        uid = uuid.uuid4().hex
        self._store_function_with_endpoint(uid, location, deployed=False)
        self._create_endpoint(uid, "inplace")
        first_version = self._store_function_with_endpoint(uid, location)

        second_version = self._store_function_with_endpoint(
            uid, location, description="second"
        )

        assert first_version != second_version
        assert self._get_linked_function_uids() == {uid: second_version}

    def test_endpoint_not_used_by_any_version_moves(self) -> None:
        """An endpoint that was created through the API is not in the function, and follows the function tag."""
        self._store_function_with_endpoint(uuid.uuid4().hex, "route")
        uid = self._store_endpoint("ep", "latest")

        second_version = self._store_function_with_endpoint(uuid.uuid4().hex, "route")

        assert self._get_linked_function_uids() == {uid: second_version}

    def test_invalid_endpoints_map_does_not_fail_storing_the_function(self) -> None:
        self._store_function_with_endpoint(uuid.uuid4().hex, "route")
        uid = self._store_endpoint("ep", "latest")
        function = self._generate_function("function-1", "project-1").to_dict()
        function["spec"]["env"] = [{"name": "MODEL_ENDPOINTS_MAP", "value": "not-json"}]

        version = self._db.store_function(
            self._db_session,
            function,
            "function-1",
            "project-1",
            "latest",
            versioned=True,
            relink_model_endpoints=True,
        )

        assert self._get_linked_function_uids() == {uid: version}

    def _store_function_with_endpoint(
        self, uid: str, location: str, deployed: bool = True, description: str = ""
    ) -> str:
        function = self._generate_function("function-1", "project-1").to_dict()
        function["spec"].update(self._get_spec_with_endpoint_uid(uid, location))
        function["spec"]["description"] = description
        return self._db.store_function(
            self._db_session,
            function,
            "function-1",
            "project-1",
            "latest",
            versioned=deployed,
            relink_model_endpoints=deployed,
        )

    @staticmethod
    def _get_spec_with_endpoint_uid(uid: str, location: str) -> dict:
        """The places where the deployment puts the uids of the function's endpoints."""
        uid_data = {"model_endpoint_uid": uid}
        return {
            "route": {"graph": {"routes": {"ep": {"class_args": uid_data}}}},
            "model_runner": {
                "graph": {
                    "steps": {
                        "runner": {"class_args": {"monitoring_data": {"ep": uid_data}}}
                    }
                }
            },
            "env": {
                "env": [
                    {"name": "FROM_SECRET", "valueFrom": {}},
                    {"name": "MODEL_ENDPOINT_UID", "value": uid},
                ]
            },
            "env_map": {
                "env": [
                    {"name": "MODEL_ENDPOINTS_MAP", "value": json.dumps({"ep": uid})}
                ]
            },
        }[location]

    def test_failed_archive_does_not_store_the_new_endpoint(self) -> None:
        self._store_function()
        uid = uuid.uuid4().hex
        self._create_endpoint(uid, "archive")

        with (
            unittest.mock.patch.object(
                self._db, "tag_objects_v2", side_effect=RuntimeError("failed")
            ),
            pytest.raises(RuntimeError),
        ):
            self._create_endpoint(uuid.uuid4().hex, "archive")
        self._db_session.rollback()

        endpoint = self._db_session.query(ModelEndpoint).one()
        assert endpoint.uid == uid
        assert [tag.name for tag in endpoint.tags] == ["latest"]

    @pytest.mark.parametrize("batch", [True, False])
    def test_reused_endpoint_is_linked_to_saved_version(self, batch: bool) -> None:
        self._store_function()
        uid = uuid.uuid4().hex
        self._create_endpoint(uid, "inplace", batch=batch)
        deployed_uid = self._store_versioned_function("latest", "deployed")

        saved_uid = self._store_versioned_function("latest", "saved", deployed=False)
        assert self._get_linked_function_uids() == {uid: deployed_uid}

        self._create_endpoint(uid, "inplace", batch=batch)
        assert self._get_linked_function_uids() == {uid: saved_uid}

        # the function tag is on the unversioned record, so the endpoint is linked when the deployment is ready
        self._store_function()
        self._create_endpoint(uid, "inplace", batch=batch)
        assert self._get_linked_function_uids() == {uid: saved_uid}

    @pytest.mark.parametrize("batch", [True, False])
    def test_reused_endpoint_that_was_archived_is_not_linked(self, batch: bool) -> None:
        """A late in-place update of an endpoint that another deployment has already archived."""
        archived_uid, first_version = self._deploy_with_archive("latest", "first")
        newest_uid, second_version = self._deploy_with_archive("latest", "second")

        self._create_endpoint(archived_uid, "inplace", batch=batch)
        assert self._get_linked_function_uids() == {
            archived_uid: first_version,
            newest_uid: second_version,
        }

    def _create_endpoint(self, uid: str, strategy: str, batch: bool = True) -> None:
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "ep", "project": "project-1", "uid": uid},
            spec={"function_name": "function-1", "function_tag": "latest"},
            status={"monitoring_mode": "disabled"},
        )
        strategy = mlrun.common.schemas.ModelEndpointCreationStrategy(strategy)
        with (
            unittest.mock.patch(
                "framework.utils.singletons.db.get_db", return_value=self._db
            ),
            unittest.mock.patch.object(
                services.api.crud.ModelEndpoints,
                "_delete_model_endpoint_monitoring_infra",
            ),
        ):
            if not batch:
                services.api.crud.ModelEndpoints().create_model_endpoint(
                    db_session=self._db_session,
                    model_endpoint=model_endpoint,
                    creation_strategy=strategy,
                    delete_background_task=unittest.mock.Mock(),
                )
                return
            services.api.crud.ModelEndpoints().create_model_endpoints(
                db_session=self._db_session,
                model_endpoints_instructions=[(model_endpoint, strategy)],
                project="project-1",
                function_name="function-1",
                function_tag="latest",
                delete_background_task=unittest.mock.Mock(),
            )

    def test_endpoint_archived_outside_of_a_deployment(self) -> None:
        """The endpoint is archived while the function tag is on a function version, and must still be found after the
        function tag moves on."""
        archived_uid, function_uid = self._deploy_with_archive("latest", "first")
        uid = self._store_endpoint("ep", "latest")

        new_uid, _ = self._deploy_with_archive("latest", "second")

        assert self._list_endpoint_uids(function_tag="latest") == {
            archived_uid,
            uid,
            new_uid,
        }
        assert self._get_linked_function_uids()[archived_uid] == function_uid

    def test_function_tag_move_keeps_endpoints_of_function_with_same_suffix(
        self,
    ) -> None:
        """Function "function-1-1" with tag "v1", and function "function-1" with tag "1-v1", have the same suffix in the
        obj_name of their endpoint tags."""
        function_uid = self._store_versioned_function("v1", name="function-1-1")
        uid = self._store_endpoint("ep", "v1", function_name="function-1-1")

        self._store_versioned_function("1-v1", "other", name="function-1")

        assert self._get_linked_function_uids() == {uid: function_uid}

    def test_endpoints_archived_without_endpoint_tag(self) -> None:
        """Endpoints that were archived before archived endpoints had an endpoint tag are on the unversioned record."""
        self._store_function()
        uids = {self._store_endpoint("ep", "latest") for _ in range(3)}
        self._db_session.query(ModelEndpoint.Tag).filter(
            ModelEndpoint.Tag.name != "latest"
        ).delete()
        self._store_versioned_function("latest")

        assert self._list_endpoint_uids(function_tag="latest") == uids

    def test_failed_endpoint_relink_rolls_back_session(self) -> None:
        """The retry of store_function must run on a clean session."""
        self._store_function()
        with (
            unittest.mock.patch.object(
                self._db,
                "_move_endpoints_to_function",
                side_effect=sqlalchemy.exc.OperationalError("", {}, Exception()),
            ),
            unittest.mock.patch.object(
                self._db_session, "rollback", wraps=self._db_session.rollback
            ) as rollback,
            pytest.raises(sqlalchemy.exc.OperationalError),
        ):
            self._store_versioned_function("latest")

        rollback.assert_called_once()

    def test_sanity(self) -> None:
        uids = []
        # store artifact
        for i in range(2):
            self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
            },
            status={"monitoring_mode": "enabled", "last_request": datetime.now()},
        )
        for i in range(2):
            model_endpoint.spec._model_id = i + 1
            uid = self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )
            self._db.list_model_endpoints(self._db_session, "project-1")
            model_endpoint_from_db = self._db.get_model_endpoint(
                self._db_session,
                name=model_endpoint.metadata.name,
                project=model_endpoint.metadata.project,
                function_name="function-1",
                function_tag="latest",
            )
            assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
            assert model_endpoint_from_db.metadata.project == "project-1"
            assert model_endpoint_from_db.metadata.uid == uid
            assert (
                model_endpoint_from_db.spec.function_uri
                == f"project-1/function-1@{unversioned_tagged_object_uid_prefix}latest"
            )
            assert model_endpoint_from_db.spec.model_name == f"model-{i}"
            assert is_hex(model_endpoint_from_db.metadata.uid), (
                "expected uid as hex value"
            )
            uids.append(uid)

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid=uids[0],
            function_name="function-1",
            function_tag="latest",
        )

        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uids[0]

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
        )
        assert len(list_mep.endpoints) == 2

        self._db.delete_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid="*",
            function_name="function-1",
            function_tag="latest",
        )
        with pytest.raises(mlrun.errors.MLRunNotFoundError):
            self._db.get_model_endpoint(
                self._db_session,
                name=model_endpoint.metadata.name,
                project=model_endpoint.metadata.project,
                function_name="function-1",
                function_tag="latest",
            )
        for uid in uids:
            with pytest.raises(mlrun.errors.MLRunNotFoundError):
                self._db.get_model_endpoint(
                    self._db_session,
                    name=model_endpoint.metadata.name,
                    project=model_endpoint.metadata.project,
                    uid=uid,
                )

    def test_batch_insert_and_update(self) -> None:
        # store artifact
        for i in range(2):
            self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        model_endpoint_1 = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-1",
                "project": "project-1",
                "uid": "5cfeed6672cc4d978ff9b7b06ebe77f2",
            },
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 2,
            },
            status={"monitoring_mode": "enabled", "last_request": datetime.now()},
        )

        model_endpoint_2 = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-2",
                "project": "project-1",
                "uid": "2127986e91f544af9be31250295f03b6",
            },
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 2,
            },
            status={"monitoring_mode": "enabled", "last_request": datetime.now()},
        )

        self._db.store_model_endpoints(
            self._db_session,
            [model_endpoint_1, model_endpoint_2],
            "function-1",
            "latest",
            "project-1",
        )

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project="project-1",
        )
        assert len(list_mep.endpoints) == 2

        self._db.update_model_endpoints(
            self._db_session,
            "project-1",
            {
                uuid.UUID("5cfeed6672cc4d978ff9b7b06ebe77f2").hex: {
                    "monitoring_mode": ModelMonitoringMode.disabled
                },
                uuid.UUID("2127986e91f544af9be31250295f03b6").hex: {
                    "model_class": "new_class"
                },
            },
        )

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint_1.metadata.name,
            project=model_endpoint_1.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == "5cfeed6672cc4d978ff9b7b06ebe77f2"

        # assert model_endpoint_from_db.status.monitoring_mode == "disabled"

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint_2.metadata.name,
            project=model_endpoint_2.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        assert model_endpoint_from_db.metadata.name == "model-endpoint-2"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == "2127986e91f544af9be31250295f03b6"

        assert model_endpoint_from_db.spec.model_class == "new_class"

    def test_list_filters(self) -> None:
        uids = []
        # store artifact
        for i in range(3):
            self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        self._store_function(tag="v1")
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-1",
                "project": "project-1",
                "mode": mlrun.common.schemas.EndpointMode.REAL_TIME,
            },
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 2,
            },
            status={"monitoring_mode": "enabled"},
        )
        different_name_model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-2",
                "project": "project-1",
                "mode": mlrun.common.schemas.EndpointMode.BATCH,
                "endpoint_type": EndpointType.BATCH_EP,
            },
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 2,
            },
            status={"monitoring_mode": "enabled"},
        )
        for i in range(2):
            model_endpoint.metadata.labels = {
                "label1": f"value_{i}",
                "label2": f"value_{i + 1}",
                "label": "value",
            }
            uid = self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )
            uids.append(uid)

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            model_name="model-1",
        ).endpoints
        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            model_name="model-2",
        ).endpoints
        assert len(list_mep) == 0

        list_mep = self._db.list_model_endpoints(
            self._db_session, project=model_endpoint.metadata.project, latest_only=True
        ).endpoints
        assert len(list_mep) == 1

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            labels=["label=value"],
        ).endpoints
        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            labels=["label1=value_0"],
        ).endpoints
        assert len(list_mep) == 1

        list_mep = self._db.list_model_endpoints(
            self._db_session, project=model_endpoint.metadata.project, uids=uids
        ).endpoints
        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            uids=[uuid.UUID("f65cf291-2829-46f3-a5ba-a04c1cfefc19")],
        ).endpoints
        assert len(list_mep) == 0

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            latest_only=True,
            names=["model-endpoint-1"],
        ).endpoints
        assert len(list_mep) == 1

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            names=["model-endpoint-1"],
        ).endpoints
        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            function_name="function-1",
        ).endpoints
        assert len(list_mep) == 2

        model_endpoint.metadata.endpoint_type = EndpointType.LEAF_EP
        model_endpoint.spec.function_tag = "v1"
        last_stored_mep_uid = self._db.store_model_endpoint(
            self._db_session,
            model_endpoint,
        )
        last_stored_mep = self._db.get_model_endpoint(
            self._db_session,
            uid=last_stored_mep_uid,
            project="project-1",
            function_name="function-1",
            function_tag="v1",
            name="model-endpoint-1",
        )

        list_mep = self._db.list_model_endpoints(
            self._db_session, project=model_endpoint.metadata.project, top_level=True
        ).endpoints

        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            latest_only=True,
        ).endpoints

        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="v1",
        ).endpoints

        assert len(list_mep) == 1

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            start=last_stored_mep.metadata.created,
        ).endpoints
        assert len(list_mep) == 1

        self._db.delete_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="v1",
            uid="*",
        )

        self._db.delete_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid=uids[0],
        )

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="v1",
        ).endpoints
        assert len(list_mep) == 0

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            function_name="function-1",
        ).endpoints
        assert len(list_mep) == 1

        self._db.store_model_endpoint(
            self._db_session,
            different_name_model_endpoint,
        )
        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            latest_only=True,
            names=["model-endpoint-1", "model-endpoint-2"],
        ).endpoints
        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            latest_only=True,
            project=model_endpoint.metadata.project,
            names=["model-endpoint-1"],
        ).endpoints
        assert len(list_mep) == 1

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            modes=[
                mlrun.common.schemas.EndpointMode.REAL_TIME,
                mlrun.common.schemas.EndpointMode.BATCH,
            ],
        ).endpoints
        assert len(list_mep) == 2

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            modes=[mlrun.common.schemas.EndpointMode.REAL_TIME],
        ).endpoints
        assert len(list_mep) == 1

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            modes=[mlrun.common.schemas.EndpointMode.BATCH],
        ).endpoints
        assert len(list_mep) == 1

    def test_latest_only(self) -> None:
        # store artifact
        for i in range(3):
            self._store_artifact(f"model-{i}")
        # store functions
        self._store_function(function_name="function-1")
        self._store_function(function_name="function-2", tag="v2")
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-1",
                "project": "project-1",
                "uid": "5cfeed66-72cc-4d97-8ff9-b7b06ebe77f2",
            },
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 2,
            },
            status={"monitoring_mode": "enabled"},
        )

        batch_model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-2",
                "project": "project-1",
                "endpoint_type": EndpointType.BATCH_EP,
            },
            spec={
                "_model_id": 2,
                "function_name": "function-2",
                "function_tag": "v2",
            },
            status={"monitoring_mode": "enabled"},
        )

        self._db.store_model_endpoint(
            self._db_session,
            model_endpoint,
        )

        self._db.store_model_endpoint(
            self._db_session,
            batch_model_endpoint,
        )

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            latest_only=True,
            project=model_endpoint.metadata.project,
        ).endpoints

        # expecting two model endpoints that are the latest
        assert len(list_mep) == 2
        assert list_mep[0].metadata.uid == "5cfeed6672cc4d978ff9b7b06ebe77f2"

        # store another model endpoint with the same name but different uid
        model_endpoint.metadata.uid = "2127986e91f544af9be31250295f03b6"
        self._db.store_model_endpoint(
            self._db_session,
            model_endpoint,
        )

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
        ).endpoints

        # expecting 3 model endpoints because we don't filter by latest
        assert len(list_mep) == 3

        # expecting 2 model endpoints that are the latest
        list_mep = self._db.list_model_endpoints(
            self._db_session,
            latest_only=True,
            project=model_endpoint.metadata.project,
        ).endpoints

        # expecting two model endpoints that are the latest
        assert len(list_mep) == 2
        assert list_mep[0].metadata.uid == "2127986e91f544af9be31250295f03b6"

        list_mep = self._db.list_model_endpoints(
            self._db_session,
            project=model_endpoint.metadata.project,
            names=["model-endpoint-2"],
        ).endpoints

        # expecting a single model endpoint with the name model-endpoint-2
        assert len(list_mep) == 1
        assert list_mep[0].metadata.name == "model-endpoint-2"
        assert list_mep[0].metadata.endpoint_type == EndpointType.BATCH_EP

    def test_update_automatically_after_function_update(self) -> None:
        # store artifact
        for i in range(2):
            self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 1,
            },
            status={"monitoring_mode": "enabled"},
        )
        for i in range(2):
            self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )
            if i == 0:
                self._db.update_function(
                    self._db_session,
                    name="function-1",
                    updates={"status": {"state": "error"}},
                    project="project-1",
                    tag="latest",
                )
                model_endpoint_from_db = self._db.get_model_endpoint(
                    self._db_session,
                    name=model_endpoint.metadata.name,
                    project=model_endpoint.metadata.project,
                    function_name="function-1",
                    function_tag="latest",
                )
                assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
                assert model_endpoint_from_db.metadata.project == "project-1"
                assert (
                    model_endpoint_from_db.metadata.labels
                    == model_endpoint.metadata.labels
                )
                assert (
                    model_endpoint_from_db.spec.function_uri
                    == f"project-1/function-1@{unversioned_tagged_object_uid_prefix}latest"
                )
                assert model_endpoint_from_db.spec.model_name == "model-0"
                assert model_endpoint_from_db.status.state == "error"
                model_endpoint.spec._model_id = 2
        mep_list = self._db.list_model_endpoints(
            session=self._db_session, project="project-1"
        ).endpoints
        assert len(mep_list) == 2
        for mep in mep_list:
            if mep.spec.model_name == "model-1":
                assert (
                    mep.spec.function_uri
                    == f"project-1/function-1@{unversioned_tagged_object_uid_prefix}latest"
                )
            else:
                # archived model endpoint should not have function_uri
                assert mep.spec.function_uri is None

    def test_update_automatically_after_model_update(self) -> None:
        # store artifact
        for i in range(2):
            uid = self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 2,
            },
            status={"monitoring_mode": "enabled"},
        )

        self._db.store_model_endpoint(
            self._db_session,
            model_endpoint,
        )
        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.spec.model_name == "model-1"
        assert model_endpoint_from_db.spec.model_tags == ["latest"]
        identifier = mlrun.common.schemas.ArtifactIdentifier(key="model-1", uid=uid)

        self._db.append_tag_to_artifacts(
            self._db_session, "project-1", "v3", [identifier]
        )

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.spec.model_name == "model-1"
        assert model_endpoint_from_db.spec.model_tags == ["latest", "v3"]

    def test_update(self) -> None:
        # store artifact
        for i in range(2):
            self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 1,
            },
            status={"monitoring_mode": "enabled"},
        )
        uids = []
        for i in range(2):
            uid = self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )
            uids.append(uid)

        self._db.update_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="latest",
            attributes={"monitoring_mode": ModelMonitoringMode.disabled},
        )

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        # check that the monitoring mode was updated for the latest model endpoint
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uids[1]
        assert model_endpoint_from_db.status.monitoring_mode == "disabled"

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid=uids[0],
        )
        # check that the monitoring mode was not updated for the old model endpoint
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uids[0]
        assert model_endpoint_from_db.status.monitoring_mode == "enabled"

        self._db.update_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid=uids[0],
            attributes={"feature_names": ["a", "b"]},
        )

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        # check that the feature_names value was not updated for the latest model endpoint
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uids[1]
        assert model_endpoint_from_db.spec.feature_names == []

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid=uids[0],
        )
        # check that the feature_names value was updated for the old model endpoint
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uids[0]
        assert model_endpoint_from_db.spec.feature_names == ["a", "b"]

    def test_delete_model_endpoints(self) -> None:
        # store artifact
        for i in range(2):
            self._store_artifact(f"model-{i}")
        # store function
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
                "_model_id": 1,
            },
            status={"monitoring_mode": "enabled"},
        )
        for i in range(4):
            self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )

        assert self._db_session.query(ModelEndpoint.Label).count() == 0
        # the newest endpoint and each of the archived ones have an endpoint tag
        assert self._db_session.query(ModelEndpoint.Tag).count() == 4
        assert self._db_session.query(ModelEndpoint).count() == 4

        self._db.delete_model_endpoints(
            session=self._db_session, project=model_endpoint.metadata.project
        )

        assert self._db_session.query(ModelEndpoint.Label).count() == 0
        assert self._db_session.query(ModelEndpoint.Tag).count() == 0
        assert self._db_session.query(ModelEndpoint).count() == 0

    def test_insert_without_model(self) -> None:
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={
                "function_name": "function-1",
                "function_tag": "latest",
            },
            status={"monitoring_mode": "enabled", "last_request": datetime.now()},
        )
        uid = self._db.store_model_endpoint(
            self._db_session,
            model_endpoint,
        )
        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            function_name="function-1",
            function_tag="latest",
        )
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uid
        assert (
            model_endpoint_from_db.spec.function_uri
            == f"project-1/function-1@{unversioned_tagged_object_uid_prefix}latest"
        )
        assert model_endpoint_from_db.spec.model_name == ""

    def test_insert_without_function(self) -> None:
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={
                "name": "model-endpoint-1",
                "project": "project-1",
                "labels": {"K": 57, "V": 44, "f": 43, "v": 4},
            },
            spec={
                "function_name": "some-non-mlrun-function",
            },
            status={"monitoring_mode": "enabled", "last_request": datetime.now()},
        )
        uid = self._db.store_model_endpoint(
            self._db_session,
            model_endpoint,
        )
        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name=model_endpoint.metadata.name,
            project=model_endpoint.metadata.project,
            uid=uid,
        )
        assert model_endpoint_from_db.metadata.name == "model-endpoint-1"
        assert model_endpoint_from_db.metadata.project == "project-1"
        assert model_endpoint_from_db.metadata.uid == uid
        assert model_endpoint_from_db.spec.model_name == ""
        assert model_endpoint_from_db.spec.function_name == ""
        assert model_endpoint_from_db.metadata.labels == {
            "K": 57,
            "V": 44,
            "f": 43,
            "v": 4,
        }

    def test_2_functions(self) -> None:
        self._store_function()
        for i in range(2):
            self._store_function(function_name=f"f-{i}")
            model_endpoint = mlrun.common.schemas.ModelEndpoint(
                metadata={"name": "model-endpoint-1", "project": "project-1"},
                spec={
                    "function_name": f"f-{i}",
                    "function_tag": "latest",
                },
                status={"monitoring_mode": "enabled", "last_request": datetime.now()},
            )
            self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )

        endpoints = self._db.list_model_endpoints(
            self._db_session, project="project-1", latest_only=True
        ).endpoints
        assert len(endpoints) == 2

        endpoints = self._db.list_model_endpoints(
            self._db_session, project="project-1", function_name="f-0"
        ).endpoints
        assert len(endpoints) == 1

        endpoints = self._db.list_model_endpoints(
            self._db_session, project="project-1", function_tag="v2"
        ).endpoints
        assert len(endpoints) == 0

    def test_delete_multi_by_uids(self):
        uids = []
        for i in range(4):
            model_endpoint = mlrun.common.schemas.ModelEndpoint(
                metadata={"name": "model-endpoint-1", "project": "project-1"},
                spec={
                    "function_name": "func",
                    "function_tag": None,
                },
                status={"monitoring_mode": "enabled", "last_request": datetime.now()},
            )
            uid = self._db.store_model_endpoint(
                self._db_session,
                model_endpoint,
            )
            uids.append(uid)

        endpoints = self._db.list_model_endpoints(
            self._db_session, project="project-1"
        ).endpoints

        assert len(endpoints) == 4

        self._db.delete_model_endpoints(
            session=self._db_session, project="project-1", uids=uids
        )

        endpoints = self._db.list_model_endpoints(
            self._db_session, project="project-1"
        ).endpoints

        assert len(endpoints) == 0


def is_hex(s: str):
    try:
        int(s, 16)
        return True
    except (ValueError, TypeError):
        return False

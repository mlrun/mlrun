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
import unittest.mock
import uuid
from datetime import datetime

import pytest
import sqlalchemy.exc
import sqlalchemy.orm

import mlrun
import mlrun.common.schemas
from mlrun.common.schemas import EndpointType, ModelMonitoringMode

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

    def test_latest_link_survives_versioned_function_store(self) -> None:
        """A versioned store of the function (e.g. a Nuclio deployment becoming ready) moves
        the "latest" tag to a new record, and endpoints linked to the previous record must follow it."""
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={"function_name": "function-1", "function_tag": "latest"},
            status={"monitoring_mode": "enabled"},
        )
        uid = self._db.store_model_endpoint(self._db_session, model_endpoint)

        function = self._generate_function(
            function_name="function-1", project="project-1"
        )
        hash_key = self._db.store_function(
            self._db_session,
            function.to_dict(),
            "function-1",
            "project-1",
            "latest",
            versioned=True,
        )

        model_endpoint_from_db = self._db.get_model_endpoint(
            self._db_session,
            name="model-endpoint-1",
            project="project-1",
            function_name="function-1",
            function_tag="latest",
        )
        assert model_endpoint_from_db.metadata.uid == uid
        assert model_endpoint_from_db.spec.function_tag == "latest"
        assert model_endpoint_from_db.spec.function_uri == (
            f"project-1/function-1@{hash_key}"
        )

    def test_latest_link_survives_redeploy(self) -> None:
        """A second deployment first stores the function unversioned again and then versioned with a
        new hash, so the "latest" tag moves twice, and the endpoints must follow it both times."""
        self._store_function()
        model_endpoint = mlrun.common.schemas.ModelEndpoint(
            metadata={"name": "model-endpoint-1", "project": "project-1"},
            spec={"function_name": "function-1", "function_tag": "latest"},
            status={"monitoring_mode": "enabled"},
        )
        uid = self._db.store_model_endpoint(self._db_session, model_endpoint)

        def store_versioned(description: str) -> str:
            function = self._generate_function(
                function_name="function-1", project="project-1"
            )
            function.spec.description = description
            return self._db.store_function(
                self._db_session,
                function.to_dict(),
                "function-1",
                "project-1",
                "latest",
                versioned=True,
            )

        def get_endpoint():
            return self._db.get_model_endpoint(
                self._db_session,
                name="model-endpoint-1",
                project="project-1",
                function_name="function-1",
                function_tag="latest",
            )

        first_hash_key = store_versioned("first deploy")
        assert (
            get_endpoint().spec.function_uri == f"project-1/function-1@{first_hash_key}"
        )

        # second deployment: starts with an unversioned store, which takes the tag back
        self._store_function()
        assert get_endpoint().metadata.uid == uid

        second_hash_key = store_versioned("second deploy")
        assert second_hash_key != first_hash_key
        model_endpoint_from_db = get_endpoint()
        assert model_endpoint_from_db.metadata.uid == uid
        assert model_endpoint_from_db.spec.function_tag == "latest"
        assert model_endpoint_from_db.spec.function_uri == (
            f"project-1/function-1@{second_hash_key}"
        )

    def test_custom_tag_link_survives_versioned_function_store(self) -> None:
        """Endpoints follow a custom function tag the same way as "latest", and moving one tag
        leaves the endpoints created under another tag of the same function untouched."""
        self._store_function(tag="v1")
        self._store_function()
        for endpoint_name, function_tag in (
            ("endpoint-v1", "v1"),
            ("endpoint-latest", "latest"),
        ):
            self._db.store_model_endpoint(
                self._db_session,
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": endpoint_name, "project": "project-1"},
                    spec={"function_name": "function-1", "function_tag": function_tag},
                    status={"monitoring_mode": "enabled"},
                ),
            )

        function = self._generate_function(
            function_name="function-1", project="project-1", tag="v1"
        )
        hash_key = self._db.store_function(
            self._db_session,
            function.to_dict(),
            "function-1",
            "project-1",
            "v1",
            versioned=True,
        )

        endpoint_v1 = self._db.get_model_endpoint(
            self._db_session,
            name="endpoint-v1",
            project="project-1",
            function_name="function-1",
            function_tag="v1",
        )
        assert endpoint_v1.spec.function_uri == f"project-1/function-1@{hash_key}"
        endpoint_latest = self._db.get_model_endpoint(
            self._db_session,
            name="endpoint-latest",
            project="project-1",
            function_name="function-1",
            function_tag="latest",
        )
        assert endpoint_latest.spec.function_uri == (
            "project-1/function-1@unversioned-latest"
        )

    @pytest.mark.parametrize("function_tag", [None, ""])
    def test_latest_link_survives_versioned_function_store_with_default_tag(
        self, function_tag: str | None
    ) -> None:
        """An endpoint stored without a function tag resolves to "latest", so it must follow the "latest" tag too."""
        self._store_function()
        self._db.store_model_endpoint(
            self._db_session,
            mlrun.common.schemas.ModelEndpoint(
                metadata={"name": "endpoint-single", "project": "project-1"},
                spec={"function_name": "function-1", "function_tag": function_tag},
                status={"monitoring_mode": "enabled"},
            ),
        )
        self._db.store_model_endpoints(
            self._db_session,
            [
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": "endpoint-batch", "project": "project-1"},
                    spec={"function_name": "function-1"},
                    status={"monitoring_mode": "enabled"},
                )
            ],
            function_name="function-1",
            function_tag=function_tag,
            project="project-1",
        )

        function = self._generate_function(
            function_name="function-1", project="project-1"
        )
        hash_key = self._db.store_function(
            self._db_session,
            function.to_dict(),
            "function-1",
            "project-1",
            "latest",
            versioned=True,
        )

        for endpoint_name in ("endpoint-single", "endpoint-batch"):
            endpoint = self._db.get_model_endpoint(
                self._db_session,
                name=endpoint_name,
                project="project-1",
                function_name="function-1",
                function_tag="latest",
            )
            assert endpoint.spec.function_uri == f"project-1/function-1@{hash_key}"

    def _store_same_name_endpoints_on_shared_record(
        self, creation_order: tuple[str, str]
    ) -> dict[str, str]:
        """Store identical function content under "v1" and "latest", so both tags point at one versioned record,
        then create an endpoint named "ep" under each tag in the given order. Returns the endpoint uid per tag."""
        function = self._generate_function(
            function_name="function-1", project="project-1"
        )
        hash_keys = {
            self._db.store_function(
                self._db_session,
                function.to_dict(),
                "function-1",
                "project-1",
                tag,
                versioned=True,
            )
            for tag in ("v1", "latest")
        }
        assert len(hash_keys) == 1, "tags are expected to share one function record"
        return {
            function_tag: self._db.store_model_endpoint(
                self._db_session,
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": "ep", "project": "project-1"},
                    spec={"function_name": "function-1", "function_tag": function_tag},
                    status={"monitoring_mode": "enabled"},
                ),
            )
            for function_tag in creation_order
        }

    @pytest.mark.parametrize("creation_order", [("v1", "latest"), ("latest", "v1")])
    def test_get_and_update_use_the_endpoint_of_the_requested_function_tag(
        self, creation_order: tuple[str, str]
    ) -> None:
        uids = self._store_same_name_endpoints_on_shared_record(creation_order)

        for function_tag in ("v1", "latest"):
            endpoint = self._db.get_model_endpoint(
                self._db_session,
                name="ep",
                project="project-1",
                function_name="function-1",
                function_tag=function_tag,
            )
            assert endpoint.metadata.uid == uids[function_tag]
            assert endpoint.spec.function_tag == function_tag

            updated_uid = self._db.update_model_endpoint(
                self._db_session,
                project="project-1",
                name="ep",
                attributes={"state": "ready"},
                function_name="function-1",
                function_tag=function_tag,
            )
            assert updated_uid == uids[function_tag]

    @pytest.mark.parametrize("creation_order", [("v1", "latest"), ("latest", "v1")])
    def test_delete_removes_only_endpoints_of_the_requested_function_tag(
        self, creation_order: tuple[str, str]
    ) -> None:
        uids = self._store_same_name_endpoints_on_shared_record(creation_order)

        self._db.delete_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            function_name="function-1",
            function_tag="v1",
            uid="*",
        )

        remaining = self._db.list_model_endpoints(
            self._db_session, project="project-1", names=["ep"]
        )
        assert [endpoint.metadata.uid for endpoint in remaining.endpoints] == [
            uids["latest"]
        ]

    @pytest.mark.parametrize("creation_order", [("v1", "latest"), ("latest", "v1")])
    def test_list_by_function_tag_returns_only_endpoints_of_that_function_tag(
        self, creation_order: tuple[str, str]
    ) -> None:
        """The delete flow lists the endpoints by function tag to collect the uids whose monitoring data is cleaned."""
        uids = self._store_same_name_endpoints_on_shared_record(creation_order)

        for function_tag in ("v1", "latest"):
            endpoints = self._db.list_model_endpoints(
                self._db_session,
                project="project-1",
                names=["ep"],
                function_name="function-1",
                function_tag=function_tag,
            )
            assert [endpoint.metadata.uid for endpoint in endpoints.endpoints] == [
                uids[function_tag]
            ]
            assert [endpoint.spec.function_tag for endpoint in endpoints.endpoints] == [
                function_tag
            ]

    @pytest.mark.parametrize("creation_order", [("v1", "latest"), ("latest", "v1")])
    @pytest.mark.parametrize("latest_only", [False, True])
    def test_list_by_function_tag_only_returns_only_endpoints_of_that_function_tag(
        self, creation_order: tuple[str, str], latest_only: bool
    ) -> None:
        """Listing by function tag without a function name must not return the endpoints of the other tag."""
        uids = self._store_same_name_endpoints_on_shared_record(creation_order)

        for function_tag in ("v1", "latest"):
            endpoints = self._db.list_model_endpoints(
                self._db_session,
                project="project-1",
                names=["ep"],
                function_tag=function_tag,
                latest_only=latest_only,
            )
            assert [endpoint.metadata.uid for endpoint in endpoints.endpoints] == [
                uids[function_tag]
            ]

    @pytest.mark.parametrize("creation_order", [("v1", "latest"), ("latest", "v1")])
    def test_latest_endpoints_dict_is_keyed_by_the_requested_function_tag(
        self, creation_order: tuple[str, str]
    ) -> None:
        """The deploy flow reuses the uid of an existing endpoint (INPLACE) by looking up the key
        "<project>-<function name>-<function tag>-<endpoint name>" of this dict."""
        uids = self._store_same_name_endpoints_on_shared_record(creation_order)

        for function_tag in ("v1", "latest"):
            endpoints_dict = self._db.list_model_endpoints(
                self._db_session,
                project="project-1",
                function_name="function-1",
                function_tag=function_tag,
                latest_only=True,
                as_dict=True,
            )
            assert endpoints_dict == {
                f"project-1-function-1-{function_tag}-ep": uids[function_tag]
            }

    @pytest.mark.parametrize("endpoint_tag", ["v1", "latest"])
    def test_latest_endpoints_dict_keys_a_fallback_endpoint_by_its_own_function_tag(
        self, endpoint_tag: str
    ) -> None:
        """An endpoint found through the function record of another tag must not be keyed by the requested tag,
        otherwise an INPLACE deploy of the requested tag would reuse an endpoint that belongs to another tag."""
        uids = self._store_same_name_endpoints_on_shared_record((endpoint_tag,))
        requested_tag = "latest" if endpoint_tag == "v1" else "v1"

        endpoints_dict = self._db.list_model_endpoints(
            self._db_session,
            project="project-1",
            function_name="function-1",
            function_tag=requested_tag,
            latest_only=True,
            as_dict=True,
        )

        assert endpoints_dict == {
            f"project-1-function-1-{endpoint_tag}-ep": uids[endpoint_tag]
        }

    @pytest.mark.parametrize("endpoint_tag", ["v1", "latest"])
    def test_get_update_and_list_fall_back_to_the_endpoint_of_another_tag_of_the_function_record(
        self, endpoint_tag: str
    ) -> None:
        """When the requested function tag has no endpoint of its own, the endpoint of another tag that points to
        the same function record is still found through the function record, as it was before the tag filter."""
        uids = self._store_same_name_endpoints_on_shared_record((endpoint_tag,))
        requested_tag = "latest" if endpoint_tag == "v1" else "v1"

        endpoint = self._db.get_model_endpoint(
            self._db_session,
            name="ep",
            project="project-1",
            function_name="function-1",
            function_tag=requested_tag,
        )
        assert endpoint.metadata.uid == uids[endpoint_tag]
        assert (
            self._db.update_model_endpoint(
                self._db_session,
                project="project-1",
                name="ep",
                attributes={"state": "ready"},
                function_name="function-1",
                function_tag=requested_tag,
            )
            == uids[endpoint_tag]
        )
        for function_name in ("function-1", None):
            endpoints = self._db.list_model_endpoints(
                self._db_session,
                project="project-1",
                names=["ep"],
                function_name=function_name,
                function_tag=requested_tag,
            )
            assert [endpoint.metadata.uid for endpoint in endpoints.endpoints] == [
                uids[endpoint_tag]
            ]

    def test_delete_by_function_tag_only_keeps_endpoints_of_other_function_tags(
        self,
    ) -> None:
        """Without a function name, the function tag must still be matched against the function each endpoint is
        linked to, and not against any function in the DB that carries the tag."""
        shared_record_uids = self._store_same_name_endpoints_on_shared_record(
            ("v1", "latest")
        )
        uids = {}
        for function_name, function_tag in (
            ("function-2", "v1"),
            ("function-3", "latest"),
        ):
            self._db.store_function(
                self._db_session,
                self._generate_function(
                    function_name=function_name, project="project-1"
                ).to_dict(),
                function_name,
                "project-1",
                function_tag,
                versioned=True,
            )
            uids[function_name] = self._db.store_model_endpoint(
                self._db_session,
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": "ep", "project": "project-1"},
                    spec={"function_name": function_name, "function_tag": function_tag},
                    status={"monitoring_mode": "enabled"},
                ),
            )

        self._db.delete_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            function_tag="v1",
            uid="*",
        )

        remaining = self._db.list_model_endpoints(
            self._db_session, project="project-1", names=["ep"]
        )
        assert {endpoint.metadata.uid for endpoint in remaining.endpoints} == {
            shared_record_uids["latest"],
            uids["function-3"],
        }

    @pytest.mark.parametrize("endpoint_tag", ["v1", "latest"])
    def test_delete_falls_back_to_the_endpoint_of_another_tag_of_the_function_record(
        self, endpoint_tag: str
    ) -> None:
        self._store_same_name_endpoints_on_shared_record((endpoint_tag,))
        requested_tag = "latest" if endpoint_tag == "v1" else "v1"

        self._db.delete_model_endpoint(
            self._db_session,
            project="project-1",
            name="ep",
            function_name="function-1",
            function_tag=requested_tag,
            uid="*",
        )

        remaining = self._db.list_model_endpoints(
            self._db_session, project="project-1", names=["ep"]
        )
        assert remaining.endpoints == []

    def test_endpoint_relink_locks_the_function_tag_holder(self) -> None:
        """Concurrent stores of the same function tag must be serialized on the tag holder, otherwise a store that
        read the previous holder finds no endpoints left to move and then moves the tag, orphaning the endpoints."""
        self._store_function()
        self._db.store_model_endpoint(
            self._db_session,
            mlrun.common.schemas.ModelEndpoint(
                metadata={"name": "model-endpoint-1", "project": "project-1"},
                spec={"function_name": "function-1", "function_tag": "latest"},
                status={"monitoring_mode": "enabled"},
            ),
        )
        function = self._generate_function(
            function_name="function-1", project="project-1"
        )
        function.spec.description = "changed"

        with unittest.mock.patch.object(
            sqlalchemy.orm.Query,
            "with_for_update",
            autospec=True,
            side_effect=sqlalchemy.orm.Query.with_for_update,
        ) as with_for_update:
            self._db.store_function(
                self._db_session,
                function.to_dict(),
                "function-1",
                "project-1",
                "latest",
                versioned=True,
            )

        with_for_update.assert_called()

    @pytest.mark.parametrize("failing_query", ["tag_holder", "endpoint_ids"])
    def test_failed_endpoint_relink_select_rolls_back_session(
        self, failing_query: str
    ) -> None:
        """A DB error in one of the selects of the re-link (not only in its update) must roll the session back,
        since on PostgreSQL the transaction stays aborted and the retry of store_function would reuse it."""
        self._store_function()
        self._db.store_model_endpoint(
            self._db_session,
            mlrun.common.schemas.ModelEndpoint(
                metadata={"name": "model-endpoint-1", "project": "project-1"},
                spec={"function_name": "function-1", "function_tag": "latest"},
                status={"monitoring_mode": "enabled"},
            ),
        )
        function = self._generate_function(
            function_name="function-1", project="project-1"
        )
        function.spec.description = "changed"
        error = sqlalchemy.exc.OperationalError("select", {}, Exception())

        original_one_or_none = sqlalchemy.orm.Query.one_or_none
        original_iter = sqlalchemy.orm.Query.__iter__

        def one_or_none(query):
            if failing_query == "tag_holder" and query._for_update_arg is not None:
                raise error
            return original_one_or_none(query)

        def iterate(query):
            description = query.column_descriptions[0]
            if (
                failing_query == "endpoint_ids"
                and description["entity"] is ModelEndpoint
                and description["name"] == "id"
            ):
                raise error
            return original_iter(query)

        with (
            unittest.mock.patch.object(
                sqlalchemy.orm.Query, "one_or_none", one_or_none
            ),
            unittest.mock.patch.object(sqlalchemy.orm.Query, "__iter__", iterate),
            unittest.mock.patch.object(
                self._db_session, "rollback", wraps=self._db_session.rollback
            ) as rollback,
            pytest.raises(sqlalchemy.exc.OperationalError),
        ):
            self._db.store_function(
                self._db_session,
                function.to_dict(),
                "function-1",
                "project-1",
                "latest",
                versioned=True,
            )

        rollback.assert_called_once()

    def test_failed_endpoint_relink_rolls_back_session(self) -> None:
        """A DB error while re-linking endpoints must roll the session back, so that the retry of
        store_function runs on a clean session."""
        self._store_function()
        self._db.store_model_endpoint(
            self._db_session,
            mlrun.common.schemas.ModelEndpoint(
                metadata={"name": "model-endpoint-1", "project": "project-1"},
                spec={"function_name": "function-1", "function_tag": "latest"},
                status={"monitoring_mode": "enabled"},
            ),
        )
        function = self._generate_function(
            function_name="function-1", project="project-1"
        )

        with (
            unittest.mock.patch.object(
                sqlalchemy.orm.Query,
                "update",
                side_effect=sqlalchemy.exc.OperationalError("update", {}, Exception()),
            ),
            unittest.mock.patch.object(
                self._db_session, "rollback", wraps=self._db_session.rollback
            ) as rollback,
            pytest.raises(sqlalchemy.exc.OperationalError),
        ):
            self._db.store_function(
                self._db_session,
                function.to_dict(),
                "function-1",
                "project-1",
                "latest",
                versioned=True,
            )

        rollback.assert_called_once()

    def test_function_tag_move_ignores_tag_with_same_suffix(self) -> None:
        """Tags "v1" and "function-1-v1" of one function share a versioned record, and the endpoint tag object name
        of the second tag also ends with "-function-1-v1". Moving "v1" must not re-link that endpoint."""
        function = self._generate_function(
            function_name="function-1", project="project-1", tag="v1"
        )
        hash_keys = {
            self._db.store_function(
                self._db_session,
                function.to_dict(),
                "function-1",
                "project-1",
                tag,
                versioned=True,
            )
            for tag in ("v1", "function-1-v1")
        }
        assert len(hash_keys) == 1, "tags are expected to share one function record"
        (shared_hash_key,) = hash_keys
        for endpoint_name, function_tag in (("ep-a", "v1"), ("ep-b", "function-1-v1")):
            self._db.store_model_endpoint(
                self._db_session,
                mlrun.common.schemas.ModelEndpoint(
                    metadata={"name": endpoint_name, "project": "project-1"},
                    spec={"function_name": "function-1", "function_tag": function_tag},
                    status={"monitoring_mode": "enabled"},
                ),
            )

        function.spec.description = "changed"
        new_hash_key = self._db.store_function(
            self._db_session,
            function.to_dict(),
            "function-1",
            "project-1",
            "v1",
            versioned=True,
        )
        assert new_hash_key != shared_hash_key

        endpoint_a = self._db.get_model_endpoint(
            self._db_session,
            name="ep-a",
            project="project-1",
            function_name="function-1",
            function_tag="v1",
        )
        assert endpoint_a.spec.function_uri == f"project-1/function-1@{new_hash_key}"
        endpoint_b = self._db.get_model_endpoint(
            self._db_session,
            name="ep-b",
            project="project-1",
            function_name="function-1",
            function_tag="function-1-v1",
        )
        assert endpoint_b.spec.function_uri == f"project-1/function-1@{shared_hash_key}"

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
        assert self._db_session.query(ModelEndpoint.Tag).count() == 1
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

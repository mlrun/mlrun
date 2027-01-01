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
import functools
from typing import Union

import sqlalchemy.orm

import mlrun.common.constants
import mlrun.common.formatters
import mlrun.common.helpers
import mlrun.common.schemas
import mlrun.common.types
import mlrun.config
import mlrun.errors
import mlrun.utils.singleton

import framework.api.utils
import framework.utils.singletons.db
import services.api.runtime_handlers


class Functions(
    metaclass=mlrun.utils.singleton.Singleton,
):
    def store_function(
        self,
        db_session: sqlalchemy.orm.Session,
        function: dict,
        name: str,
        project: str | None = None,
        tag: str = "",
        versioned: bool = False,
        auth_info: mlrun.common.schemas.AuthInfo = None,
        relink_model_endpoints: bool = False,
    ) -> str:
        get_existing_function = functools.partial(
            self.get_function,
            db_session,
            name=name,
            project=project,
            tag=tag
            or mlrun.utils.get_in(function, "metadata.tag")
            or mlrun.common.constants.RESERVED_TAG_NAME_LATEST,
        )
        if auth_info:
            function_obj = mlrun.new_function(
                name=name, project=project, runtime=function, tag=tag
            )
            # not raising exception if no access key was provided as the store of the function can be part of
            # intermediate steps or temporary objects which might not be executed at any phase and therefore we don't
            # want to enrich if user didn't requested.
            # (The way user will request to generate is by passing $generate in the metadata.credentials.access_key)
            framework.api.utils.apply_enrichment_and_validation_on_function(
                function=function_obj,
                auth_info=auth_info,
                allow_empty_access_key=True,
                perform_auto_mount=False,
                ensure_security_context=False,
                get_existing_function=get_existing_function,
            )
            function = function_obj.to_dict()
        else:
            framework.api.utils.validate_function_labels(
                function, get_existing_function
            )

        return framework.utils.singletons.db.get_db().store_function(
            session=db_session,
            function=function,
            name=name,
            project=project,
            tag=tag,
            versioned=versioned,
            relink_model_endpoints=relink_model_endpoints,
        )

    def get_function(
        self,
        db_session: sqlalchemy.orm.Session,
        name: str,
        project: str | None = None,
        tag: str = "",
        hash_key: str = "",
        format_: str | None = None,
    ) -> dict:
        return framework.utils.singletons.db.get_db().get_function(
            db_session,
            name=name,
            project=project,
            tag=tag,
            hash_key=hash_key,
            format_=format_,
        )

    def delete_function(
        self,
        db_session: sqlalchemy.orm.Session,
        project: str,
        name: str,
    ):
        return framework.utils.singletons.db.get_db().delete_function(
            db_session, project, name
        )

    def list_functions(
        self,
        db_session: sqlalchemy.orm.Session,
        project: Union[str, list[str]] | None = None,
        name: str | None = None,
        tag: str | None = None,
        kind: str | None = None,
        labels: list[str] | None = None,
        states: list[str] | None = None,
        hash_key: str | None = None,
        offset: int | None = None,
        limit: int | None = None,
        format_: mlrun.common.formatters.FunctionFormat = None,
        since: datetime.datetime | None = None,
        until: datetime.datetime | None = None,
    ) -> list:
        if labels is None:
            labels = []
        return framework.utils.singletons.db.get_db().list_functions(
            session=db_session,
            name=name,
            project=project,
            tag=tag,
            kind=kind,
            labels=labels,
            states=states or None,
            hash_key=hash_key,
            format_=format_,
            since=since,
            until=until,
            offset=offset,
            limit=limit,
        )

    def get_function_status(
        self,
        kind,
        selector,
    ):
        resource = services.api.runtime_handlers.runtime_resources_map.get(kind)
        if "status" not in resource:
            raise mlrun.errors.MLRunBadRequestError(
                reason="Runtime error: 'status' not supported by this runtime"
            )

        return resource["status"](selector)

    def start_function(self, function, client_version=None, client_python_version=None):
        resource = services.api.runtime_handlers.runtime_resources_map.get(
            function.kind
        )
        if "start" not in resource:
            raise mlrun.errors.MLRunBadRequestError(
                reason="Runtime error: 'start' not supported by this runtime"
            )

        resource["start"](
            function,
            client_version=client_version,
            client_python_version=client_python_version,
        )
        function.save(versioned=False)

    def update_function(
        self,
        db_session: sqlalchemy.orm.Session,
        function,
        project,
        updates: dict,
    ):
        return framework.utils.singletons.db.get_db().update_function(
            session=db_session,
            name=function["metadata"]["name"],
            tag=function["metadata"]["tag"],
            hash_key=function.get("metadata", {}).get("hash"),
            project=project,
            updates=updates,
        )

    def add_function_external_invocation_url(
        self,
        db_session: sqlalchemy.orm.Session,
        function_uri: str,
        project: str,
        invocation_url: str,
    ):
        _, function_name, tag, hash_key = (
            mlrun.common.helpers.parse_versioned_object_uri(function_uri)
        )
        framework.utils.singletons.db.get_db().update_function_external_invocation_url(
            session=db_session,
            name=function_name,
            url=invocation_url,
            project=project,
            tag=tag,
            hash_key=hash_key,
            operation=mlrun.common.types.Operation.ADD,
        )

    def delete_function_external_invocation_url(
        self,
        db_session: sqlalchemy.orm.Session,
        function_uri: str,
        project: str,
        invocation_url: str,
    ):
        _, function_name, tag, hash_key = (
            mlrun.common.helpers.parse_versioned_object_uri(function_uri)
        )
        framework.utils.singletons.db.get_db().update_function_external_invocation_url(
            session=db_session,
            name=function_name,
            url=invocation_url,
            project=project,
            tag=tag,
            hash_key=hash_key,
            operation=mlrun.common.types.Operation.REMOVE,
        )

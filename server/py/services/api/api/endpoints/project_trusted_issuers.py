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

from http import HTTPStatus

import fastapi
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

import mlrun.common.schemas
import mlrun.errors

import framework.api.deps
import framework.utils.auth.verifier
import framework.utils.singletons.project_member
import services.api.crud

router = fastapi.APIRouter()


@router.post(
    "/projects/{project}/trusted-issuers", status_code=HTTPStatus.CREATED.value
)
async def store_trusted_issuer(
    project: str,
    issuer: mlrun.common.schemas.TrustedIssuer,
    auth_info: mlrun.common.schemas.AuthInfo = fastapi.Depends(
        framework.api.deps.authenticate_request
    ),
    db_session: Session = fastapi.Depends(framework.api.deps.get_db_session),
):
    await _ensure_project_and_permissions(
        db_session,
        project,
        mlrun.common.schemas.AuthorizationAction.store,
        auth_info,
    )
    await run_in_threadpool(
        services.api.crud.TrustedIssuers().store_trusted_issuer, project, issuer
    )
    return fastapi.Response(status_code=HTTPStatus.CREATED.value)


@router.get(
    "/projects/{project}/trusted-issuers",
    response_model=list[mlrun.common.schemas.TrustedIssuer],
)
async def list_trusted_issuers(
    project: str,
    auth_info: mlrun.common.schemas.AuthInfo = fastapi.Depends(
        framework.api.deps.authenticate_request
    ),
    db_session: Session = fastapi.Depends(framework.api.deps.get_db_session),
):
    has_full_access = await _ensure_project_and_permissions(
        db_session,
        project,
        mlrun.common.schemas.AuthorizationAction.read,
        auth_info,
        raise_on_forbidden=False,
    )
    return await run_in_threadpool(
        services.api.crud.TrustedIssuers().list_trusted_issuers,
        project,
        full_access=has_full_access,
    )


@router.get(
    "/projects/{project}/trusted-issuers/{name}",
    response_model=mlrun.common.schemas.TrustedIssuer,
)
async def get_trusted_issuer(
    project: str,
    name: str,
    auth_info: mlrun.common.schemas.AuthInfo = fastapi.Depends(
        framework.api.deps.authenticate_request
    ),
    db_session: Session = fastapi.Depends(framework.api.deps.get_db_session),
):
    has_full_access = await _ensure_project_and_permissions(
        db_session,
        project,
        mlrun.common.schemas.AuthorizationAction.read,
        auth_info,
        raise_on_forbidden=False,
    )
    return await run_in_threadpool(
        services.api.crud.TrustedIssuers().get_trusted_issuer,
        project,
        name,
        full_access=has_full_access,
    )


@router.delete(
    "/projects/{project}/trusted-issuers/{name}",
    status_code=HTTPStatus.NO_CONTENT.value,
)
async def delete_trusted_issuer(
    project: str,
    name: str,
    auth_info: mlrun.common.schemas.AuthInfo = fastapi.Depends(
        framework.api.deps.authenticate_request
    ),
    db_session: Session = fastapi.Depends(framework.api.deps.get_db_session),
):
    await _ensure_project_and_permissions(
        db_session,
        project,
        mlrun.common.schemas.AuthorizationAction.delete,
        auth_info,
    )
    await services.api.crud.TrustedIssuers().verify_issuer_not_in_use(
        project, name, auth_info
    )
    await run_in_threadpool(
        services.api.crud.TrustedIssuers().delete_trusted_issuer, project, name
    )
    return fastapi.Response(status_code=HTTPStatus.NO_CONTENT.value)


async def _ensure_project_and_permissions(
    db_session: Session,
    project: str,
    action: mlrun.common.schemas.AuthorizationAction,
    auth_info: mlrun.common.schemas.AuthInfo,
    raise_on_forbidden: bool = True,
) -> bool:
    """
    Without ``raise_on_forbidden`` a caller lacking the trusted-issuer permission gets False instead of an error,
    as long as it has project read: any project reader may read, but only a permitted caller gets the full issuers.
    """
    # ensure_project returns 404 for a missing project and populates the OPA owner cache,
    # same as the project secrets endpoints.
    await run_in_threadpool(
        framework.utils.singletons.project_member.get_project_member().ensure_project,
        db_session,
        project,
        auth_info=auth_info,
    )
    verifier = framework.utils.auth.verifier.AuthVerifier()
    if not raise_on_forbidden:
        await verifier.query_project_permissions(
            project, mlrun.common.schemas.AuthorizationAction.read, auth_info
        )
    return await verifier.query_project_resource_permissions(
        mlrun.common.schemas.AuthorizationResourceTypes.trusted_issuer,
        project,
        "",
        action,
        auth_info,
        raise_on_forbidden=raise_on_forbidden,
        resource_namespace=mlrun.common.schemas.AuthorizationResourceNamespace.common,
    )

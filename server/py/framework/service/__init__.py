# Copyright 2024 Iguazio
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
import contextlib
import http
import traceback
import typing
from abc import ABC, abstractmethod

import anyio
import anyio.lowlevel
import anyio.to_thread
import fastapi
import fastapi.exception_handlers
import semver
from dependency_injector import containers, providers

import mlrun.common.schemas
import mlrun.errors
import mlrun.utils
import mlrun.utils.version
from mlrun import mlconf

import framework.api.responses
import framework.api.utils
import framework.db.session
import framework.middlewares
import framework.utils.clients.chief
import framework.utils.clients.messaging
import framework.utils.pagination
import framework.utils.periodic
import framework.utils.singletons.db
import framework.utils.telemetry.rest_metrics


class Service(ABC):
    def __init__(self):
        self.service_name = mlconf.services.service_name
        self.service_prefix = f"/{self.service_name}"
        self.base_versioned_service_prefix = f"{self.service_prefix}/v1"
        self.v2_service_prefix = f"{self.service_prefix}/v2"
        self.app: fastapi.FastAPI | None = None
        self._logger = mlrun.utils.logger.get_child(self.service_name)
        self._mounted_services: list[Service] = []
        self._messaging_client = framework.utils.clients.messaging.Client()
        self._paginated_methods: list[tuple[typing.Callable, str]] = []

    def initialize(self, mounts: list | None = None):
        self._logger.info("Initializing service", service_name=self.service_name)
        self._initialize_app()
        self._register_routes()
        self._mount_services(mounts)
        self._add_middlewares()
        self._add_exception_handlers()
        self._ensure_paginated_methods()

    async def move_service_to_online(self):
        self._logger.info("Moving service to online", service_name=self.service_name)
        await framework.db.session.run_async_function_with_new_db_session(
            self._sync_system_metadata
        )
        await self._move_service_to_online()

    # https://fastapi.tiangolo.com/advanced/events/
    @contextlib.asynccontextmanager
    async def lifespan(self, app_: fastapi.FastAPI):
        # set up the top-level service only then the mounted services
        await self._setup_service()
        await asyncio.gather(
            *[service._setup_mounted_service() for service in self._mounted_services]
        )

        # Let the service run
        yield

        teardown_tasks = [self._teardown_service()] + [
            service._teardown_service(mounted=True)
            for service in self._mounted_services
        ]
        await asyncio.gather(*teardown_tasks)

    async def handle_request(
        self,
        path,
        request: fastapi.Request,
        *args,
        **kwargs,
    ):
        callback = getattr(self, path, None)
        if callback is None:
            return await self._base_handler(request, *args, **kwargs)
        return await callback(
            request,
            *args,
            **kwargs,
        )

    def is_forwarded_request(self, request: fastapi.Request) -> bool:
        """
        Determines whether the incoming request should be forwarded to another service.

        :param request: The incoming FastAPI request.
        :return: `True` if the request should be forwarded to another service, otherwise `False`.
        """

        # let non-api requests pass through
        if request.url.path.startswith(
            self.service_prefix
        ) and not request.url.path.startswith("/api/"):
            return False
        return self._messaging_client.is_forwarded_request(request)

    @abstractmethod
    async def _move_service_to_online(self):
        pass

    def _mount_services(self, mounts: list | None = None):
        if not mounts:
            return

        self._mounted_services = mounts
        for service in self._mounted_services:
            service.initialize()
            self.app.mount("/", service.app)

    async def _move_mounted_services_to_online(self):
        if not self._mounted_services:
            return

        tasks = [service.move_service_to_online() for service in self._mounted_services]
        await asyncio.gather(*tasks)

    @abstractmethod
    def _register_routes(self):
        pass

    def _initialize_app(self):
        # Initializes fastAPI app - each service register the routers they implement
        # API gateway registers all routers, alerts service registers alert router
        self.app = fastapi.FastAPI(
            title="MLRun",  # TODO: configure
            description="Machine Learning automation and tracking",  # TODO: configure
            version=mlconf.version,
            debug=mlconf.httpdb.debug,
            openapi_url=f"{self.service_prefix}/openapi.json",
            docs_url=f"{self.service_prefix}/docs",
            redoc_url=f"{self.service_prefix}/redoc",
            default_response_class=framework.api.responses.JSONResponse,
            lifespan=self.lifespan,
        )
        self.app.state.mlrun_service_name = self.service_name
        self.app.state.mlrun_service = self
        self._add_swagger_authorization()

    def _add_swagger_authorization(self):
        """
        Add authorization header support to Swagger UI.
        This allows users to add a custom authorization header in the Swagger UI.
        """

        def custom_openapi():
            if self.app.openapi_schema:
                return self.app.openapi_schema
            from fastapi.openapi.utils import get_openapi

            openapi_schema = get_openapi(
                title=self.app.title,
                version=self.app.version,
                description=self.app.description,
                routes=self.app.routes,
            )
            openapi_schema.setdefault("components", {})

            # Add security scheme for authorization header
            # This makes the "Authorize" button appear in Swagger UI
            openapi_schema["components"].setdefault("securitySchemes", {})
            openapi_schema["components"]["securitySchemes"]["Authorization"] = {
                "type": "apiKey",
                "in": "header",
                "name": "Authorization",
                "description": "Enter your authorization header token. Example: Bearer <token>",
            }
            # Add security requirement at root level to make it available globally
            # Empty array [] means the security is optional (not required)
            # This allows Swagger UI to attach the header to requests when user authorizes,
            # but won't interfere with cookie-based authentication when user doesn't authorize
            openapi_schema.setdefault("security", [])
            auth_security = {"Authorization": []}
            if auth_security not in openapi_schema["security"]:
                openapi_schema["security"].append(auth_security)
            self.app.openapi_schema = openapi_schema
            return self.app.openapi_schema

        self.app.openapi = custom_openapi

    @staticmethod
    def _rest_metrics_configured() -> bool:
        return (
            mlrun.mlconf.telemetry.enabled
            and mlrun.mlconf.telemetry.rest_metrics.enabled
            and mlrun.mlconf.telemetry.otlp_endpoint
        )

    async def _setup_service(self):
        """
        This method is called when the service is starting up.
        """
        self._logger.info(
            "Setting up service",
            config=mlconf.dump_yaml(),
            version=mlrun.utils.version.Version().get(),
            service_name=self.service_name,
        )

        # Set the default thread limiter to the max workers config according to:
        # https://github.com/fastapi/fastapi/issues/4221
        anyio.lowlevel.RunVar("_default_thread_limiter").set(
            anyio.CapacityLimiter(int(mlconf.httpdb.max_workers))
        )
        self._logger.info(
            "Service default thread limiter set",
            max_workers=anyio.to_thread.current_default_thread_limiter().total_tokens,
        )

        await mlrun.utils.run_in_threadpool(framework.utils.singletons.db.initialize_db)

        if self._rest_metrics_configured():
            # Per-REST-call metrics run on every replica (chief + workers + alerts),
            # so init lives in the shared setup path (no-op when telemetry is off).
            framework.utils.telemetry.rest_metrics.init(service_name=self.service_name)

        await self._custom_setup_service()

        if (
            mlconf.httpdb.clusterization.worker.sync_with_chief.mode
            == mlrun.common.schemas.WaitForChiefToReachOnlineStateFeatureFlag.enabled
            and mlconf.httpdb.clusterization.role
            == mlrun.common.schemas.ClusterizationRole.worker
        ):
            # in the background, wait for chief to reach online state
            self._start_chief_clusterization_spec_sync_loop()

        # below logic must be relevant for chief only
        # as at this point the worker is not yet online (the condition below is for chief only)
        # and this means not all data / schemas are ready yet on worker level.

        # relevant for chief only. workers will not reach this point as they
        # are waiting for chief to reach online state.
        if mlconf.httpdb.state == mlrun.common.schemas.APIStates.online:
            await self.move_service_to_online()

    async def _setup_mounted_service(self):
        await self._custom_setup_service()

    async def _custom_setup_service(self):
        pass

    async def _teardown_service(self, mounted: bool = False):
        await self._custom_teardown_service()
        if not mounted:
            framework.utils.periodic.cancel_all_periodic_functions()

        if self._rest_metrics_configured():
            await mlrun.utils.run_in_threadpool(
                framework.utils.telemetry.rest_metrics.shutdown
            )

    async def _custom_teardown_service(self):
        pass

    def _add_middlewares(self):
        # middlewares, order matter
        # added first, so it ends up innermost (closest to the router) once the stack is built,
        # normalizing the request right before FastAPI's body parsing.
        self.app.add_middleware(
            framework.middlewares.EnsureJSONContentTypeMiddleware,
        )
        self.app.add_middleware(
            framework.middlewares.EnsureBackendVersionMiddleware,
            backend_version=mlconf.version,
        )
        self.app.add_middleware(
            framework.middlewares.UiClearCacheMiddleware, backend_version=mlconf.version
        )
        self.app.add_middleware(
            framework.middlewares.RequestLoggerMiddleware, logger=self._logger
        )
        if self._rest_metrics_configured():
            self.app.add_middleware(framework.middlewares.RestMetricsMiddleware)

    def _add_exception_handlers(self):
        self.app.add_exception_handler(Exception, self._generic_error_handler)
        self.app.add_exception_handler(
            mlrun.errors.MLRunHTTPStatusError, self._http_status_error_handler
        )

    async def _generic_error_handler(self, request: fastapi.Request, exc: Exception):
        error_message = repr(exc)
        return await fastapi.exception_handlers.http_exception_handler(
            # we have no specific knowledge on what was the exception and what status code fits so we simply use 500
            # This handler is mainly to put the error message in the right place in the body so the client will be able
            # to show it
            request,
            fastapi.HTTPException(status_code=500, detail=error_message),
        )

    async def _http_status_error_handler(
        self, request: fastapi.Request, exc: mlrun.errors.MLRunHTTPStatusError
    ):
        request_id = None

        # request might not have request id when the error is raised before the request id is set on middleware
        if hasattr(request.state, "request_id"):
            request_id = request.state.request_id
        status_code = exc.response.status_code
        error_message = repr(exc)
        log_message = "Request handling returned error status"

        if isinstance(exc, mlrun.errors.EXPECTED_ERRORS):
            self._logger.debug(
                log_message,
                error_message=error_message,
                status_code=status_code,
                request_id=request_id,
            )
        else:
            self._logger.warning(
                log_message,
                error_message=error_message,
                status_code=status_code,
                traceback=traceback.format_exc(),
                request_id=request_id,
            )

        return await fastapi.exception_handlers.http_exception_handler(
            request,
            fastapi.HTTPException(status_code=status_code, detail=error_message),
        )

    async def _base_handler(
        self,
        request: fastapi.Request,
        *args,
        **kwargs,
    ):
        framework.api.utils.log_and_raise(
            http.HTTPStatus.NOT_IMPLEMENTED.value,
            reason="Handler not implemented for request",
            request_url=request.url,
        )

    async def _start_periodic_functions(self):
        pass

    def _start_chief_clusterization_spec_sync_loop(self):
        # put it here first, because we need to set it before the periodic function starts
        # so the worker will be aligned with the chief state
        mlconf.httpdb.state = mlrun.common.schemas.APIStates.waiting_for_chief

        interval = int(mlconf.httpdb.clusterization.worker.sync_with_chief.interval)
        if interval > 0:
            self._logger.info(
                "Starting chief clusterization spec sync loop", interval=interval
            )
            framework.utils.periodic.run_function_periodically(
                interval,
                self._synchronize_with_chief_clusterization_spec.__name__,
                False,
                self._synchronize_with_chief_clusterization_spec,
            )

    async def _synchronize_with_chief_clusterization_spec(
        self,
    ):
        # sanity
        # if we are still in the periodic function and the worker has reached the terminal state, then cancel it
        if mlconf.httpdb.state in mlrun.common.schemas.APIStates.terminal_states():
            self._logger.debug(
                "Worker reached terminal state, canceling periodic function",
                state=mlconf.httpdb.state,
            )
            framework.utils.periodic.cancel_periodic_function(
                self._synchronize_with_chief_clusterization_spec.__name__
            )

        try:
            chief_client = framework.utils.clients.chief.Client()
            clusterization_spec = await chief_client.get_clusterization_spec(
                return_fastapi_response=False, raise_on_failure=True
            )
            await self._align_worker_state_with_chief_state(clusterization_spec)
        except Exception as exc:
            self._logger.debug(
                "Failed receiving clusterization spec",
                exc=mlrun.errors.err_to_str(exc),
                traceback=traceback.format_exc(),
            )

    async def _align_worker_state_with_chief_state(
        self,
        clusterization_spec: mlrun.common.schemas.ClusterizationSpec,
    ):
        # if clusterization_spec has different version (take out unstable)
        # deny the response as it may come from an older, stable chief
        worker_version = semver.version.Version.parse(
            mlrun.utils.version.Version().get()["version"]
        )
        chief_version = semver.version.Version.parse(clusterization_spec.chief_version)
        unstable_chief = chief_version.build == "unstable"
        unstable_worker = worker_version.build == "unstable"
        chief_worker_mismatch_version = (
            not (unstable_chief or unstable_worker) and worker_version != chief_version
        )

        if (
            chief_worker_mismatch_version
            and not mlconf.httpdb.clusterization.worker.sync_with_chief.allow_version_mismatch
        ):
            self._logger.warning(
                "Chief version is different than worker version, denying response",
                chief_version=chief_version,
                worker_version=worker_version,
            )
            return

        chief_state = clusterization_spec.chief_api_state
        if not chief_state:
            self._logger.warning("Chief did not return any state")
            return

        if chief_state not in mlrun.common.schemas.APIStates.terminal_states():
            self._logger.debug(
                "Chief did not reach online state yet, will retry after sync interval",
                interval=mlconf.httpdb.clusterization.worker.sync_with_chief.interval,
                chief_state=chief_state,
            )
            # we want the worker to be aligned with chief state
            mlconf.httpdb.state = chief_state
            return

        if chief_state == mlrun.common.schemas.APIStates.online:
            self._logger.info(
                "Chief reached online state",
                service_name=self.service_name,
            )
            await self.move_service_to_online()
            self._logger.info(
                "Service state reached online", service_name=self.service_name
            )

        else:
            self._logger.info(
                "Chief state is terminal, canceling periodic chief clusterization spec pulling",
                state=mlconf.httpdb.state,
                service_name=self.service_name,
            )

        mlconf.httpdb.state = chief_state
        self._logger.info("Worker state aligned with chief state", state=chief_state)
        # if reached terminal state we cancel the periodic function
        # assumption: we can't get out of a terminal api state, so no need to continue pulling when reached one
        framework.utils.periodic.cancel_periodic_function(
            self._synchronize_with_chief_clusterization_spec.__name__
        )

    def _ensure_paginated_methods(self):
        for cls, method in self._resolve_paginated_methods():
            framework.utils.pagination.PaginatedMethods.add_method(
                getattr(cls(), method)
            )

    def _resolve_paginated_methods(
        self,
    ) -> typing.Generator[tuple[typing.Callable, str], None, None]:
        for cls, method in self._paginated_methods:
            yield cls, method
        for mounted_service in self._mounted_services:
            for cls, method in mounted_service._paginated_methods:
                yield cls, method

    def _sync_system_metadata(self, db_session):
        """
        Sync system metadata values from the database to the config.
        Currently, it synchronizes only the system ID but can be extended for other new metadata values in the future.

        :param db_session: The database session to use for the synchronization.
        """

        db = framework.db.sqldb.db.SQLDB()
        system_id = db.get_system_id(db_session)
        if system_id is not None:
            self._logger.debug(
                "Existing system ID found in the database",
                system_id=system_id,
            )
            mlrun.mlconf.system_id = system_id


class Daemon(ABC):
    def __init__(self, service_cls: Service.__class__):
        self._service: Service = service_cls()

    def initialize(self):
        self._service.initialize(self.mounts)

    @staticmethod
    def wire():
        # Wire the service container to inject the providers to the routers
        container = framework.service.ServiceContainer()
        container.wire()

    @property
    def mounts(self) -> list[Service]:
        return []

    @property
    def app(self) -> fastapi.FastAPI:
        return self._service.app

    @property
    def service(self) -> Service:
        return self._service


class ServiceContainer(containers.DeclarativeContainer):
    wiring_config = containers.WiringConfiguration(packages=["framework.routers"])
    service = providers.Object(None)

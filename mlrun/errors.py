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
import copy
import typing
from http import HTTPStatus

import aiohttp
import requests


class MLRunBaseError(Exception):
    """
    A base class from which all other exceptions inherit.
    If you want to catch all errors that the MLRun SDK might raise,
    catch this base exception.
    """

    pass


class MLRunTaskNotReadyError(MLRunBaseError):
    """indicate we are trying to read a value which is not ready
    or need to come from a job which is in progress"""


MLRunTaskNotReady = MLRunTaskNotReadyError  # kept for BC only


class MLRunHTTPError(MLRunBaseError, requests.HTTPError):
    def __init__(
        self,
        *args,
        response: typing.Union[requests.Response, aiohttp.ClientResponse] | None = None,
        status_code: int | None = None,
        **kwargs,
    ):
        # because response object is probably with an error, it returns False, so we
        # should use 'is None' specifically
        if response is None:
            response = requests.Response()
        if status_code:
            response.status_code = status_code

        if isinstance(response, aiohttp.ClientResponse):
            if "request" not in kwargs:
                kwargs["request"] = response.request_info

            # consolidate the response object to be a requests.Response object-like
            setattr(
                response, "status_code", status_code if status_code else response.status
            )

        requests.HTTPError.__init__(self, *args, response=response, **kwargs)


class MLRunHTTPStatusError(MLRunHTTPError):
    """
    When an error has a matching http status code it is "HTTP statusable"
    HTTP Status errors should inherit from this class and set the right status code in the
    error_status_code attribute
    """

    error_status_code = None

    def __init__(self, *args, response: requests.Response = None, **kwargs):
        super().__init__(
            *args, response=response, status_code=self.error_status_code, **kwargs
        )


def raise_for_status(
    response: typing.Union[
        requests.Response,
        aiohttp.ClientResponse,
    ],
    message: str | None = None,
):
    """
    Raise a specific MLRunSDK error depending on the given response status code.
    If no specific error exists, raises an MLRunHTTPError
    """
    try:
        response.raise_for_status()
    except (requests.HTTPError, aiohttp.ClientResponseError) as exc:
        error_message = err_to_str(exc) if not message else message
        status_code = (
            response.status_code
            if hasattr(response, "status_code")
            else response.status
        )
        try:
            raise STATUS_ERRORS[status_code](error_message, response=response) from exc
        except KeyError:
            raise MLRunHTTPError(error_message, response=response) from exc


def err_for_status_code(status_code: int, message: str | None = None):
    """
    Return a specific MLRunSDK error depending on the given response status code.
    If no specific error exists, returns an MLRunHTTPError.
    Usage example:
    >>> try:
    >>>     ...
    >>> except ExcWithStatusCode as exc:
    >>>     raise err_for_status_code(exc.status_code, exc.message) from exc
    """
    try:
        return STATUS_ERRORS[int(status_code)](message)
    except KeyError:
        return MLRunHTTPError(message)


def err_to_str(err):
    if not err:
        return ""

    if isinstance(err, str):
        return err

    errors = []
    error_strings = []
    while err and err not in errors:
        errors.append(err)
        err_msg = str(err)
        if not err_msg:
            err_msg = repr(err)
        error_strings.append(err_msg)
        err = err.__cause__

    err_msg = ", caused by: ".join(error_strings)

    # in case the error string is longer than 32k, we truncate it
    # the truncation takes the first 16k, then the last 16k characters
    if len(err_msg) > 32_000:
        err_msg = err_msg[:16_000] + "...truncated..." + err_msg[-16_000:]
    return err_msg


# Specific Errors
class MLRunUnauthorizedError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.UNAUTHORIZED.value


class MLRunAccessDeniedError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.FORBIDDEN.value


class MLRunNotFoundError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.NOT_FOUND.value


class MLRunPaginationEndOfResultsError(MLRunNotFoundError):
    pass


class MLRunBadRequestError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunMethodNotAllowedError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.METHOD_NOT_ALLOWED.value


class MLRunUnprocessableEntityError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.UNPROCESSABLE_ENTITY.value


class MLRunInvalidArgumentError(MLRunHTTPStatusError, ValueError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunModelLimitExceededError(MLRunHTTPStatusError, ValueError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunInvalidArgumentTypeError(MLRunHTTPStatusError, TypeError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunConflictError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.CONFLICT.value


class MLRunPreconditionFailedError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.PRECONDITION_FAILED.value


class MLRunIncompatibleVersionError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunInternalServerError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.INTERNAL_SERVER_ERROR.value


class MLRunNotImplementedServerError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.NOT_IMPLEMENTED.value


class MLRunServiceUnavailableError(MLRunHTTPStatusError):
    error_status_code = HTTPStatus.SERVICE_UNAVAILABLE.value


class MLRunRuntimeError(MLRunHTTPStatusError, RuntimeError):
    error_status_code = HTTPStatus.INTERNAL_SERVER_ERROR.value


class MLRunProjectPartialSaveError(MLRunRuntimeError):
    """A project save updated the project in Orca, or Orca accepted its creation, but storing the
    MLRun-only fields failed. With ``created=True`` Orca accepted the create; ``saved_fields`` is
    set only when the create didn't complete in time but the MLRun-only fields were stored anyway.

    ``op_id``/``state`` are the project's status after the Orca operation, if known, so the caller
    can retry with a valid CAS token.
    """

    def __init__(
        self,
        project_name: str,
        not_saved_fields: list[str],
        cause: Exception,
        saved_fields: list[str] | None = None,
        created: bool = False,
        op_id: str | None = None,
        state: str | None = None,
    ):
        self.op_id = op_id
        self.state = state
        mlrun_fields = f" ({', '.join(not_saved_fields)})" if not_saved_fields else ""
        if created and saved_fields:
            message = (
                f"Project '{project_name}' was accepted by Orca and its MLRun-specific fields "
                f"({', '.join(saved_fields)}) were saved, but the project isn't online yet: "
                f"{err_to_str(cause)}. Orca's reconciliation may still complete the create. Wait "
                f"until mlrun.get_run_db().get_project('{project_name}').status.state == "
                "'online' before using the project."
            )
        elif created:
            message = (
                f"Project '{project_name}' was accepted by Orca, but its MLRun-specific "
                f"fields{mlrun_fields} were NOT saved: {err_to_str(cause)}. If the project "
                "isn't online yet, Orca's reconciliation may still create it. To save these "
                "fields, wait until "
                f"mlrun.get_run_db().get_project('{project_name}').status.state == 'online', "
                "then run project.save()."
            )
        else:
            verb = "was" if len(saved_fields or []) == 1 else "were"
            message = (
                f"Project '{project_name}': {', '.join(saved_fields or [])} {verb} saved. MLRun "
                f"settings{mlrun_fields} were not saved: {err_to_str(cause)}. Run "
                "project.save() again to apply them."
            )
        super().__init__(message)


class MLRunMissingDependencyError(MLRunInternalServerError):
    pass


class MLRunTimeoutError(MLRunHTTPStatusError, TimeoutError):
    error_status_code = HTTPStatus.GATEWAY_TIMEOUT.value


class MLRunInvalidMMStoreTypeError(MLRunHTTPStatusError, ValueError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunStreamConnectionFailureError(MLRunHTTPStatusError, ValueError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunTSDBConnectionFailureError(MLRunHTTPStatusError, ValueError):
    error_status_code = HTTPStatus.BAD_REQUEST.value


class MLRunMissingProjectError(MLRunBadRequestError):
    default_message = "Project must be provided"

    def __init__(self, message=None):
        super().__init__(message or self.default_message)


class MLRunRetryExhaustedError(Exception):
    pass


class MLRunTaskCancelledError(Exception):
    pass


class MLRunValueError(ValueError):
    pass


class MLRunEmptySampleDFError(MLRunValueError):
    """Raised when a model monitoring application's sample DataFrame is empty.

    Distinct from a generic :class:`MLRunValueError` so that callers iterating over
    monitoring windows can skip windows with no inference data without swallowing
    unrelated value errors (e.g. missing endpoint details or storage failures).
    """

    pass


class MLRunFatalFailureError(Exception):
    """
    Internal exception meant to be used inside mlrun.utils.helpers.retry_until_successful to signal the loop not to
    retry
    Allowing to pass to original exception that will be raised from the loop (instead of this exception)
    """

    def __init__(
        self, *args, original_exception: Exception | None = None, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.original_exception = original_exception


class ModelRunnerError(MLRunBaseError):
    def __init__(self, models_errors: dict[str, str], *args) -> None:
        self.models_errors = models_errors
        super().__init__(self.__repr__(), *args)

    def __repr__(self):
        return "ModelRunnerError: " + ";\n".join(
            f"{model} {msg}" for model, msg in self.models_errors.items()
        )

    def __copy__(self):
        return type(self)(models_errors=self.models_errors)

    def __deepcopy__(self, memo):
        return type(self)(copy.deepcopy(self.models_errors, memo))

    def get_errors(self):
        return self.models_errors

    def get_model_error(self, model: str):
        return self.models_errors.get(model)


STATUS_ERRORS = {
    HTTPStatus.BAD_REQUEST.value: MLRunBadRequestError,
    HTTPStatus.UNAUTHORIZED.value: MLRunUnauthorizedError,
    HTTPStatus.FORBIDDEN.value: MLRunAccessDeniedError,
    HTTPStatus.NOT_FOUND.value: MLRunNotFoundError,
    HTTPStatus.CONFLICT.value: MLRunConflictError,
    HTTPStatus.PRECONDITION_FAILED.value: MLRunPreconditionFailedError,
    HTTPStatus.INTERNAL_SERVER_ERROR.value: MLRunInternalServerError,
    HTTPStatus.SERVICE_UNAVAILABLE.value: MLRunServiceUnavailableError,
    HTTPStatus.NOT_IMPLEMENTED.value: MLRunNotImplementedServerError,
}

EXPECTED_ERRORS = (MLRunPaginationEndOfResultsError,)

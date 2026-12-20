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

import json
import urllib.parse
from typing import NoReturn

import requests

import mlrun.common.constants as mlrun_constants
import mlrun.common.schemas
import mlrun.errors
import mlrun.runtimes.nuclio.function
import mlrun.utils
import mlrun.utils.helpers
import mlrun.utils.regex
import mlrun.utils.singleton

import framework.utils.clients.async_nuclio
import framework.utils.singletons.k8s

CONFLICT_RETRY_COUNT = 5
# Same as the default API call timeout of HTTPRunDB
REQUEST_TIMEOUT_SECONDS = 45
DISCOVERY_PATH = "/.well-known/openid-configuration"
# First Nuclio version whose function list can count the functions that use an issuer
MIN_NUCLIO_VERSION_FOR_ISSUER_USAGE_COUNT = "1.18.1"


class TrustedIssuers(
    metaclass=mlrun.utils.singleton.Singleton,
):
    def store_trusted_issuer(
        self,
        project: str,
        issuer: mlrun.common.schemas.TrustedIssuer,
    ):
        self._validate_issuer(issuer)
        self._verify_issuer_endpoints(issuer)
        mlrun.utils.helpers.run_with_retry(
            retry_count=CONFLICT_RETRY_COUNT,
            func=framework.utils.singletons.k8s.get_k8s_helper().store_configmap_keys,
            retry_on_exceptions=mlrun.errors.MLRunConflictError,
            name=self._get_configmap_name(project),
            data={issuer.name: self._serialize_issuer(issuer)},
            # The project label lets project deletion remove it with the project's other ConfigMaps.
            labels={mlrun_constants.MLRunInternalLabels.project: project},
        )

    def list_trusted_issuers(
        self,
        project: str,
        full_access: bool = False,
    ) -> list[mlrun.common.schemas.TrustedIssuer]:
        stored_issuers = self._read_stored_issuers(project)
        return [
            self._to_issuer_out(name, stored_issuers[name], full_access)
            for name in sorted(stored_issuers)
        ]

    def get_trusted_issuer(
        self,
        project: str,
        name: str,
        full_access: bool = False,
    ) -> mlrun.common.schemas.TrustedIssuer:
        stored_issuer = self._read_stored_issuers(project).get(name)
        if stored_issuer is None:
            raise mlrun.errors.MLRunNotFoundError(
                f"Trusted issuer not found: project={project}, name={name}"
            )
        return self._to_issuer_out(name, stored_issuer, full_access)

    def delete_trusted_issuer(
        self,
        project: str,
        name: str,
    ):
        mlrun.utils.helpers.run_with_retry(
            retry_count=CONFLICT_RETRY_COUNT,
            func=framework.utils.singletons.k8s.get_k8s_helper().delete_configmap_keys,
            retry_on_exceptions=mlrun.errors.MLRunConflictError,
            name=self._get_configmap_name(project),
            keys=[name],
            # No issuers left, so the empty ConfigMap is deleted.
            delete_if_empty=True,
        )

    async def verify_issuer_not_in_use(
        self, project: str, name: str, auth_info: mlrun.common.schemas.AuthInfo
    ):
        if not mlrun.runtimes.nuclio.function.validate_nuclio_version_compatibility(
            MIN_NUCLIO_VERSION_FOR_ISSUER_USAGE_COUNT
        ):
            mlrun.utils.logger.warning(
                "Nuclio is not compatible with counting the functions that use the trusted issuer, skipping the check",
                project=project,
                name=name,
                nuclio_version=mlrun.mlconf.nuclio_version,
                min_nuclio_version=MIN_NUCLIO_VERSION_FOR_ISSUER_USAGE_COUNT,
            )
            return
        try:
            async with framework.utils.clients.async_nuclio.Client(
                auth_info
            ) as nuclio_client:
                functions_count = await nuclio_client.count_functions_using_issuer(
                    project, name
                )
        except Exception as exc:
            mlrun.utils.logger.error(
                "Failed to count the functions that use the trusted issuer",
                project=project,
                name=name,
                error=mlrun.errors.err_to_str(exc),
            )
            raise
        if functions_count > 0:
            raise mlrun.errors.MLRunConflictError(
                f"Trusted issuer is in use by {functions_count} functions"
            )

    def _read_stored_issuers(self, project: str) -> dict[str, str]:
        return (
            framework.utils.singletons.k8s.get_k8s_helper().read_configmap_data(
                self._get_configmap_name(project)
            )
            or {}
        )

    @staticmethod
    def _get_configmap_name(project: str) -> str:
        if not project:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "Project name is required to resolve the trusted issuers ConfigMap name"
            )
        configmap_prefix = mlrun.mlconf.trusted_issuers.configmap_prefix.rstrip("-")
        config_map_name = f"{configmap_prefix}-{project}"
        mlrun.utils.helpers.verify_field_regex(
            "trusted_issuers.configmap_name",
            config_map_name,
            mlrun.utils.regex.dns_1123_subdomain,
        )
        return config_map_name

    @staticmethod
    def _to_issuer_out(
        name: str, stored_issuer: str, full_access: bool
    ) -> mlrun.common.schemas.TrustedIssuer:
        if not full_access:
            return mlrun.common.schemas.TrustedIssuer(name=name)
        issuer = json.loads(stored_issuer)
        issuer["name"] = issuer.pop("issuer_name", name)
        return mlrun.common.schemas.TrustedIssuer.model_validate(issuer)

    @staticmethod
    def _serialize_issuer(issuer: mlrun.common.schemas.TrustedIssuer) -> str:
        # Unset optional fields are left out so the reader applies its defaults.
        # The stored name is "issuer_name", as Nuclio's issuer config names it.
        issuer_data = {
            key: value for key, value in issuer.model_dump().items() if value
        }
        issuer_data["issuer_name"] = issuer_data.pop("name")
        return json.dumps(issuer_data)

    def _validate_issuer(self, issuer: mlrun.common.schemas.TrustedIssuer):
        # The name becomes a ConfigMap key, so it must be a valid k8s name (DNS subdomain).
        mlrun.utils.helpers.verify_field_regex(
            "trusted_issuer.name",
            issuer.name,
            mlrun.utils.regex.dns_1123_subdomain,
        )
        if not issuer.issuer_url:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "Trusted issuer issuer_url is required"
            )
        self._validate_https_url("issuer_url", issuer.issuer_url)
        # jwks_url, audiences and identity_claim are optional: unset (None or empty) is valid.
        if issuer.jwks_url:
            self._validate_https_url("jwks_url", issuer.jwks_url)

    def _validate_https_url(self, field: str, url: str):
        try:
            parsed_url = urllib.parse.urlparse(url)
            valid = parsed_url.scheme == "https" and bool(parsed_url.hostname)
        except ValueError:
            # urlparse raises on malformed hosts such as "https://["
            valid = False
        if not valid:
            raise mlrun.errors.MLRunInvalidArgumentError(
                f"Trusted issuer {field} must be an https URL: {field}={url}"
            )

    def _verify_issuer_endpoints(self, issuer: mlrun.common.schemas.TrustedIssuer):
        """
        Check that the issuer's key set can be fetched and holds keys, so a broken issuer is rejected before it is
        stored. Without a jwks_url, the key set URL is the jwks_uri of the issuer's discovery document.
        The failing step is named in the error: reachable, discovery or keys.
        """
        jwks_url = issuer.jwks_url
        if not jwks_url:
            discovery_url = f"{issuer.issuer_url.rstrip('/')}{DISCOVERY_PATH}"
            discovery = self._fetch_json_object(discovery_url, step="discovery")
            jwks_url = self._verify_discovery(discovery, issuer.issuer_url)

        jwks = self._fetch_json_object(jwks_url, step="keys")
        self._verify_keys(jwks, jwks_url)

    def _fetch_json_object(self, url: str, step: str) -> dict:
        """
        One request: it must be reachable, answer 2xx, and hold a JSON object.
        :param step: The step to name when the body is not a JSON object; the other failures are "reachable".
        """
        # TLS is verified and redirects are not followed, so the document comes from the URL that was set.
        try:
            response = requests.get(
                url, timeout=REQUEST_TIMEOUT_SECONDS, allow_redirects=False
            )
        except requests.RequestException as exc:
            self._raise_issuer_verification_error(
                "reachable",
                f"Failed to reach the URL: url={url}, error={mlrun.errors.err_to_str(exc)}",
            )
        if not 200 <= response.status_code < 300:
            self._raise_issuer_verification_error(
                "reachable",
                f"Unexpected status: url={url}, status={response.status_code}",
            )

        try:
            document = response.json()
        except ValueError:
            document = None
        if not isinstance(document, dict):
            self._raise_issuer_verification_error(
                step, f"The response is not a JSON object: url={url}"
            )
        return document

    def _verify_discovery(self, discovery: dict, issuer_url: str) -> str:
        """
        :return: The jwks_uri of the discovery document.
        """
        # OIDC Discovery requires the document's issuer to equal the issuer URL it was fetched for.
        discovery_issuer = discovery.get("issuer")
        if not isinstance(discovery_issuer, str) or discovery_issuer.rstrip(
            "/"
        ) != issuer_url.rstrip("/"):
            self._raise_issuer_verification_error(
                "discovery",
                f"The discovery document issuer does not match: issuer_url={issuer_url}, issuer={discovery_issuer}",
            )
        jwks_uri = discovery.get("jwks_uri")
        if not isinstance(jwks_uri, str) or not jwks_uri:
            self._raise_issuer_verification_error(
                "discovery",
                f"The discovery document has no jwks_uri: jwks_uri={jwks_uri}",
            )
        # A discovered URL was not validated when the issuer was set, and OIDC Discovery requires https for it.
        try:
            self._validate_https_url("jwks_uri", jwks_uri)
        except mlrun.errors.MLRunInvalidArgumentError as exc:
            self._raise_issuer_verification_error(
                "discovery", mlrun.errors.err_to_str(exc)
            )
        return jwks_uri

    def _verify_keys(self, jwks: dict, jwks_url: str):
        keys = jwks.get("keys")
        if not isinstance(keys, list) or not keys:
            self._raise_issuer_verification_error(
                "keys", f"The key set has no keys: url={jwks_url}"
            )

    @staticmethod
    def _raise_issuer_verification_error(step: str, message: str) -> NoReturn:
        raise mlrun.errors.MLRunInvalidArgumentError(
            f"Trusted issuer check failed at step '{step}': {message}"
        )

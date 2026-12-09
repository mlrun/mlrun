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

import kubernetes.client

import mlrun.common.constants as mlrun_constants
import mlrun.common.schemas
import mlrun.errors
import mlrun.utils.helpers
import mlrun.utils.regex
import mlrun.utils.singleton

import framework.utils.singletons.k8s

CONFLICT_RETRY_COUNT = 5


class TrustedIssuers(
    metaclass=mlrun.utils.singleton.Singleton,
):
    def store_trusted_issuer(
        self,
        project: str,
        issuer: mlrun.common.schemas.TrustedIssuer,
    ):
        self._validate_issuer(issuer)
        mlrun.utils.helpers.run_with_retry(
            retry_count=CONFLICT_RETRY_COUNT,
            func=self._store_issuer,
            retry_on_exceptions=mlrun.errors.MLRunConflictError,
            project=project,
            issuer=issuer,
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
            func=self._delete_issuer,
            retry_on_exceptions=mlrun.errors.MLRunConflictError,
            project=project,
            name=name,
        )

    def _store_issuer(self, project: str, issuer: mlrun.common.schemas.TrustedIssuer):
        k8s_helper = framework.utils.singletons.k8s.get_k8s_helper()
        configmap_name = self._get_configmap_name(project)
        stored_issuer = {issuer.name: self._serialize_issuer(issuer)}
        configmap = k8s_helper.read_configmap(configmap_name)
        if configmap is None:
            k8s_helper.create_configmap(
                body=kubernetes.client.V1ConfigMap(
                    metadata=kubernetes.client.V1ObjectMeta(
                        name=configmap_name,
                        # The project label lets project deletion remove it with the project's other ConfigMaps.
                        labels={mlrun_constants.MLRunInternalLabels.project: project},
                    ),
                    data=stored_issuer,
                )
            )
            return

        # Replacing the object that was read keeps its resourceVersion, so a concurrent write fails with a conflict.
        configmap.data = {**(configmap.data or {}), **stored_issuer}
        k8s_helper.replace_configmap(configmap_name, configmap)

    def _delete_issuer(self, project: str, name: str):
        k8s_helper = framework.utils.singletons.k8s.get_k8s_helper()
        configmap_name = self._get_configmap_name(project)
        configmap = k8s_helper.read_configmap(configmap_name)
        if configmap is None or name not in (configmap.data or {}):
            return

        remaining_issuers = {
            issuer_name: issuer
            for issuer_name, issuer in configmap.data.items()
            if issuer_name != name
        }
        try:
            if remaining_issuers:
                configmap.data = remaining_issuers
                k8s_helper.replace_configmap(configmap_name, configmap)
                return

            # No issuers left, so delete the empty ConfigMap. The preconditions make a concurrent addition
            # fail with a conflict instead of being deleted.
            k8s_helper.delete_configmap(
                configmap_name,
                body=kubernetes.client.V1DeleteOptions(
                    preconditions=kubernetes.client.V1Preconditions(
                        resource_version=configmap.metadata.resource_version,
                        uid=configmap.metadata.uid,
                    )
                ),
            )
        except mlrun.errors.MLRunNotFoundError:
            # The ConfigMap was deleted concurrently, which is the outcome that was asked for.
            return

    def _read_stored_issuers(self, project: str) -> dict[str, str]:
        configmap = framework.utils.singletons.k8s.get_k8s_helper().read_configmap(
            self._get_configmap_name(project)
        )
        return (configmap.data if configmap else None) or {}

    @staticmethod
    def _get_configmap_name(project: str) -> str:
        if not project:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "Project name is required to resolve the trusted issuers ConfigMap name"
            )
        return f"{mlrun.mlconf.trusted_issuers.configmap_prefix}-{project}"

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

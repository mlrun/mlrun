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

import mlrun.common.schemas
import mlrun.errors
import mlrun.utils.helpers
import mlrun.utils.regex
import mlrun.utils.singleton

import framework.utils.singletons.k8s


class TrustedIssuers(
    metaclass=mlrun.utils.singleton.Singleton,
):
    def store_trusted_issuer(
        self,
        project: str,
        issuer: mlrun.common.schemas.TrustedIssuer,
    ):
        self._validate_issuer(issuer)
        stored_issuers = self._read_stored_issuers(project)
        stored_issuers[issuer.name] = self._serialize_issuer(issuer)
        framework.utils.singletons.k8s.get_k8s_helper().store_project_trusted_issuers(
            project, stored_issuers
        )

    def store_trusted_issuers(
        self,
        project: str,
        issuers: list[mlrun.common.schemas.TrustedIssuer],
    ):
        """Replace the project's whole issuer list; an empty list clears it but keeps the ConfigMap."""
        names = [issuer.name for issuer in issuers]
        if len(set(names)) != len(names):
            raise mlrun.errors.MLRunInvalidArgumentError(
                "Trusted issuer names must be unique within a project"
            )
        for issuer in issuers:
            self._validate_issuer(issuer)
        framework.utils.singletons.k8s.get_k8s_helper().store_project_trusted_issuers(
            project,
            {issuer.name: self._serialize_issuer(issuer) for issuer in issuers},
        )

    def list_trusted_issuers(
        self,
        project: str,
        full_access: bool = False,
    ) -> list[mlrun.common.schemas.TrustedIssuerOut]:
        stored_issuers = self._read_stored_issuers(project)
        if not full_access:
            return [
                mlrun.common.schemas.TrustedIssuerOut(name=name)
                for name in sorted(stored_issuers)
            ]
        return [
            mlrun.common.schemas.TrustedIssuerOut.model_validate_json(
                stored_issuers[name]
            )
            for name in sorted(stored_issuers)
        ]

    def get_trusted_issuer(
        self,
        project: str,
        name: str,
    ) -> mlrun.common.schemas.TrustedIssuer:
        stored_issuer = self._read_stored_issuers(project).get(name)
        if stored_issuer is None:
            raise mlrun.errors.MLRunNotFoundError(
                f"Trusted issuer not found: project={project}, name={name}"
            )
        return mlrun.common.schemas.TrustedIssuer.model_validate_json(stored_issuer)

    def delete_trusted_issuer(
        self,
        project: str,
        name: str,
    ):
        stored_issuers = self._read_stored_issuers(project)
        if name not in stored_issuers:
            return
        del stored_issuers[name]
        framework.utils.singletons.k8s.get_k8s_helper().store_project_trusted_issuers(
            project, stored_issuers
        )

    @staticmethod
    def _read_stored_issuers(project: str) -> dict[str, str]:
        stored_issuers = (
            framework.utils.singletons.k8s.get_k8s_helper().get_project_trusted_issuers(
                project
            )
        )
        return stored_issuers or {}

    @staticmethod
    def _serialize_issuer(issuer: mlrun.common.schemas.TrustedIssuer) -> str:
        # Unset optional fields arrive from orca as empty values; leaving them out lets the reader apply defaults.
        return json.dumps(
            {key: value for key, value in issuer.model_dump().items() if value}
        )

    @staticmethod
    def _validate_issuer(issuer: mlrun.common.schemas.TrustedIssuer):
        # The name becomes a ConfigMap key, so it must be a valid k8s name (DNS subdomain).
        mlrun.utils.helpers.verify_field_regex(
            "trusted_issuer.name",
            issuer.name,
            mlrun.utils.regex.dns_1123_subdomain,
        )
        TrustedIssuers._validate_https_url("issuer_url", issuer.issuer_url)
        if issuer.jwks_cache_ttl:
            raise mlrun.errors.MLRunInvalidArgumentError(
                "Trusted issuer jwks_cache_ttl can not be set"
            )
        # jwks_url, audiences and identity_claim are optional: unset (None or empty) is valid.
        if issuer.jwks_url:
            TrustedIssuers._validate_https_url("jwks_url", issuer.jwks_url)

    @staticmethod
    def _validate_https_url(field: str, url: str):
        parsed_url = urllib.parse.urlparse(url)
        if parsed_url.scheme != "https" or not parsed_url.hostname:
            raise mlrun.errors.MLRunInvalidArgumentError(
                f"Trusted issuer {field} must be an https URL: {field}={url}"
            )

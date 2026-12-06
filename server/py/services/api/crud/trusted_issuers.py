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
        framework.utils.singletons.k8s.get_k8s_helper().store_project_trusted_issuer(
            project, issuer.name, self._serialize_issuer(issuer)
        )

    def list_trusted_issuers(
        self,
        project: str,
        full_access: bool = False,
    ) -> list[mlrun.common.schemas.TrustedIssuerOut]:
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
    ) -> mlrun.common.schemas.TrustedIssuerOut:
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
        framework.utils.singletons.k8s.get_k8s_helper().delete_project_trusted_issuer(
            project, name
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
    def _to_issuer_out(
        name: str, stored_issuer: str, full_access: bool
    ) -> mlrun.common.schemas.TrustedIssuerOut:
        if not full_access:
            return mlrun.common.schemas.TrustedIssuerOut(name=name)
        issuer = json.loads(stored_issuer)
        issuer["name"] = issuer.pop("issuer_name")
        return mlrun.common.schemas.TrustedIssuerOut.model_validate(issuer)

    @staticmethod
    def _serialize_issuer(issuer: mlrun.common.schemas.TrustedIssuer) -> str:
        # Unset optional fields are left out so the reader applies its defaults.
        # The stored name is "issuer_name", as Nuclio's issuer config names it.
        issuer_data = {
            key: value for key, value in issuer.model_dump().items() if value
        }
        issuer_data["issuer_name"] = issuer_data.pop("name")
        return json.dumps(issuer_data)

    @staticmethod
    def _validate_issuer(issuer: mlrun.common.schemas.TrustedIssuer):
        # The name becomes a ConfigMap key, so it must be a valid k8s name (DNS subdomain).
        mlrun.utils.helpers.verify_field_regex(
            "trusted_issuer.name",
            issuer.name,
            mlrun.utils.regex.dns_1123_subdomain,
        )
        TrustedIssuers._validate_https_url("issuer_url", issuer.issuer_url)
        # jwks_url, audiences and identity_claim are optional: unset (None or empty) is valid.
        if issuer.jwks_url:
            TrustedIssuers._validate_https_url("jwks_url", issuer.jwks_url)

    @staticmethod
    def _validate_https_url(field: str, url: str):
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

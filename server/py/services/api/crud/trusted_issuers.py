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

import mlrun.common.schemas
import mlrun.errors
import mlrun.utils.singleton


class TrustedIssuers(
    metaclass=mlrun.utils.singleton.Singleton,
):
    def store_trusted_issuer(
        self,
        project: str,
        issuer: mlrun.common.schemas.TrustedIssuer,
    ):
        raise mlrun.errors.MLRunNotImplementedServerError(
            "Trusted issuers CRUD is not implemented yet"
        )

    def list_trusted_issuers(
        self,
        project: str,
        full_access: bool = False,
    ) -> list[mlrun.common.schemas.TrustedIssuerOut]:
        raise mlrun.errors.MLRunNotImplementedServerError(
            "Trusted issuers CRUD is not implemented yet"
        )

    def get_trusted_issuer(
        self,
        project: str,
        name: str,
    ) -> mlrun.common.schemas.TrustedIssuer:
        raise mlrun.errors.MLRunNotImplementedServerError(
            "Trusted issuers CRUD is not implemented yet"
        )

    def delete_trusted_issuer(
        self,
        project: str,
        name: str,
    ):
        raise mlrun.errors.MLRunNotImplementedServerError(
            "Trusted issuers CRUD is not implemented yet"
        )

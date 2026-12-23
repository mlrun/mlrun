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

import typing

import fastapi.responses
import meteorjson


class JSONResponse(fastapi.responses.JSONResponse):
    """
    Default JSON response of the API services.

    Supports NumPy values and non-string dictionary keys, and serializes NaN as null.
    """

    def render(self, content: typing.Any) -> bytes:
        return meteorjson.dumps(
            content,
            option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY,
        )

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

import fastapi
import fastapi.testclient
import numpy
import pytest

import framework.api.responses


@pytest.mark.parametrize(
    "content,expected",
    [
        ({"a": 1, "b": [1, 2, {"c": None}]}, b'{"a":1,"b":[1,2,{"c":null}]}'),
        ({1: "x", 2: "y"}, b'{"1":"x","2":"y"}'),
        ({"v": numpy.int64(3)}, b'{"v":3}'),
        ({"v": numpy.array([1.5, 2.0])}, b'{"v":[1.5,2.0]}'),
        ({"v": numpy.bool_(True)}, b'{"v":true}'),
        ({"v": float("nan")}, b'{"v":null}'),
        ("text", b'"text"'),
    ],
)
def test_render(content, expected):
    response = framework.api.responses.JSONResponse(content)
    assert response.body == expected
    assert response.media_type == "application/json"


def test_default_response_class():
    app = fastapi.FastAPI(default_response_class=framework.api.responses.JSONResponse)

    @app.get("/values")
    def values():
        return {"count": 2, 1: float("nan")}

    response = fastapi.testclient.TestClient(app).get("/values")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"count": 2, "1": None}

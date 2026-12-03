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

import asyncio
import unittest.mock

import pytest

import mlrun
import mlrun.utils

import framework.service
import framework.utils.singletons.db


class _StubService(framework.service.Service):
    service_name = "stub"
    service_prefix = "/stub"

    def __init__(self):
        self._logger = unittest.mock.MagicMock()

    async def _move_service_to_online(self):
        pass

    def _register_routes(self):
        pass


@pytest.mark.parametrize(
    "dsn, password",
    [
        (
            "postgresql+psycopg2://mlrun:S3cr3tPw@mlrun-db:5432/mlrun",  # ggignore
            "S3cr3tPw",
        ),
        (
            "mysql+pymysql://mlrun:p@ss/w:rd@mlrun-db:3306/mlrun",  # ggignore
            "p@ss/w:rd",
        ),
    ],
)
def test_setup_service_config_output(monkeypatch, dsn, password):
    monkeypatch.setattr(mlrun.mlconf.httpdb, "dsn", dsn)
    monkeypatch.setattr(mlrun.mlconf.httpdb, "token", "sentinel-token")
    monkeypatch.setattr(mlrun.mlconf.httpdb, "state", "offline")
    monkeypatch.setattr(mlrun.utils, "run_in_threadpool", unittest.mock.AsyncMock())

    service = _StubService()
    asyncio.run(service._setup_service())

    setup_call = service._logger.info.call_args_list[0]
    assert setup_call.args == ("Setting up service",)
    logged_config = setup_call.kwargs["config"]
    assert password not in logged_config
    assert "sentinel-token" not in logged_config
    assert "mlrun-db" in logged_config

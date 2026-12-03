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

import pytest

import mlrun.common.helpers


@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "postgresql://mlrun:S3cr3t@db:5432/mlrun",  # ggignore
            ("postgresql", "mlrun", "S3cr3t", "db:5432/mlrun"),
        ),
        (
            "postgresql+psycopg2://mlrun:p@ss/w:rd#1@db/mlrun",  # ggignore
            ("postgresql+psycopg2", "mlrun", "p@ss/w:rd#1", "db/mlrun"),
        ),
        (
            "redis://:S3cr3t@redis:6379",  # ggignore
            ("redis", "", "S3cr3t", "redis:6379"),
        ),
        ("postgresql://mlrun:@db", ("postgresql", "mlrun", "", "db")),
        ("postgresql://mlrun@db", ("postgresql", "mlrun", None, "db")),
    ],
)
def test_split_url_user_info(url, expected):
    assert mlrun.common.helpers.split_url_user_info(url) == expected


@pytest.mark.parametrize(
    "url",
    ["sqlite:///db/mlrun.db", "postgresql://@db", "user:pw@host", "no-url", ""],
)
def test_split_url_user_info_without_user_info(url):
    assert mlrun.common.helpers.split_url_user_info(url) is None

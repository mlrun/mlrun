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

"""Fakes of the Hadoop configuration a Spark session exposes, for tests without a JVM."""

import re
import types

_VARIABLE_PATTERN = re.compile(r"\$\{([^}$ ]+)\}")
_MAX_SUBSTITUTIONS = 20


class FakeHadoopConfiguration:
    """Models org.apache.hadoop.conf.Configuration: get() expands ${key} references from the
    raw values (an unbound reference stays literal), set() records the keys it sets, and the
    constructor copies another configuration's raw values, like Hadoop's copy constructor.
    """

    def __init__(
        self, conf: "dict[str, str] | FakeHadoopConfiguration | None" = None
    ) -> None:
        if isinstance(conf, FakeHadoopConfiguration):
            conf = conf.conf
        self.conf = dict(conf or {})
        self.set_keys = []

    def get(self, key: str, default: str | None = None) -> str | None:
        value = self.conf.get(key, default)
        for _ in range(_MAX_SUBSTITUTIONS):
            match = _VARIABLE_PATTERN.search(value or "")
            if not match or match.group(1) not in self.conf:
                return value
            value = (
                value[: match.start()]
                + self.conf[match.group(1)]
                + value[match.end() :]
            )
        raise ValueError("Variable substitution depth too large")

    def set(self, key: str, value: str) -> None:
        self.set_keys.append(key)
        self.conf[key] = value


def make_spark_context(hadoop_conf: FakeHadoopConfiguration) -> types.SimpleNamespace:
    """
    Make a fake SparkContext with the given Hadoop configuration, and a JVM gateway that
    copies a configuration with FakeHadoopConfiguration.

    :param hadoop_conf: The session's Hadoop configuration.
    :return: The fake SparkContext.
    """
    hadoop_conf_package = types.SimpleNamespace(Configuration=FakeHadoopConfiguration)
    return types.SimpleNamespace(
        _jsc=types.SimpleNamespace(hadoopConfiguration=lambda: hadoop_conf),
        _jvm=types.SimpleNamespace(
            org=types.SimpleNamespace(
                apache=types.SimpleNamespace(
                    hadoop=types.SimpleNamespace(conf=hadoop_conf_package)
                )
            )
        ),
    )

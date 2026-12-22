# Copyright 2023 Iguazio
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


class UrlUserInfo(typing.NamedTuple):
    scheme: str
    username: str
    password: str | None
    location: str


def parse_versioned_object_uri(
    uri: str, default_project: str = ""
) -> tuple[str, str, str, str]:
    project = default_project
    tag = ""
    hash_key = ""
    if "/" in uri:
        loc = uri.find("/")
        project = uri[:loc]
        uri = uri[loc + 1 :]
    if ":" in uri:
        loc = uri.find(":")
        tag = uri[loc + 1 :]
        uri = uri[:loc]
    if "@" in uri:
        loc = uri.find("@")
        hash_key = uri[loc + 1 :]
        uri = uri[:loc]

    return project, uri, tag, hash_key


def generate_api_gateway_name(project: str, name: str) -> str:
    """
    Generate a unique (within project) api gateway name
    :param project: project name
    :param name: api gateway name

    :return: the resolved api gateway name
    """
    return f"{project}-{name}" if project else name


def split_url_user_info(url: str) -> UrlUserInfo | None:
    """
    Split a ``scheme://username[:password]@location`` URL into its parts.

    The user info is everything between ``://`` and the last ``@``, so a raw ``@`` or any other reserved
    character inside the password stays part of the password.

    :param url: The URL to split.
    :return:    The parts of the URL, or None when it has no ``://`` or no user info.
    """
    scheme, has_scheme, remainder = url.partition("://")
    if not has_scheme:
        return None

    # split on the last "@" to tolerate a raw "@" inside the password
    user_info, _, location = remainder.rpartition("@")
    if not user_info:
        return None

    username, has_password, password = user_info.partition(":")
    return UrlUserInfo(
        scheme=scheme,
        username=username,
        password=password if has_password else None,
        location=location,
    )

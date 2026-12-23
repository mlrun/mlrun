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

# Tests for the Buildah cloud-registry credential exchange (ML-12886): the provider classifier, the
# ECR/ACR init-container wiring (they invoke `python -m mlrun mint-registry-credentials` - see
# tests/utils/test_registry_auth.py for the actual credential-exchange logic those calls run), and
# the generated GAR/GCR script (no mlrun installed where it runs, so it stays a generated script
# `exec()`'d directly here with the underlying stdlib call mocked). Also covers the optional `dest`
# and `container_name` (ML-12961) that let a pull-side (base-image) exchange run alongside a
# push-side one in the same pod - see test_builder_backend.py for the make_buildah_pod-level wiring.

import base64
import io
import json
import stat
import subprocess
import sys
import unittest.mock

import pytest

from mlrun.config import config

import framework.utils.singletons.k8s
from services.api.utils.builder import registry_auth


@pytest.mark.parametrize(
    "target,expected",
    [
        ("123456789012.dkr.ecr.us-east-1.amazonaws.com", "ecr"),
        ("myregistry.azurecr.io", "acr"),
        ("us-docker.pkg.dev", "gar"),
        ("gcr.io", "gar"),
        ("us.gcr.io", "gar"),
        ("index.docker.io", None),
        ("myregistry.internal.example.com", None),
        ("", None),
    ],
)
def test_classify_cloud_registry(target, expected):
    assert registry_auth.classify_cloud_registry(target) == expected


@pytest.mark.parametrize(
    "image,expected",
    [
        ("us-docker.pkg.dev/some-project/some-image:tag", "us-docker.pkg.dev"),
        ("myregistry.azurecr.io/mlrun/mlrun:1.13.0-rc2", "myregistry.azurecr.io"),
        ("localhost:5000/some-image:tag", "localhost:5000"),
        ("localhost/some-image:tag", "localhost"),
        # no explicit registry - implicitly Docker Hub, per Docker's own reference-parsing rule
        ("python:3.11-slim", None),
        ("some-org/some-image:tag", None),
        ("mlrun/mlrun:1.13.0-rc2", None),
    ],
)
def test_registry_from_image(image, expected):
    assert registry_auth.registry_from_image(image) == expected


def _init_container(pod) -> object:
    assert len(pod.init_containers) == 1
    return pod.init_containers[0]


def test_append_secret_authfile_init_container():
    # ML-12988: merges the secrets in (no soft-fail - a misconfigured secret is a real error worth
    # surfacing directly), using buildah_image since the main container always pulls it anyway -
    # never the credential-exchange image, which a GAR-only build wouldn't otherwise need. The
    # secrets are passed in priority order, each from its own mount directory.
    pod = framework.utils.singletons.k8s.BasePod(task_name="t", image="img")
    registry_auth.append_secret_authfile_init_container(
        pod, "/auth/config.json", secret_count=2
    )

    container = _init_container(pod)
    assert container.name == "copy-registry-auth-secret"
    assert container.image == config.httpdb.builder.buildah_image
    assert container.command[:2] == ["python3", "-c"]
    assert container.args == [
        "/auth/config.json",
        "/auth-secret/0/config.json",
        "/auth-secret/1/config.json",
    ]


def test_append_secret_authfile_init_container_single_secret_copies():
    # a lone secret needs no merge, so it only relies on coreutils - not on the image's python3
    pod = framework.utils.singletons.k8s.BasePod(task_name="t", image="img")
    registry_auth.append_secret_authfile_init_container(
        pod, "/auth/config.json", secret_count=1
    )

    container = _init_container(pod)
    assert container.name == "copy-registry-auth-secret"
    assert container.command == ["/bin/sh", "-c"]
    script = container.args[0]
    assert "cp /auth-secret/0/config.json /auth/config.json" in script
    assert "chmod 0660 /auth/config.json" in script


def test_merge_secret_authfiles_script(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    out = tmp_path / "out.json"
    first.write_text(
        json.dumps({"auths": {"a.io": {"auth": "a1"}, "shared.io": {"auth": "first"}}})
    )
    second.write_text(
        json.dumps({"auths": {"b.io": {"auth": "b1"}, "shared.io": {"auth": "second"}}})
    )
    # stale content from a previous run must not leak into the merge
    out.write_text(json.dumps({"auths": {"stale.io": {"auth": "x"}}}))

    result = _run_merge_script(out, [first, second])

    assert result.returncode == 0
    assert json.loads(out.read_text()) == {
        "auths": {
            "a.io": {"auth": "a1"},
            "b.io": {"auth": "b1"},
            "shared.io": {"auth": "second"},
        }
    }
    assert stat.S_IMODE(out.stat().st_mode) == 0o660


def test_merge_secret_authfiles_script_only_merges_auths(tmp_path):
    # credential helpers name binaries the Buildah image doesn't ship, so they are not carried over
    source = tmp_path / "source.json"
    out = tmp_path / "out.json"
    source.write_text(
        json.dumps(
            {
                "auths": {"a.io": {"auth": "a1"}},
                "credHelpers": {"gcr.io": "gcloud"},
                "credsStore": "store",
            }
        )
    )

    result = _run_merge_script(out, [source])

    assert result.returncode == 0
    assert json.loads(out.read_text()) == {"auths": {"a.io": {"auth": "a1"}}}


def test_merge_secret_authfiles_script_secret_without_auths(tmp_path):
    source = tmp_path / "source.json"
    out = tmp_path / "out.json"
    source.write_text(json.dumps({"credsStore": "store"}))

    result = _run_merge_script(out, [source])

    assert result.returncode == 0
    assert json.loads(out.read_text()) == {"auths": {}}


def test_merge_secret_authfiles_script_fails_on_malformed_secret(tmp_path):
    malformed = tmp_path / "malformed.json"
    malformed.write_text("not json")
    out = tmp_path / "out.json"

    result = _run_merge_script(out, [malformed])

    assert result.returncode != 0
    assert not out.exists()


def test_append_ecr_credential_exchange_init_container():
    pod = framework.utils.singletons.k8s.BasePod(task_name="t", image="img")
    registry = "123456789012.dkr.ecr.us-east-1.amazonaws.com"
    dest = f"{registry}/myrepo:latest"
    registry_auth.append_ecr_credential_exchange_init_container(
        pod, registry, "/auth/config.json", dest=dest
    )

    container = _init_container(pod)
    assert container.name == "registry-credential-exchange"
    # same python -m mlrun <subcommand> convention Kaniko's source-fetch init container uses -
    # mlrun is installed on the init container's image, so there's no need to inline a script.
    # Wrapped in a shell so a failed mint (ML-12988) logs a warning and exits 0 rather than
    # failing the pod - see registry_auth.soft_fail_script.
    assert container.command == ["/bin/sh", "-c"]
    assert len(container.args) == 1
    script = container.args[0]
    assert script.startswith("python -m mlrun mint-registry-credentials")
    assert "--provider ecr" in script
    assert f"--registry {registry}" in script
    assert f"--dest {dest}" in script
    assert "--authfile /auth/config.json" in script
    assert script.endswith(
        "|| echo 'WARNING: failed to mint ECR registry credentials' >&2"
    )


def test_append_ecr_credential_exchange_init_container_pull_only_omits_dest():
    # a base-image (pull-only) exchange has no dest - no reason to create a repository, and the
    # container name must differ so it can coexist with a push-side exchange in the same pod.
    pod = framework.utils.singletons.k8s.BasePod(task_name="t", image="img")
    registry = "123456789012.dkr.ecr.us-east-1.amazonaws.com"
    registry_auth.append_ecr_credential_exchange_init_container(
        pod,
        registry,
        "/auth/config.json",
        container_name=registry_auth.PULL_CREDENTIAL_EXCHANGE_INIT_CONTAINER_NAME,
    )

    container = _init_container(pod)
    assert container.name == "registry-credential-exchange-pull"
    script = container.args[0]
    assert "--dest" not in script
    assert "--provider ecr" in script
    assert f"--registry {registry}" in script
    assert "--authfile /auth/config.json" in script


def test_append_acr_credential_exchange_init_container():
    pod = framework.utils.singletons.k8s.BasePod(task_name="t", image="img")
    registry = "myregistry.azurecr.io"
    registry_auth.append_acr_credential_exchange_init_container(
        pod, registry, "/auth/config.json"
    )

    container = _init_container(pod)
    assert container.name == "registry-credential-exchange"
    assert container.command == ["/bin/sh", "-c"]
    script = container.args[0]
    assert script.startswith("python -m mlrun mint-registry-credentials")
    assert "--provider acr" in script
    assert f"--registry {registry}" in script
    assert "--authfile /auth/config.json" in script
    assert script.endswith(
        "|| echo 'WARNING: failed to mint ACR registry credentials' >&2"
    )


def test_append_acr_credential_exchange_init_container_custom_container_name():
    # a pull-side (base-image) exchange running alongside a push-side one in the same pod needs a
    # distinct container name - k8s requires unique container names within a pod.
    pod = framework.utils.singletons.k8s.BasePod(task_name="t", image="img")
    registry = "myregistry.azurecr.io"
    registry_auth.append_acr_credential_exchange_init_container(
        pod,
        registry,
        "/auth/config.json",
        container_name=registry_auth.PULL_CREDENTIAL_EXCHANGE_INIT_CONTAINER_NAME,
    )

    assert _init_container(pod).name == "registry-credential-exchange-pull"


def test_credential_exchange_image_defaults_to_default_base_image(monkeypatch):
    monkeypatch.setattr(config.httpdb.builder, "registry_credential_exchange_image", "")
    monkeypatch.setattr(config, "default_base_image", "myorg/custom-mlrun:v9")

    assert registry_auth._credential_exchange_image() == "myorg/custom-mlrun:v9"


def test_credential_exchange_image_explicit_override(monkeypatch):
    monkeypatch.setattr(
        config.httpdb.builder, "registry_credential_exchange_image", "myorg/other:v1"
    )

    assert registry_auth._credential_exchange_image() == "myorg/other:v1"


def test_gar_credential_exchange_script_uses_metadata_server_only(
    tmp_path, monkeypatch
):
    fake_response = unittest.mock.MagicMock()
    monkeypatch.setattr(
        "urllib.request.urlopen", unittest.mock.Mock(return_value=fake_response)
    )
    monkeypatch.setattr(
        "json.load", unittest.mock.Mock(return_value={"access_token": "gcp-token"})
    )

    authfile = tmp_path / "config.json"
    registry = "us-docker.pkg.dev"
    script = registry_auth.gar_credential_exchange_script(registry, str(authfile))
    # regression guard: only the stdlib the stock buildah image ships - no mlrun/cloud SDK import,
    # since this runs in the Buildah main container, which has neither installed.
    assert "import mlrun" not in script
    assert "import google" not in script
    assert "Metadata-Flavor" in script
    exec(script, {})  # noqa: S102 - exercising the generated script, not user input

    written = json.loads(authfile.read_text())
    decoded = base64.b64decode(written["auths"][registry]["auth"]).decode()
    assert decoded == "oauth2accesstoken:gcp-token"


def test_gar_credential_exchange_script_merges_existing_entry(tmp_path, monkeypatch):
    # a push-side and a pull-side GAR script (different hosts, ML-12961), an ACR/ECR init
    # container, or a copied-in static secret (ML-12988) may already have written to this file -
    # this must merge, not clobber it, and must preserve any other top-level docker-config keys
    # (credHelpers, credsStore, ...) the secret may have carried, not just the sibling auths entry.
    authfile = tmp_path / "config.json"
    other_registry = "myregistry.azurecr.io"
    authfile.write_text(
        json.dumps(
            {
                "auths": {other_registry: {"auth": "existing"}},
                "credHelpers": {"some.other.registry": "docker-credential-helper"},
            }
        )
    )

    monkeypatch.setattr(
        "urllib.request.urlopen",
        unittest.mock.Mock(
            return_value=io.BytesIO(json.dumps({"access_token": "gcp-token"}).encode())
        ),
    )

    registry = "us-docker.pkg.dev"
    script = registry_auth.gar_credential_exchange_script(registry, str(authfile))
    exec(script, {})  # noqa: S102 - exercising the generated script, not user input

    written = json.loads(authfile.read_text())
    auths = written["auths"]
    assert auths[other_registry]["auth"] == "existing"
    decoded = base64.b64decode(auths[registry]["auth"]).decode()
    assert decoded == "oauth2accesstoken:gcp-token"
    assert written["credHelpers"] == {"some.other.registry": "docker-credential-helper"}


def _run_merge_script(out, sources) -> subprocess.CompletedProcess:
    script = registry_auth.merge_secret_authfiles_script()
    # -I: isolated mode, so nothing in the working directory can shadow a stdlib module
    return subprocess.run(
        [sys.executable, "-I", "-c", script, str(out), *map(str, sources)],
        capture_output=True,
        text=True,
    )

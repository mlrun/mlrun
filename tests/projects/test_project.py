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
import concurrent.futures
import os
import os.path
import pathlib
import re
import shutil
import tempfile
import unittest.mock
import zipfile
from base64 import b64decode
from contextlib import nullcontext as does_not_raise

import deepdiff
import inflection
import nuclio
import pytest
import yaml

import mlrun
import mlrun.alerts.alert
import mlrun.artifacts
import mlrun.common.constants as mlrun_constants
import mlrun.common.schemas
import mlrun.common.schemas.model_monitoring as mm_consts
import mlrun.db.nopdb
import mlrun.errors
import mlrun.projects.project
import mlrun.run
import mlrun.runtimes.base
import mlrun.runtimes.nuclio.api_gateway
import mlrun.utils.helpers
import tests.conftest
from mlrun_pipelines.common.models import RunStatuses


@pytest.fixture()
def context(tmp_path):
    return tmp_path / "test"


@pytest.fixture
def cwd_in_tmp_path(tmp_path, monkeypatch):
    """``cwd == tmp_path`` — keeps cwd-relative writes (``log_*`` uploads,
    local launcher per-run workdirs) out of the working tree."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def assets_path():
    return pathlib.Path(__file__).absolute().parent / "assets"


def test_setting_active_project_closes_previous_repository():
    previous_project = unittest.mock.Mock()
    current_project = unittest.mock.Mock()
    current_project.metadata.name = "current-project"
    mlrun.pipeline_context.set(previous_project)

    try:
        mlrun.projects.project._set_as_current_active_project(current_project)
    finally:
        mlrun.pipeline_context.clear(with_project=True)

    previous_project.spec.repo.close.assert_called_once_with()


def test_setting_same_project_active_does_not_close_repository():
    project = unittest.mock.Mock()
    project.metadata.name = "current-project"
    mlrun.pipeline_context.set(project)

    try:
        mlrun.projects.project._set_as_current_active_project(project)
    finally:
        mlrun.pipeline_context.clear(with_project=True)

    project.spec.repo.close.assert_not_called()


def test_sync_functions(rundb_mock):
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    project.set_function("hub://describe", "describe")
    project_function_object = project.spec._function_objects
    project_file_path = pathlib.Path(tests.conftest.results) / "project.yaml"
    project.export(str(project_file_path))
    imported_project = mlrun.load_project(
        "./", str(project_file_path), save=False, allow_cross_project=True
    )
    assert imported_project.spec._function_objects == {}
    imported_project.sync_functions()
    _assert_project_function_objects(imported_project, project_function_object)

    fn = project.get_function("describe")
    assert fn.metadata.name == "describe", "func did not return"

    # test that functions can be fetched from the DB (w/o set_function)
    mlrun.import_function("hub://auto-trainer", new_name="train").save()
    fn = project.get_function("train")
    assert fn.metadata.name == "train", "train func did not return"


def test_sync_functions_with_names_different_than_default(rundb_mock):
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)

    describe_func = mlrun.import_function("hub://describe")
    # set a different name than the default
    project.set_function(describe_func, "new_describe_func")

    project_function_object = project.spec._function_objects
    project_function_definition = project.spec._function_definitions

    # sync functions - expected to sync the function objects from the definitions
    project.sync_functions()

    assert project.spec._function_objects == project_function_object
    assert project.spec._function_definitions == project_function_definition


def test_sync_functions_preserves_existing(rundb_mock):
    project = mlrun.new_project("project-name", save=False)
    project.set_function("hub://describe", "describe")
    project.set_function("hub://auto-trainer", "auto-trainer")

    old_trainer = project.spec._function_objects.pop("auto-trainer")
    old_describe = project.spec._function_objects["describe"]

    project.sync_functions(always=False)
    assert old_trainer is not project.spec._function_objects["auto-trainer"]
    assert old_trainer is not project.get_function("auto-trainer")
    assert old_describe is project.spec._function_objects["describe"]
    assert old_describe is project.get_function("describe")

    project._initialized = False
    project.sync_functions(always=True)
    assert old_describe is not project.spec._function_objects["describe"]
    assert old_describe is not project.get_function("describe")


def test_sync_functions_unavailable_file():
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    project.spec._function_definitions["non-existing-function"] = {
        "handler": "func",
        "image": "mlrun/mlrun",
        "kind": "job",
        "name": "func",
        "url": "func.py",
    }
    with pytest.raises(mlrun.errors.MLRunMissingDependencyError):
        project.sync_functions()


def test_export_project_dir_doesnt_exist():
    project_name = "project-name"
    project_file_path = (
        pathlib.Path(tests.conftest.results)
        / "new-dir"
        / "another-new-dir"
        / "project.yaml"
    )
    project = mlrun.projects.project.new_project(project_name, save=False)
    project.export(filepath=project_file_path)


def test_new_project_context_doesnt_exist():
    project_name = "project-name"
    project_dir_path = (
        pathlib.Path(tests.conftest.results) / "new-dir" / "another-new-dir"
    )
    mlrun.projects.project.new_project(project_name, project_dir_path, save=False)


def test_create_project_with_invalid_name():
    invalid_name = "project_name"
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        mlrun.projects.project.new_project(invalid_name, init_git=False, save=False)


def test_get_set_params():
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    param_key = "param-key"
    param_value = "param-value"
    project.params[param_key] = param_value
    assert param_value == project.get_param(param_key)
    default_value = "default-value"
    assert project.get_param("not-exist", default_value) == default_value


def test_user_project(monkeypatch):
    project_name = "project-name"
    usernames = ["valid-username", "require_Normalization"]
    for username in usernames:
        monkeypatch.setenv("V3IO_USERNAME", username)
        project = mlrun.new_project(project_name, user_project=True, save=False)
        assert (
            project.metadata.name
            == f"{project_name}-{inflection.dasherize(username.lower())}"
        ), "project name doesnt include user name"


def test_build_project_from_minimal_dict():
    # When mlrun is follower, the created project will usually have all values set to None when created from the leader
    # API, verify we successfully initialize Project instance from that
    project_dict = {
        "metadata": {"name": "default", "labels": None, "annotations": None},
        "spec": {
            "description": None,
            "goals": None,
            "params": None,
            "functions": None,
            "workflows": None,
            "artifacts": None,
            "artifact_path": None,
            "conda": None,
            "source": None,
            "subpath": None,
            "origin_url": None,
            "desired_state": "online",
        },
        "status": {"state": "online"},
    }
    mlrun.projects.MlrunProject.from_dict(project_dict)


@pytest.mark.parametrize(
    "url,project_name,project_files,clone,allow_cross_project,num_of_files_to_create,create_child_dir,"
    "override_context,expect_error,error_msg",
    [
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.zip",
            "pipe2",
            ["prep_data.py", "project.yaml"],
            True,
            False,
            3,
            True,
            "",
            False,
            "",
        ),
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.zip",
            "different1name",
            ["prep_data.py", "project.yaml"],
            True,
            False,
            3,
            True,
            "",
            True,
            "Project name mismatch",
        ),
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.zip",
            "different2name",
            ["prep_data.py", "project.yaml"],
            True,
            None,
            3,
            True,
            "",
            True,
            "Project name mismatch",
        ),
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.zip",
            "different1name",
            ["prep_data.py", "project.yaml"],
            True,
            True,
            3,
            True,
            "",
            False,
            "",
        ),
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.tar.gz",
            "pipe2",
            ["prep_data.py", "project.yaml"],
            True,
            False,
            3,
            True,
            "",
            False,
            "",
        ),
        (
            "git://github.com/mlrun/project-demo.git#refs/commits/38699adc4016bf29d1f4ab11ddd70dcc4e569388",
            "pipe",
            ["prep_data.py", "project.yaml", "kflow.py", "newflow.py"],
            True,
            False,
            3,
            True,
            "",
            False,
            "",
        ),
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.zip",
            "pipe2",
            ["prep_data.py", "project.yaml"],
            False,
            False,
            3,
            True,
            "",
            False,
            "",
        ),
        (
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "project.tar.gz",
            "pipe2",
            ["prep_data.py", "project.yaml"],
            False,
            False,
            3,
            True,
            "",
            False,
            "",
        ),
        (
            "git://github.com/mlrun/project-demo.git",
            "pipe",
            [],
            False,
            False,
            3,
            True,
            "",
            True,
            "Failed to load project from git, context directory is not empty. "
            "Set clone param to True to remove the contents of the context directory.",
        ),
        (
            "git://github.com/mlrun/project-demo.git",
            "pipe",
            [],
            False,
            False,
            0,
            False,
            pathlib.Path(tests.conftest.tests_root_directory)
            / "projects"
            / "assets"
            / "body.txt",
            True,
            "projects/assets/body.txt' already exists and is not an empty directory",
        ),
        (
            "git://github.com/mlrun/project-demo.git#refs/commits/38699adc4016bf29d1f4ab11ddd70dcc4e569388",
            "pipe",
            ["prep_data.py", "project.yaml", "kflow.py", "newflow.py"],
            False,
            False,
            0,
            False,
            "",
            False,
            "",
        ),
        (
            "ssh://git@something/something",
            "something",
            [],
            False,
            False,
            0,
            False,
            "",
            True,
            "Unsupported url scheme, supported schemes are: git://, db:// or "
            ".zip/.tar.gz/.yaml file path (could be local or remote) or project name which will be loaded from DB",
        ),
    ],
)
def test_load_project(
    context,
    url,
    project_name,
    project_files,
    clone,
    allow_cross_project,
    num_of_files_to_create,
    create_child_dir,
    override_context,
    expect_error,
    error_msg,
):
    temp_files = []
    child_dir = os.path.join(context, "child")

    # use override context to test invalid paths - it will not be deleted on teardown
    context = override_context or context

    # create random files
    if num_of_files_to_create:
        context.mkdir()
        temp_files = [
            tempfile.NamedTemporaryFile(dir=context, delete=False).name
            for _ in range(num_of_files_to_create)
        ]
        for temp_file in temp_files:
            assert os.path.exists(os.path.join(context, temp_file))

    if create_child_dir:
        os.mkdir(child_dir)

    if expect_error:
        with pytest.raises(Exception) as exc:
            mlrun.load_project(
                context=context,
                url=url,
                clone=clone,
                save=False,
                name=project_name,
                allow_cross_project=allow_cross_project,
            )
        assert error_msg in str(exc.value)
        return

    project = mlrun.load_project(
        context=context,
        url=url,
        clone=clone,
        save=False,
        name=project_name,
        allow_cross_project=allow_cross_project,
    )

    for temp_file in temp_files:
        # verify that the context directory was cleaned if clone is True
        assert os.path.exists(os.path.join(context, temp_file)) is not clone

    if create_child_dir:
        assert os.path.exists(child_dir) is not clone

    assert project.name == project_name
    assert project.spec.context == context
    assert project.spec.source == str(url)
    for project_file in project_files:
        assert os.path.exists(os.path.join(context, project_file))


@pytest.mark.parametrize(
    "from_template,project_name,override_context,expect_error,error_msg",
    [
        (
            str(
                pathlib.Path(tests.conftest.tests_root_directory)
                / "projects"
                / "assets"
                / "project.zip"
            ),
            "different1name",
            "",
            False,
            "",
        ),
    ],
)
def test_new_project(
    context,
    from_template,
    project_name,
    override_context,
    expect_error,
    error_msg,
):
    # use override context to test invalid paths - it will not be deleted on teardown
    context = override_context or context

    if expect_error:
        with pytest.raises(Exception) as exc:
            mlrun.new_project(
                context=context,
                from_template=from_template,
                save=False,
                name=project_name,
            )
        assert error_msg in str(exc.value)
        return

    project = mlrun.new_project(
        context=context,
        from_template=from_template,
        save=False,
        name=project_name,
    )

    assert project.name == project_name


@pytest.mark.parametrize("op", ["new", "load"])
def test_project_with_setup(context, op):
    # load the project from the "assets/load_setup_test" dir, and init using the project_setup.py in it
    project_path = (
        pathlib.Path(tests.conftest.tests_root_directory)
        / "projects"
        / "assets"
        / f"{op}_setup_test"
    )
    name = f"projset-{op}"
    if op == "new":
        func = mlrun.new_project
    else:
        func = mlrun.load_project
    project = func(
        context=project_path, name=name, save=False, parameters={"p2": "123"}
    )
    mlrun.utils.logger.info("Created project", project=project)

    # see assets/load_setup_test/project_setup.py for extra project settings
    # test that a function was added and its metadata was set from param[p2]
    prep_func = project.get_function("prep-data")
    assert prep_func.metadata.labels == {"tst1": "123"}  # = p2

    # test that a serving function was set with a graph element (model)
    srv_func = project.get_function("serving")
    assert srv_func.spec.graph["x"].class_name == "MyCls", "serving graph was not set"

    # test that the project metadata was set correctly
    assert project.name == name
    assert project.spec.context == project_path

    # test that the params contain all params from the yaml, the load, and the setup script
    if op == "new":
        assert project.spec.params == {"p2": "123", "test123": "456"}  # no YAML
    else:
        assert project.spec.params == {"p1": "xyz", "p2": "123", "test123": "456"}


def test_project_spec_params_null_coerced_to_dict():
    """API/git project.yaml often sets params: null; keep a mutable dict."""
    project = mlrun.projects.MlrunProject.from_dict(
        {
            "metadata": {"name": "null-params"},
            "spec": {"params": None},
        }
    )
    assert project.spec.params == {}
    project.spec.params["default_image"] = "my_image"
    assert project.get_param("default_image") == "my_image"


def test_load_project_git_with_null_params_applies_parameters(context):
    """Regression for #9275: git/API-style project.yaml with params: null must still
    accept load-time parameters and expose them to project_setup.setup().

    Archive/zip exports omit null fields, so they keep ``params={}`` from
    ``ProjectSpec.__init__`` and were not affected — only git/API dumps were.
    """
    project_dir = pathlib.Path(context) / "git_null_params"
    project_dir.mkdir(parents=True, exist_ok=True)
    # Leader/API-style dump — params explicitly null (omitted fields behave
    # differently and already worked before this fix).
    (project_dir / "project.yaml").write_text(
        yaml.safe_dump(
            {
                "kind": "project",
                "metadata": {"name": "git-null-params"},
                "spec": {
                    "params": None,
                    "source": "git://github.com/org/repo.git#main",
                },
            }
        )
    )
    (project_dir / "project_setup.py").write_text(
        "def setup(project):\n"
        "    project.spec.params['seen_default_image'] = project.get_param('default_image')\n"
        "    project.spec.params['seen_source'] = project.get_param('source')\n"
        "    return project\n"
    )

    fake_repo = unittest.mock.MagicMock()
    fake_repo.active_branch.name = "main"
    fake_repo.remotes = []
    git_url = "git://github.com/org/repo.git#main"

    with (
        unittest.mock.patch(
            "mlrun.projects.project.clone_git",
            return_value=(f"{git_url.replace('#main', '#refs/heads/main')}", fake_repo),
        ),
        unittest.mock.patch(
            "mlrun.projects.project.ensure_git_branch",
            side_effect=lambda url, repo: url,
        ),
    ):
        project = mlrun.load_project(
            context=str(project_dir),
            url=git_url,
            name="git-null-params",
            save=False,
            parameters={
                "source": git_url,
                "default_image": "my_image",
            },
            allow_cross_project=True,
        )

    assert project.get_param("default_image") == "my_image"
    assert project.get_param("source") == git_url
    assert project.get_param("seen_default_image") == "my_image"
    assert project.get_param("seen_source") == git_url


def test_load_project_parameters_survive_save_enrich(context):
    """Load-time parameters must still be visible to setup after save()/_enrich."""
    project_dir = pathlib.Path(context) / "git_save_enrich"
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "project.yaml").write_text(
        yaml.safe_dump(
            {
                "kind": "project",
                "metadata": {"name": "git-save-enrich"},
                "spec": {"params": None},
            }
        )
    )
    (project_dir / "project_setup.py").write_text(
        "def setup(project):\n"
        "    project.spec.params['seen'] = project.get_param('default_image')\n"
        "    return project\n"
    )

    fake_repo = unittest.mock.MagicMock()
    fake_repo.active_branch.name = "main"
    fake_repo.remotes = []

    class _FakeDB:
        def store_project(self, name, project):
            # Simulate an API body that nulls out params (leader-style dump).
            body = project if isinstance(project, dict) else project.to_dict()
            body = {
                "kind": "project",
                "metadata": {"name": name},
                "spec": {
                    "source": (body.get("spec") or {}).get("source"),
                    "params": None,
                },
            }
            return mlrun.projects.MlrunProject.from_dict(body)

    original_dbpath = mlrun.mlconf.dbpath
    mlrun.mlconf.dbpath = "http://fake-db"
    try:
        with (
            unittest.mock.patch("mlrun.db.get_run_db", return_value=_FakeDB()),
            unittest.mock.patch(
                "mlrun.projects.project.clone_git",
                return_value=(
                    "git://github.com/org/repo.git#refs/heads/main",
                    fake_repo,
                ),
            ),
            unittest.mock.patch(
                "mlrun.projects.project.ensure_git_branch",
                side_effect=lambda url, repo: url,
            ),
        ):
            project = mlrun.load_project(
                context=str(project_dir),
                url="git://github.com/org/repo.git#main",
                name="git-save-enrich",
                save=True,
                parameters={"default_image": "my_image"},
                allow_cross_project=True,
            )
    finally:
        mlrun.mlconf.dbpath = original_dbpath

    assert project.get_param("default_image") == "my_image"
    assert project.get_param("seen") == "my_image"


@pytest.mark.parametrize("run_setup", [True, False])
def test_load_project_run_setup_flag(context, run_setup):
    # load_project should run the setup script only when run_setup is True, while the
    # save/register_artifacts side effects (DB is the source of truth) always happen.
    project_path = (
        pathlib.Path(tests.conftest.tests_root_directory)
        / "projects"
        / "assets"
        / "load_setup_test"
    )
    mlrun_project_cls = mlrun.projects.project.MlrunProject

    # to_save = save and mlconf.dbpath, so a dbpath is required to exercise the save path
    original_dbpath = mlrun.mlconf.dbpath
    mlrun.mlconf.dbpath = "http://localhost:12345"
    try:
        with (
            unittest.mock.patch.object(
                mlrun_project_cls,
                "setup",
                autospec=True,
                side_effect=lambda self, save=True: self,
            ) as setup_mock,
            unittest.mock.patch.object(
                mlrun_project_cls, "save", autospec=True
            ) as save_mock,
            unittest.mock.patch.object(
                mlrun_project_cls, "register_artifacts", autospec=True
            ) as register_artifacts_mock,
        ):
            mlrun.load_project(
                context=project_path,
                name="projset-runsetup",
                save=True,
                parameters={"p2": "123"},
                run_setup=run_setup,
            )
    finally:
        mlrun.mlconf.dbpath = original_dbpath

    # setup runs only when explicitly opted in
    assert setup_mock.called is run_setup
    # the project is still saved and its artifacts registered regardless of run_setup
    save_mock.assert_called_once()
    register_artifacts_mock.assert_called_once()


@pytest.mark.parametrize(
    "setup_file_contents, exception",
    [
        (b"def setup(project): return 5", pytest.raises(Exception)),
        (b"def setup(project): pass", pytest.raises(Exception)),
        (b"def setup(project): return None", pytest.raises(Exception)),
        (b"def setup(project): return project", does_not_raise()),
    ],
)
def test_project_setup_must_return_project_object(
    context, setup_file_contents, exception
):
    mlrun_project = mlrun.new_project(context=context, name="projset", save=False)
    with tempfile.NamedTemporaryFile(dir=context, delete=False, suffix=".py") as fp:
        fp.write(setup_file_contents)

        # ensure the file is written, so the setup will be imported properly
        fp.flush()
        with exception as exc:
            mlrun.projects.project._run_project_setup(
                mlrun_project, fp.name, save=False
            )
        if exc:
            assert "must return a project object" in str(exc.value)


@pytest.mark.parametrize(
    "sync, has_functions, save",
    [
        (
            False,
            False,
            False,
        ),
        (
            True,
            True,
            False,
        ),
        (
            True,
            True,
            True,
        ),
    ],
)
def test_load_project_and_sync_functions(
    context, rundb_mock, sync, has_functions, save
):
    url = "git://github.com/mlrun/project-demo.git#refs/commits/38699adc4016bf29d1f4ab11ddd70dcc4e569388"
    project = mlrun.load_project(
        context=str(context),
        url=url,
        sync_functions=sync,
        save=save,
        allow_cross_project=True,
    )
    assert has_functions == (len(project.spec._function_objects) > 0)

    if sync:
        function_names = project.spec._function_definitions.keys()
        assert has_functions == (len(function_names) > 0)
        for function_name in function_names:
            fn = project.get_function(function_name)
            normalized_name = mlrun.utils.helpers.normalize_name(function_name)
            assert fn.metadata.name == normalized_name, "func did not return"
            if save:
                assert normalized_name in rundb_mock._functions


def _assert_project_function_objects(project, expected_function_objects):
    project_function_objects = project.spec._function_objects
    assert len(project_function_objects) == len(expected_function_objects)
    for function_name, function_object in expected_function_objects.items():
        assert function_name in project_function_objects
        project_function = project_function_objects[function_name].to_dict()
        project_function["metadata"]["tag"] = (
            project_function["metadata"]["tag"] or "latest"
        )
        assert (
            deepdiff.DeepDiff(
                project_function,
                function_object.to_dict(),
                ignore_order=True,
                exclude_paths=["root['spec']['build']['code_origin']"],
            )
            == {}
        )


def test_set_function_requirements(rundb_mock):
    project = mlrun.projects.project.MlrunProject.from_dict(
        {
            "metadata": {
                "name": "newproj",
            },
            "spec": {
                "default_requirements": ["pandas>1, <3"],
            },
        }
    )
    project.set_function("hub://describe", "desc1", requirements=["x"])
    assert project.get_function("desc1", enrich=True).spec.build.requirements == [
        "x",
        "pandas>1, <3",
    ]

    fn = mlrun.import_function("hub://describe")
    project.set_function(fn, "desc2", requirements=["y"])
    assert project.get_function("desc2", enrich=True).spec.build.requirements == [
        "y",
        "pandas>1, <3",
    ]


@pytest.mark.parametrize(
    "current_run_state, expected_notifications_count",
    [
        (RunStatuses.running, 1),
        (RunStatuses.succeeded, 2),
        (RunStatuses.failed, 1),
    ],
)
def test_push_pipeline_notification_kfp_runner(
    current_run_state, expected_notifications_count
):
    notifications = [
        mlrun.model.Notification(
            name="slack",
            kind=mlrun.common.schemas.notification.NotificationKind.slack,
            when=["completed", "error"],
        ),
        mlrun.model.Notification(
            name="mail",
            kind=mlrun.common.schemas.notification.NotificationKind.mail,
            when=["completed"],
        ),
        mlrun.model.Notification(
            name="running-mail-notification",
            kind=mlrun.common.schemas.notification.NotificationKind.mail,
            when=["running"],
        ),
    ]
    project = mlrun.projects.project.MlrunProject.from_dict(
        {
            "metadata": {
                "name": "newproj",
            },
            "spec": {
                "default_requirements": ["pandas>1, <3"],
                "notifications": notifications,
            },
        }
    )
    with unittest.mock.patch(
        "mlrun.db.nopdb.NopDB.push_pipeline_notifications"
    ) as push_pipeline_notifications_mock:
        pipeline_id = "pipeline-id"
        message = "message"
        project.push_pipeline_notification_kfp_runner(
            pipeline_id=pipeline_id,
            message=message,
            current_run_state=current_run_state,
        )
        push_pipeline_notifications_mock.assert_called()
        notifications = push_pipeline_notifications_mock.call_args.args[2]
        assert len(notifications) == expected_notifications_count


def test_backwards_compatibility_get_non_normalized_function_name(rundb_mock):
    project = mlrun.projects.MlrunProject(
        mlrun.ProjectMetadata("project"),
        mlrun.projects.ProjectSpec(default_requirements=["pandas>1, <3"]),
    )
    func_name = "name_with_underscores"
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")

    func = mlrun.code_to_function(
        name=func_name,
        kind="job",
        image="mlrun/mlrun",
        handler="myhandler",
        filename=func_path,
    )
    # nuclio also normalizes the name, so we de-normalize the function name before storing it
    func.metadata.name = func_name

    # mock the normalize function response in order to insert a non-normalized function name to the db
    with unittest.mock.patch("mlrun.utils.normalize_name", return_value=func_name):
        project.set_function(name=func_name, func=func)

    # getting the function using the original non-normalized name, and ensure that querying it works
    enriched_function = project.get_function(key=func_name)
    assert enriched_function.metadata.name == func_name

    enriched_function = project.get_function(key=func_name, sync=True)
    assert enriched_function.metadata.name == func_name

    # override the function by sending an update request,
    # a new function is created, and the old one is no longer accessible
    normalized_function_name = mlrun.utils.normalize_name(func_name)
    func.metadata.name = normalized_function_name
    project.set_function(name=func_name, func=func)

    # using both normalized and non-normalized names to query the function
    enriched_function = project.get_function(key=normalized_function_name)
    assert enriched_function.metadata.name == normalized_function_name

    resp = project.get_function(key=func_name)
    assert resp.metadata.name == normalized_function_name


def test_set_function_underscore_name(rundb_mock):
    project = mlrun.projects.MlrunProject(
        mlrun.projects.ProjectMetadata("project"),
        mlrun.projects.ProjectSpec(default_requirements=["pandas>1, <3"]),
    )
    func_name = "name_with_underscores"

    # create a function with a name that includes underscores
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    func = mlrun.code_to_function(
        name=func_name,
        kind="job",
        image="mlrun/mlrun",
        handler="myhandler",
        filename=func_path,
    )
    project.set_function(name=func_name, func=func)

    # get the function using the original name (with underscores) and ensure that it works and returns normalized name
    normalized_name = mlrun.utils.normalize_name(func_name)
    enriched_function = project.get_function(key=func_name)
    assert enriched_function.metadata.name == normalized_name

    # get the function using a normalized name and make sure it works
    enriched_function = project.get_function(key=normalized_name)
    assert enriched_function.metadata.name == normalized_name


def test_set_func_with_tag():
    project = mlrun.projects.project.MlrunProject.from_dict(
        {
            "metadata": {
                "name": "newproj",
            },
            "spec": {
                "default_requirements": ["pandas"],
            },
        }
    )
    project.set_function(
        str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        "desc1",
        tag="v1",
        image="mlrun/mlrun",
    )

    func = project.get_function("desc1")
    assert func.metadata.tag == "v1"
    project.set_function(
        str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        "desc1",
        image="mlrun/mlrun",
    )
    func = project.get_function("desc1")
    assert func.metadata.tag == "latest"
    project.set_function(
        str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        "desc2",
        image="mlrun/mlrun",
    )
    func = project.get_function("desc2")
    assert func.metadata.tag == "latest"


def test_set_function_with_tagged_key():
    project = mlrun.new_project("set-func-tagged-key", save=False)
    # create 2 functions with different tags
    tag_v1 = "v1"
    tag_v2 = "v2"
    my_func_v1 = mlrun.code_to_function(
        filename=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        kind="job",
        tag=tag_v1,
    )
    my_func_v2 = mlrun.code_to_function(
        filename=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        kind="job",
        name="my_func",
        tag=tag_v2,
    )

    # set the functions
    # function key is <function name> ("handler")
    project.set_function(my_func_v1)
    # function key is <function name>:<tag> ("handler:v1")
    project.set_function(my_func_v1, tag=tag_v1)
    # function key is "my_func"
    project.set_function(my_func_v2, name=my_func_v2.metadata.name)
    # function key is "my_func:v2"
    project.set_function(my_func_v2, name=f"{my_func_v2.metadata.name}:{tag_v2}")

    assert len(project.spec._function_objects) == 4

    func = project.get_function(f"{my_func_v1.metadata.name}:{tag_v1}")
    assert func.metadata.tag == tag_v1

    func = project.get_function(my_func_v1.metadata.name, tag=tag_v1)
    assert func.metadata.tag == tag_v1

    func = project.get_function(my_func_v1.metadata.name)
    assert func.metadata.tag == tag_v1

    func = project.get_function(my_func_v2.metadata.name)
    assert func.metadata.tag == tag_v2

    func = project.get_function(f"{my_func_v2.metadata.name}:{tag_v2}")
    assert func.metadata.tag == tag_v2

    func = project.get_function(my_func_v2.metadata.name, tag=tag_v2)
    assert func.metadata.tag == tag_v2

    func = project.get_function(f"{my_func_v2.metadata.name}:{tag_v2}", tag=tag_v2)
    assert func.metadata.tag == tag_v2


def test_set_function_update_code():
    project = mlrun.new_project("set-func-update-code", save=False)
    for i in range(2):
        func = project.set_function(
            func=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
            name="handler",
            kind="job",
            image="mlrun/mlrun",
            handler="myhandler",
            tag="v1",
        )

        assert id(func) == id(project.get_function("handler")), (
            f"Function of index {i} was not set correctly"
        )
        assert id(func) == id(project.get_function("handler:v1")), (
            f"Function of index {i} was not set and tagged correctly"
        )


def test_set_function_with_conflicting_tag():
    project = mlrun.new_project("set-func-conflicting-tag", save=False)
    with pytest.raises(ValueError) as exc:
        project.set_function(
            func=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
            name="handler:v2",
            kind="job",
            image="mlrun/mlrun",
            handler="myhandler",
            tag="v1",
        )
    assert "Tag parameter (v1) and tag in function name (handler:v2) must match" in str(
        exc.value
    )


def test_set_function_with_multiple_tags():
    project = mlrun.new_project("set-func-multi-tags", save=False)
    name = "handler:v2:v3"
    with pytest.raises(ValueError) as exc:
        project.set_function(
            func=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
            name=name,
            kind="job",
            image="mlrun/mlrun",
            handler="myhandler",
        )
    assert (
        f"Function name ({name}) must be in the format <name>:<tag> or <name>"
        in str(exc.value)
    )


@pytest.mark.parametrize(
    "name, tag, expected_name, expected_tag",
    [
        ("handler:v2", None, "handler", "v2"),
        ("handler", None, "handler", "latest"),
        ("handler", "v2", "handler", "v2"),
    ],
)
def test_set_function_name_and_tag(name, tag, expected_name, expected_tag):
    project = mlrun.new_project("set-func-untagged-name", save=False)
    func = project.set_function(
        func=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        name=name,
        kind="job",
        image="mlrun/mlrun",
        handler="myhandler",
        tag=tag,
    )
    assert func.metadata.name == expected_name
    assert func.metadata.tag == expected_tag


def test_set_function_from_object():
    project = mlrun.new_project("set-func-from-object", save=False)
    func = mlrun.code_to_function(
        filename=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        kind="job",
        name="handler",
        image="mlrun/mlrun",
        handler="myhandler",
        tag="v1",
    )
    project_function = project.set_function(func)
    assert project_function.metadata.name == "handler"
    assert project_function.metadata.tag == "v1"

    project_function = project.get_function("handler")
    assert project_function.metadata.name == "handler"
    assert project_function.metadata.tag == "v1"

    assert "handler:v1" not in project.spec._function_objects


def test_set_function_from_object_override_tag():
    project = mlrun.new_project("set-func-from-object", save=False)
    func = mlrun.code_to_function(
        filename=str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
        kind="job",
        name="handler",
        image="mlrun/mlrun",
        handler="myhandler",
        tag="v1",
    )
    project_function_v2 = project.set_function(func, tag="v2")
    assert project_function_v2.metadata.name == "handler"
    assert project_function_v2.metadata.tag == "v2"

    project_function_v2 = project.get_function("handler")
    assert project_function_v2.metadata.name == "handler"
    assert project_function_v2.metadata.tag == "v2"

    project_function_v2 = project.get_function("handler:v2")
    assert project_function_v2.metadata.name == "handler"
    assert project_function_v2.metadata.tag == "v2"

    project_function_v3 = project.set_function(func, name="other-func:v3")
    assert project_function_v3.metadata.name == "other-func"
    assert project_function_v3.metadata.tag == "v3"

    project_function_v3 = project.get_function("other-func:v3")
    assert project_function_v3.metadata.name == "other-func"
    assert project_function_v3.metadata.tag == "v3"

    # only name param (other-func:v3) should be set
    assert "other-func" not in project.spec._function_objects

    # assert original function changed
    assert func.metadata.name == "other-func"
    assert func.metadata.tag == "v3"


def test_set_function_with_relative_path():
    project = mlrun.new_project("inline", context=str(assets_path()), save=False)

    project.set_function(
        "handler.py",
        "desc1",
        image="mlrun/mlrun",
    )

    func = project.get_function("desc1")
    assert func is not None and func.spec.build.origin_filename.startswith(
        str(assets_path())
    )


@pytest.mark.parametrize(
    "artifact_path,file_exists,expectation",
    [
        ("handler.py", True, does_not_raise()),
        ("handler.py", False, pytest.raises(OSError)),
    ],
)
def test_set_artifact_validates_file_exists(
    monkeypatch, artifact_path, file_exists, expectation
):
    artifact_key = "my-artifact"
    project = mlrun.new_project("inline", context=str(assets_path()), save=False)

    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda path: path == str(assets_path() / artifact_path) and file_exists,
    )

    with expectation:
        project.set_artifact(
            artifact_key,
            artifact_path,
        )
        assert project.spec.artifacts[0]["key"] == artifact_key
        assert project.spec.artifacts[0]["import_from"] == str(
            assets_path() / artifact_path
        )


def test_import_artifact_using_relative_path(tmp_path):
    project = mlrun.new_project("inline", context=str(tmp_path), save=False)

    # log an artifact and save the content/body in the object (inline)
    artifact = project.log_artifact(
        "x", body="123", is_inline=True, artifact_path=str(tmp_path)
    )
    assert artifact.spec.get_body() == "123"
    artifact.export(f"{tmp_path}/artifact.yaml")

    # importing the artifact using a relative path
    artifact = project.import_artifact("artifact.yaml", "y")
    assert artifact.spec.get_body() == "123"
    assert artifact.metadata.key == "y"
    assert artifact.spec.db_key == "y"


def test_import_artifact_retain_producer(rundb_mock):
    base_path = tests.conftest.results
    project_1 = mlrun.new_project(
        name="project-1", context=f"{base_path}/project_1", save=False
    )
    project_2 = mlrun.new_project(
        name="project-2", context=f"{base_path}/project_2", save=False
    )

    # set project owners
    project_1.spec.owner = "owner-1"

    # create an artifact with a 'run' producer
    artifact = mlrun.artifacts.Artifact(key="x", body="123", is_inline=True)
    run_name = "my-run"
    run_tag = "sometag123"

    # we set the producer as dict so the export will work
    artifact.producer = mlrun.artifacts.ArtifactProducer(
        kind="run",
        project=project_1.name,
        name=run_name,
        owner=project_1.spec.owner,
    ).get_meta()

    # imitate the artifact being produced by a run with uri and without a tag
    artifact.producer["uri"] = f"{project_1.name}/{run_tag}"
    artifact.producer["project"] = project_1.name

    # the uri is parsed when importing the artifact, so we set the expected producer
    # also, the project is removed from the producer when importing
    expected_producer = {
        "kind": "run",
        "name": run_name,
        "tag": run_tag,
        "owner": project_1.spec.owner,
    }

    # export the artifact
    artifact_path = f"{base_path}/my-artifact.yaml"
    artifact.export(artifact_path)

    # import the artifact to another project
    new_key = "y"
    imported_artifact = project_2.import_artifact(artifact_path, new_key)
    assert imported_artifact.producer == expected_producer

    # set the artifact on the first project
    project_1.set_artifact(artifact.key, artifact)
    project_1.save()

    # load a new project from the first project's context
    project_3 = mlrun.load_project(
        name="project-3", context=project_1.context, allow_cross_project=True
    )

    # make sure the artifact was registered with the new key
    loaded_artifact = project_3.get_artifact(new_key)
    assert loaded_artifact.producer == expected_producer


def test_replace_exported_artifact_producer(rundb_mock):
    base_path = tests.conftest.results
    project_1 = mlrun.new_project(
        name="project-1", context=f"{base_path}/project_1", save=False
    )
    project_2 = mlrun.new_project(
        name="project-2", context=f"{base_path}/project_2", save=False
    )

    # create an artifact with a 'project' producer
    key = "x"
    artifact = mlrun.artifacts.Artifact(key=key, body="123", is_inline=True)

    # we set the producer as dict so the export will work
    artifact.producer = mlrun.artifacts.ArtifactProducer(
        kind="project",
        project=project_1.name,
        name=project_1.name,
    ).get_meta()

    # export the artifact
    artifact_path = f"{base_path}/my-artifact.yaml"
    artifact.export(artifact_path)

    # import the artifact to another project
    new_key = "y"
    imported_artifact = project_2.import_artifact(artifact_path, new_key)
    assert imported_artifact.producer != artifact.producer
    assert imported_artifact.producer["name"] == project_2.name

    # set the artifact on the first project
    project_1.set_artifact(artifact.key, artifact)
    project_1.save()

    # load a new project from the first project's context
    project_3 = mlrun.load_project(
        name="project-3", context=project_1.context, allow_cross_project=True
    )

    # make sure the artifact was registered with the new project producer
    loaded_artifact = project_3.get_artifact(key)
    assert loaded_artifact.producer != artifact.producer
    assert loaded_artifact.producer["name"] == project_3.name


@pytest.mark.parametrize(
    "project_owner,username",
    [
        ("project-owner", None),
        (None, "username"),
        ("project-owner", "username"),
        (None, None),
    ],
)
def test_artifact_owner(
    rundb_mock, project_owner, username, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    if username:
        monkeypatch.setenv("V3IO_USERNAME", username)

    project = mlrun.new_project("artifact-owner", save=False, context=str(tmp_path))
    project.spec.artifact_path = str(tmp_path)
    project.spec.owner = project_owner
    artifact = project.log_artifact("x", body="123", format="txt")
    if username:
        assert artifact.producer.get("owner") == username
    else:
        assert artifact.producer.get("owner") == project_owner


def test_delete_artifacts_with_iteration(rundb_mock):
    project_name = "my-project"
    project = mlrun.new_project(project_name, save=False)

    artifact_key = "my-artifact"
    for iteration in range(1, 4):
        artifact = mlrun.artifacts.Artifact(
            key=artifact_key,
            body="123",
        )
        artifact.db_key = artifact_key
        artifact.iter = iteration
        # store the artifacts directly to the rundb as with project iteration is always 0
        rundb_mock.store_artifact(artifact_key, artifact.to_dict(), iter=iteration)

    artifacts = project.list_artifacts()
    assert len(artifacts) == 3

    artifact_2 = project.get_artifact(artifact_key, iter=2)
    assert artifact_2.iter == 2

    project.delete_artifact(artifact_2)

    artifacts = project.list_artifacts()
    assert len(artifacts) == 2


@pytest.mark.parametrize(
    "relative_artifact_path,project_context,expected_path,expected_in_context",
    [
        (
            "artifact.yml",
            "/project/context/assets",
            "/project/context/assets/artifact.yml",
            True,
        ),
        (
            "../../artifact.yml",
            "/project/assets/project/context",
            "/project/assets/artifact.yml",
            True,
        ),
        ("../artifact.json", "/project/context", "/project/artifact.json", True),
        ("v3io://artifact.zip", "/project/context", "v3io://artifact.zip", False),
        ("/artifact.json", "/project/context", "/artifact.json", False),
    ],
)
def test_get_item_absolute_path(
    relative_artifact_path, project_context, expected_path, expected_in_context
):
    with unittest.mock.patch("os.path.isfile", return_value=True):
        project = mlrun.new_project("inline", save=False)
        project.spec.context = project_context
        result, in_context = project.get_item_absolute_path(relative_artifact_path)
        assert result == expected_path and in_context == expected_in_context


def test_function_run_cli():
    # run function stored in the project spec
    project_dir_path = pathlib.Path(tests.conftest.results) / "project-run-func"
    function_path = pathlib.Path(__file__).parent / "assets" / "handler.py"
    project = mlrun.new_project("run-cli", str(project_dir_path), save=False)
    project.set_function(
        str(function_path),
        "my-func",
        image="mlrun/mlrun",
        handler="myhandler",
    )
    project.export()

    args = "-f my-func --local --dump -p x=3".split()
    out = tests.conftest.exec_mlrun(args, str(project_dir_path))
    assert out.find("state: completed") != -1, out
    assert out.find("y: 6") != -1, out  # = x * 2


def test_get_artifact_uri():
    project = mlrun.new_project("arti", save=False)
    uri = project.get_artifact_uri("x")
    assert uri == "store://artifacts/arti/x"
    uri = project.get_artifact_uri("y", category="model", tag="prod")
    assert uri == "store://models/arti/y:prod"


def test_export_to_zip(rundb_mock):
    project_dir_path = pathlib.Path(tests.conftest.results) / "zip-project"
    project = mlrun.new_project(
        "tozip", context=str(project_dir_path / "code"), save=False
    )
    project.set_function("hub://describe", "desc")
    with (project_dir_path / "code" / "f.py").open("w") as f:
        f.write("print(1)\n")

    zip_path = str(project_dir_path / "proj.zip")
    project.export(zip_path)

    assert os.path.isfile(str(project_dir_path / "code" / "project.yaml"))
    assert os.path.isfile(zip_path)

    zipf = zipfile.ZipFile(zip_path, "r")
    assert set(zipf.namelist()) == {"./", "f.py", "project.yaml"}

    # check upload to (remote) DataItem
    project.export("memory://x.zip")
    assert mlrun.get_dataitem("memory://x.zip").stat().size


def test_export_to_zip_downloads_store_function_code(rundb_mock, cwd_in_tmp_path):
    """Zip-export: store:// function source is downloaded into the project
    context and project.yaml is rewritten to a local relative path inside
    the zip."""
    project_dir = cwd_in_tmp_path / "store-zip-project"
    project_dir.mkdir(parents=True)

    # Local source file that will be uploaded as a CodeArtifact.
    handler_path = project_dir / "handler_source.py"
    handler_body = "def my_func(context, p1=1):\n    return {'echo': p1}\n"
    handler_path.write_text(handler_body)

    project = mlrun.new_project(
        "tozipstore", context=str(project_dir / "code"), save=False
    )

    # Log the code file so rundb_mock has a real artifact backing the
    # store:// URI we hand to set_function. Use the artifact's canonical
    # uri rather than reconstructing one with an f-string template.
    code_artifact = project.log_code_file(
        key="my_handler", local_path=str(handler_path)
    )
    store_uri = code_artifact.uri

    project.set_function(
        func=store_uri, name="my-func", kind="job", handler="handler_source:my_func"
    )

    zip_path = str(project_dir / "proj.zip")
    project.export(zip_path)

    # Unzip and inspect contents.
    extract_dir = project_dir / "extracted"
    extract_dir.mkdir()
    with zipfile.ZipFile(zip_path, "r") as zipf:
        zipf.extractall(extract_dir)

    # The downloaded code file lives under .mlrun/code/<basename>_<hash16>.py.
    code_files = list((extract_dir / ".mlrun" / "code").glob("*.py"))
    assert len(code_files) == 1, (
        f"expected exactly one downloaded code file, got {code_files}"
    )
    assert code_files[0].read_text() == handler_body, (
        "downloaded file content must match original"
    )

    # Embedded project.yaml: function entry's url is rewritten to the
    # local relative path, NOT the original store:// URI.
    project_data = yaml.safe_load((extract_dir / "project.yaml").read_text())
    function_entries = [
        f for f in project_data["spec"]["functions"] if f["name"] == "my-func"
    ]
    assert len(function_entries) == 1
    rewritten_url = function_entries[0]["url"]
    assert not rewritten_url.startswith("store://"), (
        f"function url must not be a store:// URI after rewrite, got {rewritten_url!r}"
    )
    assert rewritten_url.startswith(".mlrun/code/"), (
        f"function url must point at the downloaded local path, got {rewritten_url!r}"
    )
    assert rewritten_url == f".mlrun/code/{code_files[0].name}", (
        "function url must reference the actual downloaded file"
    )


def test_export_to_yaml_keeps_store_uri(rundb_mock, cwd_in_tmp_path):
    """YAML-only export does NOT download or rewrite — store:// URIs are
    preserved verbatim because same-cluster round-trip resolves them at
    load time via _init_function_from_dict."""
    project_dir = cwd_in_tmp_path / "store-yaml-project"
    project_dir.mkdir(parents=True)

    handler_path = project_dir / "handler_source.py"
    handler_path.write_text("def my_func(context, p1=1):\n    return p1\n")

    project = mlrun.new_project(
        "toyamlstore", context=str(project_dir / "code"), save=False
    )
    code_artifact = project.log_code_file(
        key="my_handler", local_path=str(handler_path)
    )
    store_uri = code_artifact.uri

    project.set_function(
        func=store_uri, name="my-func", kind="job", handler="handler_source:my_func"
    )

    yaml_path = str(project_dir / "project.yaml")
    project.export(yaml_path)

    yaml_content = pathlib.Path(yaml_path).read_text()
    assert store_uri in yaml_content, (
        "YAML-only export must preserve store:// URI verbatim (no download, no rewrite)"
    )
    # No .mlrun/code/ directory should be created for YAML-only exports.
    # (export() would create it relative to the YAML file's parent if the
    # zip branch were taken in error.)
    assert not (project_dir / ".mlrun" / "code").exists(), (
        "YAML-only export must not create .mlrun/code/ download directory"
    )


def test_export_to_zip_raises_on_unresolvable_store_uri(rundb_mock, tmp_path):
    """Fail-fast: a store:// URI with no backing artifact aborts the export
    with MLRunRuntimeError; the partial zip is not produced and the user's
    in-memory project state is unchanged."""
    project_dir = tmp_path / "store-zip-broken-project"
    project_dir.mkdir(parents=True)

    project = mlrun.new_project(
        "tozipstorebroken", context=str(project_dir / "code"), save=False
    )
    # No log_code_file — the store:// URI below points at nothing.
    broken_uri = f"store://artifacts/{project.metadata.name}/missing_handler"
    project.set_function(
        func=broken_uri, name="my-func", kind="job", handler="missing:fn"
    )

    zip_path = str(project_dir / "proj.zip")
    with pytest.raises(mlrun.errors.MLRunRuntimeError, match="my-func"):
        project.export(zip_path)

    # In-memory state is unchanged after the failed export.
    func_def = project.spec._function_definitions["my-func"]
    assert func_def["url"] == broken_uri, (
        f"in-memory function source must be unchanged after failed export, "
        f"got {func_def.get('url')!r}"
    )
    # No partial zip should be produced when the export aborts.
    assert not pathlib.Path(zip_path).exists(), (
        "fail-fast export must not leave a partial zip on disk"
    )


def test_export_to_zip_raises_on_download_failure(
    rundb_mock, cwd_in_tmp_path, monkeypatch
):
    """Different failure path from unresolvable-artifact: the artifact IS
    resolvable but `mlrun.get_dataitem(target_path).download(...)` raises
    OSError (network/permission failure). Same fail-fast contract —
    MLRunRuntimeError aborts the export, in-memory state untouched."""
    project_dir = cwd_in_tmp_path / "store-zip-download-failure"
    project_dir.mkdir(parents=True)

    handler_path = project_dir / "handler_source.py"
    handler_path.write_text("def my_func(context):\n    return 1\n")

    project = mlrun.new_project(
        "tozipdlfail", context=str(project_dir / "code"), save=False
    )
    code_artifact = project.log_code_file(
        key="my_handler", local_path=str(handler_path)
    )
    store_uri = code_artifact.uri
    project.set_function(
        func=store_uri, name="my-func", kind="job", handler="handler_source:my_func"
    )

    # Patch get_dataitem so its returned object's .download() raises.
    # monkeypatch auto-restores after the test.
    class _BoomDataItem:
        def download(self, target):
            raise OSError("simulated network or permission failure")

    monkeypatch.setattr(
        mlrun,
        "get_dataitem",
        lambda *args, **kwargs: _BoomDataItem(),
    )

    zip_path = str(project_dir / "proj.zip")
    with pytest.raises(mlrun.errors.MLRunRuntimeError, match="my-func"):
        project.export(zip_path)

    # In-memory state unchanged.
    func_def = project.spec._function_definitions["my-func"]
    assert func_def["url"] == store_uri
    assert not pathlib.Path(zip_path).exists(), (
        "fail-fast export must not leave a partial zip on disk"
    )


def test_export_to_zip_downloads_store_workflow_code(rundb_mock, cwd_in_tmp_path):
    """Zip-export: store:// workflow source is downloaded into the project
    context and the embedded project.yaml's workflow path is rewritten to a
    local relative path. Same behavior as functions, but on `_workflows`.

    Note: `set_workflow(store://...)` requires a file suffix on the URI
    (e.g. `.py`) — `_validate_file_path` rejects suffix-less remote URLs.
    Tests that the export rewrite restores in-memory state on success.
    """
    project_dir = cwd_in_tmp_path / "store-zip-workflow-project"
    project_dir.mkdir(parents=True)

    workflow_source = project_dir / "workflow_source.py"
    workflow_body = (
        "from kfp import dsl\n\n@dsl.pipeline(name='p')\ndef pipeline():\n    pass\n"
    )
    workflow_source.write_text(workflow_body)

    project = mlrun.new_project(
        "tozipstoreworkflow", context=str(project_dir / "code"), save=False
    )

    workflow_artifact = project.log_code_file(
        key="my_workflow.py",
        local_path=str(workflow_source),
        code_type="workflow",
    )
    workflow_store_uri = workflow_artifact.uri
    project.set_workflow("main", workflow_store_uri)

    zip_path = str(project_dir / "proj.zip")
    project.export(zip_path)

    # Unzip and confirm the workflow source landed under .mlrun/code/.
    extract_dir = project_dir / "extracted"
    extract_dir.mkdir()
    with zipfile.ZipFile(zip_path, "r") as zipf:
        zipf.extractall(extract_dir)

    code_files = list((extract_dir / ".mlrun" / "code").glob("my_workflow*.py"))
    assert len(code_files) == 1, (
        f"expected exactly one downloaded workflow file, got {code_files}"
    )
    assert code_files[0].read_text() == workflow_body, (
        "downloaded workflow content must match original"
    )

    # Embedded project.yaml: workflow entry's path is rewritten to the actual
    # downloaded local path, NOT the original store:// URI.
    project_data = yaml.safe_load((extract_dir / "project.yaml").read_text())
    workflow_entries = [
        w for w in project_data["spec"]["workflows"] if w["name"] == "main"
    ]
    assert len(workflow_entries) == 1
    rewritten_path = workflow_entries[0]["path"]
    assert rewritten_path == f".mlrun/code/{code_files[0].name}", (
        f"workflow path must reference the downloaded local file, "
        f"got {rewritten_path!r}"
    )

    # In-memory state restored on success — workflow_spec.path is back to
    # the original store:// URI.
    assert project.spec._workflows["main"].path == workflow_store_uri, (
        f"in-memory workflow path must be restored after export, "
        f"got {project.spec._workflows['main'].path!r}"
    )


def test_export_to_zip_downloads_store_function_code_for_runtime_object(
    rundb_mock, cwd_in_tmp_path
):
    """Runtime-object branch of the export walker: function assigned via
    `project.spec.functions = [runtime_obj]` stores a BaseRuntime whose
    source lives at `spec.build.source` (separate code path from the
    dict-form `set_function(func=store_uri)`).
    """
    project_dir = cwd_in_tmp_path / "store-zip-runtime"
    project_dir.mkdir(parents=True)

    handler_path = project_dir / "handler_source.py"
    handler_path.write_text("def my_func(context):\n    return 1\n")

    project = mlrun.new_project(
        "toziprt", context=str(project_dir / "code"), save=False
    )
    code_artifact = project.log_code_file(
        key="rt_handler", local_path=str(handler_path)
    )
    store_uri = code_artifact.uri

    rt = mlrun.code_to_function(
        name="rt-fn",
        kind="job",
        filename=str(handler_path),
        handler="my_func",
        image="mlrun/mlrun",
    )
    rt.spec.build.source = store_uri
    project.spec.functions = [rt]

    zip_path = str(project_dir / "proj.zip")
    project.export(zip_path)

    extract_dir = project_dir / "extracted"
    extract_dir.mkdir()
    with zipfile.ZipFile(zip_path, "r") as zipf:
        zipf.extractall(extract_dir)

    code_files = list((extract_dir / ".mlrun" / "code").glob("rt_handler*.py"))
    assert len(code_files) == 1, (
        f"expected exactly one downloaded code file, got {code_files}"
    )

    project_data = yaml.safe_load((extract_dir / "project.yaml").read_text())
    function_entries = [
        f for f in project_data["spec"]["functions"] if f["name"] == "rt-fn"
    ]
    assert len(function_entries) == 1
    rewritten_source = function_entries[0]["spec"]["spec"]["build"]["source"]
    assert rewritten_source == f".mlrun/code/{code_files[0].name}", (
        f"runtime function spec.build.source must be rewritten to local "
        f"arcname, got {rewritten_source!r}"
    )

    restored_rt = project.spec._function_definitions["rt-fn"]
    assert restored_rt.spec.build.source == store_uri, (
        f"in-memory runtime source must be restored after export, "
        f"got {restored_rt.spec.build.source!r}"
    )


def test_export_to_zip_keeps_context_yaml_loadable(rundb_mock, cwd_in_tmp_path):
    """After `export("proj.zip")`, the on-disk `<context>/project.yaml`
    must still carry the ORIGINAL store:// URIs, not the .mlrun/code/...
    arcnames that only resolve inside the zip. Otherwise
    `load_project(<context>)` after the export would fail because those
    local paths don't exist outside the zip.

    Regression guard for: zip export rewriting the on-disk yaml in place.
    """
    project_dir = cwd_in_tmp_path / "store-zip-keepyaml"
    project_dir.mkdir(parents=True)

    handler_path = project_dir / "handler_source.py"
    handler_path.write_text("def my_func(context):\n    return 1\n")

    context_dir = project_dir / "code"
    project = mlrun.new_project("tozipkeep", context=str(context_dir), save=False)
    code_artifact = project.log_code_file(
        key="my_handler", local_path=str(handler_path)
    )
    store_uri = code_artifact.uri
    project.set_function(
        func=store_uri, name="my-func", kind="job", handler="handler_source:my_func"
    )

    zip_path = str(project_dir / "proj.zip")
    project.export(zip_path)

    # Post-condition 1: on-disk project.yaml exists and preserves the
    # original store:// URI.
    on_disk_yaml = context_dir / "project.yaml"
    assert on_disk_yaml.exists(), "on-disk project.yaml must be written"
    on_disk_data = yaml.safe_load(on_disk_yaml.read_text())
    on_disk_funcs = [
        f for f in on_disk_data["spec"]["functions"] if f["name"] == "my-func"
    ]
    assert len(on_disk_funcs) == 1
    assert on_disk_funcs[0]["url"] == store_uri, (
        f"on-disk yaml must keep the original store:// URI so "
        f"load_project(<context>) resolves it, got {on_disk_funcs[0]['url']!r}"
    )

    # Post-condition 2: zip's embedded project.yaml has the REWRITTEN path
    # (so the zip is self-contained). Same export call, divergent content.
    extract_dir = project_dir / "extracted"
    extract_dir.mkdir()
    with zipfile.ZipFile(zip_path, "r") as zipf:
        zipf.extractall(extract_dir)
    in_zip_data = yaml.safe_load((extract_dir / "project.yaml").read_text())
    in_zip_funcs = [
        f for f in in_zip_data["spec"]["functions"] if f["name"] == "my-func"
    ]
    assert in_zip_funcs[0]["url"].startswith(".mlrun/code/"), (
        f"zip-embedded yaml must use the rewritten local arcname, "
        f"got {in_zip_funcs[0]['url']!r}"
    )

    # Post-condition 3: load_project(<context>) still works after export.
    reloaded = mlrun.load_project(str(context_dir), save=False)
    reloaded_funcs = [f for f in reloaded.spec.functions if f["name"] == "my-func"]
    assert len(reloaded_funcs) == 1
    assert reloaded_funcs[0]["url"] == store_uri, (
        f"load_project(<context>) after export must still see the original "
        f"store:// URI, got {reloaded_funcs[0]['url']!r}"
    )


def test_function_receives_project_artifact_path(
    rundb_mock, cwd_in_tmp_path, monkeypatch
):
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    monkeypatch.setattr(mlrun.mlconf, "artifact_path", "/tmp")
    proj1 = mlrun.new_project("proj1", save=False)

    # expected to call `get_project`
    mlrun.get_run_db().store_project("proj1", proj1)
    func1 = mlrun.code_to_function(
        "func", kind="job", image="mlrun/mlrun", handler="myhandler", filename=func_path
    )
    run1 = func1.run(local=True)
    # because there is not artifact path in the project, then the default artifact path is used
    assert run1.spec.output_path == mlrun.mlconf.artifact_path
    rundb_mock.reset()

    proj1.spec.artifact_path = "/var"
    mlrun.get_run_db().store_project("proj1", proj1)

    func2 = mlrun.code_to_function(
        "func", kind="job", image="mlrun/mlrun", handler="myhandler", filename=func_path
    )
    run2 = func2.run(local=True)
    assert run2.spec.output_path == proj1.spec.artifact_path

    run3 = func2.run(local=True, output_path="/not/tmp")
    assert run3.spec.output_path == "/not/tmp"

    # expected to call `get_project`
    mlrun.get_run_db().store_project("proj1", proj1)

    run4 = func2.run(local=True, project="proj1")
    assert run4.spec.output_path == proj1.spec.artifact_path

    rundb_mock.reset()
    mlrun.pipeline_context.clear(with_project=True)

    proj1.set_function(func_path, "func", kind="job", image="mlrun/mlrun")
    run = proj1.run_function("func", local=True)
    assert run.spec.output_path == proj1.spec.artifact_path

    run = proj1.run_function("func", local=True, output_path="/not/tmp")
    assert run.spec.output_path == "/not/tmp"


def test_function_receives_project_default_image(cwd_in_tmp_path, monkeypatch):
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    monkeypatch.setattr(mlrun.mlconf, "artifact_path", "/tmp")
    proj1 = mlrun.new_project("proj1", save=False)
    default_image = "myrepo/myimage1"

    # Without a project default image, set_function with file-path in context and repo for remote kind must get an image
    with pytest.raises(ValueError, match="image must be provided"):
        proj1.set_source("git://mock.git", pull_at_runtime=False)
        # Specify the relative path for the file to be considered in the project's context
        proj1.set_function(
            func="./assets/handler.py",
            name="func",
            kind="job",
            handler="myhandler",
            with_repo=True,
        )

    proj1.set_default_image(default_image)
    proj1.set_function(func=func_path, name="func", kind="job", handler="myhandler")

    # Functions should remain without the default image in the project cache (i.e. without enrichment). Only with
    # enrichment, the default image should apply
    non_enriched_function = proj1.get_function("func", enrich=False)
    assert non_enriched_function.spec.image == ""
    enriched_function = proj1.get_function("func", enrich=True)
    assert enriched_function.spec.image == default_image

    # Same check - with a function object
    func1 = mlrun.code_to_function(
        "func2", kind="job", handler="myhandler", filename=func_path
    )
    proj1.set_function(func1, name="func2")

    non_enriched_function = proj1.get_function("func2", enrich=False)
    assert non_enriched_function.spec.image == ""
    enriched_function = proj1.get_function("func2", enrich=True)
    assert enriched_function.spec.image == default_image

    # If function already had an image, the default image must not override
    func1.spec.image = "some/other_image"
    proj1.set_function(func1, name="func3")

    enriched_function = proj1.get_function("func3", enrich=True)
    assert enriched_function.spec.image == "some/other_image"

    # Enrich the function in-place. Validate that changing the default image affects this function
    proj1.get_function("func", enrich=True, copy_function=False)
    new_default_image = "mynewrepo/mynewimage1"
    proj1.set_default_image(new_default_image)

    enriched_function = proj1.get_function("func")
    assert enriched_function.spec.image == new_default_image


def test_function_not_enriched_with_project_default_function_node_selector(monkeypatch):
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    monkeypatch.setattr(mlrun.mlconf, "artifact_path", "/tmp")
    proj1 = mlrun.new_project("proj1", save=False)
    default_function_node_selector = {"gpu": "true"}

    non_enriched_function = proj1.set_function(
        func=func_path,
        name="func",
        kind="job",
        image="mlrun/mlrun",
        handler="myhandler",
    )
    assert non_enriched_function.spec.node_selector == {}

    proj1.default_function_node_selector = default_function_node_selector
    enriched_function = proj1.get_function("func", enrich=True)
    # Check that function is not affected by project
    assert (
        enriched_function.spec.node_selector == non_enriched_function.spec.node_selector
    )

    # Same check - with a function object
    func1 = mlrun.code_to_function(
        "func2",
        kind="job",
        handler="myhandler",
        image="mlrun/mlrun",
        filename=func_path,
    )
    proj1.set_function(func1, name="func2")

    non_enriched_function = proj1.get_function("func2", enrich=False)
    assert non_enriched_function.spec.node_selector == {}

    enriched_function = proj1.get_function("func2", enrich=True)
    assert enriched_function.spec.node_selector == {}

    # If a function already has a node selector defined, the project-level node selector should merge with it,
    # but only apply the merged node selector to the job object. The function itself should remain unaffected.
    func1.spec.node_selector = {"zone": "us-west"}
    proj1.set_function(func1, name="func3")

    enriched_function = proj1.get_function("func3", enrich=True)
    assert enriched_function.spec.node_selector == {"zone": "us-west"}


def test_project_exports_default_image():
    project_file_path = pathlib.Path(tests.conftest.results) / "project.yaml"
    default_image = "myrepo/myimage1"
    project = mlrun.new_project("proj1", save=False)
    project.set_default_image(default_image)

    project.export(str(project_file_path))
    imported_project = mlrun.load_project(
        "./", str(project_file_path), save=False, allow_cross_project=True
    )
    assert imported_project.default_image == default_image


def test_run_function_passes_project_artifact_path(
    rundb_mock, cwd_in_tmp_path, monkeypatch
):
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    monkeypatch.setattr(mlrun.mlconf, "artifact_path", "/tmp")

    proj1 = mlrun.new_project("proj1", save=False)
    proj1.set_function(func_path, "f1", image="mlrun/mlrun", handler="myhandler")

    # expected to call `get_project` because there is no proj1.artifact_path
    mlrun.get_run_db().store_project("proj1", proj1)
    run1 = proj1.run_function("f1", local=True)
    assert run1.spec.output_path == mlrun.mlconf.artifact_path
    rundb_mock.reset()

    mlrun.get_run_db().store_project("proj1", proj1)
    proj1.spec.artifact_path = "/var"

    run2 = proj1.run_function("f1", local=True)
    assert run2.spec.output_path == proj1.spec.artifact_path

    monkeypatch.setattr(mlrun.pipeline_context, "workflow_artifact_path", "/data")
    run3 = proj1.run_function("f1", local=True)
    assert run3.spec.output_path == mlrun.pipeline_context.workflow_artifact_path

    # without using project's run_function
    run4 = mlrun.run_function(proj1.get_function("f1"))
    assert run4.spec.output_path == mlrun.pipeline_context.workflow_artifact_path

    # without using project's run_function, but passing project object instead
    run5 = mlrun.run_function(proj1.get_function("f1"), project_object=proj1)
    assert run5.spec.output_path == mlrun.pipeline_context.workflow_artifact_path

    mlrun.pipeline_context.clear(with_project=True)
    # expected to call `get_project`
    mlrun.get_run_db().store_project("proj1", proj1)
    run6 = mlrun.run_function(proj1.get_function("f1"), project_object=proj1)
    assert run6.spec.output_path == proj1.spec.artifact_path


@pytest.mark.parametrize(
    "workflow_path,exception,engine",
    [
        (
            "./",
            pytest.raises(
                mlrun.errors.MLRunInvalidArgumentError,
                match=str(
                    re.escape(
                        "Invalid 'workflow_path': './'. Got a path to a non-existing file. Path must be absolute or "
                        "relative to the project code path i.e. <project.spec.get_code_path()>/<workflow_path>)."
                    )
                ),
            ),
            None,
        ),
        (
            "https://test",
            pytest.raises(
                mlrun.errors.MLRunInvalidArgumentError,
                match=str(
                    re.escape(
                        "Invalid 'workflow_path': 'https://test'. Got a remote URL without a file suffix."
                    )
                ),
            ),
            None,
        ),
        (
            "",
            pytest.raises(
                mlrun.errors.MLRunInvalidArgumentError,
                match=str(re.escape("workflow_path must be provided.")),
            ),
            None,
        ),
        ("https://test.py", does_not_raise(), None),
        # relative path
        ("./workflow.py", does_not_raise(), None),
        ("./assets/handler.py", does_not_raise(), None),
        # only file name
        ("workflow.py", does_not_raise(), None),
        ("assets/handler.py", does_not_raise(), None),
        # absolute path
        (
            str(pathlib.Path(__file__).parent / "assets" / "handler.py"),
            does_not_raise(),
            None,
        ),
        # absolute path that doesn't exist
        (
            str(pathlib.Path("/non_existing_file.py")),
            pytest.raises(
                mlrun.errors.MLRunInvalidArgumentError,
                match=str(
                    re.escape(
                        "Invalid 'workflow_path': '/non_existing_file.py'. Got a path to a non-existing file. "
                        "Path must be absolute or relative to the project code path i.e. "
                        "<project.spec.get_code_path()>/<workflow_path>)."
                    )
                ),
            ),
            None,
        ),
        # relative path with engine="remote", should not raise an error since the file does not need to exist locally
        ("./remote_workflow.py", does_not_raise(), "remote"),
        ("./remote_workflow.py", does_not_raise(), "remote:local"),
        ("./remote_workflow.py", does_not_raise(), "remote:kfp"),
    ],
)
def test_set_workflow_path_validation(
    chdir_to_test_location, workflow_path, exception, engine
):
    proj = mlrun.new_project("proj", save=False)
    with exception:
        proj.set_workflow("main", workflow_path, engine=engine)


def test_set_workflow_local_engine():
    proj = mlrun.new_project("proj", save=False)
    with pytest.raises(ValueError):
        proj.set_workflow("main", "workflow.py", schedule="*/5 * * * *", engine="local")


def _workflow_entry_path(project, workflow_name):
    """Look up a workflow's path on the project via the public spec.workflows
    list. Raises if the workflow is not present."""
    for wf in project.spec.workflows:
        if wf["name"] == workflow_name:
            return wf["path"]
    raise AssertionError(f"workflow {workflow_name!r} not found on project")


def test_set_workflow_accepts_store_uri_with_workflow_code_type(
    rundb_mock, cwd_in_tmp_path
):
    """log_code_file(code_type='workflow') → set_workflow(store_uri) succeeds."""
    project = mlrun.new_project(
        "set-wf-store-ok", context=str(cwd_in_tmp_path), save=False
    )
    workflow_src = cwd_in_tmp_path / "my_pipeline.py"
    workflow_src.write_text("def pipeline(): pass\n")

    artifact = project.log_code_file(
        key="my_pipeline_code",
        local_path=str(workflow_src),
        code_type="workflow",
    )

    # Should not raise.
    project.set_workflow("my_pipeline", workflow_path=artifact.uri, engine="kfp")
    assert _workflow_entry_path(project, "my_pipeline") == artifact.uri


def test_set_workflow_rejects_store_uri_with_wrong_code_type(
    rundb_mock, cwd_in_tmp_path
):
    """log_code_file(code_type='function') → set_workflow(store_uri) raises."""
    project = mlrun.new_project(
        "set-wf-store-bad", context=str(cwd_in_tmp_path), save=False
    )
    func_src = cwd_in_tmp_path / "my_handler.py"
    func_src.write_text("def handler(): pass\n")

    artifact = project.log_code_file(
        key="not_a_workflow",
        local_path=str(func_src),
        code_type="function",
    )

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="code_type"):
        project.set_workflow("my_pipeline", workflow_path=artifact.uri, engine="kfp")


def test_set_workflow_rejects_store_uri_with_non_code_artifact(
    rundb_mock, cwd_in_tmp_path
):
    """A store:// URI pointing at a non-code artifact (e.g. a model/dataset)
    must be rejected at set_workflow, not silently accepted."""
    project = mlrun.new_project(
        "set-wf-non-code", context=str(cwd_in_tmp_path), save=False
    )
    src = cwd_in_tmp_path / "model.pkl"
    src.write_bytes(b"binary model bytes")
    # log_artifact creates a generic Artifact (kind='artifact'), not a CodeArtifact.
    artifact = project.log_artifact("not_a_code_artifact", local_path=str(src))

    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="expected a code artifact"
    ):
        project.set_workflow("my_pipeline", workflow_path=artifact.uri, engine="kfp")


def test_set_workflow_propagates_resolver_error(monkeypatch):
    """All resolver errors propagate (typo'd key → MLRunNotFoundError, DB
    unreachable → MLRunRuntimeError, etc.). set_workflow has no deferral
    fallback — get_store_resource is a metadata-only DB read and is
    expected to work in any client setup with backend connectivity."""

    def _raise(*args, **kwargs):
        raise mlrun.errors.MLRunNotFoundError("artifact not found")

    monkeypatch.setattr(mlrun.datastore, "get_store_resource", _raise)
    project = mlrun.new_project("set-wf-typo", save=False)
    store_uri = "store://artifacts/set-wf-typo/typoed_key"

    with pytest.raises(mlrun.errors.MLRunNotFoundError, match="artifact not found"):
        project.set_workflow("my_pipeline", workflow_path=store_uri, engine="kfp")


@pytest.mark.parametrize(
    "remote_path",
    [
        "store://artifacts/set-wf-embed-remote/some_key",
        "s3://bucket/some/workflow.py",
        "git://github.com/org/repo.git#main",
    ],
)
def test_set_workflow_rejects_embed_with_remote_path(remote_path):
    """embed=True opens workflow_path as a local file, so any "://" URL would
    otherwise raise an opaque FileNotFoundError downstream. Reject up front
    with a clear path-forward message."""
    project = mlrun.new_project("set-wf-embed-remote", save=False)

    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError,
        match="embed=True is not supported for remote workflow_path",
    ):
        project.set_workflow(
            "my_pipeline", workflow_path=remote_path, embed=True, engine="kfp"
        )


def test_workflow_spec_get_source_file_resolves_store_uri(rundb_mock, cwd_in_tmp_path):
    """WorkflowSpec(path='store://...').get_source_file resolves to local file."""
    src = cwd_in_tmp_path / "pipeline_v1.py"
    src.write_text("def pipeline(): return 'v1'\n")
    project = mlrun.new_project(
        "wf-spec-resolve", context=str(cwd_in_tmp_path), save=False
    )
    artifact = project.log_code_file(
        key="my_workflow", local_path=str(src), code_type="workflow"
    )

    spec = mlrun.projects.pipelines.WorkflowSpec(path=artifact.uri)
    workflow_file = spec.get_source_file(
        context=str(cwd_in_tmp_path), project_name="wf-spec-resolve"
    )

    assert os.path.isfile(workflow_file)
    assert pathlib.Path(workflow_file).read_text() == src.read_text()
    # Resolved file lives under <context>/.mlrun/code/
    assert ".mlrun/code" in workflow_file


def test_workflow_spec_get_source_file_rejects_store_uri_with_wrong_code_type(
    rundb_mock, cwd_in_tmp_path
):
    """get_source_file raises when the resolved artifact has wrong code_type."""
    src = cwd_in_tmp_path / "handler.py"
    src.write_text("def handler(): pass\n")
    project = mlrun.new_project(
        "wf-spec-bad-type", context=str(cwd_in_tmp_path), save=False
    )
    artifact = project.log_code_file(
        key="not_a_workflow", local_path=str(src), code_type="function"
    )
    spec = mlrun.projects.pipelines.WorkflowSpec(path=artifact.uri)

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="code_type"):
        spec.get_source_file(
            context=str(cwd_in_tmp_path), project_name="wf-spec-bad-type"
        )


def test_workflow_spec_get_source_file_rejects_non_code_artifact(
    rundb_mock, cwd_in_tmp_path
):
    """get_source_file raises when the resolved artifact is not a code artifact
    (e.g. user pointed at a model/dataset). Defense-in-depth on the runner-pod
    side; mirrors set_workflow's client-side check."""
    src = cwd_in_tmp_path / "model.pkl"
    src.write_bytes(b"binary model bytes")
    project = mlrun.new_project(
        "wf-spec-non-code", context=str(cwd_in_tmp_path), save=False
    )
    artifact = project.log_artifact("not_a_code_artifact", local_path=str(src))
    spec = mlrun.projects.pipelines.WorkflowSpec(path=artifact.uri)

    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="expected a code artifact"
    ):
        spec.get_source_file(
            context=str(cwd_in_tmp_path), project_name="wf-spec-non-code"
        )


def test_validate_workflow_code_artifact_pure():
    """The pure-validation helper handles the kind/code_type matrix in isolation.

    This is the seam the integration tests above cover via set_workflow /
    get_source_file end-to-end; testing it directly pins the matrix without
    rebuilding rundb mocks.
    """
    validate = mlrun.projects.pipelines._validate_workflow_code_artifact

    # accepted: kind='code' + code_type='workflow'
    ok = mlrun.artifacts.CodeArtifact(
        key="ok",
        src_path="ok.py",
        code_type=mlrun.artifacts.CodeArtifactCodeType.workflow,
    )
    validate(ok, "store://artifacts/p/ok")

    # accepted: kind='code' + code_type=None (older clients, backward compat)
    legacy = mlrun.artifacts.CodeArtifact(key="legacy", src_path="legacy.py")
    legacy.spec.code_type = None
    validate(legacy, "store://artifacts/p/legacy")

    # rejected: kind='code' + code_type='function'
    function_kind = mlrun.artifacts.CodeArtifact(
        key="function_kind",
        code_type=mlrun.artifacts.CodeArtifactCodeType.function,
    )
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="expected 'workflow'"
    ):
        validate(function_kind, "store://artifacts/p/function_kind")

    # rejected: kind='artifact' (a generic non-code artifact)
    not_code = mlrun.artifacts.Artifact(key="not_code")
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="expected a code artifact"
    ):
        validate(not_code, "store://artifacts/p/not_code")


@pytest.mark.parametrize(
    "workflow_path, expected_after_rewrite",
    [
        # Local paths under the project code path get relativized.
        ("/path/to/project/workflow.py", "./workflow.py"),
        ("/path/to/project/subdir/workflow.py", "./subdir/workflow.py"),
        # Local paths outside the project code path are left as-is.
        ("/other/place/workflow.py", "/other/place/workflow.py"),
        # URL paths must be left as-is — the runner pod resolves them verbatim.
        (
            "store://artifacts/some-proj/some_key",
            "store://artifacts/some-proj/some_key",
        ),
        ("s3://bucket/dir/workflow.py", "s3://bucket/dir/workflow.py"),
        ("git://github.com/org/repo.git#main", "git://github.com/org/repo.git#main"),
        # Empty / None pass through unchanged.
        ("", ""),
        (None, None),
    ],
)
def test_remote_runner_resolve_relative_workflow_path(
    workflow_path, expected_after_rewrite
):
    """_RemoteRunner.resolve_relative_workflow_path: convert project-local paths
    to ``./relative`` form; leave URL paths verbatim so the runner pod can
    resolve them via WorkflowSpec.get_source_file."""
    result = mlrun.projects.pipelines._RemoteRunner.resolve_relative_workflow_path(
        workflow_path, "/path/to/project"
    )
    assert result == expected_after_rewrite


@pytest.mark.parametrize("code_path", ["", None])
def test_resolve_relative_workflow_path_passes_through_when_code_path_empty(code_path):
    """Empty / None code_path must pass workflow_path through unchanged.
    Without this guard, ``startswith("")`` is True for every path and every
    input gets a stray ``./`` prefix.
    """
    workflow_path = "/some/abs/path.py"
    result = mlrun.projects.pipelines._RemoteRunner.resolve_relative_workflow_path(
        workflow_path, code_path
    )
    assert result == workflow_path


def test_validate_workflow_code_artifact_rejects_none():
    """get_store_resource can return None for link-kind artifacts whose target
    re-read returns falsy; the validator must surface that as a typed
    NotFound error rather than an opaque AttributeError on attribute access.
    """
    validate = mlrun.projects.pipelines._validate_workflow_code_artifact
    with pytest.raises(
        mlrun.errors.MLRunNotFoundError, match="did not resolve to an artifact"
    ):
        validate(None, "store://artifacts/p/missing_link_target")


def test_validate_workflow_code_artifact_rejects_non_artifact():
    """get_store_resource can also return FeatureSet / FeatureVector / DataItem
    for non-artifact store URIs; the validator must reject those at the type
    boundary before touching .kind / .spec.code_type.
    """
    validate = mlrun.projects.pipelines._validate_workflow_code_artifact

    class _NotAnArtifact:
        kind = "code"

    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError,
        match="resolves to a _NotAnArtifact; expected an Artifact",
    ):
        validate(_NotAnArtifact(), "store://feature-sets/p/x")


@pytest.mark.parametrize(
    "src_path, target_path, key",
    [
        # archive suffixes are not .py
        ("workflow.zip", None, "k"),
        ("workflow.tar.gz", None, "k"),
        # .tgz (the suffix a blacklist would miss) is rejected for free
        ("workflow.tgz", None, "k"),
        # non-python single file
        ("workflow.sh", None, "k"),
        # rejected via target_path fallback (src_path unset)
        (None, "s3://b/archive.zip", "k"),
        # rejected via metadata.key fallback (src_path + target_path unset)
        (None, None, "archive.tar.gz"),
        # no resolvable filename at all -> "" -> not .py -> rejected
        (None, None, None),
    ],
)
def test_validate_workflow_code_artifact_rejects_non_python_payloads(
    src_path, target_path, key
):
    """KFP runs Python workflows, so a workflow code artifact must resolve
    to a single .py file. The validator whitelists .py — archives (incl.
    .tgz), other languages, and unresolvable filenames are all rejected.
    """
    artifact = mlrun.artifacts.CodeArtifact(
        key=key,
        code_type=mlrun.artifacts.CodeArtifactCodeType.workflow,
        src_path=src_path,
        target_path=target_path,
    )
    validate = mlrun.projects.pipelines._validate_workflow_code_artifact
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError,
        match="must be a single Python",
    ):
        validate(artifact, "store://artifacts/p/k")


@pytest.mark.parametrize("src_path", ["workflow.py", "workflow.PY", "./sub/wf.py"])
def test_validate_workflow_code_artifact_accepts_python_payload(src_path):
    """A workflow code artifact resolving to a .py file passes (case-
    insensitive) — pins that the whitelist doesn't over-reject.
    """
    artifact = mlrun.artifacts.CodeArtifact(
        key="k",
        code_type=mlrun.artifacts.CodeArtifactCodeType.workflow,
        src_path=src_path,
    )
    mlrun.projects.pipelines._validate_workflow_code_artifact(
        artifact, "store://artifacts/p/k"
    )


def test_remote_runner_run_relativizes_workflow_path(monkeypatch, tmp_path):
    """_RemoteRunner.run must rewrite an absolute workflow_path under the
    project code-path into a relative form before submitting it to the API.
    Pins the in-place mutation contract on workflow_spec.path — the runner
    pod mounts the project context, so absolute client-side paths don't
    resolve on its filesystem.
    """
    proj = mlrun.new_project("relativize-proj", context=str(tmp_path), save=False)
    workflow_spec = mlrun.projects.pipelines.WorkflowSpec(
        engine="kfp",
        path=str(tmp_path / "workflow.py"),
    )

    # submit_workflow raises so _RemoteRunner.run's outer except Exception
    # swallows it; the path mutation already happened before that call.
    fake_db = unittest.mock.Mock()
    fake_db.submit_workflow.side_effect = RuntimeError("stop here")
    monkeypatch.setattr(mlrun, "get_run_db", lambda *a, **kw: fake_db)

    mlrun.projects.pipelines._RemoteRunner.run(
        project=proj,
        workflow_spec=workflow_spec,
        name="wf",
    )

    assert workflow_spec.path == "./workflow.py"
    submitted_spec = fake_db.submit_workflow.call_args.kwargs["workflow_spec"]
    assert submitted_spec.path == "./workflow.py"


def test_run_non_existing_workflow(rundb_mock):
    proj = mlrun.new_project("proj", save=False)
    proj.set_function("hub://describe", "describe")
    with pytest.raises(mlrun.errors.MLRunNotFoundError):
        proj.run("non-existing-workflow")


def test_project_ops(cwd_in_tmp_path):
    # verify that project ops (run_function, ..) will use the right project (and not the pipeline_context)
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    proj1 = mlrun.new_project("proj1", save=False)
    proj1.set_function(func_path, "f1", image="mlrun/mlrun", handler="myhandler")

    proj2 = mlrun.new_project("proj2", save=False)
    proj2.set_function(func_path, "f2", image="mlrun/mlrun", handler="myhandler")

    run = proj1.run_function("f1", params={"x": 1}, local=True)
    assert run.spec.function.startswith("proj1/f1")
    assert run.output("y") == 2  # = x * 2

    run = proj2.run_function("f2", params={"x": 2}, local=True)
    assert run.spec.function.startswith("proj2/f2")
    assert run.output("y") == 4  # = x * 2


@pytest.mark.parametrize(
    "parameters,hyperparameters,expectation,run_saved",
    [
        (
            {"x": 2**63},
            None,
            pytest.raises(mlrun.errors.MLRunInvalidArgumentError),
            False,
        ),
        (
            {"x": -(2**63)},
            None,
            pytest.raises(mlrun.errors.MLRunInvalidArgumentError),
            False,
        ),
        ({"x": 2**63 - 1}, None, does_not_raise(), True),
        ({"x": -(2**63) + 1}, None, does_not_raise(), True),
        (
            None,
            {"x": [1, 2**63]},
            pytest.raises(mlrun.errors.MLRunInvalidArgumentError),
            False,
        ),
        (
            None,
            {"x": [1, -(2**63)]},
            pytest.raises(mlrun.errors.MLRunInvalidArgumentError),
            False,
        ),
        (None, {"x": [3, 2**63 - 1]}, does_not_raise(), True),
        (None, {"x": [3, -(2**63) + 1]}, does_not_raise(), True),
    ],
)
def test_validating_large_int_params(
    rundb_mock,
    parameters,
    hyperparameters,
    expectation,
    run_saved,
    cwd_in_tmp_path,
):
    func_path = str(pathlib.Path(__file__).parent / "assets" / "handler.py")
    proj1 = mlrun.new_project("proj1")
    proj1.set_function(func_path, "f1", image="mlrun/mlrun", handler="myhandler")

    with expectation:
        proj1.run_function(
            "f1",
            params=parameters,
            hyperparams=hyperparameters,
            local=True,
        )

    assert run_saved == (rundb_mock._runs != {})


def test_load_project_with_git_enrichment(
    context,
    rundb_mock,
):
    url = "git://github.com/mlrun/project-demo.git"
    project = mlrun.load_project(
        context=str(context), url=url, save=True, allow_cross_project=True
    )

    assert (
        project.spec.source == "git://github.com/mlrun/project-demo.git#refs/heads/main"
    )


def test_remove_owner_name_in_load_project_from_yaml():
    # Create project and generate owner name
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    project.spec.owner = "some_owner"

    # Load the project from yaml and validate that the owner name was removed
    project_file_path = pathlib.Path(tests.conftest.results) / "project.yaml"
    project.export(str(project_file_path))
    imported_project = mlrun.load_project(
        "./", str(project_file_path), save=False, allow_cross_project=True
    )
    assert project.spec.owner == "some_owner"
    assert imported_project.spec.owner is None


def test_set_secrets_file_not_found():
    # Create project and generate owner name
    project_name = "project-name"
    file_name = ".env-test"
    project = mlrun.new_project(project_name, save=False)
    with pytest.raises(mlrun.errors.MLRunNotFoundError) as excinfo:
        project.set_secrets(file_path=file_name)
    assert f"{file_name} does not exist" in str(excinfo.value)


@pytest.mark.parametrize("method_name", ["add_trusted_issuer", "update_trusted_issuer"])
def test_project_store_issuer(method_name):
    project = mlrun.new_project("project-name", save=False)
    db = unittest.mock.Mock()
    with unittest.mock.patch("mlrun.db.get_run_db", return_value=db):
        getattr(project, method_name)(
            name="okta",
            issuer_url="https://okta.example.com",
            audiences=["aud"],
        )

    db.store_trusted_issuer.assert_called_once_with(
        "project-name",
        mlrun.common.schemas.TrustedIssuer(
            name="okta", issuer_url="https://okta.example.com", audiences=["aud"]
        ),
    )


def test_project_issuer_read_and_remove():
    project = mlrun.new_project("project-name", save=False)
    db = unittest.mock.Mock()
    with unittest.mock.patch("mlrun.db.get_run_db", return_value=db):
        assert project.get_trusted_issuer("okta") == db.get_trusted_issuer.return_value
        assert project.list_trusted_issuers() == db.list_trusted_issuers.return_value
        project.remove_trusted_issuer("okta")

    db.get_trusted_issuer.assert_called_once_with("project-name", "okta")
    db.list_trusted_issuers.assert_called_once_with("project-name")
    db.delete_trusted_issuer.assert_called_once_with("project-name", "okta")


def test_authenticated_git_action_with_remote_cleanup(mock_git_repo):
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    project.spec.repo = mock_git_repo

    dummy = unittest.mock.Mock()
    project._run_authenticated_git_action(
        action=dummy, remote="origin", secrets={"GIT_TOKEN": "my-token"}
    )

    expected_calls = [
        unittest.mock.call(
            "https://my-token:x-oauth-basic@git.server/my-repo",
            "https://git.server/my-repo",
        ),
        unittest.mock.call(
            "https://git.server/my-repo",
            "https://my-token:x-oauth-basic@git.server/my-repo",
        ),
    ]

    dummy.assert_called_once()
    project.spec.repo.remotes["origin"].set_url.assert_has_calls(
        expected_calls,
        any_order=False,
    )
    project.spec.repo.remotes["organization"].set_url.assert_not_called()


def test_unauthenticated_git_action_with_remote_pristine(mock_git_repo):
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    project.spec.repo = mock_git_repo

    dummy = unittest.mock.Mock()
    project._run_authenticated_git_action(
        action=dummy,
        remote="organization",
    )

    dummy.assert_called_once()
    project.spec.repo.remotes["organization"].set_url.assert_not_called()
    project.spec.repo.remotes["origin"].set_url.assert_not_called()


def test_get_or_create_project_no_db(monkeypatch):
    monkeypatch.setattr(mlrun.mlconf, "dbpath", "")
    project_name = "project-name"
    project = mlrun.get_or_create_project(project_name, allow_cross_project=True)
    assert project.name == project_name


def test_get_or_create_project_concurrent_context_creation(rundb_mock, context):
    # concurrent get_or_create_project calls sharing one not-yet-existing context dir
    # must not race on directory creation.
    project_name = "concurrent-context-project"
    rundb_mock.create_project({"metadata": {"name": project_name}})

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        futures = [
            pool.submit(mlrun.get_or_create_project, project_name, context=str(context))
            for _ in range(10)
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    assert os.path.isdir(context)


def test_get_or_create_project_context_dir_race_guard(rundb_mock, context, monkeypatch):
    # deterministically simulate the TOCTOU window: another thread/process creates the
    # context dir the instant this call's makedirs executes. A bare check-then-act
    # makedirs would raise FileExistsError here; the exist_ok=True fix must not.
    project_name = "existing-context-project"
    rundb_mock.create_project({"metadata": {"name": project_name}})
    real_makedirs = os.makedirs

    def racy_makedirs(name, *args, **kwargs):
        real_makedirs(name, exist_ok=True)
        return real_makedirs(name, *args, **kwargs)

    monkeypatch.setattr(mlrun.projects.project, "makedirs", racy_makedirs)

    project = mlrun.get_or_create_project(project_name, context=str(context))

    assert project.name == project_name


def test_get_or_create_project_context_path_is_file(rundb_mock, context):
    # a context path that collides with an existing plain file (not a directory) must
    # still fail loudly, not be silently accepted.
    project_name = "file-collision-project"
    rundb_mock.create_project({"metadata": {"name": project_name}})
    os.makedirs(context.parent, exist_ok=True)
    context.touch()

    with pytest.raises(FileExistsError):
        mlrun.get_or_create_project(project_name, context=str(context))


@pytest.mark.parametrize(
    "requirements ,with_requirements_file, commands",
    [
        (["pandas", "scikit-learn"], False, ["echo 123"]),
        (["pandas", "scikit-learn"], True, ["echo 123"]),
        ([], True, ["echo 123"]),
        (None, True, ["echo 123"]),
        ([], False, ["echo 123"]),
    ],
)
def test_project_build_config(requirements, with_requirements_file, commands):
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    image = "my-image"
    requirements_file = str(assets_path() / "requirements-test.txt")
    project.build_config(
        image=image,
        requirements=requirements,
        requirements_file=requirements_file if with_requirements_file else None,
        commands=commands,
    )

    expected_requirements = requirements
    if with_requirements_file:
        expected_requirements = [
            "faker",
            "python-dotenv",
            "chardet>=3.0.2, <4.0",
        ] + (requirements or [])
    assert project.spec.build.image == image
    assert project.spec.build.requirements == expected_requirements
    assert project.spec.build.commands == commands


@pytest.mark.parametrize(
    "requirements ,with_requirements_file",
    [
        (["pandas", "scikit-learn"], False),
        (["pandas", "scikit-learn"], True),
        ([], True),
        (None, True),
        ([], False),
    ],
)
def test_project_set_function_with_requirements(requirements, with_requirements_file):
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    image = "my-image"
    requirements_file = str(assets_path() / "requirements-test.txt")
    func = project.set_function(
        name="my-func",
        image=image,
        func=str(assets_path() / "handler.py"),
        requirements=requirements,
        requirements_file=requirements_file if with_requirements_file else None,
    )

    expected_requirements = requirements
    if with_requirements_file:
        expected_requirements = [
            "faker",
            "python-dotenv",
            "chardet>=3.0.2, <4.0",
        ] + (requirements or [])

    if requirements or with_requirements_file:
        assert func.spec.build.base_image == image
    else:
        assert func.spec.image == image

    assert func.spec.build.requirements == expected_requirements

    # set from object
    if requirements or with_requirements_file:
        # change requirements to make sure they are overriden
        func.spec.build.requirements = ["some-req"]
    project.set_function(
        name="my-func",
        image=image,
        func=func,
        requirements=requirements,
        requirements_file=requirements_file if with_requirements_file else None,
    )

    if requirements or with_requirements_file:
        assert func.spec.build.base_image == image
    else:
        assert func.spec.image == image

    assert func.spec.build.requirements == expected_requirements


def test_init_function_from_dict_function_in_spec():
    project_name = "project-name"
    project = mlrun.new_project(project_name, save=False)
    func_dict = {
        "name": "sparkjob-from-github",
        "spec": {
            "kind": "spark",
            "metadata": {
                "name": "sparkjob-from-github",
                "tag": "latest",
                "project": project_name,
            },
            "spec": {
                "command": "simple_job.py",
                "image": ".sparkjob-from-github:latest",
                "build": {
                    "source": "./",
                    "base_image": "iguazio/spark-app:3.5.5-b697",
                    "load_source_on_run": False,
                    "requirements": ["pyspark==3.2.3"],
                    "source_code_target_dir": "/home/mlrun_code/",
                },
                "description": "",
                "disable_auto_mount": False,
                "mount_otlp_secret": False,
                "replicas": 1,
                "image_pull_policy": "Always",
                "priority_class_name": "dummy-class",
                "preemption_mode": "prevent",
                "driver_resources": {
                    "requests": {"memory": "512m", "cpu": 1},
                    "limits": {"cpu": "1300m"},
                },
                "executor_resources": {
                    "requests": {"memory": "512m", "cpu": 1},
                    "limits": {"cpu": "1400m"},
                },
                "deps": {
                    "jars": [
                        "local:///spark/v3io-libs/v3io-hcfs_2.12.jar",
                        "local:///spark/v3io-libs/v3io-spark3-streaming_2.12.jar",
                        "local:///spark/v3io-libs/v3io-spark3-object-dataframe_2.12.jar",
                        "local:///igz/java/libs/scala-library-2.12.14.jar",
                        "local:///spark/jars/jmx_prometheus_javaagent-0.16.1.jar",
                    ],
                    "files": ["local:///igz/java/libs/v3io-pyspark.zip"],
                },
                "use_default_image": False,
                "monitoring": {
                    "enabled": True,
                    "exporter_jar": "/spark/jars/jmx_prometheus_javaagent-0.16.1.jar",
                },
                "driver_preemption_mode": "prevent",
                "executor_preemption_mode": "prevent",
                "affinity": None,
                "tolerations": None,
                "node_selector": None,
                "executor_affinity": None,
                "executor_tolerations": None,
                "executor_node_selector": None,
                "driver_affinity": None,
                "driver_tolerations": None,
                "driver_node_selector": None,
                "state_thresholds": mlrun.mlconf.function.spec.state_thresholds.default.to_dict(),
            },
            "verbose": False,
        },
    }
    func = mlrun.projects.project._init_function_from_dict(func_dict, project)
    assert (
        deepdiff.DeepDiff(func[1].to_dict(), func_dict["spec"], ignore_order=True) == {}
    )


def test_load_project_from_yaml_with_function(context):
    project_name = "project-name"
    project = mlrun.new_project(project_name, context=str(context), save=False)
    function = mlrun.code_to_function(
        name="my-func",
        image="my-image",
        kind="job",
        filename=str(assets_path() / "handler.py"),
    )
    function.save()
    project.set_function(function)
    project.set_function(
        name="my-other-func",
        image="my-image",
        func=str(assets_path() / "handler.py"),
        tag="latest",
    )
    project.save()
    loaded_project = mlrun.load_project(context=str(context), allow_cross_project=True)
    for function_name in ["my-func", "my-other-func"]:
        assert (
            deepdiff.DeepDiff(
                project.get_function(function_name).to_dict(),
                loaded_project.get_function(function_name).to_dict(),
                ignore_order=True,
                exclude_paths=[
                    "root['spec']['build']['code_origin']",
                ],
            )
            == {}
        )


@pytest.mark.parametrize(
    "kind_1 ,kind_2, canary, upstreams",
    [
        (
            "nuclio",
            "nuclio",
            [20, 80],
            [
                mlrun.common.schemas.APIGatewayUpstream(
                    nucliofunction={"name": "my-func1"}, percentage=80
                ),
                mlrun.common.schemas.APIGatewayUpstream(
                    nucliofunction={"name": "my-func2"}, percentage=20
                ),
            ],
        ),
        (
            "nuclio",
            None,
            None,
            [
                mlrun.common.schemas.APIGatewayUpstream(
                    nucliofunction={"name": "my-func1"}, percentage=0
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    "authentication_mode",
    [
        mlrun.common.schemas.APIGatewayAuthenticationMode.none,
        mlrun.common.schemas.APIGatewayAuthenticationMode.basic,
        mlrun.common.schemas.APIGatewayAuthenticationMode.access_key,
        mlrun.common.schemas.APIGatewayAuthenticationMode.iguazio,
    ],
)
@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "store_api_gateway")
def test_create_api_gateway_valid(
    patched_create_api_gateway,
    context,
    kind_1,
    kind_2,
    canary,
    upstreams,
    authentication_mode,
    monkeypatch,
):
    monkeypatch.setattr(mlrun.mlconf, "igz_version", "3.6.0")
    patched_create_api_gateway.return_value = mlrun.common.schemas.APIGateway(
        metadata=mlrun.common.schemas.APIGatewayMetadata(
            name="new-gw",
            labels={
                mlrun_constants.MLRunInternalLabels.nuclio_project_name: "project-name"
            },
        ),
        spec=mlrun.common.schemas.APIGatewaySpec(
            name="new-gw",
            path="/",
            host="gateway-f1-f2-project-name.some-domain.com",
            upstreams=upstreams,
            authenticationMode=authentication_mode,
        ),
        status=mlrun.common.schemas.APIGatewayStatus(
            state=mlrun.common.schemas.APIGatewayState.ready,
        ),
    )
    project_name = "project-name"
    project = mlrun.new_project(project_name, context=str(context), save=False)
    f1 = mlrun.code_to_function(
        name="my-func1",
        image="my-image",
        kind=kind_1,
        filename=str(assets_path() / "handler.py"),
    )
    f1.save()
    functions = f1
    project.set_function(f1)
    if kind_2:
        f2 = mlrun.code_to_function(
            name="my-func2",
            image="my-image",
            kind=kind_2,
            filename=str(assets_path() / "handler.py"),
        )
        f2.save()
        project.set_function(f2)
        functions = [f1, f2]
    api_gateway = mlrun.runtimes.nuclio.api_gateway.APIGateway(
        metadata=mlrun.runtimes.nuclio.api_gateway.APIGatewayMetadata(
            name="gateway-f1-f2",
        ),
        spec=mlrun.runtimes.nuclio.api_gateway.APIGatewaySpec(
            functions=functions,
            canary=canary,
            project=project_name,
        ),
    )
    if authentication_mode == mlrun.common.schemas.APIGatewayAuthenticationMode.basic:
        api_gateway.with_basic_auth("test_username", "test_password")
    elif (
        authentication_mode
        == mlrun.common.schemas.APIGatewayAuthenticationMode.access_key
    ):
        api_gateway.with_access_key_auth()
    elif (
        authentication_mode == mlrun.common.schemas.APIGatewayAuthenticationMode.iguazio
    ):
        api_gateway.with_iguazio_auth()

    gateway = project.store_api_gateway(api_gateway=api_gateway)

    gateway_dict = gateway.to_dict()
    assert "metadata" in gateway_dict
    assert "spec" in gateway_dict

    assert gateway.invoke_url == "https://gateway-f1-f2-project-name.some-domain.com"
    if authentication_mode == mlrun.common.schemas.APIGatewayAuthenticationMode.basic:
        assert gateway.authentication.authentication_mode == "basicAuth"
    elif (
        authentication_mode
        == mlrun.common.schemas.APIGatewayAuthenticationMode.access_key
    ):
        assert gateway.authentication.authentication_mode == "accessKey"
    elif (
        authentication_mode == mlrun.common.schemas.APIGatewayAuthenticationMode.iguazio
    ):
        assert gateway.authentication.authentication_mode == "iguazio"
    else:
        assert gateway.authentication.authentication_mode == "none"


@pytest.mark.parametrize(
    "kind_1 ,kind_2, canary",
    [
        ("nuclio", "nuclio", [20]),
        ("nuclio", "nuclio", [20, 10]),
        ("nuclio", "job", [20, 80]),
        ("job", None, None),
    ],
)
def test_create_api_gateway_invalid(context, kind_1, kind_2, canary):
    project_name = "project-name"
    project = mlrun.new_project(project_name, context=str(context), save=False)
    f1 = mlrun.code_to_function(
        name="my-func1",
        image="my-image",
        kind=kind_1,
        filename=str(assets_path() / "handler.py"),
    )
    f1.save()
    functions = f1
    project.set_function(f1)
    if kind_2:
        f2 = mlrun.code_to_function(
            name="my-func2",
            image="my-image",
            kind=kind_2,
            filename=str(assets_path() / "handler.py"),
        )
        f2.save()
        project.set_function(f2)
        functions = [f1, f2]
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        mlrun.runtimes.nuclio.api_gateway.APIGateway(
            mlrun.runtimes.nuclio.api_gateway.APIGatewayMetadata(
                name="gateway-f1-f2",
            ),
            mlrun.runtimes.nuclio.api_gateway.APIGatewaySpec(
                functions=functions,
                canary=canary,
                project=project_name,
            ),
        )


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "list_api_gateways")
def test_list_api_gateways(patched_list_api_gateways, context):
    patched_list_api_gateways.return_value = mlrun.common.schemas.APIGatewaysOutput(
        api_gateways={
            "test": mlrun.common.schemas.APIGateway(
                metadata=mlrun.common.schemas.APIGatewayMetadata(
                    name="test",
                    labels={
                        mlrun_constants.MLRunInternalLabels.nuclio_project_name: "project-name"
                    },
                ),
                spec=mlrun.common.schemas.APIGatewaySpec(
                    name="test",
                    path="/",
                    host="http://gateway-f1-f2-project-name.some-domain.com",
                    upstreams=[
                        mlrun.common.schemas.APIGatewayUpstream(
                            nucliofunction={"name": "my-func1"}, percentage=0
                        ),
                    ],
                ),
            ),
            "test2": mlrun.common.schemas.APIGateway(
                metadata=mlrun.common.schemas.APIGatewayMetadata(
                    name="test2",
                    labels={
                        mlrun_constants.MLRunInternalLabels.nuclio_project_name: "project-name"
                    },
                ),
                spec=mlrun.common.schemas.APIGatewaySpec(
                    name="test2",
                    path="/",
                    host="http://test-basic-default.domain.com",
                    upstreams=[
                        mlrun.common.schemas.APIGatewayUpstream(
                            nucliofunction={"name": "my-func1"}, percentage=0
                        )
                    ],
                ),
            ),
        }
    )
    project_name = "project-name"
    project = mlrun.new_project(project_name, context=str(context), save=False)
    gateways = project.list_api_gateways()

    assert gateways[0].name == "test"
    assert gateways[0].host == "http://gateway-f1-f2-project-name.some-domain.com"
    assert gateways[0].spec.functions == ["project-name/my-func1"]

    assert gateways[1].invoke_url == "http://test-basic-default.domain.com"


def test_project_create_remote():
    # test calling create_remote without git_init=True on project creation

    with tempfile.TemporaryDirectory() as tmp_dir:
        # create a project
        project_name = "project-name"
        project = mlrun.get_or_create_project(
            project_name, context=tmp_dir, allow_cross_project=True
        )

        project.create_remote(
            url="https://github.com/mlrun/some-git-repo.git",
            name="mlrun-remote",
        )

        assert project.spec.repo is not None
        assert "mlrun-remote" in [remote.name for remote in project.spec.repo.remotes]


@pytest.mark.parametrize(
    "url,set_url,name,set_name,overwrite,expected_url,expected",
    [
        # Remote doesn't exist, create normally
        (
            "https://github.com/mlrun/some-git-repo.git",
            "https://github.com/mlrun/some-other-git-repo.git",
            "mlrun-remote",
            "mlrun-another-remote",
            False,
            "https://github.com/mlrun/some-other-git-repo.git",
            does_not_raise(),
        ),
        # Remote exists, overwrite False, raise MLRunConflictError
        (
            "https://github.com/mlrun/some-git-repo.git",
            "https://github.com/mlrun/some-git-other-repo.git",
            "mlrun-remote",
            "mlrun-remote",
            False,
            "https://github.com/mlrun/some-git-repo.git",
            pytest.raises(mlrun.errors.MLRunConflictError),
        ),
        # Remote exists, overwrite True, update remote
        (
            "https://github.com/mlrun/some-git-repo.git",
            "https://github.com/mlrun/some-git-other-repo.git",
            "mlrun-remote",
            "mlrun-remote",
            True,
            "https://github.com/mlrun/some-git-other-repo.git",
            does_not_raise(),
        ),
    ],
)
def test_set_remote_as_update(
    url, set_url, name, set_name, overwrite, expected_url, expected
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        # create a project
        project_name = "project-name"
        project = mlrun.get_or_create_project(
            project_name, context=tmp_dir, allow_cross_project=True
        )

        project.create_remote(
            url=url,
            name=name,
        )
        with expected:
            project.set_remote(
                url=set_url,
                name=set_name,
                overwrite=overwrite,
            )

            if name != set_name:
                assert project.spec.repo.remote(name).url == url
            assert project.spec.repo.remote(set_name).url == expected_url


@pytest.mark.parametrize(
    "url,name,expected",
    [
        # Remote doesn't exist, create normally
        (
            "https://github.com/mlrun/some-other-git-repo.git",
            "mlrun-remote2",
            does_not_raise(),
        ),
        # Remote exists, raise MLRunConflictError
        (
            "https://github.com/mlrun/some-git-repo.git",
            "mlrun-remote",
            pytest.raises(mlrun.errors.MLRunConflictError),
        ),
    ],
)
def test_create_remote(url, name, expected):
    with tempfile.TemporaryDirectory() as tmp_dir:
        # create a project
        project_name = "project-name"
        project = mlrun.get_or_create_project(
            project_name, context=tmp_dir, allow_cross_project=True
        )

        project.create_remote(
            url="https://github.com/mlrun/some-git-repo.git",
            name="mlrun-remote",
        )

        with expected:
            project.create_remote(
                url=url,
                name=name,
            )
            assert project.spec.repo.remote(name).url == url


@pytest.mark.parametrize(
    "name",
    [
        # Remote exists
        "mlrun-remote",
        # Remote doesn't exist
        "non-existent-remote",
    ],
)
def test_remove_remote(name):
    with tempfile.TemporaryDirectory() as tmp_dir:
        # create a project
        project_name = "project-name"
        project = mlrun.get_or_create_project(
            project_name, context=tmp_dir, allow_cross_project=True
        )

        project.create_remote(
            url="https://github.com/mlrun/some-git-repo.git",
            name="mlrun-remote",
        )
        project.remove_remote(name)
        assert name not in project.spec.repo.remotes


def test_set_source():
    project_name = "project1"
    project = mlrun.new_project(project_name, save=False)
    # set source + workdir, make sure it persist correctly
    project.set_source("git://some/repo", workdir="/x")
    assert project.spec.source == "git://some/repo"
    assert project.spec.workdir == "/x"

    # set another source, workdir needs to be reset
    project.set_source("git://some/other/repo")
    assert project.spec.source == "git://some/other/repo"
    assert project.spec.workdir is None

    # set workdir, retain it as source would be the same as it was before
    project.spec.workdir = "/y"
    project.set_source("git://some/other/repo")
    assert project.spec.workdir == "/y"


@pytest.mark.parametrize(
    "source_url, pull_at_runtime, base_image, image_name, target_dir",
    [
        (None, None, "aaa/bbb", "ccc/ddd", None),
        ("git://some/repo", False, None, ".some-image", None),
        (
            "git://some/other/repo",
            False,
            ".some-base-image",
            "some-repo/some-target-image",
            "/target/path/for/source",
        ),
        ("git://some/repo", True, None, ".some-image", "/target/path"),
        ("db://project-name", None, None, ".some-image", None),
    ],
)
def test_project_build_image(
    source_url, pull_at_runtime, base_image, image_name, target_dir, remote_builder_mock
):
    project_name = "project1"

    project = mlrun.new_project(project_name, save=False)

    if source_url:
        project.set_source(source_url, pull_at_runtime=pull_at_runtime)

    project.build_image(image=image_name, base_image=base_image, target_dir=target_dir)

    (
        build_config,
        source_code_target_dir,
    ) = remote_builder_mock.get_build_config_and_target_dir()

    # If pull-at-runtime, then source will not be provided to the build process since no configuration is needed
    # at build time. Also, there will be no source_code_target_dir, since no pulling/cloning is happening at build.
    if pull_at_runtime:
        assert build_config.load_source_on_run is None
        assert build_config.source is None
        assert source_code_target_dir is None
    else:
        if source_url and source_url.startswith("db://"):
            # db:// is metadata-only, not an actual build source
            assert build_config.source is None
            assert source_code_target_dir is None
            assert build_config.load_source_on_run is None
        else:
            assert not build_config.load_source_on_run
            assert build_config.source == source_url
            assert source_code_target_dir == target_dir

    assert build_config.image == image_name
    # If no base image was used, then mlrun/mlrun is expected
    assert build_config.base_image == base_image or "mlrun/mlrun"
    assert project.default_image == image_name


@pytest.mark.parametrize(
    "project_name, valid",
    [
        ("project", True),
        ("project-name", True),
        ("project-name-1", True),
        ("1project", True),
        ("project_name", False),
        ("project@", False),
        ("project/a", False),
    ],
)
def test_project_name_validation(project_name, valid):
    assert valid == mlrun.projects.ProjectMetadata.validate_project_name(
        project_name, raise_on_failure=False
    )


@pytest.mark.parametrize(
    "project_labels, valid",
    [
        ({}, True),
        ({"key": "value"}, True),
        ({"some.key": "value"}, True),
        ({"key.some/a": "value"}, True),
        # too many subcomponents
        ({"key/a/b": "value"}, False),
        # must start with alphanumeric
        ({".key": "value"}, False),
        ({"/key": "value"}, False),
        # no key
        ({"": "value"}, False),
        # long value
        ({"key": "a" * 64}, False),
        # long key
        ({"a" * 64: "a"}, False),
    ],
)
def test_project_labels_validation(project_labels, valid):
    assert valid == mlrun.projects.ProjectMetadata.validate_project_labels(
        project_labels, raise_on_failure=False
    )


@pytest.mark.parametrize(
    "project_file_name, expectation",
    [
        ("project.yaml", does_not_raise()),
        ("project.yml", does_not_raise()),
        ("non-valid-file.yamrt", pytest.raises(mlrun.errors.MLRunNotFoundError)),
    ],
)
def test_load_project_dir(project_file_name, expectation):
    project_dir = "project-dir"
    os.makedirs(project_dir, exist_ok=True)
    try:
        # copy project.yaml from assets to project_dir
        shutil.copy(
            str(assets_path() / "project.yaml"),
            str(pathlib.Path(project_dir) / project_file_name),
        )
        with expectation:
            project = mlrun.load_project(
                project_dir, save=False, allow_cross_project=True
            )
            # just to make sure the project was loaded correctly from the file
            assert project.name == "pipe2"
    finally:
        shutil.rmtree(project_dir)


def test_workflow_path_with_project_workdir():
    project_name = "project1"

    project = mlrun.new_project(project_name, save=False, context="./context")
    workflow_path = "workflow.py"
    workflow_spec = mlrun.projects.pipelines.WorkflowSpec(path=workflow_path)
    # with_out_workdir
    path = workflow_spec.get_source_file(project.spec.get_code_path())
    assert path == "./context/workflow.py"

    # with__subpath
    project = mlrun.new_project(
        project_name, save=False, context="./context", subpath="./subpath"
    )
    path = workflow_spec.get_source_file(project.spec.get_code_path())
    assert path == "./context/./subpath/workflow.py"

    # with__workdir
    project.spec.workdir = "./workdir"
    path = workflow_spec.get_source_file(project.spec.get_code_path())
    assert path == "./context/./workdir/workflow.py"


@pytest.mark.parametrize(
    "alert_data",
    [None, ""],
)
def test_store_alert_config_missing_alert_data(alert_data):
    project_name = "dummy-project"
    project = mlrun.new_project(project_name, save=False)
    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="Alert data must be provided"
    ):
        project.store_alert_config(alert_data=alert_data)


def test_run_project_sync_functions_fails_silently(rundb_mock):
    proj = mlrun.new_project("proj", save=False)
    proj.spec._function_definitions = {
        "prep-data": {
            "url": "prep_data.py",
            "image": "mlrun/mlrun",
            "handler": "prep_data",
        },
        "train": {
            "url": "/User/some-notebook.ipynb",  # Absolute path
            "name": "train",
            "kind": "job",
            "image": "mlrun/mlrun",
            "handler": "trainer",
        },
    }
    name = "my-pipeline"
    proj.set_workflow(
        name=name,
        workflow_path=str(assets_path() / "localpipe.py"),
        handler="my_pipe",
    )

    # Sync should fail silently and run should fail as the functions were not saved
    run_status = proj.run(name)
    assert run_status.state == RunStatuses.failed
    assert "Function tstfunc not found" in str(run_status.exc)


@pytest.mark.parametrize(
    "engine, should_call",
    [
        ("remote", False),
        ("remote:local", False),
        ("remote:kfp", False),
        (None, True),
    ],
)
def test_run_remote_engine_not_syncing_functions(
    rundb_mock, engine, should_call, monkeypatch
):
    monkeypatch.setattr(mlrun.mlconf, "force_run_local", False)
    proj = mlrun.new_project("proj", save=False)
    proj.spec._function_definitions = {
        "prep-data": {
            "url": "prep_data.py",
            "image": "mlrun/mlrun",
            "handler": "prep_data",
        },
        "train": {
            "url": "/User/some-notebook.ipynb",  # Absolute path
            "name": "train",
            "kind": "job",
            "image": "mlrun/mlrun",
            "handler": "trainer",
        },
    }
    name = "my-pipeline"
    proj.set_workflow(
        name=name,
        workflow_path=str(assets_path() / "localpipe.py"),
        handler="my_pipe",
    )

    with unittest.mock.patch(
        "mlrun.projects.project.MlrunProject.sync_functions"
    ) as mock_sync:
        proj.run(name, engine=engine)
        if should_call:
            mock_sync.assert_called_once()
        else:
            mock_sync.assert_not_called()


class TestModelMonitoring:
    """Test model monitoring project methods"""

    @staticmethod
    @pytest.fixture
    def project() -> mlrun.projects.MlrunProject:
        return unittest.mock.Mock()

    @staticmethod
    def test_enable_wait_for_deployment(project: mlrun.projects.MlrunProject) -> None:
        with unittest.mock.patch.object(
            project, "_wait_for_functions_deployment"
        ) as mock:
            mlrun.projects.MlrunProject.enable_model_monitoring(
                project, deploy_histogram_data_drift_app=False, wait_for_deployment=True
            )

        mock.assert_called_once()
        assert (
            mock.call_args_list[0].args[0] == mm_consts.MonitoringFunctionNames.list()
        ), "Expected to wait for the infra functions"

    @staticmethod
    def test_function_with_invalid_name() -> None:
        with pytest.raises(
            mlrun.errors.MLRunValueError,
            match="application names cannot end with `-batch`",
        ):
            mlrun.projects.MlrunProject().create_model_monitoring_function(
                name="my-invalid-app-name-batch", application_class="NoApp"
            )

    @staticmethod
    def test_project_spec_accepts_model_monitoring_dict() -> None:
        """ProjectSpec.model_monitoring accepts a dict and converts it to a
        ProjectMonitoringSpec(ModelObj) instance via the property setter."""
        spec = mlrun.projects.project.ProjectSpec()
        # Default is a populated struct so callers don't need to None-guard.
        assert isinstance(
            spec.model_monitoring,
            mlrun.projects.project.ProjectMonitoringSpec,
        )

        spec.model_monitoring = {
            "enabled": True,
            "otlp_enabled": True,
            "stream_type": "kafka",
            "tsdb_type": "v3io-tsdb",
        }
        assert isinstance(
            spec.model_monitoring,
            mlrun.projects.project.ProjectMonitoringSpec,
        )
        assert spec.model_monitoring.enabled is True
        assert spec.model_monitoring.otlp_enabled is True
        assert spec.model_monitoring.stream_type == "kafka"
        assert spec.model_monitoring.tsdb_type == "v3io-tsdb"

    @staticmethod
    def test_project_spec_model_monitoring_setter_coerces_none() -> None:
        """Assigning None back to the property yields a fresh default instance,
        not None. Callers can rely on `project.spec.model_monitoring.<flag>`
        working without None-guards.
        """
        spec = mlrun.projects.project.ProjectSpec(
            model_monitoring=mlrun.projects.project.ProjectMonitoringSpec(enabled=True),
        )
        assert spec.model_monitoring.enabled is True

        spec.model_monitoring = None
        assert isinstance(
            spec.model_monitoring,
            mlrun.projects.project.ProjectMonitoringSpec,
        )
        assert spec.model_monitoring.enabled is False
        assert spec.model_monitoring.otlp_enabled is False
        assert spec.model_monitoring.stream_type is None
        assert spec.model_monitoring.tsdb_type is None

    @staticmethod
    def test_project_spec_model_monitoring_round_trip() -> None:
        """SDK ProjectSpec.model_monitoring round-trips through to_dict/from_dict."""
        original = mlrun.projects.project.ProjectSpec(
            model_monitoring=mlrun.projects.project.ProjectMonitoringSpec(
                enabled=True, otlp_enabled=True
            )
        )
        reparsed = mlrun.projects.project.ProjectSpec.from_dict(original.to_dict())
        assert reparsed.model_monitoring is not None
        assert reparsed.model_monitoring.enabled is True
        assert reparsed.model_monitoring.otlp_enabled is True

    @staticmethod
    def test_enable_model_monitoring_forwards_otlp_enabled() -> None:
        """MlrunProject.enable_model_monitoring forwards otlp_enabled to the DB layer."""
        project = mlrun.projects.MlrunProject(metadata={"name": "p"})
        # _enrich runs after the API call and needs a real project to merge.
        server_view = mlrun.projects.MlrunProject(metadata={"name": "p"})

        with unittest.mock.patch("mlrun.db.get_run_db") as get_db:
            mock_db = unittest.mock.Mock()
            mock_db.get_project.return_value = server_view
            get_db.return_value = mock_db

            project.enable_model_monitoring(otlp_enabled=True)

        mock_db.enable_model_monitoring.assert_called_once()
        kwargs = mock_db.enable_model_monitoring.call_args.kwargs
        assert kwargs["otlp_enabled"] is True
        # Default still False — sanity check on the param plumbing.
        mock_db.reset_mock()
        with unittest.mock.patch("mlrun.db.get_run_db") as get_db2:
            mock_db2 = unittest.mock.Mock()
            mock_db2.get_project.return_value = server_view
            get_db2.return_value = mock_db2
            project.enable_model_monitoring()
        assert (
            mock_db2.enable_model_monitoring.call_args.kwargs["otlp_enabled"] is False
        )

    @staticmethod
    def test_enable_model_monitoring_refreshes_local_spec() -> None:
        """After the server-side call, the SDK re-fetches the project and
        merges the enriched spec (enabled=True, otlp_enabled=True) onto the
        local object so callers don't see a stale None/False value.
        """
        project = mlrun.projects.MlrunProject(metadata={"name": "p"})

        # Server-side post-enable state — what db.get_project returns.
        server_view = mlrun.projects.MlrunProject(
            metadata={"name": "p"},
            spec={
                "model_monitoring": {
                    "enabled": True,
                    "otlp_enabled": True,
                    "stream_type": "kafka",
                    "tsdb_type": "postgresql",
                },
            },
        )

        with unittest.mock.patch("mlrun.db.get_run_db") as get_db:
            mock_db = unittest.mock.Mock()
            mock_db.get_project.return_value = server_view
            get_db.return_value = mock_db

            project.enable_model_monitoring(otlp_enabled=True)

        # The SDK must have re-fetched the project after the API call …
        mock_db.get_project.assert_called_once_with("p")
        # … and merged the enriched spec back onto the local object.
        assert project.spec.model_monitoring.enabled is True
        assert project.spec.model_monitoring.otlp_enabled is True
        assert project.spec.model_monitoring.stream_type == "kafka"
        assert project.spec.model_monitoring.tsdb_type == "postgresql"

    @staticmethod
    def test_disable_model_monitoring_refreshes_local_spec() -> None:
        """After the server-side teardown, the SDK re-fetches the project and
        merges the now-disabled spec back so the local object reflects
        enabled=False / otlp_enabled=False without an extra get_project.
        """
        # Pre-populate as if monitoring was previously enabled.
        project = mlrun.projects.MlrunProject(
            metadata={"name": "p"},
            spec={
                "model_monitoring": {
                    "enabled": True,
                    "otlp_enabled": True,
                    "stream_type": "kafka",
                    "tsdb_type": "postgresql",
                },
            },
        )
        # Server-side post-disable state: server resets enabled/otlp_enabled
        # but preserves stream/tsdb types so re-enabling doesn't need
        # set_credentials again.
        server_view = mlrun.projects.MlrunProject(
            metadata={"name": "p"},
            spec={
                "model_monitoring": {
                    "enabled": False,
                    "otlp_enabled": False,
                    "stream_type": "kafka",
                    "tsdb_type": "postgresql",
                },
            },
        )

        with unittest.mock.patch("mlrun.db.get_run_db") as get_db:
            mock_db = unittest.mock.Mock()
            # Disable returns truthy to skip the lag-alert teardown path.
            mock_db.disable_model_monitoring.return_value = False
            mock_db.get_project.return_value = server_view
            get_db.return_value = mock_db

            project.disable_model_monitoring()

        mock_db.disable_model_monitoring.assert_called_once()
        mock_db.get_project.assert_called_once_with("p")
        assert project.spec.model_monitoring.enabled is False
        assert project.spec.model_monitoring.otlp_enabled is False
        # Backend types preserved so a re-enable doesn't need credentials again.
        assert project.spec.model_monitoring.stream_type == "kafka"
        assert project.spec.model_monitoring.tsdb_type == "postgresql"

    @staticmethod
    def test_set_model_monitoring_credentials_refreshes_local_spec() -> None:
        """After set_model_monitoring_credentials, the SDK re-fetches the
        project so stream_type/tsdb_type derived server-side from the registered
        profile classes land on the local spec.
        """
        project = mlrun.projects.MlrunProject(metadata={"name": "p"})

        server_view = mlrun.projects.MlrunProject(
            metadata={"name": "p"},
            spec={
                "model_monitoring": {
                    "enabled": False,
                    "otlp_enabled": False,
                    "stream_type": "kafka",
                    "tsdb_type": "postgresql",
                },
            },
        )

        with unittest.mock.patch("mlrun.db.get_run_db") as get_db:
            mock_db = unittest.mock.Mock()
            mock_db.get_project.return_value = server_view
            get_db.return_value = mock_db

            project.set_model_monitoring_credentials(
                tsdb_profile_name="my-pg",
                stream_profile_name="my-kafka",
            )

        # Server gets the canonical write …
        mock_db.set_model_monitoring_credentials.assert_called_once()
        # … and the local spec is refreshed from db.get_project.
        mock_db.get_project.assert_called_once_with("p")
        assert project.spec.model_monitoring.stream_type == "kafka"
        assert project.spec.model_monitoring.tsdb_type == "postgresql"
        # enable hasn't been called yet — the enable flag stays False.
        assert project.spec.model_monitoring.enabled is False

    # --- ML-12532: set_model_monitoring_function otlp_enabled wiring -------

    @staticmethod
    @pytest.mark.parametrize(
        "param_value, project_spec_value, expected",
        [
            # Explicit True only allowed when the project has also opted in
            # (see test_set_model_monitoring_function_otlp_true_raises_when_project_off
            # for the rejection path).
            (True, True, True),
            # Explicit False pins the function to off regardless of project.
            (False, True, False),
            (False, False, False),
            # None inherits the project-level value.
            (None, True, True),
            (None, False, False),
        ],
        ids=[
            "explicit_true_project_true",
            "explicit_false_overrides_project_true",
            "explicit_false_project_false",
            "none_inherits_project_true",
            "none_inherits_project_false",
        ],
    )
    def test_set_model_monitoring_function_otlp_resolution(
        param_value: bool | None,
        project_spec_value: bool,
        expected: bool,
        tmp_path,
    ) -> None:
        """`otlp_enabled` resolution truth table at set-time.

        Side effects of the resolution:
        - When resolved True, the graph contains an `OTelMetricsExporter`
          step (parallel sibling of PushToMonitoringWriter).
        - When resolved False, the OTel step is absent.
        - `function.spec.mount_otlp_secret` reflects the resolved value so the
          server-side runtime injector mounts the operator-managed headers
          secret on True.
        """
        project = mlrun.new_project(
            "otlp-resolution",
            context=str(tmp_path),
            save=False,
        )
        # Seed project-level otlp_enabled; SDK setter coerces None → default
        # instance, so we can mutate the field directly.
        project.spec.model_monitoring.otlp_enabled = project_spec_value

        app_path = str(
            pathlib.Path(__file__).parents[1]
            / "model_monitoring"
            / "assets"
            / "application.py"
        )

        fn = project.set_model_monitoring_function(
            name=f"resolution-{param_value}-{project_spec_value}",
            func=app_path,
            application_class="DemoMonitoringApp",
            param_1=1,
            param_2=2,
            otlp_enabled=param_value,
        )

        assert fn.spec.mount_otlp_secret is expected
        if expected:
            assert "OTelMetricsExporter" in fn.spec.graph.steps
        else:
            assert "OTelMetricsExporter" not in fn.spec.graph.steps

    @staticmethod
    def test_set_model_monitoring_function_otlp_true_raises_when_project_off(
        tmp_path,
    ) -> None:
        """Explicit `otlp_enabled=True` on a function whose project hasn't
        opted into OTel raises `MLRunInvalidArgumentError`, preventing the
        user from registering a function that exports OTel metrics into a
        project the operator hasn't configured for that. The error message
        points at the right escape hatch (`enable_model_monitoring`)."""
        project = mlrun.new_project(
            "otlp-raise",
            context=str(tmp_path),
            save=False,
        )
        # Project default — never opted into OTel.
        assert project.spec.model_monitoring.otlp_enabled is False

        app_path = str(
            pathlib.Path(__file__).parents[1]
            / "model_monitoring"
            / "assets"
            / "application.py"
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="project hasn't opted into OTel",
        ):
            project.set_model_monitoring_function(
                name="must-raise",
                func=app_path,
                application_class="DemoMonitoringApp",
                param_1=1,
                param_2=2,
                otlp_enabled=True,
            )

    @staticmethod
    def test_create_model_monitoring_function_forwards_otlp_enabled(tmp_path) -> None:
        """`create_model_monitoring_function` (which does not register the
        function on the project) honors the same resolution rule.
        """
        project = mlrun.new_project(
            "otlp-create",
            context=str(tmp_path),
            save=False,
        )
        project.spec.model_monitoring.otlp_enabled = True
        app_path = str(
            pathlib.Path(__file__).parents[1]
            / "model_monitoring"
            / "assets"
            / "application.py"
        )

        fn = project.create_model_monitoring_function(
            name="created-app",
            func=app_path,
            application_class="DemoMonitoringApp",
            param_1=1,
            param_2=2,
            # otlp_enabled=None → inherit True from project spec
        )
        assert fn.spec.mount_otlp_secret is True
        assert "OTelMetricsExporter" in fn.spec.graph.steps

    @staticmethod
    def test_create_model_monitoring_function_otlp_true_raises_when_project_off(
        tmp_path,
    ) -> None:
        """`create_model_monitoring_function` goes through the same
        `_instantiate_model_monitoring_function` as `set_…`, so the
        project-not-opted-in raise applies here too.
        """
        project = mlrun.new_project(
            "otlp-create-raise",
            context=str(tmp_path),
            save=False,
        )
        assert project.spec.model_monitoring.otlp_enabled is False

        app_path = str(
            pathlib.Path(__file__).parents[1]
            / "model_monitoring"
            / "assets"
            / "application.py"
        )

        with pytest.raises(
            mlrun.errors.MLRunInvalidArgumentError,
            match="project hasn't opted into OTel",
        ):
            project.create_model_monitoring_function(
                name="must-raise-create",
                func=app_path,
                application_class="DemoMonitoringApp",
                param_1=1,
                param_2=2,
                otlp_enabled=True,
            )


def _auth_prefix() -> str:
    # Matches how the code builds the pattern: format(hashed_access_key="")
    return mlrun.mlconf.secret_stores.kubernetes.auth_secret_name.format(
        hashed_access_key=""
    )


class _StubAzureVaultStore:
    """No-op stub to avoid real Azure config and network."""

    def __init__(self, name: str):
        self.name = name

    def get_secrets(self, secrets):
        # Return empty dict; we only care that client-side validation didn't block.
        return {}


def test_with_secrets_azure_vault_blocks_auth_secret_name(tmp_path, monkeypatch):
    # Ensure we never touch the real Azure implementation
    monkeypatch.setattr(mlrun.secrets, "AzureVaultStore", _StubAzureVaultStore)

    project = mlrun.new_project("proj-auth-block", context=str(tmp_path), save=False)

    forbidden = _auth_prefix() + "anything"
    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError) as exc:
        project.with_secrets(
            "azure_vault",
            {
                "name": "vault1",
                "k8s_secret": forbidden,
                "tenant_id": "t",
                "vault_url": "https://x",
                "secrets": [],  # required by secrets store path
            },
        )
    assert "Forbidden secret" in str(exc.value)
    assert forbidden in str(exc.value)


def test_with_secrets_azure_vault_allows_non_auth_secret(tmp_path, monkeypatch):
    # Stub Azure so we don't require tenant/client_id config
    monkeypatch.setattr(mlrun.secrets, "AzureVaultStore", _StubAzureVaultStore)

    project = mlrun.new_project("proj-auth-allow", context=str(tmp_path), save=False)

    allowed = "my-regular-k8s-secret"
    # Should not raise
    project.with_secrets(
        "azure_vault",
        {
            "name": "vault1",
            "k8s_secret": allowed,
            "tenant_id": "t",
            "vault_url": "https://x",
            "secrets": [],  # minimal valid payload for add_source
        },
    )


def test_project_enrich():
    base = mlrun.projects.project.MlrunProject(
        metadata=mlrun.projects.project.ProjectMetadata(
            name="p1",
        ),
        spec=mlrun.projects.project.ProjectSpec(
            source="repo1",
            params={"a": "1", "b": "2"},
        ),
    )
    base.status = mlrun.projects.project.ProjectStatus(state="offline")
    base.spec.context = "/somewhere"

    other = mlrun.projects.project.MlrunProject(
        metadata=mlrun.projects.project.ProjectMetadata(
            name="p1",
            labels={"b": "3"},
            annotations={"y": "2"},
        ),
        spec=mlrun.projects.project.ProjectSpec(
            source="repo1",
            owner="bob",
        ),
    )
    other.status = mlrun.projects.project.ProjectStatus(state="online")

    base_metadata_id = id(base.metadata)
    base_spec_id = id(base.spec)
    base_status_id = id(base.status)

    base._enrich(other)

    # string overwrite
    assert base.kind == "project"

    # objects are mutated in-place (not replaced)
    assert id(base.metadata) == base_metadata_id
    assert id(base.spec) == base_spec_id
    assert id(base.status) == base_status_id

    # shallow merge semantics: dict-valued fields are replaced (not deep-merged)
    assert base.metadata.labels == {"b": "3"}
    assert base.metadata.annotations == {"y": "2"}
    assert base.spec.params == {"a": "1", "b": "2"}
    assert base.spec.context == "/somewhere"

    # override precedence: other wins on collisions
    assert base.spec.owner == "bob"
    assert base.status.state == "online"


def test_project_enrich_skips_none_fields():
    """
    Cover the additive enrichment behavior: if the incoming project doesn't provide a value
    for a field (e.g. status=None), enrichment must not override the current value.

    This specifically covers `MlrunProject._enrich()`:
    `if other_value is None: continue`
    """
    base = mlrun.projects.project.MlrunProject(
        metadata=mlrun.projects.project.ProjectMetadata(
            name="p1",
        ),
        spec=mlrun.projects.project.ProjectSpec(
            source="repo1",
        ),
    )
    base.status = mlrun.projects.project.ProjectStatus(state="offline")
    base_status_id = id(base.status)

    other = mlrun.projects.project.MlrunProject(
        metadata=mlrun.projects.project.ProjectMetadata(
            name="p1",
        ),
        spec=mlrun.projects.project.ProjectSpec(
            source="repo1",
        ),
    )
    # `status=None` is normalized by the public setter into an empty ProjectStatus(),
    # so to cover the exact "other_value is None" branch we set the private field directly.
    other._status = None
    assert other.status is None

    base._enrich(other)

    # `other` didn't provide status, so base.status should be preserved (same object, same state)
    assert id(base.status) == base_status_id
    assert base.status.state == "offline"


# ---------------------------------------------------------------------------
# Tests for MlrunProject.create_user_model_endpoint
# ---------------------------------------------------------------------------


def _make_endpoint_response(
    name: str, uid: str = "test-uid"
) -> mlrun.common.schemas.ModelEndpoint:
    return mlrun.common.schemas.ModelEndpoint(
        metadata=mlrun.common.schemas.ModelEndpointMetadata(
            name=name,
            project="project-name",
            uid=uid,
            endpoint_type=mm_consts.EndpointType.USER_EP,
        ),
        spec=mlrun.common.schemas.ModelEndpointSpec(),
        status=mlrun.common.schemas.ModelEndpointStatus(),
    )


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_basic(mock_create, context):
    """create_user_model_endpoint returns (name, uid) from the DB response."""
    mock_create.return_value = _make_endpoint_response("ep1", uid="uid-abc")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    name, uid = project.create_user_model_endpoint("ep1")

    assert name == "ep1"
    assert uid == "uid-abc"
    mock_create.assert_called_once()
    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.metadata.endpoint_type == mm_consts.EndpointType.USER_EP
    assert endpoint_arg.metadata.name == "ep1"
    assert endpoint_arg.metadata.project == "project-name"


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_with_schema(mock_create, context):
    """input_schema and output_schema are mapped to feature_names / label_names."""
    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    project.create_user_model_endpoint(
        "ep1",
        input_schema=["f1", "f2"],
        output_schema=["label"],
        function_name="my-fn",
        function_tag="v1",
    )

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.spec.feature_names == ["f1", "f2"]
    assert endpoint_arg.spec.label_names == ["label"]
    assert endpoint_arg.spec.function_name == "my-fn"
    assert endpoint_arg.spec.function_tag == "v1"


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_from_instruction(mock_create, context):
    """model_endpoint_instruction populates spec fields."""
    from mlrun.common.schemas.model_monitoring.model_endpoints import (
        ModelEndpointInstruction,
    )

    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)
    instruction = ModelEndpointInstruction(
        name="ep1",
        input_schema=["a", "b"],
        output_schema=["out"],
        function_name="fn",
        function_tag="latest",
    )

    project.create_user_model_endpoint(model_endpoint_instruction=instruction)

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.spec.feature_names == ["a", "b"]
    assert endpoint_arg.spec.label_names == ["out"]
    assert endpoint_arg.spec.function_name == "fn"
    assert endpoint_arg.spec.function_tag == "latest"


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_instruction_and_params_conflict(
    mock_create, context
):
    """Providing both model_endpoint_instruction and individual params raises."""
    from mlrun.common.schemas.model_monitoring.model_endpoints import (
        ModelEndpointInstruction,
    )

    project = mlrun.new_project("project-name", context=str(context), save=False)
    instruction = ModelEndpointInstruction(name="ep1")

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        project.create_user_model_endpoint(
            "ep1",
            input_schema=["f1"],
            model_endpoint_instruction=instruction,
        )

    mock_create.assert_not_called()


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_monitoring_mode_default(mock_create, context):
    """Without a monitoring_mode arg, status.monitoring_mode defaults to enabled."""
    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    project.create_user_model_endpoint("ep1")

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.status.monitoring_mode == mm_consts.ModelMonitoringMode.enabled


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_monitoring_mode_from_param(mock_create, context):
    """An explicit monitoring_mode param is written to status.monitoring_mode."""
    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    project.create_user_model_endpoint(
        "ep1",
        monitoring_mode=mm_consts.ModelMonitoringMode.disabled,
    )

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.status.monitoring_mode == mm_consts.ModelMonitoringMode.disabled


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_monitoring_mode_from_instruction(
    mock_create, context
):
    """monitoring_mode on the instruction is written to status.monitoring_mode."""
    from mlrun.common.schemas.model_monitoring.model_endpoints import (
        ModelEndpointInstruction,
    )

    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)
    instruction = ModelEndpointInstruction(
        name="ep1",
        monitoring_mode=mm_consts.ModelMonitoringMode.disabled,
    )

    project.create_user_model_endpoint(model_endpoint_instruction=instruction)

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.status.monitoring_mode == mm_consts.ModelMonitoringMode.disabled


def test_create_user_model_endpoint_monitoring_mode_with_instruction_conflicts(
    context,
):
    """Passing monitoring_mode together with an instruction raises."""
    from mlrun.common.schemas.model_monitoring.model_endpoints import (
        ModelEndpointInstruction,
    )

    project = mlrun.new_project("project-name", context=str(context), save=False)
    instruction = ModelEndpointInstruction(name="ep1")

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError):
        project.create_user_model_endpoint(
            model_endpoint_instruction=instruction,
            monitoring_mode=mm_consts.ModelMonitoringMode.disabled,
        )


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_creation_strategy_forwarded(mock_create, context):
    """The creation_strategy kwarg is forwarded to the DB call."""
    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    project.create_user_model_endpoint(
        "ep1",
        creation_strategy=mm_consts.ModelEndpointCreationStrategy.OVERWRITE,
    )

    assert (
        mock_create.call_args[1]["creation_strategy"]
        == mm_consts.ModelEndpointCreationStrategy.OVERWRITE
    )


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_extra_spec_kwarg(mock_create, context):
    """Extra spec kwargs (e.g. model_path) are forwarded to ModelEndpointSpec."""
    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    project.create_user_model_endpoint("ep1", model_path="store://mymodel")

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.spec.model_path == "store://mymodel"


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "create_model_endpoint")
def test_create_user_model_endpoint_extra_metadata_kwarg(mock_create, context):
    """Extra metadata kwargs (e.g. labels) are forwarded to ModelEndpointMetadata."""
    mock_create.return_value = _make_endpoint_response("ep1")
    project = mlrun.new_project("project-name", context=str(context), save=False)

    project.create_user_model_endpoint("ep1", labels={"env": "prod"})

    endpoint_arg = mock_create.call_args[1]["model_endpoint"]
    assert endpoint_arg.metadata.labels == {"env": "prod"}


@pytest.mark.parametrize(
    "protected_kwarg",
    [
        # Fields that are explicit function params (name/function_name/function_tag)
        # are intercepted by Python before reaching _split_endpoint_kwargs.
        # Only fields that would arrive in **kwargs but are still protected:
        {"feature_names": ["f1"]},
        {"label_names": ["out"]},
        {"project": "other-project"},
        {"endpoint_type": mm_consts.EndpointType.NODE_EP},
    ],
)
def test_create_user_model_endpoint_protected_kwarg_raises(protected_kwarg, context):
    """Passing a field owned by ModelEndpointInstruction via kwargs raises."""
    project = mlrun.new_project("project-name", context=str(context), save=False)

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="already set"):
        project.create_user_model_endpoint("ep1", **protected_kwarg)


def test_create_user_model_endpoint_unknown_kwarg_raises(context):
    """An unrecognised kwarg raises MLRunInvalidArgumentError."""
    project = mlrun.new_project("project-name", context=str(context), save=False)

    with pytest.raises(mlrun.errors.MLRunInvalidArgumentError, match="not a valid"):
        project.create_user_model_endpoint("ep1", nonexistent_field="value")


def test_split_endpoint_kwargs_routes_correctly():
    """_split_endpoint_kwargs separates metadata and spec fields correctly."""
    from mlrun.projects.project import MlrunProject

    metadata_fields, spec_fields = MlrunProject._split_endpoint_kwargs(
        {"labels": {"k": "v"}, "model_path": "store://m", "model_class": "MyModel"}
    )

    assert metadata_fields == {"labels": {"k": "v"}}
    assert spec_fields == {"model_path": "store://m", "model_class": "MyModel"}


def test_split_endpoint_kwargs_empty():
    """_split_endpoint_kwargs handles empty input."""
    from mlrun.projects.project import MlrunProject

    metadata_fields, spec_fields = MlrunProject._split_endpoint_kwargs({})
    assert metadata_fields == {}
    assert spec_fields == {}


@pytest.mark.parametrize("valid_name", ["my-endpoint", "ep_1", "Endpoint123", "a"])
def test_model_endpoint_instruction_valid_name(valid_name):
    """ModelEndpointInstruction accepts names matching MODEL_ENDPOINT_ID_PATTERN."""
    from mlrun.common.schemas.model_monitoring.model_endpoints import (
        ModelEndpointInstruction,
    )

    instr = ModelEndpointInstruction(name=valid_name)
    assert instr.name == valid_name


@pytest.mark.parametrize(
    "invalid_name", ["my endpoint", "ep/1", "ep.name", "", "ep@v1"]
)
def test_model_endpoint_instruction_invalid_name_raises(invalid_name):
    """ModelEndpointInstruction rejects names that don't match MODEL_ENDPOINT_ID_PATTERN."""
    from pydantic.v1 import ValidationError

    from mlrun.common.schemas.model_monitoring.model_endpoints import (
        ModelEndpointInstruction,
    )

    with pytest.raises(ValidationError):
        ModelEndpointInstruction(name=invalid_name)


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "get_model_monitoring_url")
def test_get_model_monitoring_url_module_level(mock_get):
    """mlrun.get_model_monitoring_url() delegates to the DB layer."""
    mock_get.return_value = "http://stream:8080"
    url = mlrun.get_model_monitoring_url("my-project")
    assert url == "http://stream:8080"
    mock_get.assert_called_once_with("my-project")


def _nuclio_stream_url(project: str) -> str:
    return (
        f"http://nuclio-{project}-model-monitoring-stream"
        f".default-tenant.svc.cluster.local:8080"
    )


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "get_model_monitoring_url")
def test_project_get_model_monitoring_url_delegates_to_module(
    mock_get, monkeypatch: pytest.MonkeyPatch
):
    """Project.get_model_monitoring_url() goes through mlrun.run.get_model_monitoring_url
    and reaches the DB layer with the project name."""
    monkeypatch.delenv(
        mm_consts.NuclioMonitoringEnvVars.MODEL_MONITORING_URL, raising=False
    )
    expected = _nuclio_stream_url("my-project")
    mock_get.return_value = expected

    project = mlrun.new_project("my-project", save=False)
    url = project.get_model_monitoring_url()

    assert url == expected
    mock_get.assert_called_once_with("my-project")


@unittest.mock.patch.object(mlrun.db.nopdb.NopDB, "get_model_monitoring_url")
def test_project_get_model_monitoring_url_caches_across_calls(
    mock_get, monkeypatch: pytest.MonkeyPatch
):
    """Two Project.get_model_monitoring_url() calls for the same project hit the cache,
    so the DB is only queried once."""
    env_var = mm_consts.NuclioMonitoringEnvVars.MODEL_MONITORING_URL
    monkeypatch.delenv(env_var, raising=False)
    expected = _nuclio_stream_url("my-project")
    mock_get.return_value = expected

    project = mlrun.new_project("my-project", save=False)
    first = project.get_model_monitoring_url()
    second = project.get_model_monitoring_url()

    assert first == second == expected
    assert os.environ.get(env_var) == expected
    mock_get.assert_called_once_with("my-project")


@pytest.mark.parametrize(
    "kind, handler, expected_runtime_kind",
    [
        ("job", "main", "job"),
        ("nuclio", "main", "remote"),
        ("serving", None, "serving"),
    ],
)
def test_init_function_from_dict_store_uri(kind, handler, expected_runtime_kind):
    """set_function with store:// URI stores it in spec.build.source for any runtime kind."""
    project = mlrun.new_project("test-proj", save=False)
    project.spec.context = tempfile.mkdtemp()

    kwargs = {
        "func": "store://artifacts/test-proj/my_func_code",
        "name": "my_func",
        "kind": kind,
    }
    if handler:
        kwargs["handler"] = handler

    func = project.set_function(**kwargs)

    assert func.spec.build.source == "store://artifacts/test-proj/my_func_code"
    assert func.kind == expected_runtime_kind
    assert func.metadata.name == "my-func"


def test_init_function_from_dict_store_uri_with_repo_raises():
    """store:// with with_repo=True raises ValueError."""
    project = mlrun.new_project("test-proj", save=False)
    project.spec.context = tempfile.mkdtemp()

    with pytest.raises(ValueError, match="with_repo=True is not supported"):
        project.set_function(
            func="store://artifacts/test-proj/my_func_code",
            name="my_func",
            kind="job",
            handler="main",
            with_repo=True,
        )


@pytest.mark.parametrize(
    "remote_url",
    [
        "az://bucket/iguazio/naipi-artifacts/handler.py",
        "ds://my-profile/path/handler.py",
        "gs://bucket/handler.py",
        "wasbs://container@acct.blob.core.windows.net/handler.py",
        "dbfs://handler.py",
    ],
)
def test_set_function_remote_py_prefetches_via_dataitem(
    monkeypatch, tmp_path, remote_url
):
    """Regression test for ML-12701: a `.py` URL on a nuclio-incompatible
    scheme is downloaded via mlrun.get_dataitem before nuclio.build_file is
    called, so set_function returns a function with the source embedded."""
    handler_body = "def my_handler(context):\n    return 'ml-12701-ok'\n"
    item = _make_handler_dataitem(tmp_path, handler_body)
    monkeypatch.setattr(mlrun, "get_dataitem", lambda url, *a, **kw: item)
    monkeypatch.setattr(mlrun.run, "get_dataitem", lambda url, *a, **kw: item)

    project = mlrun.new_project("ml-12701-proj", save=False)
    project.spec.context = str(tmp_path)

    func = project.set_function(
        func=remote_url,
        name="my-func",
        kind="job",
        handler="fetched_handler:my_handler",
    )

    item.local.assert_called_once()
    embedded = b64decode(func.spec.build.functionSourceCode).decode("utf-8")
    assert "my_handler" in embedded
    assert "ml-12701-ok" in embedded


def test_code_to_function_does_not_intercept_git_scheme(monkeypatch):
    """git:// stays with nuclio's GitRepo because mlrun's datastore has no
    GitStore — passing the original URL through is the only way to make it work."""

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("mlrun.get_dataitem must not be called for git:// URLs")

    monkeypatch.setattr(mlrun, "get_dataitem", _fail_if_called)
    monkeypatch.setattr(mlrun.run, "get_dataitem", _fail_if_called)

    captured = {}

    def fake_build_file(filename, **kwargs):
        captured["filename"] = filename
        return (
            "x",
            {
                "kind": "Function",
                "spec": {
                    "build": {"functionSourceCode": "ZGVmIGYoY3R4KTogcGFzcwo="},
                    "env": [],
                },
            },
            "def f(ctx): pass\n",
        )

    monkeypatch.setattr(nuclio, "build_file", fake_build_file)

    mlrun.code_to_function(
        name="x",
        kind="job",
        filename="git://github.com/me/repo.git#handler.py",
        handler="f",
    )

    assert captured["filename"] == "git://github.com/me/repo.git#handler.py"


def test_set_function_remote_py_propagates_dataitem_fetch_errors(monkeypatch, tmp_path):
    """If the underlying mlrun datastore raises (e.g. missing Azure creds),
    set_function must surface that loud error instead of silently swallowing
    it. Strict improvement over the previous opaque 'unsupported repo scheme'."""
    item = unittest.mock.MagicMock()
    item.local.side_effect = mlrun.errors.MLRunInvalidArgumentError(
        "Azure Blob storage requires an account_name"
    )
    monkeypatch.setattr(mlrun, "get_dataitem", lambda url, *a, **kw: item)
    monkeypatch.setattr(mlrun.run, "get_dataitem", lambda url, *a, **kw: item)

    project = mlrun.new_project("ml-12701-proj-err", save=False)
    project.spec.context = str(tmp_path)

    with pytest.raises(
        mlrun.errors.MLRunInvalidArgumentError, match="Azure Blob storage requires"
    ):
        project.set_function(
            func="az://bucket/handler.py",
            name="my-func",
            kind="job",
            handler="handler:main",
        )


def _make_handler_dataitem(tmp_path, body: str):
    """Build a fake DataItem.local() that materialises ``body`` to disk."""
    target = tmp_path / "fetched_handler.py"
    target.write_text(body)
    item = unittest.mock.MagicMock()
    item.local.return_value = str(target)
    return item

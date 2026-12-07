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

import collections
import dataclasses
import json
import os
import time

import humanfriendly
import pytest
import requests
from _pytest.terminal import TerminalReporter
from pytest import CallInfo, ExitCode, Function, TestReport


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--system-test-open-source",
        action="store_true",
        default=False,
        help="Run system tests in open source mode (skip enterprise features)",
    )


def pytest_sessionstart(
    session: pytest.Session,
):
    # caching test results
    session.results = collections.defaultdict(TestReport)


@pytest.fixture(autouse=True)
def track_test_start_time(request):
    """Track test start time for pod log collection on failure."""
    request.node._test_start_time = time.time()
    yield


def _collect_pod_logs_on_failure(item: Function) -> None:
    """Collect and print pod logs when a test fails.

    This helps debug test failures by showing logs from relevant pods
    (project-specific pods and system pods like mlrun-api).

    Only runs for tests marked with @pytest.mark.collect_pod_logs.
    """
    # Only collect logs for tests that opt-in via marker
    if not item.get_closest_marker("collect_pod_logs"):
        return

    try:
        test_instance = item.instance
        if test_instance is None:
            return

        if not hasattr(test_instance, "collect_pod_logs_on_failure"):
            return

        # Calculate test duration
        start_time = getattr(item, "_test_start_time", None)
        test_duration = 300 if start_time is None else int(time.time() - start_time)
        print(f"\n>>> Collecting pod logs for FAILED test: {item.nodeid}")
        print(f">>> Test duration: {test_duration}s")

        logs = test_instance.collect_pod_logs_on_failure(
            test_duration_seconds=test_duration
        )
        test_instance.print_pod_logs(logs)

    except Exception as exc:
        print(f">>> Failed to collect pod logs: {exc}")


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item: Function, call: CallInfo) -> TestReport:
    outcome = yield
    report: TestReport = outcome.get_result()

    # cache test call result
    if report.when == "call":
        item.session.results[item] = report

        # Collect pod logs on test failure
        if report.failed:
            _collect_pod_logs_on_failure(item)

    # commented due to spamming
    # try:
    #     post_report_failed_to_slack(
    #         report, os.getenv("MLRUN_SYSTEM_TESTS_SLACK_WEBHOOK_URL")
    #     )
    # except Exception as exc:
    #     print(f"Failed to post test report to slack: {exc}")


_MAX_REPORTED_TESTS = 10
# AWS SNS Publish requires Subject to be strictly less than 100 characters
_SNS_SUBJECT_MAX_LENGTH = 99


@dataclasses.dataclass
class SessionSummary:
    title: str
    session_info: str
    component: str
    branch: str
    succeeded: bool
    total_executed_tests: int
    total_failed_tests: int
    # (node_id, pytest outcome) for tests that did not pass
    not_passed_tests: list[tuple[str, str]]


def pytest_sessionfinish(session: pytest.Session, exitstatus: ExitCode):
    slack_url = os.getenv("MLRUN_SYSTEM_TESTS_SLACK_WEBHOOK_URL")
    report_path = os.getenv("MLRUN_SYSTEM_TESTS_REPORT_PATH")
    if not slack_url and not report_path:
        return

    summary = _build_session_summary(session=session, exitstatus=exitstatus)

    # write the report first, so a slack failure doesn't prevent it
    if report_path:
        try:
            write_session_report(summary=summary, report_path=report_path)
        except OSError as exc:
            print(f"Failed to write session report to {report_path}: {exc}")

    if slack_url:
        post_report_session_finish_to_slack(
            summary=summary,
            slack_webhook_url=slack_url,
        )


def post_report_session_finish_to_slack(
    summary: SessionSummary, slack_webhook_url: str
):
    text = f"*{summary.title}*\n{summary.session_info}"
    data = {"text": text, "attachments": []}
    for node_id, outcome in summary.not_passed_tests[:_MAX_REPORTED_TESTS]:
        test_failed = outcome == "failed"
        data["attachments"].append(
            {
                "color": "danger" if test_failed else "good",
                "fields": [
                    {
                        "value": f"{node_id} - {'Failed' if test_failed else 'Passed'}",
                        "short": False,
                    }
                ],
            }
        )

    res = requests.post(slack_webhook_url, json=data)
    res.raise_for_status()


def write_session_report(summary: SessionSummary, report_path: str):
    subject = _build_sns_subject(summary=summary)

    # list failed tests first so skipped tests don't crowd them out of the cap
    reported_tests = sorted(
        summary.not_passed_tests, key=lambda item: item[1] != "failed"
    )[:_MAX_REPORTED_TESTS]

    message = f"{summary.title}\n{summary.session_info}"
    if reported_tests:
        message += "\n\nTests that did not pass:"
    for node_id, outcome in reported_tests:
        message += f"\n{node_id} - {outcome.capitalize()}"

    # keys are SNS publish arguments
    report = {"Subject": subject, "Message": message}
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file)


def post_report_failed_to_slack(report: TestReport, slack_webhook_url: str):
    if not report.failed:
        return

    if not slack_webhook_url:
        return

    data = {
        "text": f"Test `{report.head_line}` has failed.",
        "attachments": [
            {
                "color": "danger",
                "fields": [
                    {
                        "value": f"```{report.longreprtext[-1000:]}```",
                        "short": False,
                    },
                ],
            },
        ],
    }
    res = requests.post(slack_webhook_url, json=data)
    res.raise_for_status()


def _build_session_summary(
    session: pytest.Session, exitstatus: ExitCode
) -> SessionSummary:
    reporter: TerminalReporter = session.config.pluginmanager.get_plugin(
        "terminalreporter"
    )

    # pytest < 8.4
    if hasattr(reporter, "_sessionstarttime"):
        test_duration = time.time() - reporter._sessionstarttime
    else:
        test_duration = reporter._session_start.elapsed().seconds
    mlrun_version = os.getenv("MLRUN_VERSION", "")
    mlrun_current_branch = os.getenv("MLRUN_SYSTEM_TESTS_BRANCH", "")
    mlrun_tested_commit = os.getenv("MLRUN_SYSTEM_TESTS_COMMIT", "")
    mlrun_system_tests_component = os.getenv("MLRUN_SYSTEM_TESTS_COMPONENT", "")
    run_url = os.getenv(
        "MLRUN_SYSTEM_TESTS_GITHUB_RUN_URL",
        "https://github.com/mlrun/mlrun/actions/workflows/system-tests-enterprise.yml",
    )
    total_executed_tests = session.testscollected
    total_failed_tests = session.testsfailed
    text = ""
    if mlrun_current_branch:
        text += f"[{mlrun_current_branch}] "

    if exitstatus == ExitCode.OK:
        text += f"All {total_executed_tests} tests passed successfully"
    else:
        text += f"{total_failed_tests} out of {total_executed_tests} tests failed"

    test_session_info = ""
    if mlrun_system_tests_component:
        test_session_info += f"Component: {mlrun_system_tests_component}"
    else:
        test_session_info += "Component: mlrun"

    # get mlrun version from envvar or fallback to git commit
    if mlrun_version:
        test_session_info += f"\nVersion: {mlrun_version}"
    if mlrun_tested_commit:
        test_session_info += f"\nCommit: {mlrun_tested_commit}"
    if not mlrun_version and not mlrun_tested_commit:
        try:
            git_commit = os.popen("git rev-parse --short HEAD").read().strip()
            test_session_info += f"\nVersion: {git_commit}"
        except Exception:
            test_session_info += "\nVersion: unknown"

    test_session_info += f"\nDuration: {humanfriendly.format_timespan(test_duration)}"
    test_session_info += f"\nRun URL: {run_url}"
    test_session_info += f"\nPath: {','.join(session.config.option.file_or_dir)}"

    # skip passed tests, listing them spams the channel and can exceed the message size limit
    not_passed_tests = [
        (item.nodeid, test_report.outcome)
        for item, test_report in session.results.items()
        if not test_report.passed
    ]

    return SessionSummary(
        title=text,
        session_info=test_session_info,
        component=mlrun_system_tests_component or "mlrun",
        branch=mlrun_current_branch,
        succeeded=exitstatus == ExitCode.OK,
        total_executed_tests=total_executed_tests,
        total_failed_tests=total_failed_tests,
        not_passed_tests=not_passed_tests,
    )


def _build_sns_subject(summary: SessionSummary) -> str:
    if summary.succeeded:
        result = f"passed ({summary.total_executed_tests} tests)"
    else:
        result = (
            f"failed ({summary.total_failed_tests} of {summary.total_executed_tests})"
        )

    component = " ".join(
        "".join(ch if ch.isprintable() else " " for ch in summary.component).split()
    )
    branch = " ".join(
        "".join(ch if ch.isprintable() else " " for ch in summary.branch).split()
    )

    prefix = f"System tests {component}"
    suffix = f": {result}"
    if branch:
        # reserve space for " [" + "]"
        max_branch_len = _SNS_SUBJECT_MAX_LENGTH - len(prefix) - len(suffix) - 3
        if max_branch_len > 0:
            if len(branch) > max_branch_len:
                branch = (
                    f"{branch[: max_branch_len - 3]}..."
                    if max_branch_len > 3
                    else branch[:max_branch_len]
                )
            subject = f"{prefix} [{branch}]{suffix}"
        else:
            subject = f"{prefix}{suffix}"
    else:
        subject = f"{prefix}{suffix}"

    return subject[:_SNS_SUBJECT_MAX_LENGTH]

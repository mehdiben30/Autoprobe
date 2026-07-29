"""Phase 0 tests: the CLI surface exists, is offline, and never crashes on stubs."""

import pytest
from typer.testing import CliRunner

from autoprobe import __version__
from autoprobe.cli import EXIT_NOT_IMPLEMENTED, EXIT_USAGE, app

runner = CliRunner()

#: Every command the final workflow must expose (Phase 0.4).
EXPECTED_COMMANDS = [
    "download",
    "build-seeds",
    "audit-descriptors",
    "calibrate",
    "run",
    "cluster",
    "report",
    "dashboard",
]

#: Commands whose implementation phase has not landed yet.
STUB_INVOCATIONS = [
    ["cluster", "--experiment-group", "main"],
    ["dashboard", "--experiment-group", "main"],
]

#: Implemented, but only for the benchmark they were built for (Phase 4).
IMPLEMENTED_INVOCATIONS = [
    ["download", "--benchmark", "bfcl"],
    ["build-seeds", "--benchmark", "bfcl"],
]


def invoke(args: list[str]):
    """Run the CLI with a wide terminal so help text is never truncated."""
    return runner.invoke(app, args, env={"COLUMNS": "200"})


def test_help_lists_every_command():
    result = invoke(["--help"])
    assert result.exit_code == 0
    for command in EXPECTED_COMMANDS:
        assert command in result.output


def test_version_flag():
    result = invoke(["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_no_args_shows_help():
    """A bare invocation shows help (Click reports it as a usage error, not a crash)."""
    result = invoke([])
    assert result.exit_code == EXIT_USAGE
    assert "Usage" in result.output
    for command in EXPECTED_COMMANDS:
        assert command in result.output


@pytest.mark.parametrize("args", STUB_INVOCATIONS, ids=[a[0] for a in STUB_INVOCATIONS])
def test_stub_commands_report_explicitly(args):
    """An unimplemented command exits cleanly with a message, not a traceback."""
    result = invoke(args)
    assert result.exit_code == EXIT_NOT_IMPLEMENTED
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "not implemented yet" in result.output
    assert "no API call was made" in result.output


@pytest.mark.parametrize("command", EXPECTED_COMMANDS)
def test_every_command_has_help(command):
    result = invoke([command, "--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output


@pytest.mark.parametrize(
    "args", IMPLEMENTED_INVOCATIONS, ids=[a[0] for a in IMPLEMENTED_INVOCATIONS]
)
def test_implemented_commands_are_no_longer_stubs(args):
    result = invoke(args)
    assert "not implemented yet" not in result.output


@pytest.mark.parametrize("command", ["download", "build-seeds"])
def test_an_unsupported_benchmark_still_reports_its_phase(command):
    """BFCL landed in Phase 4; ToolSandbox has not landed at all."""
    result = invoke([command, "--benchmark", "toolsandbox"])
    assert result.exit_code == EXIT_NOT_IMPLEMENTED
    assert "Phase 20" in result.output


@pytest.mark.parametrize("command", ["calibrate", "run"])
def test_live_without_budget_is_refused(command):
    """Rule 4: no API call may be made without an explicit --budget-usd ceiling."""
    result = invoke([command, "--live"])
    assert result.exit_code == EXIT_USAGE
    assert "--budget-usd" in result.output


def test_live_with_budget_passes_the_guard():
    """With a ceiling the budget guard is cleared and the next check takes over."""
    result = invoke(["run", "--live", "--budget-usd", "0.25"])
    assert result.exit_code == EXIT_USAGE
    assert "--config is required" in result.output


def test_offline_is_the_default():
    """Rule 2/3: without --live nothing may be sent, so the budget guard is silent."""
    result = invoke(["run"])
    assert result.exit_code == EXIT_USAGE
    assert "--budget-usd" not in result.output
    assert "--config is required" in result.output


def test_run_refuses_to_override_an_offline_config_with_live():
    """Turning a free config live from the command line must be a deliberate edit."""
    result = invoke(["run", "--config", "configs/pilot.yaml", "--live", "--budget-usd", "1"])
    assert result.exit_code == EXIT_USAGE
    assert "declares live: false" in result.output


def test_calibrate_without_live_only_estimates(tmp_path):
    result = invoke(["calibrate", "--seeds-dir", str(tmp_path)])
    # No Seed Bank in an empty directory, so it refuses rather than inventing a plan.
    assert result.exit_code == EXIT_USAGE
    assert "build-initial-families" in result.output


def test_calibrate_live_does_not_silently_dry_run():
    """--live must never quietly estimate and let the caller think it smoke-tested."""
    result = invoke(["calibrate", "--live", "--budget-usd", "0.25"])
    assert "dry run: nothing sent" not in result.output


def test_calibrate_live_still_requires_a_budget():
    result = invoke(["calibrate", "--live"])
    assert result.exit_code == EXIT_USAGE
    assert "--budget-usd" in result.output

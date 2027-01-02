"""The opt-in Pax launcher configures an installed plugin and real child process."""

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast, override

import pytest
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore

from ds4py import ThinkMode, agent_cli, cli, pax_launcher
from ds4py.agent_composition import DefaultAgentExtension
from ds4py.errors import Ds4pyError


class PaxHandoffExtension(DefaultAgentExtension):
    """A top-level downstream-style extension handed to the Pax child."""

    program = "pax-handoff"

    @override
    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--downstream-flag", action="store_true")


def _settings_store(home: Path) -> SettingsStore:
    return SettingsStore(home / "config" / "pydantic-ai-pax" / "config.db")


def _install_fake_python(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    executable = root / "bin" / "python"
    executable.parent.mkdir()
    executable.write_text(
        f"""#!{sys.executable}
import json
import os
import signal
import sys
from pathlib import Path
from typing import Callable, cast
import signal
import subprocess

signal_number = os.environ.get("PAX_PROBE_SIGNAL")
if signal_number:
    os.kill(os.getpid(), int(signal_number))
root = Path(os.environ["PAX_PROBE_ROOT"])
(root / "argv.json").write_text(json.dumps(sys.argv[1:]))
(root / "executable.txt").write_text(sys.argv[0])
(root / "env.json").write_text(json.dumps({{
    key: os.environ.get(key)
    for key in (
        "DS4_PAX_HOME",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
        "PYTHONPATH",
        "DS4_PAX_EXTENSION_FACTORY",
        "DS4_PAX_EXTENSION_ARGV",
    )
}}))
raise SystemExit(int(os.environ.get("PAX_PROBE_EXIT", "0")))
"""
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PAX_PROBE_ROOT", str(root))


def _prepare_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SettingsStore:
    home = tmp_path / "pax-home"
    monkeypatch.setenv("DS4_PAX_HOME", str(home))
    monkeypatch.delenv("DS4PY_HOME", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    store = _settings_store(home)
    store.set("sessions.naming", True)
    store.set("run.code_mode", True)
    store.set("run.speculative_code_mode", True)
    _install_fake_python(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    return store


def test_pax_cli_arguments_can_disable_loop_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DS4_PAX_DETECT_LOOPS", "0")
    assert pax_launcher._pax_cli_arguments(prompt=None) == ["--minimal", "-x", "ds4", "-m", "ds4:current"]
    monkeypatch.setenv("DS4_PAX_DETECT_LOOPS", "1")
    assert pax_launcher._pax_cli_arguments(prompt=None) == [
        "--minimal",
        "-x",
        "ds4",
        "-x",
        "detect_loops",
        "-m",
        "ds4:current",
    ]


def test_pax_cli_arguments_load_active_localpowers_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DS4_PAX_DETECT_LOOPS", "0")
    monkeypatch.delenv("M05_LOCALPOWERS_ACTIVE", raising=False)
    assert "localpowers" not in pax_launcher._pax_cli_arguments(prompt=None)
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "false")
    assert "localpowers" not in pax_launcher._pax_cli_arguments(prompt=None)
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "true")
    assert pax_launcher._pax_cli_arguments(prompt=None) == [
        "--minimal",
        "-x",
        "ds4",
        "-x",
        "localpowers",
        "-m",
        "ds4:current",
    ]


def test_pax_launcher_registers_text_aware_loop_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("DS4_PAX_DETECT_LOOPS", "1")

    assert cli.main(["--ui", "pax"]) == 0

    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    plugin = next(plugin for plugin in store.plugins() if plugin.id == "detect_loops")
    assert plugin.factory == "ds4py.pax_loop_guard:DS4LoopGuardPlugin"
    assert plugin.enabled is True
    assert plugin.settings == {}


def test_pax_launcher_removes_loop_guard_when_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    store.save_plugin(
        PluginSettings(
            id="detect_loops",
            factory="ds4py.pax_loop_guard:DS4LoopGuardPlugin",
            settings={},
        )
    )
    monkeypatch.setenv("DS4_PAX_DETECT_LOOPS", "0")

    assert cli.main(["--ui", "pax"]) == 0

    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    assert [plugin.id for plugin in store.plugins()] == ["ds4"]


def test_pax_ui_launches_installed_plugin_with_safe_isolated_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A launch must not inherit unsafe naming/code-mode preferences or require spike files."""
    store = _prepare_launch(monkeypatch, tmp_path)
    home = Path(os.environ["DS4_PAX_HOME"])
    library = tmp_path / "libds4.so"

    result = cli.main(
        [
            "--ui",
            "pax",
            "--model",
            "custom.gguf",
            "--ctx",
            "32000",
            "--tokens",
            "1234",
            "--cpu",
            "--think",
            "low",
            "--seed",
            "7",
            "--threads",
            "3",
            "--lib",
            str(library),
            "--read-only",
            "--system",
            "persistent rules",
            "--tool-profile",
            "native",
            "--request-limit",
            "9",
            "--temp",
            "0.2",
            "--top-k",
            "4",
            "--top-p",
            "0.8",
            "--min-p",
            "0.1",
            "--presence-penalty",
            "1.25",
            "--embedded-mtp",
        ]
    )

    assert result == 0
    assert json.loads((tmp_path / "argv.json").read_text()) == [
        "-m",
        "ds4py.pax_entrypoint",
        "--minimal",
        "-x",
        "ds4",
        "-x",
        "detect_loops",
        "-m",
        "ds4:current",
    ]
    assert json.loads((tmp_path / "env.json").read_text()) == {
        "DS4_PAX_HOME": str(home),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_STATE_HOME": str(home / "state"),
        "PYTHONPATH": None,
        "DS4_PAX_EXTENSION_FACTORY": None,
        "DS4_PAX_EXTENSION_ARGV": None,
    }
    launched = store.load()
    assert launched.session_namer is False
    assert launched.code_mode is False
    assert launched.speculative_code_mode is False
    assert launched.request_limit == 9
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "ds4"]
    assert plugin.factory == "ds4py.pax_plugin:DS4Plugin"
    from ds4py.pax_plugin import DS4Plugin

    module_name, class_name = plugin.factory.split(":", 1)
    assert getattr(importlib.import_module(module_name), class_name) is DS4Plugin
    assert plugin.enabled is True
    assert plugin.settings == {
        "model": "custom.gguf",
        "ctx": 32000,
        "tokens": 1234,
        "backend": "cpu",
        "think": int(ThinkMode.LOW),
        "seed": 7,
        "threads": 3,
        "lib": str(library),
        "temperature": 0.2,
        "top_k": 4,
        "top_p": 0.8,
        "min_p": 0.1,
        "presence_penalty": 1.25,
        "mtp": True,
        "tool_profile": "native",
        "read_only": True,
        "interactive": True,
        "system": "persistent rules",
        "store_root": str(home / "ds4-native"),
        "request_limit": 9,
        "context_strategy": "compaction",
        "context_token_budget": None,
        "context_trim_to": None,
    }


def test_pax_ui_forwards_rolling_context_strategy_and_window_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    result = cli.main(
        [
            "--ui",
            "pax",
            "--non-interactive",
            "--prompt",
            "hello",
            "--ctx",
            "61440",
            "--context-strategy",
            "rolling",
            "--context-token-budget",
            "48000",
            "--context-trim-to",
            "30000",
        ]
    )

    assert result == 0
    assert json.loads((tmp_path / "argv.json").read_text())[-1] == "--prompt=hello"
    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "ds4"]
    assert plugin.settings["ctx"] == 61440
    assert plugin.settings["context_strategy"] == "rolling"
    assert plugin.settings["context_token_budget"] == 48000
    assert plugin.settings["context_trim_to"] == 30000


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (
            ["--context-strategy", "compaction", "--context-token-budget", "5000"],
            "require --context-strategy rolling",
        ),
        (
            ["--context-strategy", "rolling", "--context-trim-to", "100"],
            "--context-trim-to requires --context-token-budget",
        ),
    ],
)
def test_pax_ui_rejects_incomplete_rolling_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    option: list[str],
    message: str,
) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    assert cli.main(["--ui", "pax", "--non-interactive", "--prompt", "hello", *option]) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "argv.json").exists()


@pytest.mark.parametrize("prompt_file", [False, True])
@pytest.mark.parametrize("prompt", ["hello", "--version"])
def test_pax_ui_maps_noninteractive_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prompt_file: bool, prompt: str
) -> None:
    """Pax must receive even a dash-leading prompt as one literal option value."""
    _prepare_launch(monkeypatch, tmp_path)
    argv = ["--ui", "pax", "--non-interactive"]
    if prompt_file:
        source = tmp_path / "prompt.txt"
        source.write_text(prompt)
        argv.extend(["--prompt-file", str(source)])
    else:
        # The outer argparse parser also needs the joined form for a dash-leading value.
        argv.append(f"--prompt={prompt}")

    assert cli.main(argv) == 0
    assert json.loads((tmp_path / "argv.json").read_text())[-1] == f"--prompt={prompt}"
    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "ds4"]
    assert plugin.settings["interactive"] is False
    assert store.load().permissions == "full"
    assert store.workspace_trust(Path.cwd().resolve()) is True
    coder = next(plugin for plugin in store.plugins() if plugin.id == "coder")
    assert coder.settings["unrestricted_filesystem"] is False


def test_pax_headless_honors_ds4py_home_for_the_native_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    native = tmp_path / "native-state"
    monkeypatch.setenv("DS4PY_HOME", str(native))

    assert cli.main(["--ui", "pax", "--non-interactive", "--prompt", "hello"]) == 0

    [plugin] = [plugin for plugin in _settings_store(Path(os.environ["DS4_PAX_HOME"])).plugins() if plugin.id == "ds4"]
    assert plugin.settings["store_root"] == str(native.resolve())


def _record_sequence(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on: int = 0,
) -> tuple[list[tuple[str, ...]], list[str]]:
    calls: list[tuple[str, ...]] = []
    seen_environment: list[str] = []

    def fake_run_prompt(argv: list[str]) -> int:
        calls.append(tuple(argv))
        seen_environment.append(os.environ.get("XDG_CONFIG_HOME", ""))
        return 1 if fail_on == len(calls) else 0

    monkeypatch.setattr(pax_launcher, "_run_pax_prompt", fake_run_prompt)
    return calls, seen_environment


def _sequence_args(tmp_path: Path, prompts: list[str]) -> argparse.Namespace:
    source = tmp_path / "prompts.json"
    source.write_text(json.dumps(prompts), encoding="utf-8")
    parser = agent_cli.parser(DefaultAgentExtension())
    args = parser.parse_args(["--ui", "pax", "--non-interactive", "--model", "custom.gguf", "--ctx", "4096"])
    args.prompt_sequence_file = source
    return args


def test_pax_headless_sequence_uses_one_conversation_and_stops_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    calls, seen_environment = _record_sequence(monkeypatch)
    home = Path(os.environ["DS4_PAX_HOME"])
    original_config = os.environ.get("XDG_CONFIG_HOME")
    args = _sequence_args(tmp_path, ["first", "second", "third", "fourth"])

    assert pax_launcher.run_pax(args) == 0

    assert len(calls) == 4
    session_id = calls[0][calls[0].index("--session-id") + 1]
    assert "--resume" not in calls[0]
    assert "--prompt=first" in calls[0]
    for call, prompt in zip(calls[1:], ["second", "third", "fourth"], strict=True):
        assert call[call.index("--resume") + 1] == session_id
        assert "--session-id" not in call
        assert f"--prompt={prompt}" in call
    assert seen_environment == [str(home / "config")] * 4
    assert os.environ.get("XDG_CONFIG_HOME") == original_config

    failed_calls, _ = _record_sequence(monkeypatch, fail_on=2)
    failed_args = _sequence_args(tmp_path, ["first", "second", "third"])
    assert pax_launcher.run_pax(failed_args) == 1
    assert len(failed_calls) == 2


def test_run_pax_prompt_reenters_the_pax_cli_in_one_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sqlite3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    (tmp_path / "fake_agent.py").write_text(
        "from pydantic_ai import Agent\n"
        "from pydantic_ai.models.test import TestModel\n"
        "agent = Agent(TestModel(custom_output_text='ok'))\n",
        encoding="utf-8",
    )
    session_id = "22222222-2222-4222-8222-222222222222"

    assert (
        pax_launcher._run_pax_prompt(["--agent", "fake_agent:agent", "--prompt", "first", "--session-id", session_id])
        == 0
    )
    assert (
        pax_launcher._run_pax_prompt(["--agent", "fake_agent:agent", "--prompt", "second", "--resume", session_id]) == 0
    )

    connection = sqlite3.connect(tmp_path / "config" / "pydantic-ai-pax" / "sessions.db")
    try:
        [row] = connection.execute("SELECT id, search_text FROM conversations").fetchall()
    finally:
        connection.close()
    assert row == (session_id, "user: first\nassistant: ok\nuser: second\nassistant: ok")


def test_pax_headless_sequence_never_spawns_a_child_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    _record_sequence(monkeypatch)

    def unexpected_child(*args: object, **kwargs: object) -> int:
        raise AssertionError("a prompt sequence must not spawn a child process")

    monkeypatch.setattr(pax_launcher, "_run_child", unexpected_child)
    args = _sequence_args(tmp_path, ["first", "second"])

    assert pax_launcher.run_pax(args) == 0


def test_pax_headless_sequence_uses_a_fresh_session_per_trial(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    calls, _ = _record_sequence(monkeypatch)
    args = _sequence_args(tmp_path, ["first", "second"])

    assert pax_launcher.run_pax(args) == 0
    assert pax_launcher.run_pax(args) == 0

    first_id = calls[0][calls[0].index("--session-id") + 1]
    second_id = calls[2][calls[2].index("--session-id") + 1]
    assert first_id != second_id
    assert calls[1][calls[1].index("--resume") + 1] == first_id
    assert calls[3][calls[3].index("--resume") + 1] == second_id


def test_run_pax_prompt_runs_the_pax_cli_in_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], int]] = []

    def fake_main() -> None:
        seen.append((list(sys.argv), os.getpid()))
        raise SystemExit(7)

    monkeypatch.setattr("pydantic_ai_pax.__main__.main", fake_main)
    original = list(sys.argv)
    pid = os.getpid()

    assert pax_launcher._run_pax_prompt(["--prompt=hello"]) == 7

    assert len(seen) == 1
    assert seen[0][0] == ["pax", "--prompt=hello"]
    assert seen[0][1] == pid
    assert sys.argv == original


@pytest.mark.parametrize(
    "option",
    [
        ["--trace", "trace.jsonl"],
        ["--prefix-file", "prefix.txt"],
        ["--trust-project-settings"],
        ["--ssd-streaming", "--ssd-streaming-cache-bytes", "6442450944"],
    ],
)
def test_pax_ui_rejects_stock_only_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], option: list[str]
) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    assert cli.main(["--ui", "pax", *option]) == 1
    assert "not supported with --ui pax" in capsys.readouterr().err
    assert not (tmp_path / "argv.json").exists()


@pytest.mark.parametrize("prompt_file", [False, True])
def test_pax_ui_rejects_interactive_one_shot_prompts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    prompt_file: bool,
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    prompt_args = ["--prompt=hello"]
    if prompt_file:
        source = tmp_path / "prompt.txt"
        source.write_text("hello")
        prompt_args = ["--prompt-file", str(source)]

    assert cli.main(["--ui", "pax", *prompt_args]) == 1
    assert "require --non-interactive with --ui pax" in capsys.readouterr().err
    assert not (tmp_path / "argv.json").exists()


def test_pax_ui_does_not_execute_pax_from_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    assert cli.main(["--ui", "pax"]) == 0
    assert (tmp_path / "executable.txt").read_text() == str(tmp_path / "bin" / "python")


def test_pax_ui_reports_a_missing_pax_package_without_importing_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DS4_PAX_HOME", str(tmp_path / "pax-home"))
    monkeypatch.setattr("ds4py.agent_cli.find_spec", lambda name: None)
    # The guard must run before the import, so a blocked module proves the order.
    monkeypatch.setitem(sys.modules, "ds4py.pax_launcher", None)

    assert cli.main(["--ui", "pax"]) == 1
    assert "pydantic-ai-pax not found" in capsys.readouterr().err


@pytest.mark.parametrize("cache_home", ["", "relative-cache"])
def test_pax_home_ignores_a_relative_or_empty_cache_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache_home: str
) -> None:
    monkeypatch.delenv("DS4_PAX_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", cache_home)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert pax_launcher._home() == tmp_path / ".cache" / "ds4py" / "pax"


def test_pax_ui_reports_a_signalled_child_as_128_plus_the_signal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("PAX_PROBE_SIGNAL", "9")

    assert cli.main(["--ui", "pax"]) == 137


def test_pax_ui_shuts_down_the_child_without_a_traceback_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    waits: list[float | None] = []

    class FakeChild:
        def wait(self, timeout: float | None = None) -> int:
            waits.append(timeout)
            if len(waits) == 1:
                raise KeyboardInterrupt
            return 130

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: FakeChild())

    assert cli.main(["--ui", "pax"]) == 130
    assert len(waits) == 2
    assert waits[0] is None
    assert waits[1] == pax_launcher.INTERRUPT_GRACE


def test_pax_ui_terminates_a_child_that_ignores_the_interrupt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    calls: list[str] = []

    class StubbornChild:
        def wait(self, timeout: float | None = None) -> int:
            calls.append("wait")
            if len(calls) == 1:
                raise KeyboardInterrupt
            if len(calls) == 2:
                raise subprocess.TimeoutExpired("pax", timeout or 0)
            return -15

        def terminate(self) -> None:
            calls.append("terminate")

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: StubbornChild())

    assert cli.main(["--ui", "pax"]) == 130
    assert calls == ["wait", "wait", "terminate", "wait"]


def test_pax_ui_forwards_supervisor_signals_and_restores_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    sent: list[int] = []
    original = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGHUP)}

    class FakeChild:
        def poll(self) -> None:
            return None

        def send_signal(self, signum: int) -> None:
            sent.append(signum)

        def wait(self, timeout: float | None = None) -> int:
            for signum in (signal.SIGTERM, signal.SIGHUP):
                handler = cast("Callable[[int, object | None], None]", signal.getsignal(signum))
                handler(signum, None)
            return 0

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: FakeChild())

    assert cli.main(["--ui", "pax"]) == 0
    assert sent == [signal.SIGTERM, signal.SIGHUP]
    assert {signum: signal.getsignal(signum) for signum in original} == original


def test_pax_ui_escalates_when_a_second_interrupt_arrives(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    calls: list[str] = []

    class StubbornChild:
        def poll(self) -> None:
            return None

        def send_signal(self, signum: int) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            calls.append("wait")
            if len(calls) <= 2:
                raise KeyboardInterrupt
            if len(calls) == 4:
                raise subprocess.TimeoutExpired("pax", timeout or 0)
            return -9

        def terminate(self) -> None:
            calls.append("terminate")

        def kill(self) -> None:
            calls.append("kill")

    monkeypatch.setattr(pax_launcher.subprocess, "Popen", lambda *args, **kwargs: StubbornChild())

    assert cli.main(["--ui", "pax"]) == 130
    assert calls == ["wait", "wait", "terminate", "wait", "kill", "wait"]


def test_pax_ui_returns_the_child_exit_status(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("PAX_PROBE_EXIT", "23")

    assert cli.main(["--ui", "pax"]) == 23


def test_pax_ui_hands_an_importable_extension_to_the_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    argv = ["--ui", "pax", "--downstream-flag", "--ctx", "1234"]

    assert agent_cli.main(argv, extension=PaxHandoffExtension()) == 0

    env = json.loads((tmp_path / "env.json").read_text())
    assert env["DS4_PAX_EXTENSION_FACTORY"] == "test_pax_launcher:PaxHandoffExtension"
    assert json.loads(env["DS4_PAX_EXTENSION_ARGV"]) == [
        "--ui",
        "pax",
        "--downstream-flag",
        "--ctx",
        "1234",
    ]


def test_plain_pax_removes_stale_extension_handoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("DS4_PAX_EXTENSION_FACTORY", "stale.module:StaleExtension")
    monkeypatch.setenv("DS4_PAX_EXTENSION_ARGV", '["--stale-flag"]')

    assert cli.main(["--ui", "pax"]) == 0

    env = json.loads((tmp_path / "env.json").read_text())
    assert env["DS4_PAX_EXTENSION_FACTORY"] is None
    assert env["DS4_PAX_EXTENSION_ARGV"] is None


def test_pax_rejects_a_local_extension_class_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_launch(monkeypatch, tmp_path)

    class LocalExtension(DefaultAgentExtension):
        pass

    assert agent_cli.main(["--ui", "pax"], extension=LocalExtension()) == 1

    error = capsys.readouterr().err
    assert "top-level importable" in error
    assert "no-argument constructor" in error
    assert not (tmp_path / "argv.json").exists()


def test_pax_launcher_registers_active_localpowers_plugin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    settings = {
        "active": True,
        "plan_path": "docs/superpowers/plans/2026-12-31-add-complaint.md",
        "ledger_path": ".superpowers/sdd/2026-12-31-add-complaint/progress.md",
        "approved_revision": "3e46c1a736e7ea93bcd42771de01b4b927ad9622f3ddd051a8aa396d995285aa",
    }
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "true")
    monkeypatch.setenv("M05_LOCALPOWERS_PLAN_PATH", str(settings["plan_path"]))
    monkeypatch.setenv("M05_LOCALPOWERS_LEDGER_PATH", str(settings["ledger_path"]))
    monkeypatch.setenv("M05_LOCALPOWERS_APPROVED_REVISION", str(settings["approved_revision"]))

    assert cli.main(["--ui", "pax"]) == 0

    assert json.loads((tmp_path / "argv.json").read_text()) == [
        "-m",
        "ds4py.pax_entrypoint",
        "--minimal",
        "-x",
        "ds4",
        "-x",
        "detect_loops",
        "-x",
        "localpowers",
        "-m",
        "ds4:current",
    ]
    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "localpowers"]
    assert plugin.factory == "localpowers_pax:LocalpowersPlugin"
    assert plugin.enabled is True
    assert plugin.settings == settings


def test_pax_launcher_registers_gated_active_localpowers_plugin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    settings = {
        "active": True,
        "evidence_gate": True,
        "plan_path": "docs/superpowers/plans/2026-12-31-add-complaint.md",
        "ledger_path": ".superpowers/sdd/2026-12-31-add-complaint/progress.md",
        "approved_revision": "0711a8e16a7922df7f8b8d05835beee1e2e3f818d101ea08b358c279513e0933",
    }
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "true")
    monkeypatch.setenv("M05_LOCALPOWERS_EVIDENCE_GATE", "true")
    monkeypatch.setenv("M05_LOCALPOWERS_PLAN_PATH", str(settings["plan_path"]))
    monkeypatch.setenv("M05_LOCALPOWERS_LEDGER_PATH", str(settings["ledger_path"]))
    monkeypatch.setenv("M05_LOCALPOWERS_APPROVED_REVISION", str(settings["approved_revision"]))

    assert cli.main(["--ui", "pax"]) == 0

    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "localpowers"]
    assert plugin.factory == "localpowers_pax:LocalpowersPlugin"
    assert plugin.enabled is True
    assert plugin.settings == settings


def _set_localpowers_base_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "M05_LOCALPOWERS_EVIDENCE_GATE",
        "M05_LOCALPOWERS_WORKFLOW_STATE",
        "M05_LOCALPOWERS_REQUIRED_CAPABILITIES",
        "M05_LOCALPOWERS_PREPARATORY_READ_PATHS",
        "M05_LOCALPOWERS_PREPARATORY_READ_AFTER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "true")
    monkeypatch.setenv("M05_LOCALPOWERS_PLAN_PATH", "docs/superpowers/plans/2026-12-31-add-complaint.md")
    monkeypatch.setenv("M05_LOCALPOWERS_LEDGER_PATH", ".superpowers/sdd/2026-12-31-add-complaint/progress.md")
    monkeypatch.setenv(
        "M05_LOCALPOWERS_APPROVED_REVISION",
        "fef4cbe3a6d85997a5612c1d56ffcf0773eddaa9bd3d56e028f64cc82719ec0d",
    )


def test_pax_launcher_preserves_baseline_localpowers_plugin_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    _set_localpowers_base_env(monkeypatch)
    monkeypatch.setenv("M05_LOCALPOWERS_EVIDENCE_GATE", "true")
    settings = {
        "active": True,
        "evidence_gate": True,
        "plan_path": "docs/superpowers/plans/2026-12-31-add-complaint.md",
        "ledger_path": ".superpowers/sdd/2026-12-31-add-complaint/progress.md",
        "approved_revision": "fef4cbe3a6d85997a5612c1d56ffcf0773eddaa9bd3d56e028f64cc82719ec0d",
    }

    assert cli.main(["--ui", "pax"]) == 0

    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "localpowers"]
    assert plugin.settings == settings
    assert not {
        "workflow_state",
        "required_capabilities",
        "preparatory_read_paths",
        "preparatory_read_after",
    }.intersection(plugin.settings)


def test_pax_launcher_registers_treatment_localpowers_plugin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    _set_localpowers_base_env(monkeypatch)
    plan_path = "docs/superpowers/plans/2026-12-31-add-complaint.md"
    design_path = "docs/superpowers/specs/2026-12-31-add-complaint-design.md"
    ledger_dir = ".superpowers/sdd/2026-12-31-add-complaint/"
    required_capabilities = ["using-superpowers", "executing-plans", "test-driven-development"]
    preparatory_read_paths = [plan_path, design_path, ledger_dir]
    preparatory_read_after = ["executing-plans"]
    settings = {
        "active": True,
        "evidence_gate": True,
        "workflow_state": True,
        "plan_path": plan_path,
        "ledger_path": ".superpowers/sdd/2026-12-31-add-complaint/progress.md",
        "approved_revision": "fef4cbe3a6d85997a5612c1d56ffcf0773eddaa9bd3d56e028f64cc82719ec0d",
        "required_capabilities": required_capabilities,
        "preparatory_read_paths": preparatory_read_paths,
        "preparatory_read_after": preparatory_read_after,
    }
    monkeypatch.setenv("M05_LOCALPOWERS_EVIDENCE_GATE", "true")
    monkeypatch.setenv("M05_LOCALPOWERS_WORKFLOW_STATE", "true")
    monkeypatch.setenv("M05_LOCALPOWERS_REQUIRED_CAPABILITIES", json.dumps(required_capabilities))
    monkeypatch.setenv("M05_LOCALPOWERS_PREPARATORY_READ_PATHS", json.dumps(preparatory_read_paths))
    monkeypatch.setenv("M05_LOCALPOWERS_PREPARATORY_READ_AFTER", json.dumps(preparatory_read_after))

    assert cli.main(["--ui", "pax"]) == 0

    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    [plugin] = [plugin for plugin in store.plugins() if plugin.id == "localpowers"]
    assert plugin.settings == settings
    for field in ("required_capabilities", "preparatory_read_paths", "preparatory_read_after"):
        assert isinstance(plugin.settings[field], list)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("false", False), ("YES", True), ("off", False)],
)
def test_localpowers_plugin_parses_workflow_state(monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool) -> None:
    _set_localpowers_base_env(monkeypatch)
    monkeypatch.setenv("M05_LOCALPOWERS_WORKFLOW_STATE", raw)

    plugin = pax_launcher._localpowers_plugin()

    assert plugin.settings["workflow_state"] is expected


@pytest.mark.parametrize("raw", ["", "maybe", "2", "truthy"])
def test_localpowers_plugin_rejects_invalid_workflow_state(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    _set_localpowers_base_env(monkeypatch)
    monkeypatch.setenv("M05_LOCALPOWERS_WORKFLOW_STATE", raw)

    with pytest.raises(Ds4pyError, match="M05_LOCALPOWERS_WORKFLOW_STATE must be true or false"):
        pax_launcher._localpowers_plugin()


@pytest.mark.parametrize(
    "env_name",
    [
        "M05_LOCALPOWERS_REQUIRED_CAPABILITIES",
        "M05_LOCALPOWERS_PREPARATORY_READ_PATHS",
        "M05_LOCALPOWERS_PREPARATORY_READ_AFTER",
    ],
)
@pytest.mark.parametrize("raw", ["not-json", '{"value": "item"}', '["ok", 1]', '"one"'])
def test_localpowers_plugin_rejects_invalid_contract_arrays(
    monkeypatch: pytest.MonkeyPatch, env_name: str, raw: str
) -> None:
    _set_localpowers_base_env(monkeypatch)
    monkeypatch.setenv(env_name, raw)

    with pytest.raises(Ds4pyError, match=f"{env_name} must .*strings"):
        pax_launcher._localpowers_plugin()


def test_pax_launcher_leaves_localpowers_absent_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.delenv("M05_LOCALPOWERS_ACTIVE", raising=False)

    assert cli.main(["--ui", "pax"]) == 0

    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    assert [plugin.id for plugin in store.plugins()] == ["detect_loops", "ds4"]


def test_pax_launcher_removes_inactive_localpowers_plugin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    store = _settings_store(Path(os.environ["DS4_PAX_HOME"]))
    store.save_plugin(
        PluginSettings(
            id="localpowers",
            factory="localpowers_pax:LocalpowersPlugin",
            settings={"active": False},
        )
    )
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "false")

    assert cli.main(["--ui", "pax"]) == 0

    assert [plugin.id for plugin in _settings_store(Path(os.environ["DS4_PAX_HOME"])).plugins()] == [
        "detect_loops",
        "ds4",
    ]


def test_pax_launcher_rejects_active_localpowers_without_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare_launch(monkeypatch, tmp_path)
    monkeypatch.setenv("M05_LOCALPOWERS_ACTIVE", "true")
    monkeypatch.delenv("M05_LOCALPOWERS_PLAN_PATH", raising=False)
    monkeypatch.delenv("M05_LOCALPOWERS_LEDGER_PATH", raising=False)

    assert cli.main(["--ui", "pax"]) == 1

    assert "M05_LOCALPOWERS_PLAN_PATH" in capsys.readouterr().err
    assert not (tmp_path / "argv.json").exists()

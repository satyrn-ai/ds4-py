"""Per-request tool, prompt, and response evidence on the session bus."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FunctionToolset
from test_runtime import fake_engine, make_model, project_dir, scripted_rounds

from ds4py import ThinkMode
from ds4py.runtime import AgentRuntime


def _events(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_request_evidence_records_ordered_tool_definitions_and_prompt_shape(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("answer")) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path))
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"

        async def scenario() -> None:
            await runtime.run("hello")
            await runtime.close()

        asyncio.run(scenario())
        requests = [event for event in _events(record_path) if event["kind"] == "request_evidence"]
        assert len(requests) == 1
        payload = cast("dict[str, Any]", requests[0]["payload"])
        assert payload["attempt"] == 1
        assert payload["message_count"] >= 1
        assert payload["message_chars"] > 0
        assert isinstance(payload["messages_sha256"], str)
        assert len(payload["messages_sha256"]) == 64
        assert payload["transcript_tokens"] >= 0
        names = [tool["name"] for tool in payload["tools"]]
        expected_workspace = [
            "read_file",
            "write_file",
            "edit_file",
            "search_files",
            "find_files",
            "create_directory",
            "file_info",
            "run_command",
            "start_command",
            "check_command",
            "stop_command",
        ]
        assert [name for name in names if name in expected_workspace] == expected_workspace
        for tool in payload["tools"]:
            assert set(tool) == {"name", "capability_id", "schema_sha256"}
            assert len(tool["schema_sha256"]) == 64


def test_response_evidence_records_reasoning_text_and_tool_calls(tmp_path: Path) -> None:
    tool_call = "<tool_call><function=read_file><parameter=path>hello.txt</parameter></function></tool_call>"
    with fake_engine(
        script=scripted_rounds("thought</think>" + tool_call, "final</think> final answer"),
        think=ThinkMode.HIGH,
    ) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            interactive=False,
        )
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"

        async def scenario() -> None:
            await runtime.run("read hello")
            await runtime.close()

        asyncio.run(scenario())
        responses = [event for event in _events(record_path) if event["kind"] == "response_evidence"]
        assert len(responses) == 2
        first = cast("dict[str, Any]", responses[0]["payload"])
        assert first["reasoning_chars"] > 0
        assert len(str(first["reasoning_sha256"])) == 64
        assert first["tool_call_names"] == ["read_file"]
        second = cast("dict[str, Any]", responses[1]["payload"])
        assert second["text_chars"] > 0
        assert second["tool_call_names"] == []


def test_rolling_pax_settings_compose_rolling_window_with_engine_capacity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from test_pax_plugin import _install_fake_engine, _load_plugin, _session_and_host
    from test_runtime import fake_engine as plugin_engine
    from test_runtime import scripted_rounds as plugin_rounds

    from ds4py.capabilities.rolling_window import RollingWindow
    from ds4py.pax_plugin import DS4Settings

    project = project_dir(tmp_path)
    settings = DS4Settings(
        store_root=tmp_path / "native",
        ctx=61440,
        interactive=False,
        context_strategy="rolling",
        context_token_budget=48000,
        context_trim_to=30000,
    )
    engine = plugin_engine(script=plugin_rounds("answer"), think=ThinkMode.NONE, ctx=61440)
    opened: list[tuple[str, dict[str, object]]] = []
    _install_fake_engine(monkeypatch, engine, opened)
    session, host = _session_and_host(project, settings, tmp_path)
    runtimes = []

    async def scenario() -> None:
        from pydantic_ai_pax.plugins import SessionStart
        from test_pax_plugin import _completed_turn

        loaded, runtime, _ = _load_plugin(session, host)
        runtimes.append(runtime)
        await loaded.dispatch(SessionStart(agent=runtime.components.agent))
        assert opened[0][1]["ctx"] == 61440
        owner = runtime.model.context_owner
        assert isinstance(owner, RollingWindow)
        effective = owner.effective_configuration(61440)
        assert effective["engine_capacity_tokens"] == 61440
        assert effective["effective_trigger_tokens"] == 48000
        assert effective["effective_target_tokens"] == 30000
        await _completed_turn(loaded, session, runtime, "hello")
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"
        events = _events(record_path)
        policy = cast(
            "dict[str, Any]",
            next(event["payload"] for event in events if event["kind"] == "context_policy_effective"),
        )
        selection = cast(
            "dict[str, Any]",
            next(event["payload"] for event in events if event["kind"] == "context_selection"),
        )
        assert policy["engine_capacity_tokens"] == 61440
        assert policy["effective_trigger_tokens"] == 48000
        assert policy["effective_target_tokens"] == 30000
        assert selection["engine_capacity_tokens"] == 61440
        assert selection["effective_trigger_tokens"] == 48000
        assert selection["effective_target_tokens"] == 30000
        await loaded.dispatch(__import__("pydantic_ai_pax.plugins", fromlist=["SessionEnd"]).SessionEnd(reason="exit"))

    try:
        asyncio.run(scenario())
    finally:
        for runtime in runtimes:
            asyncio.run(runtime.close())
        engine.close()


def test_native_profile_exposes_run_command_for_pax_hosted_composition(tmp_path: Path) -> None:
    from pydantic_ai_harness import Shell

    from ds4py.agent import build_agent_components

    with fake_engine(script=scripted_rounds("answer")) as engine:
        model = make_model(engine)
        components = build_agent_components(model, tmp_path, tool_profile="native")
        hosted_shells = [item for item in components.hosted_components if isinstance(item, Shell)]
        assert len(hosted_shells) == 1
        assert hosted_shells[0] is not components.components[1]


def test_request_evidence_reports_a_revealed_deferred_capability_tool(
    tmp_path: Path,
) -> None:
    from typing import override

    class DeferredMarkerCapability(AbstractCapability[object]):
        id = "journey_extra_tools"
        description = "Adds journey_marker after load."
        defer_loading = True

        @override
        def get_instructions(self) -> str:
            return "Journey extra capability loaded."

        @override
        def get_toolset(self) -> FunctionToolset[object]:
            toolset: FunctionToolset[object] = FunctionToolset()

            @toolset.tool(name="journey_marker")
            async def journey_marker(ctx: RunContext[object]) -> str:
                del ctx
                return "journey-extra-ok"

            return toolset

    def compose(model: Any, project_dir: Any, components: Any) -> Any:
        from pydantic_ai import Agent

        del project_dir
        deferred = DeferredMarkerCapability()
        components.components.append(deferred)
        components.hosted_components.append(deferred)
        components.agent = Agent(
            model,
            capabilities=list(components.components),
            instructions=components.instructions,
        )
        return components

    script = scripted_rounds(
        "<tool_call><function=load_capability><parameter=id>journey_extra_tools</parameter></function></tool_call>",
        "<tool_call><function=journey_marker></function></tool_call>",
        "done",
    )
    with fake_engine(script=script) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            capability_composer=compose,
        )
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"

        async def scenario() -> None:
            await runtime.run("hello")
            await runtime.close()

        asyncio.run(scenario())
        events = _events(record_path)
        requests = [event for event in events if event["kind"] == "request_evidence"]
        names = [[tool["name"] for tool in cast("dict[str, Any]", request["payload"])["tools"]] for request in requests]
        assert "journey_marker" not in names[0]
        assert "journey_marker" in names[1]
        returns = [
            cast("dict[str, Any]", event["payload"])["part"]
            for event in events
            if event["kind"] == "FunctionToolResultEvent"
        ]
        marker_return = next(part for part in returns if part["tool_name"] == "journey_marker")
        assert marker_return["outcome"] == "success"
        assert marker_return["content"] == "journey-extra-ok"

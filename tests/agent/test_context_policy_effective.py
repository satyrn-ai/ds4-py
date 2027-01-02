"""Rolling-window effective settings evidence and request evidence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from test_runtime import fake_engine, make_model, project_dir, scripted_rounds

from ds4py.binding import RESPONSE_RESERVE
from ds4py.capabilities.context import ContextComposition
from ds4py.capabilities.rolling_window import RollingWindow
from ds4py.runtime import AgentRuntime


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_rolling_effective_configuration_separates_capacity_trigger_target_and_reserve() -> None:
    from test_context_strategy import fake_engine as strategy_engine
    from test_context_strategy import make_model

    from ds4py.capabilities.compaction import LLMCompaction

    with strategy_engine() as engine:
        model = make_model(engine.session())
        owner = RollingWindow(
            model.binder,
            disabled_owner=LLMCompaction(model.binder),
            token_budget=48_000,
            trim_to=30_000,
        )

        effective = owner.effective_configuration(61_440)

    assert effective == {
        "strategy": "rolling",
        "enabled": True,
        "engine_capacity_tokens": 61_440,
        "output_reserve_tokens": RESPONSE_RESERVE,
        "request_limit_tokens": 48_000,
        "model_request_limit_tokens": 61_440 - RESPONSE_RESERVE,
        "requested_trigger_tokens": 48_000,
        "requested_target_tokens": 30_000,
        "effective_trigger_tokens": 48_000,
        "effective_budget_tokens": 48_000,
        "effective_target_tokens": 30_000,
        "trim_to_explicit": True,
        "explicit_target_at_budget": False,
    }


def test_rolling_effective_configuration_caps_trigger_without_reducing_engine_capacity() -> None:
    from test_context_strategy import fake_engine as strategy_engine
    from test_context_strategy import make_model

    from ds4py.capabilities.compaction import LLMCompaction

    with strategy_engine() as engine:
        model = make_model(engine.session())
        owner = RollingWindow(
            model.binder,
            disabled_owner=LLMCompaction(model.binder),
            token_budget=100_000,
            trim_to=50_000,
        )

        effective = owner.effective_configuration(61_440)

    assert effective["engine_capacity_tokens"] == 61_440
    assert effective["effective_budget_tokens"] == 61_440
    assert effective["effective_trigger_tokens"] == 61_440 - RESPONSE_RESERVE
    assert effective["effective_target_tokens"] == 50_000 * 61_440 // 100_000
    assert effective["request_limit_tokens"] == 61_440 - RESPONSE_RESERVE
    assert effective["model_request_limit_tokens"] == 61_440 - RESPONSE_RESERVE


def test_runtime_emits_context_policy_effective_with_engine_capacity(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("answer")) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            context=ContextComposition.rolling(token_budget=48_000, trim_to=30_000),
        )
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"

        async def scenario() -> None:
            await runtime.run("hello")
            await runtime.close()

        asyncio.run(scenario())
        events = [event for event in _events(record_path) if event["kind"] == "context_policy_effective"]
    assert len(events) == 1
    payload = events[0]["payload"]
    assert payload["engine_capacity_tokens"] == 65_536
    assert payload["effective_trigger_tokens"] == 48_000
    assert payload["effective_target_tokens"] == 30_000
    assert payload["output_reserve_tokens"] == RESPONSE_RESERVE


def test_rolling_request_emits_context_selection_for_each_request(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("first answer", "second answer")) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            context=ContextComposition.rolling(token_budget=48_000, trim_to=30_000),
        )
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"

        async def scenario() -> None:
            await runtime.run("one " * 300)
            await runtime.run("two")
            await runtime.close()

        asyncio.run(scenario())
        all_events = _events(record_path)
    selections = [event for event in all_events if event["kind"] == "context_selection"]
    policies = [event for event in all_events if event["kind"] == "context_policy_effective"]
    assert len(selections) == 2
    assert len(policies) == 1
    policy = policies[0]["payload"]
    assert policy["engine_capacity_tokens"] == 65_536
    assert policy["effective_trigger_tokens"] == 48_000
    assert policy["effective_target_tokens"] == 30_000
    for event in selections:
        payload = event["payload"]
        assert payload["strategy"] == "rolling"
        assert payload["engine_capacity_tokens"] == policy["engine_capacity_tokens"]
        assert payload["effective_trigger_tokens"] == policy["effective_trigger_tokens"]
        assert payload["effective_target_tokens"] == policy["effective_target_tokens"]
        assert isinstance(payload["input_tokens"], int)
        assert isinstance(payload["view_message_count"], int)
        assert isinstance(payload["canonical_message_count"], int)


def test_rolling_effective_configuration_reports_live_enabled_settings() -> None:
    from test_context_strategy import fake_engine as strategy_engine
    from test_context_strategy import make_model

    from ds4py.capabilities.compaction import LLMCompaction

    with strategy_engine() as engine:
        model = make_model(engine.session())
        owner = RollingWindow(
            model.binder,
            disabled_owner=LLMCompaction(model.binder),
            token_budget=48_000,
            trim_to=30_000,
        )
        assert owner.effective_configuration(61_440)["enabled"] is True
        assert owner.command("off") == "paging off"
        effective = owner.effective_configuration(61_440)

    assert effective["enabled"] is False


def test_rolling_request_selection_uses_the_policy_effective_trigger_limit(
    tmp_path: Path,
) -> None:
    with fake_engine(script=scripted_rounds("answer"), ctx=61_440) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            context=ContextComposition.rolling(token_budget=100_000, trim_to=50_000),
        )
        record_path = runtime.store.session_dir(runtime.session_id) / "events.jsonl"

        async def scenario() -> None:
            await runtime.run("hello")
            await runtime.close()

        asyncio.run(scenario())
        events = _events(record_path)
    policy = next(event["payload"] for event in events if event["kind"] == "context_policy_effective")
    selection = next(event["payload"] for event in events if event["kind"] == "context_selection")
    assert policy["engine_capacity_tokens"] == 61_440
    assert policy["effective_trigger_tokens"] == 61_440 - RESPONSE_RESERVE
    assert selection["effective_trigger_tokens"] == policy["effective_trigger_tokens"]
    assert selection["effective_target_tokens"] == policy["effective_target_tokens"]

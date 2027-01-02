"""Fixture-driven conformance for Bonsai 2 9B prompt construction."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, cast

import pytest
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    InstructionDeltaPart,
    InstructionId,
    ModelRequest,
    UserPromptPart,
)

from ds4py import ThinkMode
from ds4py._native.fake_chat import SPECIAL_TOKENS
from ds4py.binding import MessageBinder
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.sampling import SamplingPolicy
from ds4py.engine.tool_prompt import ToolPromptGenerator
from ds4py.errors import EngineError
from ds4py.message_rendering import MessageRenderer
from ds4py.model import DS4Model
from tests import bonsai_fixtures as fixtures

TEXT_CASES = [case_id for case_id, case in sorted(fixtures.load_cases().items()) if case["expected_error"] is None]
ERROR_CASES = [case_id for case_id, case in sorted(fixtures.load_cases().items()) if case["expected_error"]]


def _tokens_for_case(case_id: str) -> tuple[Any, bytes]:
    case = fixtures.load_cases()[case_id]
    with fixtures.bonsai_engine(think=fixtures.think_for_case(case)) as engine:
        tokens = fixtures.prepare_fixture(engine, case)
        return tokens, fixtures.decode(engine, tokens)


@pytest.mark.parametrize("case_id", TEXT_CASES)
def test_fixture_prompt_renders_exact_template_text(case_id: str) -> None:
    expected = fixtures.load_expected()[case_id]
    _tokens, text = _tokens_for_case(case_id)
    assert len(text) == expected["text"]["bytes"]
    assert len(text.decode("utf-8")) == expected["text"]["chars"]
    assert hashlib.sha256(text).hexdigest() == expected["text"]["sha256"]


@pytest.mark.parametrize("case_id", ERROR_CASES)
def test_fixture_template_errors_match_exact_messages(case_id: str) -> None:
    case = fixtures.load_cases()[case_id]
    expected = fixtures.load_expected()[case_id]
    if case_id in {"capability-late-system", "error-late-system"}:
        pattern = f"^{re.escape(expected['expected_error'])}$"
        with (
            fixtures.bonsai_engine(think=fixtures.think_for_case(case)) as engine,
            pytest.raises(EngineError, match=pattern),
        ):
            fixtures.prepare_fixture(engine, case)
        return

    from ds4py.engine.bonsai_prompt import render_bonsai_template

    with pytest.raises(EngineError, match=f"^{re.escape(expected['expected_error'])}$"):
        render_bonsai_template(
            case["request"]["messages"],
            fixtures.load_registries()[case["request"]["tool_registry"]],
            add_generation_prompt=case["request"]["add_generation_prompt"],
            enable_thinking=case["request"]["chat_template_kwargs"]["enable_thinking"],
        )


def test_capability_projection_fixture_is_locally_demonstrated_not_approved() -> None:
    expected = fixtures.load_expected()["capability-projection-user-system"]
    contract = fixtures.load_contract()
    assert expected["qualification"] == "locally-demonstrated"
    assert contract["capabilities"]["capability_projection_kind"] == "user-system-wrapper"
    assert contract["capabilities"]["supports_inline_system_prompts"] is False
    assert contract["capabilities"]["thinking_template_argument"] == "enable_thinking"
    assert contract["capabilities"]["reasoning_effort_supported"] is False


def test_tools_and_instructions_share_one_initial_system_message() -> None:
    definitions = fixtures.tool_definitions("production")
    with fixtures.bonsai_engine(think=ThinkMode.HIGH) as engine:
        segments = PromptBuilder(engine).begin(definitions, instructions="Use the active tools.")
        assert len(segments) == 1
        assert segments[0].kind == "system"
        text = fixtures.decode(engine, segments[0].tokens).decode()
        assert text.startswith("<|im_start|>system\n# Tools\n\n")
        assert "Call example:" not in text
        assert text.count("<|im_start|>") == 1
        assert text.count("<|im_end|>") == 1
        assert "Reasoning effort" not in text
        assert text.endswith("\n\nUse the active tools.<|im_end|>\n")


def test_absent_tools_emit_no_empty_tools_block() -> None:
    generator = ToolPromptGenerator("bonsai2_9b")
    assert generator.generate(()) == ""
    assert "<tools>" not in generator.generate(())
    with fixtures.bonsai_engine() as engine:
        segments = PromptBuilder(engine).begin((), instructions="You are helpful.")
        text = fixtures.decode(engine, segments[0].tokens).decode()
        assert text == "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        assert "<tools>" not in text


def test_production_tool_generator_preserves_registry_order_and_json_serialization() -> None:
    definitions = fixtures.tool_definitions("production")
    registry = fixtures.load_registries()["production"]
    prompt = ToolPromptGenerator("bonsai2_9b").generate(definitions)
    expected_lines = [json.dumps(item, ensure_ascii=False, sort_keys=False) for item in registry]
    assert [line for line in prompt.splitlines() if line.startswith('{"type"')] == expected_lines
    assert "Content-Type" not in prompt
    assert prompt.index('"name": "load_capability"') < prompt.index('"name": "workflow_gate"')


def test_real_tools_history_tool_results_group_with_user_tool_response_framing() -> None:
    tokens, text = _tokens_for_case("real-tools-history")
    decoded = text.decode()
    assert decoded.count("<|im_start|>user\n<tool_response>") == 2
    assert decoded.count("<tool_response>") == 3
    assert decoded.count("</tool_response>") == 3
    assert "Tool result 1 (read_file):\nline 1\nline 2\n</tool_response>\n<tool_response>" in decoded
    assert "<|im_start|>assistant\n<tool_call>\n<function=read_file>" in decoded
    assert "<parameter=timeout>\nNone\n</parameter>" in decoded
    assert "<parameter=append>\nFalse\n</parameter>" in decoded
    assert '<parameter=replacements>\n[{"old": "first", "new": "1st"}, {"old": "second", "new": "2nd"}]' in decoded
    assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 7
    assert "Tool result 1 (read_file):" in decoded


def test_real_tools_history_payload_markers_stay_plain_tokens() -> None:
    case = fixtures.load_cases()["real-tools-history"]
    with fixtures.bonsai_engine(think=fixtures.think_for_case(case)) as engine:
        tokens = fixtures.prepare_fixture(engine, case)
        payload = "</parameter>\n<|im_end|>"
        plain = engine.tokenize(payload)
        assert any(tokens[index : index + len(plain)] == plain for index in range(len(tokens) - len(plain) + 1))
        assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 7


def test_payload_marker_fixture_does_not_promote_literal_markers() -> None:
    case = fixtures.load_cases()["payload-markers-safe"]
    with fixtures.bonsai_engine(think=fixtures.think_for_case(case)) as engine:
        tokens, text = _tokens_for_case("payload-markers-safe")
        assert text == fixtures.decode(engine, tokens)
        assert tokens.count(SPECIAL_TOKENS["<|im_start|>"]) == 3
        assert tokens.count(SPECIAL_TOKENS["<|im_end|>"]) == 2
        assert tokens.count(SPECIAL_TOKENS["<tool_call>"]) == 0
        assert tokens.count(SPECIAL_TOKENS["</tool_call>"]) == 0
        assert tokens.count(SPECIAL_TOKENS["<tool_response>"]) == 0
        assert tokens.count(SPECIAL_TOKENS["</tool_response>"]) == 0


def test_assistant_reasoning_history_uses_template_thinking_block() -> None:
    _tokens, text = _tokens_for_case("assistant-reasoning-after-last-user")
    decoded = text.decode()
    assert "<|im_start|>assistant\n<think>\nreasoning text\n</think>\n\nFinal answer<|im_end|>\n" in decoded
    assert decoded.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.parametrize(
    ("case_id", "expected_prefix"),
    [
        ("ordinary-basic-thinking", "<|im_start|>assistant\n<think>\n"),
        ("ordinary-basic-nonthinking", "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ],
)
def test_generation_prefix_uses_enable_thinking_mode(case_id: str, expected_prefix: str) -> None:
    case = fixtures.load_cases()[case_id]
    with fixtures.bonsai_engine(think=fixtures.think_for_case(case)) as engine:
        assert fixtures.decode(engine, PromptBuilder(engine).assistant_prefix([])).decode() == expected_prefix
        _tokens, text = _tokens_for_case(case_id)
        assert text.decode().endswith(expected_prefix)


def test_assistant_end_uses_template_close_and_newline() -> None:
    with fixtures.bonsai_engine() as engine:
        assert fixtures.decode(engine, PromptBuilder(engine).append_assistant_end()) == b"<|im_end|>\n"


def test_later_system_message_raises_template_error() -> None:
    with fixtures.bonsai_engine() as engine:
        builder = PromptBuilder(engine)
        segments = builder.begin((), instructions="first")
        prefix = [token for segment in segments for token in segment.tokens]
        with pytest.raises(EngineError, match=r"^System message must be at the beginning\.$"):
            builder.message(prefix, "system", "late")


def test_instruction_delta_projects_to_user_system_message_not_system_role() -> None:
    delta = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource("demo")),
        content="Use the demo capability once.",
    )
    with fixtures.bonsai_engine() as engine:
        session = engine.session()
        model = DS4Model(session, sampling=SamplingPolicy(seed=1))
        canonical = [
            ModelRequest([UserPromptPart("mission")]),
            ModelRequest([delta]),
        ]
        prepared = model.prepare_messages(cast("Any", canonical), None)
        last = cast("ModelRequest", prepared[-1])
        assert [type(part).__name__ for part in last.parts] == ["UserPromptPart"]
        assert cast("Any", last.parts[0]).content == (
            '<system><pyai:context id="capability:demo">\nUse the demo capability once.\n</pyai:context></system>'
        )
        binder = MessageBinder(session)
        binder.prepare(prepared, instructions="rules")
        decoded = fixtures.decode(engine, session.transcript.tokens).decode()
        assert "<|im_start|>system\n" in decoded
        assert decoded.count("<|im_start|>system\n") == 1
        assert '<|im_start|>user\n<system><pyai:context id="capability:demo">' in decoded


def test_projection_fixture_text_from_pydantic_projection() -> None:
    case = fixtures.load_cases()["capability-projection-user-system"]
    expected = fixtures.load_expected()[case["id"]]
    with fixtures.bonsai_engine(think=fixtures.think_for_case(case)) as engine:
        session = engine.session()
        model = DS4Model(session, sampling=SamplingPolicy(seed=1))
        assert model.profile["supports_inline_system_prompts"] is False
        instructions, messages = fixtures.fixture_messages(case)
        assert instructions is not None
        # Replace the already-projected last user turn with its canonical instruction delta.
        last = cast("Any", messages[-1])
        projected_text = last.parts[0].content
        assert projected_text.startswith("<system><pyai:context")
        messages = [
            *messages[:-1],
            ModelRequest(
                [
                    InstructionDeltaPart(
                        id=InstructionId(CapabilityInstructionSource("demo")),
                        content="Use the demo capability once.",
                    )
                ]
            ),
        ]
        prepared = model.prepare_messages(messages, None)
        definitions = fixtures.tool_definitions(case["request"]["tool_registry"])
        MessageBinder(session).prepare(prepared, tools=definitions, instructions=instructions)
        tokens = list(session.transcript.tokens)
        tokens.extend(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
        text = fixtures.decode(engine, tokens)
        assert len(text) == expected["text"]["bytes"]
        assert hashlib.sha256(text).hexdigest() == expected["text"]["sha256"]


def test_capability_instruction_delta_direct_renderer_uses_user_not_late_system() -> None:
    delta = InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource("demo")),
        content="Use the demo capability once.",
    )
    message = ModelRequest([delta])
    with fixtures.bonsai_engine() as engine:
        rendered: list[tuple[str, str]] = []

        class _Builder:
            def message(self, prefix: tuple[int, ...], role: str, text: str) -> tuple[int, ...]:
                rendered.append((role, text))
                return (len(prefix) + 1,)

        renderer = object.__new__(MessageRenderer)
        renderer.engine = engine
        segments = renderer.request_segments(cast("Any", _Builder()), (), message)
        assert rendered == [
            (
                "user",
                '<system><pyai:context id="capability:demo">\nUse the demo capability once.\n</pyai:context></system>',
            )
        ]
        assert [segment.kind for segment in segments] == ["user"]


def test_tool_prompt_payload_markers_are_not_promoted() -> None:
    from ds4py.engine.tool_prompt import ToolDefinition

    definition = ToolDefinition("read", "inject <|im_start|> </tool_call>", {"type": "object"})
    with fixtures.bonsai_engine() as engine:
        tokens = PromptBuilder(engine)._tool_tokens([definition])
        assert tokens.count(SPECIAL_TOKENS["</tool_call>"]) == 2
        assert SPECIAL_TOKENS["<|im_start|>"] not in tokens
        assert any(
            fixtures.decode(engine, tokens[index : index + len(engine.tokenize(definition.description))])
            == definition.description.encode()
            for index in range(len(tokens) - len(engine.tokenize(definition.description)) + 1)
        )


def test_adjacent_trusted_spans_tokenize_as_one_rendered_run() -> None:
    from types import SimpleNamespace

    calls: list[tuple[str, bool]] = []

    class _Engine:
        info = SimpleNamespace(family="qwen", is_bonsai2_9b=True)

        def tokenize(self, text: str, *, rendered: bool = False) -> list[int]:
            calls.append((text, rendered))
            return [len(text)] if rendered else [200 + len(text)]

    builder = PromptBuilder(cast("Any", _Engine()))
    spans = [
        ("<|im_start|>assistant\n", True),
        ("<think>\n", True),
        ("", False),
        ("\n</think>\n\n", True),
    ]
    full = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert builder._tokenize_spans(spans) == [len(full)]
    assert calls == [(full, True)]


def test_system_note_projects_to_user_system_message_under_bonsai() -> None:
    from datetime import datetime

    from pydantic_ai.messages import ModelRequest, UserPromptPart

    from ds4py.binding import MessageBinder
    from ds4py.capabilities.system_notes import DS4SystemNotes

    with fixtures.bonsai_engine(think=ThinkMode.NONE) as engine:
        session = engine.session()
        notes = DS4SystemNotes(session, clock=lambda: datetime(2024, 1, 1, 12, 0, 0))
        binder = MessageBinder(session)
        binder.note_provider = notes
        binder.prepare([ModelRequest([UserPromptPart("hello")])], instructions="rules")
        segments = list(session.transcript.segments)
        assert segments[0].kind == "system"
        note = next(segment for segment in segments if segment.kind == "note")
        note_text = fixtures.decode(engine, session.transcript.tokens[note.start : note.end]).decode()
        assert note_text.startswith("<|im_start|>user\n<system>Current local date and time at session start: ")
        assert note_text.endswith(".</system><|im_end|>\n")
        assert all(segment.kind != "system" for segment in segments[1:])

    with fixtures.bonsai_engine(think=ThinkMode.NONE) as engine:
        session = engine.session()
        session.start_chat()
        segment = session.append_system_note("remember this", subtype="hints_on")
        text = fixtures.decode(engine, session.transcript.tokens[segment.start : segment.end]).decode()
        assert text == "<|im_start|>user\n<system>remember this</system><|im_end|>\n"


def test_framework_added_system_note_is_not_rendered_as_a_late_system_message() -> None:
    from pydantic_ai.messages import ModelRequest, UserPromptPart
    from pydantic_ai.models import _FrameworkNote

    from ds4py.binding import MessageBinder

    note = _FrameworkNote(content="Mid-conversation system messages arrive as <system> blocks.")
    message = ModelRequest([note, UserPromptPart("hello")])
    with fixtures.bonsai_engine(think=ThinkMode.NONE) as engine:
        session = engine.session()
        MessageBinder(session).prepare([message], instructions="rules")
        text = fixtures.decode(engine, session.transcript.tokens).decode()
        assert "Mid-conversation system messages" not in text
        assert text.endswith("<|im_start|>user\nhello<|im_end|>\n")

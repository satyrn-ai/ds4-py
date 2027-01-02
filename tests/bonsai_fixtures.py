"""Load exported independent Bonsai fixtures and build model-free prompts."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative
from ds4py.binding import MessageBinder
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.session import Engine
from ds4py.engine.tool_prompt import ToolDefinition

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "bonsai2_9b"
_TOOL_LABEL = re.compile(r"^Tool result \d+ \(([^)]+)\):\n", re.MULTILINE)


def load_contract() -> dict[str, Any]:
    return json.loads((FIXTURE_ROOT / "contract.json").read_text(encoding="utf-8"))


def load_registries() -> dict[str, list[dict[str, Any]]]:
    document = json.loads((FIXTURE_ROOT / "tool_registries.json").read_text(encoding="utf-8"))
    return dict(document["registries"])


def load_cases() -> dict[str, dict[str, Any]]:
    document = json.loads((FIXTURE_ROOT / "cases.json").read_text(encoding="utf-8"))
    return dict(document["cases"])


def load_expected() -> dict[str, dict[str, Any]]:
    document = json.loads((FIXTURE_ROOT / "expected.json").read_text(encoding="utf-8"))
    return dict(document["expected"])


def load_provenance() -> dict[str, Any]:
    return json.loads((FIXTURE_ROOT / "provenance.json").read_text(encoding="utf-8"))


def tool_definitions(registry_name: str) -> list[ToolDefinition]:
    registry = load_registries()[registry_name]
    return [
        ToolDefinition(
            item["function"]["name"],
            item["function"]["description"],
            item["function"]["parameters"],
        )
        for item in registry
    ]


def bonsai_info(*, think: int = ThinkMode.NONE) -> Any:
    info = replace(
        FakeNative()._info,
        model_id=11,
        family="qwen",
        is_qwen4=True,
        is_qwen4_35b=False,
    )
    if hasattr(info, "is_bonsai2_9b"):
        return replace(info, is_bonsai2_9b=True)
    return info


def bonsai_engine(*, think: int = ThinkMode.NONE) -> Engine:
    return ds4py.open("f.gguf", ctx=8192, think=think, native=FakeNative(info=bonsai_info(think=think)))


def _tool_call_part(call: dict[str, Any], index: int) -> ToolCallPart:
    function = call["function"]
    return ToolCallPart(
        function["name"],
        function.get("arguments", {}),
        tool_call_id=call.get("id", f"call_{index}"),
    )


def fixture_messages(case: dict[str, Any]) -> tuple[str | None, list[ModelMessage]]:
    messages = case["request"]["messages"]
    instructions: str | None = None
    start = 0
    if messages and messages[0]["role"] == "system":
        content = messages[0]["content"]
        assert isinstance(content, str)
        instructions = content
        start = 1
    canonical: list[ModelMessage] = []
    index = start
    call_index = 0
    while index < len(messages):
        message = messages[index]
        role = message["role"]
        if role == "user":
            canonical.append(ModelRequest([UserPromptPart(message["content"])]))
            index += 1
        elif role == "assistant":
            parts: list[Any] = []
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str):
                parts.append(ThinkingPart(reasoning))
            if message.get("content"):
                parts.append(TextPart(message["content"]))
            for call in message.get("tool_calls", ()):
                call_index += 1
                parts.append(_tool_call_part(call, call_index))
            canonical.append(ModelResponse(parts))
            index += 1
        elif role == "tool":
            returns: list[Any] = []
            while index < len(messages) and messages[index]["role"] == "tool":
                tool_message = messages[index]
                content = tool_message["content"]
                match = _TOOL_LABEL.match(content)
                name = match.group(1) if match else "unknown"
                body = content[match.end() :] if match else content
                returns.append(
                    ToolReturnPart(
                        name,
                        body,
                        tool_call_id=tool_message.get("tool_call_id", f"call_{index}"),
                    )
                )
                index += 1
            canonical.append(ModelRequest(returns))
        elif role == "system":
            canonical.append(ModelRequest([SystemPromptPart(message["content"])]))
            index += 1
        else:
            raise AssertionError(f"unsupported fixture role: {role!r}")
    return instructions, canonical


def prepare_fixture(engine: Engine, case: dict[str, Any]) -> list[int]:
    instructions, messages = fixture_messages(case)
    definitions = tool_definitions(case["request"]["tool_registry"])
    session = engine.session()
    MessageBinder(session).prepare(messages, tools=definitions, instructions=instructions)
    tokens = list(session.transcript.tokens)
    if case["request"]["add_generation_prompt"]:
        tokens.extend(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
    return tokens


def decode(engine: Engine, tokens: list[int] | tuple[int, ...]) -> bytes:
    return b"".join(engine.token_text(token) for token in tokens)


def think_for_case(case: dict[str, Any]) -> int:
    enabled = case["request"]["chat_template_kwargs"].get("enable_thinking", True)
    return ThinkMode.HIGH if enabled else ThinkMode.NONE

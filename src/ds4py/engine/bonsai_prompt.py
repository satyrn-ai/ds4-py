"""Render the pinned Bonsai 2 9B chat-template contract as trusted spans."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

from ds4py._json import is_string_key_mapping
from ds4py.errors import EngineError

if TYPE_CHECKING:
    from .tool_prompt import ToolDefinition

type BonsaiSpan = tuple[str, bool]

TOOL_PREFIX = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
TOOL_SUFFIX = (
    "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
    "but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and "
    "do not tell the user about function calls\n"
    "</IMPORTANT>"
)
THINK_OPEN = "<think>\n"
THINK_CLOSE = "\n</think>\n\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


@dataclass(frozen=True)
class BonsaiToolCall:
    """One restored assistant tool call for template history."""

    name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True)
class BonsaiMessage:
    """One plain message for the full template contract renderer."""

    role: str
    content: object = ""
    reasoning_content: str | None = None
    tool_calls: tuple[Mapping[str, object], ...] = ()


def _fail(message: str) -> NoReturn:
    raise EngineError(message)


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False, allow_nan=False)


def _schema_payload(tool: ToolDefinition) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _tool_spans(payloads: Sequence[Mapping[str, object]]) -> list[BonsaiSpan]:
    if not payloads:
        return []
    spans: list[BonsaiSpan] = [(TOOL_PREFIX, True)]
    for payload in payloads:
        spans.append(("\n", True))
        spans.append((_json_text(payload), False))
    spans.append((TOOL_SUFFIX, True))
    return spans


def tool_block_spans(tools: Sequence[ToolDefinition]) -> list[BonsaiSpan]:
    """Return the populated template tool block, or nothing when no tools exist."""
    return _tool_spans([_schema_payload(tool) for tool in tools])


def system_spans(tools: Sequence[ToolDefinition], instructions: str | None) -> list[BonsaiSpan]:
    """Render the one allowed initial system message."""
    content = instructions.strip() if instructions is not None else ""
    tool_spans = tool_block_spans(tools)
    if tool_spans:
        spans: list[BonsaiSpan] = [("<|im_start|>system\n", True), *tool_spans]
        if content:
            spans.extend((("\n\n", True), (content, False)))
        spans.append(("<|im_end|>\n", True))
        return spans
    if content:
        return [("<|im_start|>system\n", True), (content, False), ("<|im_end|>\n", True)]
    return []


def user_spans(content: str) -> list[BonsaiSpan]:
    """Render one user turn with a plain payload."""
    return [("<|im_start|>user\n", True), (content.strip(), False), ("<|im_end|>\n", True)]


def tool_result_spans(results: Sequence[str]) -> list[BonsaiSpan]:
    """Render one grouped user turn with a template tool response per result."""
    if not results:
        return []
    spans: list[BonsaiSpan] = [("<|im_start|>user", True)]
    for result in results:
        spans.extend(
            (
                ("\n<tool_response>\n", True),
                (result.strip(), False),
                ("\n</tool_response>", True),
            )
        )
    spans.append(("<|im_end|>\n", True))
    return spans


def _assistant_content(content: str, reasoning_content: str | None) -> tuple[str, str]:
    trimmed = content.strip()
    if reasoning_content is not None:
        return trimmed, reasoning_content.strip()
    if "</think>" in trimmed:
        reasoning = trimmed.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        content = trimmed.split("</think>")[-1].lstrip("\n")
        return content, reasoning.strip()
    return trimmed, ""


def _argument_value(value: object) -> str:
    if isinstance(value, Mapping) or (isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))):
        return _json_text(value)
    return str(value)


def assistant_spans(
    content: str,
    reasoning_content: str | None = None,
    tool_calls: Sequence[BonsaiToolCall] = (),
    *,
    after_last_query: bool = False,
) -> list[BonsaiSpan]:
    """Render assistant history or a restored response with template framing."""
    content, reasoning = _assistant_content(content, reasoning_content)
    spans: list[BonsaiSpan] = [("<|im_start|>assistant\n", True)]
    if after_last_query:
        spans.extend(((THINK_OPEN, True), (reasoning, False), (THINK_CLOSE, True)))
    spans.append((content, False))
    for index, call in enumerate(tool_calls):
        if index == 0:
            if content.strip():
                spans.append(("\n\n<tool_call>\n<function=", True))
            else:
                spans.append(("<tool_call>\n<function=", True))
        else:
            spans.append(("\n<tool_call>\n<function=", True))
        spans.append((call.name, False))
        spans.append((">\n", True))
        for name, value in call.arguments.items():
            spans.append(("<parameter=", True))
            spans.append((name, False))
            spans.append((">\n", True))
            spans.append((_argument_value(value), False))
            spans.append(("\n</parameter>\n", True))
        spans.append(("</function>\n</tool_call>", True))
    spans.append(("<|im_end|>\n", True))
    return spans


def generation_prefix_spans(*, enable_thinking: bool) -> list[BonsaiSpan]:
    """Render the template generation opener for the selected thinking mode."""
    return [("<|im_start|>assistant\n", True), (THINK_OPEN if enable_thinking else EMPTY_THINK, True)]


def _content_text(content: object, *, system_content: bool = False) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        pieces: list[str] = []
        for item in content:
            if not is_string_key_mapping(item):
                _fail("Unexpected item type in content.")
            item_type = item.get("type")
            if "image" in item or "image_url" in item or item_type == "image":
                if system_content:
                    _fail("System message cannot contain images.")
                pieces.append("<|vision_start|><|image_pad|><|vision_end|>")
            elif "video" in item or item_type == "video":
                if system_content:
                    _fail("System message cannot contain videos.")
                pieces.append("<|vision_start|><|video_pad|><|vision_end|>")
            elif "text" in item:
                pieces.append(str(item["text"]))
            else:
                _fail("Unexpected item type in content.")
        return "".join(pieces)
    _fail("Unexpected content type.")


def _message_tool_calls(message: Mapping[str, object]) -> tuple[BonsaiToolCall, ...]:
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        return ()
    if isinstance(raw_calls, (str, bytes, bytearray)) or not isinstance(raw_calls, Sequence):
        return ()
    calls: list[BonsaiToolCall] = []
    for raw_call in raw_calls:
        if not is_string_key_mapping(raw_call):
            continue
        raw_function = raw_call.get("function")
        function = raw_function if is_string_key_mapping(raw_function) else raw_call
        name = function.get("name")
        if not isinstance(name, str):
            continue
        raw_arguments = function.get("arguments")
        if raw_arguments is None:
            arguments: Mapping[str, object] = {}
        elif is_string_key_mapping(raw_arguments):
            arguments = raw_arguments
        else:
            continue
        calls.append(BonsaiToolCall(name, arguments))
    return tuple(calls)


def _message_call_spans(call: BonsaiToolCall) -> list[BonsaiSpan]:
    spans: list[BonsaiSpan] = [(call.name, False), (">\n", True)]
    for key, value in call.arguments.items():
        spans.extend(
            (
                ("<parameter=", True),
                (key, False),
                (">\n", True),
                (_argument_value(value), False),
                ("\n</parameter>\n", True),
            )
        )
    spans.append(("</function>\n</tool_call>", True))
    return spans


def _last_query_index(messages: Sequence[Mapping[str, object]]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "user":
            continue
        content = _content_text(message.get("content")).strip()
        if not (content.startswith("<tool_response>") and content.endswith("</tool_response>")):
            return index
    _fail("No user query found in messages.")


def _initial_system_spans(
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]],
) -> list[BonsaiSpan]:
    first_role = messages[0].get("role")
    first_content = _content_text(messages[0].get("content"), system_content=first_role == "system").strip()
    if tools:
        spans: list[BonsaiSpan] = [("<|im_start|>system\n", True), *_tool_spans(tools)]
        if first_role == "system" and first_content:
            spans.extend((("\n\n", True), (first_content, False)))
        spans.append(("<|im_end|>\n", True))
        return spans
    if first_role == "system" and first_content:
        return [("<|im_start|>system\n", True), (first_content, False), ("<|im_end|>\n", True)]
    return []


def _assistant_template_spans(
    message: Mapping[str, object],
    content: str,
    *,
    after_last_query: bool,
) -> list[BonsaiSpan]:
    reasoning = message.get("reasoning_content")
    calls = _message_tool_calls(message)
    rendered_content, rendered_reasoning = _assistant_content(
        content,
        reasoning if isinstance(reasoning, str) else None,
    )
    spans: list[BonsaiSpan] = [("<|im_start|>assistant\n", True)]
    if after_last_query:
        spans.extend(((THINK_OPEN, True), (rendered_reasoning, False), (THINK_CLOSE, True)))
    spans.append((rendered_content, False))
    for call_index, call in enumerate(calls):
        if call_index == 0:
            prefix = "\n\n<tool_call>\n<function=" if rendered_content.strip() else "<tool_call>\n<function="
        else:
            prefix = "\n<tool_call>\n<function="
        spans.append((prefix, True))
        spans.extend(_message_call_spans(call))
    spans.append(("<|im_end|>\n", True))
    return spans


def _tool_template_spans(
    messages: Sequence[Mapping[str, object]],
    index: int,
    content: str,
) -> list[BonsaiSpan]:
    previous_role = messages[index - 1].get("role") if index else None
    next_role = messages[index + 1].get("role") if index + 1 < len(messages) else None
    spans: list[BonsaiSpan] = [] if previous_role == "tool" else [("<|im_start|>user", True)]
    spans.extend((("\n<tool_response>\n", True), (content, False), ("\n</tool_response>", True)))
    if next_role != "tool":
        spans.append(("<|im_end|>\n", True))
    return spans


def render_bonsai_template(
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, object]],
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool = True,
) -> list[BonsaiSpan]:
    """Render one complete request through the pinned template contract."""
    if not messages:
        _fail("No messages provided.")
    spans = _initial_system_spans(messages, tools)
    last_query = _last_query_index(messages)
    for index, message in enumerate(messages):
        role = message.get("role")
        content = _content_text(message.get("content")).strip()
        if role == "system":
            if index != 0:
                _fail("System message must be at the beginning.")
        elif role == "user":
            spans.extend((("<|im_start|>user\n", True), (content, False), ("<|im_end|>\n", True)))
        elif role == "assistant":
            spans.extend(_assistant_template_spans(message, content, after_last_query=index > last_query))
        elif role == "tool":
            spans.extend(_tool_template_spans(messages, index, content))
        else:
            _fail("Unexpected message role.")
    if add_generation_prompt:
        spans.extend(generation_prefix_spans(enable_thinking=enable_thinking))
    return spans

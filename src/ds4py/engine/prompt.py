"""Render trusted chat structure while keeping caller payloads plain."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ds4py._native.protocol import THINK_LEVEL_BASE, ThinkMode
from ds4py.errors import EngineError

from . import bonsai_prompt
from .tool_prompt import ToolDefinition, ToolPromptGenerator
from .tool_syntax.text import escape_tool_text

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .bonsai_prompt import BonsaiSpan
    from .session import Engine


@dataclass(frozen=True)
class RenderedSegment:
    """Internal rendered delta and transcript kind; not a second history."""

    kind: str
    tokens: list[int]


class PromptBuilder:
    """Build deltas without mutating history; native work dispatches to the engine worker.

    Call from outside the worker, between rounds. Trusted markup is rendered;
    caller payloads are tokenized as plain text.
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.family = engine.info.family
        self.bonsai = engine.info.is_bonsai2_9b

    @staticmethod
    def _thinking_enabled(mode: int) -> bool:
        value = int(mode)
        return value in (ThinkMode.LOW, ThinkMode.MEDIUM, ThinkMode.HIGH, ThinkMode.MAX) or (
            THINK_LEVEL_BASE < value <= THINK_LEVEL_BASE + 100
        )

    def _tokenize_spans(self, spans: Iterable[BonsaiSpan]) -> list[int]:
        tokens: list[int] = []
        trusted: list[str] = []

        def flush_trusted() -> None:
            if trusted:
                tokens.extend(self.engine.tokenize("".join(trusted), rendered=True))
                trusted.clear()

        for text, rendered in spans:
            if not text:
                continue
            if rendered:
                trusted.append(text)
                continue
            flush_trusted()
            tokens.extend(self.engine.tokenize(text, rendered=False))
        flush_trusted()
        return tokens

    def begin(
        self,
        tools: Iterable[ToolDefinition] = (),
        instructions: str | None = None,
    ) -> list[RenderedSegment]:
        """Build initial chat segments for definitions and optional plain instructions."""
        segments: list[RenderedSegment] = []
        prefix: list[int] = []

        def append(kind: str, tokens: list[int]) -> None:
            if tokens:
                segments.append(RenderedSegment(kind, tokens))
                prefix.extend(tokens)

        if self.bonsai:
            tokens = self._tokenize_spans(bonsai_prompt.system_spans(list(tools), instructions))
            append("system", tokens)
            return segments

        append("system", self.engine._chat_begin())
        if self.family == "hermes":
            instruction_tokens = self.engine.tokenize(instructions + "\n\n") if bool(instructions) else []
            tokens = self._qwen_open("system") + instruction_tokens + self._tool_tokens(tools) + self._qwen_close()
            append("system", tokens)
            return segments
        if self.family == "qwen":
            effort = self.engine._qwen_reasoning_effort(self.engine.think)
            if bool(effort):
                append("system", self.message(prefix, "system", effort))
        else:
            append("system", self.engine._think_prefix(prefix, self.engine.think))

        if self.family == "deepseek41":
            append("system", self.engine._render_message(prefix, "system", ""))
        if bool(instructions):
            append("system", self.message(prefix, "system", instructions + "\n\n"))

        tool_tokens = self._tool_tokens(tools)
        if self.family == "glm":
            role = self.engine._render_message(prefix, "system", "")
            append("system", role + tool_tokens)
        elif self.family == "qwen":
            append("system", self._qwen_open("system") + tool_tokens + self._qwen_close())
        else:
            append("system", tool_tokens)
        return segments

    def _tool_tokens(self, tools: Iterable[ToolDefinition]) -> list[int]:
        tokens: list[int] = []
        family = "bonsai2_9b" if self.bonsai else self.family
        for span in ToolPromptGenerator(family).spans(tools):
            tokens.extend(self.engine.tokenize(span.text, rendered=span.rendered))
        return tokens

    def _qwen_open(self, role: str) -> list[int]:
        return self.engine.tokenize("<|im_start|>", rendered=True) + self.engine.tokenize(role + "\n")

    def _qwen_close(self) -> list[int]:
        return self.engine.tokenize("<|im_end|>", rendered=True) + self.engine.tokenize("\n")

    def note(self, prefix: Sequence[int], text: str) -> list[int]:
        """Render one mid-conversation application note in a template-legal form."""
        if self.bonsai:
            return self.message(prefix, "user", f"<system>{text}</system>")
        return self.message(prefix, "system", "\n" + text)

    def message(self, prefix: Sequence[int], role: str, text: str) -> list[int]:
        """Render one role delta against prefix, keeping text untrusted."""
        if self.bonsai:
            return self._bonsai_message(prefix, role, text)
        if role in ("tool", "function"):
            return self._tool_message(prefix, text)
        return self._family_message(prefix, role, text)

    def _family_message(self, prefix: Sequence[int], role: str, text: str) -> list[int]:
        if self.family == "glm":
            if role in ("system", "developer"):
                return self.engine._render_message(prefix, "system", "") + self.engine.tokenize(text)
            if role == "assistant":
                return self._glm_assistant(prefix, text)
        elif self.family in ("qwen", "hermes") and role == "assistant":
            if self.family == "hermes":
                return self._hermes_assistant(text)
            return self._qwen_open("assistant") + self.engine.tokenize(text) + self._qwen_close()
        return self.engine._render_message(prefix, role, text)

    def _bonsai_message(self, prefix: Sequence[int], role: str, text: str) -> list[int]:
        if role in ("tool", "function"):
            return self._tokenize_spans(bonsai_prompt.tool_result_spans([text]))
        if role in ("system", "developer"):
            if prefix:
                raise EngineError("System message must be at the beginning.")
            content = text.strip()
            if not content:
                return []
            return self._tokenize_spans([("<|im_start|>system\n", True), (content, False), ("<|im_end|>\n", True)])
        if role == "user":
            return self._tokenize_spans(bonsai_prompt.user_spans(text))
        if role == "assistant":
            return self._tokenize_spans(bonsai_prompt.assistant_spans(text, after_last_query=False))
        raise EngineError("Unexpected message role.")

    def bonsai_assistant(
        self,
        prefix: Sequence[int],
        *,
        content: str,
        reasoning_content: str | None = None,
        tool_calls: Sequence[tuple[str, Mapping[str, object]]] = (),
        after_last_query: bool = False,
    ) -> list[int]:
        """Render one template-conformant assistant message for restored history."""
        del prefix
        calls = tuple(bonsai_prompt.BonsaiToolCall(name, arguments) for name, arguments in tool_calls)
        return self._tokenize_spans(
            bonsai_prompt.assistant_spans(
                content,
                reasoning_content,
                calls,
                after_last_query=after_last_query,
            )
        )

    def bonsai_assistant_prefix(self, mode: int | None = None) -> list[int]:
        """Render the template generation opener for a thinking mode."""
        resolved = self.engine.think if mode is None else mode
        return self._tokenize_spans(
            bonsai_prompt.generation_prefix_spans(enable_thinking=self._thinking_enabled(resolved))
        )

    @staticmethod
    def _without_hermes_reasoning(spans: Iterable[tuple[str, bool]]) -> list[tuple[str, bool]]:
        items = list(spans)
        for index, (text, rendered) in enumerate(items):
            if "</think>" not in text:
                continue
            suffix = text.split("</think>", 1)[1].lstrip("\n")
            remainder = [(suffix, rendered)] if suffix else []
            following = [item for item in items[index + 1 :] if item != ("</think>", True)]
            return [*remainder, *following]
        return items

    def _hermes_assistant(self, text: str) -> list[int]:
        tokens = self._qwen_open("assistant")
        for span, rendered in self._without_hermes_reasoning([(text, False)]):
            tokens.extend(self.engine.tokenize(span, rendered=rendered))
        return tokens + self._qwen_close()

    def _glm_assistant(self, prefix: Sequence[int], text: str) -> list[int]:
        if text.startswith(("<think>", "</think>")):
            marker = "<think>" if text.startswith("<think>") else "</think>"
            rendered = self.engine._render_message(prefix, "assistant", marker)
            suffix = self.engine.tokenize(marker, rendered=True)
            if not suffix or rendered[-len(suffix) :] != suffix:
                raise EngineError("native GLM assistant template has an unexpected think marker")
            return rendered[: -len(suffix)] + self.engine.tokenize(text)
        return self.engine._render_message(prefix, "assistant", "") + self.engine.tokenize(text)

    def _tool_message(self, prefix: Sequence[int], text: str) -> list[int]:
        if self.family == "glm":
            closing = self.engine.tokenize("</tool_response>", rendered=True)
            rendered = self.engine._render_message(prefix, "tool", "")
            if not closing or rendered[-len(closing) :] != closing:
                raise EngineError("native GLM tool template has an unexpected closing delimiter")
            escaped = escape_tool_text(text, "</tool_response>")
            return rendered[: -len(closing)] + self.engine.tokenize(escaped) + closing
        if self.family == "hermes":
            return self._hermes_tool_results([text])
        if self.family == "qwen" and self.engine.info.is_qwen4_35b:
            return self.engine._render_message(prefix, "tool", text)
        if self.family == "qwen":
            escaped = escape_tool_text(text, "</tool_response>")
            return (
                self._qwen_open("user")
                + self.engine.tokenize("<tool_response>", rendered=True)
                + self.engine.tokenize("\n")
                + self.engine.tokenize(escaped)
                + self.engine.tokenize("\n")
                + self.engine.tokenize("</tool_response>", rendered=True)
                + self._qwen_close()
            )
        return self.engine._render_message(prefix, "tool", text)

    def restored_assistant(
        self,
        prefix: Sequence[int],
        spans: Iterable[tuple[str, bool]],
    ) -> list[int]:
        """Render an assistant body from plain text and trusted-markup spans.

        This path is only for genuinely reconstructed history. Ordinary external
        assistant text uses message(), which never renders payload markup.
        """
        if self.bonsai:
            content = "".join(text for text, _ in spans)
            return self._tokenize_spans(bonsai_prompt.assistant_spans(content, after_last_query=False))
        tokens = self.message(prefix, "assistant", "")
        closing = self._qwen_close() if self.family in ("qwen", "hermes") else []
        if closing:
            if tokens[-len(closing) :] != closing:
                raise EngineError("native Qwen assistant template has an unexpected close")
            tokens = tokens[: -len(closing)]
        if self.family == "hermes":
            spans = self._without_hermes_reasoning(spans)
        for text, rendered in spans:
            if text:
                tokens.extend(self.engine.tokenize(text, rendered=rendered))
        return tokens + closing

    def assistant_prefix(self, prefix: Sequence[int]) -> list[int]:
        """Build the family/mode assistant opener through the worker."""
        if self.bonsai:
            return self.bonsai_assistant_prefix()
        return self.engine._assistant_prefix(prefix, self.engine.think)

    def _hermes_tool_results(self, results: Iterable[str]) -> list[int]:
        tokens = self._qwen_open("user")
        for index, result in enumerate(results):
            if index:
                tokens.extend(self.engine.tokenize("\n"))
            escaped = escape_tool_text(result, "</tool_response>")
            tokens.extend(self.engine.tokenize("<tool_response>", rendered=True))
            tokens.extend(self.engine.tokenize("\n"))
            tokens.extend(self.engine.tokenize(escaped))
            tokens.extend(self.engine.tokenize("\n"))
            tokens.extend(self.engine.tokenize("</tool_response>", rendered=True))
        return tokens + self._qwen_close()

    def tool_results(self, prefix: Sequence[int], results: Iterable[str]) -> list[int]:
        """Render all results in the family's native tool-message form."""
        if self.bonsai:
            return self._tokenize_spans(bonsai_prompt.tool_result_spans(list(results)))
        if self.family == "hermes":
            return self._hermes_tool_results(results)
        if self.family == "qwen" and self.engine.info.is_qwen4_35b:
            # The C agent adds a newline to each result body that lacks one;
            # the native tool template then contributes its own final newline.
            text = "".join(result if result.endswith("\n") else result + "\n" for result in results)
            return self._tool_message(prefix, text)
        return self._tool_message(prefix, "\n\n".join(results))

    def append_assistant_end(self) -> list[int]:
        """Return the family EOS delta (empty for GLM) through the worker."""
        if self.bonsai:
            return self._tokenize_spans([("<|im_end|>", True), ("\n", True)])
        return [] if self.family == "glm" else [self.engine._eos()]

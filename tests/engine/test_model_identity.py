"""Identity contract effects on prompt rendering, parsing, thinking, and capabilities."""

from __future__ import annotations

from dataclasses import replace

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FakeNative
from ds4py._native.protocol import EngineInfo
from ds4py.capabilities.compaction import LLMCompaction
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.tool_prompt import ToolDefinition
from ds4py.engine.tool_syntax import make_parser
from ds4py.engine.tool_syntax.hermes import Hermes
from ds4py.engine.tool_syntax.qwen import Qwen

BASE = FakeNative()._info
BONSAI2_9B = replace(
    BASE,
    model_id=11,
    family="qwen",
    is_qwen4=True,
    is_qwen4_35b=False,
    is_bonsai2_9b=True,
)
LEGACY_BONSAI2_9B = replace(BONSAI2_9B, model_id=10)
MELLUM = replace(
    BASE,
    model_id=10,
    family="hermes",
    is_qwen4=True,
    is_mellum=True,
    is_bonsai2_9b=False,
)
BONSAI25 = replace(BASE, model_id=9, family="qwen", is_qwen4=True, is_qwen4_35b=False)
QWEN4_35B = replace(BASE, model_id=7, family="qwen", is_qwen4=True, is_qwen4_35b=True)


def _prompt_text(info: EngineInfo, *, think: int = ThinkMode.NONE) -> str:
    native = FakeNative(info=info)
    with ds4py.open("f.gguf", ctx=2048, think=think, native=native) as engine:
        builder = PromptBuilder(engine)
        tokens = []
        for segment in builder.begin((ToolDefinition("read", "Read a file", {"type": "object"}),), "instructions"):
            tokens.extend(segment.tokens)
        return b"".join(engine.token_text(token) for token in tokens).decode("utf-8", errors="replace")


def test_identity_selects_prompt_renderer_and_sampling_capabilities() -> None:
    current = _prompt_text(BONSAI2_9B)
    legacy = _prompt_text(LEGACY_BONSAI2_9B)
    mellum = _prompt_text(MELLUM)
    assert current == legacy
    assert "You have access to the following functions" in current
    assert "You may call one or more functions" in mellum
    assert "tool_call" in current and "tool_call" in mellum


def test_identity_selects_tool_parser_and_think_controls() -> None:
    for bonsai in (BONSAI2_9B, LEGACY_BONSAI2_9B):
        parser = make_parser(bonsai)
        assert isinstance(parser, Qwen)
        parser.feed(b"<tool_call>")
        assert not parser.wants_greedy_sampling()
    assert isinstance(make_parser(MELLUM), Hermes)
    assert isinstance(make_parser(BONSAI25), Qwen)
    assert isinstance(make_parser(QWEN4_35B), Qwen)
    with ds4py.open("f.gguf", ctx=2048, think=ThinkMode.NONE, native=FakeNative(info=MELLUM)) as engine:
        builder = PromptBuilder(engine)
        assert builder._thinking_enabled(ThinkMode.NONE) is False
        assert builder._thinking_enabled(ThinkMode.HIGH) is True


def test_identity_controls_mellum_compaction_refusal_but_not_legacy_bonsai() -> None:
    for info, refused in ((MELLUM, True), (LEGACY_BONSAI2_9B, False), (BONSAI2_9B, False)):
        with ds4py.open("f.gguf", ctx=2048, think=ThinkMode.NONE, native=FakeNative(info=info)) as engine:
            binder = __import__("ds4py.binding", fromlist=["MessageBinder"]).MessageBinder(engine.session())
            compactor = LLMCompaction(binder)
            assert compactor._is_mellum() is refused

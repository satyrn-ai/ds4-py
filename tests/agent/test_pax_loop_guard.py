"""The default Pax loop guard rejects visible-text loops before reserve exhaustion."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

import pytest
from pydantic_ai import Agent
from pydantic_ai_pax.plugins import NoSettings

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.binding import MessageBinder
from ds4py.capabilities.compaction import LLMCompaction
from ds4py.errors import ContextExhausted
from ds4py.model import DS4Model
from ds4py.pax_loop_guard import DS4LoopGuardPlugin


def _plugin_capabilities() -> tuple[Any, ...]:
    plugin = DS4LoopGuardPlugin(cast("Any", object()), NoSettings())
    return tuple(plugin.get_capabilities())


def test_default_pax_loop_guard_recovers_a_repeated_text_response() -> None:
    loop = tuple(tokenize_rendered("\n</div>"))
    retry_marker = tuple(tokenize_rendered("Your response repeated the same passage"))
    calls = 0

    def script(prompt: Sequence[int], generated: Sequence[int]) -> int:
        nonlocal calls
        if not generated:
            calls += 1
        if any(tuple(prompt[i : i + len(retry_marker)]) == retry_marker for i in range(len(prompt))):
            done = b"done"
            return done[len(generated)] + 1 if len(generated) < len(done) else FAKE_EOS
        return loop[len(generated) % len(loop)]

    async def scenario() -> str:
        native = FakeNative(script=script, info=replace(FakeNative()._info, family="qwen", is_qwen4=True))
        with ds4py.open("f.gguf", ctx=4096, think=ThinkMode.NONE, native=native) as engine:
            session = engine.session()
            binder = MessageBinder(session)
            model = DS4Model(session, binder=binder, sampling=engine.sampling_defaults)
            model.context_owner = LLMCompaction(binder)
            agent: Agent[object, str] = Agent(model, capabilities=list(_plugin_capabilities()))

            async def drain(_ctx: object, stream: Any) -> None:
                async for _ in stream:
                    pass

            result = await agent.run("add the complaint form", event_stream_handler=drain)
            assert calls == 2
            return result.output

    assert asyncio.run(scenario()) == "done"


def test_without_the_guard_the_same_repeated_text_hits_context_exhausted() -> None:
    loop = tuple(tokenize_rendered("\n</div>"))
    marker = tuple(tokenize_rendered("Internal ds4-agent context compaction request."))

    def script(prompt: Sequence[int], generated: Sequence[int]) -> int:
        if any(tuple(prompt[i : i + len(marker)]) == marker for i in range(len(prompt))):
            summary = b"durable state"
            return summary[len(generated)] + 1 if len(generated) < len(summary) else FAKE_EOS
        return loop[len(generated) % len(loop)]

    async def scenario() -> None:
        native = FakeNative(script=script, info=replace(FakeNative()._info, family="qwen", is_qwen4=True))
        with ds4py.open("f.gguf", ctx=4096, think=ThinkMode.NONE, native=native) as engine:
            session = engine.session()
            binder = MessageBinder(session)
            model = DS4Model(session, binder=binder, sampling=engine.sampling_defaults)
            model.context_owner = LLMCompaction(binder)
            agent: Agent[object, str] = Agent(model)
            with pytest.raises(ContextExhausted):
                await agent.run("add the complaint form")

    asyncio.run(scenario())

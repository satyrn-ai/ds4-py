"""Rolling-window workflow transitions retain recent reasoning and failed work."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from test_context_strategy import fake_engine, make_model

from ds4py.capabilities.compaction import LLMCompaction
from ds4py.capabilities.rolling_window import RollingWindow
from ds4py.message_metadata import DS4_KEY


def _user(text: str, key: str) -> ModelRequest:
    return ModelRequest([UserPromptPart(text)], metadata={DS4_KEY: key})


def _context(model: Any, messages: list[ModelMessage]) -> ModelRequestContext:
    return ModelRequestContext(
        model=model,
        messages=messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )


def test_multiple_requests_drop_old_reasoning_and_keep_recent_reasoning_and_failed_tool_across_transition() -> None:
    async def scenario() -> None:
        with fake_engine() as engine:
            model = make_model(engine.session())
            owner = RollingWindow(
                model.binder,
                disabled_owner=LLMCompaction(model.binder),
                token_budget=12000,
                trim_to=8000,
            )
            canonical: list[ModelMessage] = [
                _user("old request " * 3000, "old-user"),
                ModelResponse(
                    [
                        ThinkingPart("old private reasoning"),
                        TextPart("old answer " * 1000),
                    ],
                    metadata={DS4_KEY: "old-response"},
                ),
                _user("recent request", "recent-user"),
                ModelResponse(
                    [
                        ThinkingPart("recent reasoning"),
                        ToolCallPart("read_file", {"path": "x"}, tool_call_id="failed-call"),
                        TextPart("recent answer"),
                    ],
                    metadata={DS4_KEY: "recent-response"},
                ),
                ModelRequest(
                    [
                        ToolReturnPart(
                            "read_file",
                            "failed result",
                            tool_call_id="failed-call",
                            outcome="failed",
                        )
                    ],
                    metadata={DS4_KEY: "failed-result"},
                ),
                _user("active request", "active-user"),
            ]
            before = deepcopy(canonical)
            ctx = RunContext(deps=None, model=model, usage=RunUsage(), messages=canonical)

            await owner.before_model_request(ctx, _context(model, list(canonical)))
            view = owner.request_messages(canonical, ctx)

            assert canonical == before
            thinkings = [part.content for message in view for part in message.parts if isinstance(part, ThinkingPart)]
            assert "old private reasoning" not in thinkings
            assert "recent reasoning" in thinkings
            failed = [
                part
                for message in view
                for part in message.parts
                if isinstance(part, ToolReturnPart) and part.tool_call_id == "failed-call"
            ]
            assert len(failed) == 1
            assert failed[0].content == "failed result"
            assert failed[0].outcome == "failed"
            assert any(
                isinstance(message, ModelRequest)
                and any(isinstance(part, UserPromptPart) and part.content == "active request" for part in message.parts)
                for message in view
            )
            assert owner.effective_configuration(engine.config.ctx)["engine_capacity_tokens"] == engine.config.ctx

    asyncio.run(scenario())

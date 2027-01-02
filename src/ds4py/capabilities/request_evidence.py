"""Publish compact per-request prompt, tool, and response evidence."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, override

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessagesTypeAdapter, TextPart, ThinkingPart, ToolCallPart

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
    from pydantic_ai.tools import RunContext

    from ds4py.engine.session import Session


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_value(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return _sha256_text(canonical)


def _definition_payload(definition: object) -> dict[str, object]:
    name = getattr(definition, "name", "")
    schema = getattr(definition, "parameters_json_schema", {})
    capability_id = getattr(definition, "capability_id", None)
    return {
        "name": name if isinstance(name, str) else str(name),
        "capability_id": capability_id if isinstance(capability_id, str) else None,
        "schema_sha256": _sha256_value(schema),
    }


def _instructions_payload(request_context: ModelRequestContext) -> dict[str, object]:
    parts = request_context.model_request_parameters.instruction_parts or []
    serialized: list[object] = []
    for part in parts:
        dump = getattr(part, "model_dump", None)
        serialized.append(dump(mode="json", exclude_none=True) if callable(dump) else str(part))
    return {
        "instruction_part_count": len(serialized),
        "instructions_sha256": _sha256_value(serialized),
    }


class RequestEvidence(AbstractCapability[object]):
    """Record the exact ordered request shape and compact response evidence."""

    def __init__(self, session: Session) -> None:
        self._session = session

    @staticmethod
    def _declared_tool_defs(params: ModelRequestParameters) -> list[object]:
        if params.tool_visibility is not None:
            return [
                definition
                for definition in [*params.function_tools, *params.output_tools]
                if params.visibility_of(definition.name) not in ("withheld", "via_history")
            ]
        return [
            *(
                definition
                for definition in params.function_tools
                if not definition.defer_loading or definition.name in params.revealed_tool_names
            ),
            *params.output_tools,
        ]

    @override
    async def before_model_request(
        self,
        ctx: RunContext[object],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        params = request_context.model_request_parameters
        tool_defs = self._declared_tool_defs(params)
        messages = request_context.messages
        encoded = bytes(ModelMessagesTypeAdapter.dump_json(messages))
        transcript = getattr(self._session, "transcript", None)
        tokens = len(transcript.tokens) if transcript is not None else 0
        emit = getattr(self._session, "emit", None)
        if callable(emit):
            emit(
                "request_evidence",
                run_id=getattr(ctx, "run_id", None),
                step_index=getattr(ctx, "run_step", None),
                attempt=getattr(request_context, "attempt", 1),
                message_count=len(messages),
                message_chars=len(encoded),
                messages_sha256=hashlib.sha256(encoded).hexdigest(),
                transcript_tokens=tokens,
                tools=[_definition_payload(definition) for definition in tool_defs],
                **_instructions_payload(request_context),
            )
        return request_context

    @override
    async def after_model_request(
        self,
        ctx: RunContext[object],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        reasoning = "".join(str(part.content) for part in response.parts if isinstance(part, ThinkingPart))
        text = "".join(str(part.content) for part in response.parts if isinstance(part, TextPart))
        tool_calls = [
            {
                "name": part.tool_name,
                "tool_call_id": part.tool_call_id,
            }
            for part in response.parts
            if isinstance(part, ToolCallPart)
        ]
        emit = getattr(self._session, "emit", None)
        if callable(emit):
            emit(
                "response_evidence",
                run_id=getattr(ctx, "run_id", None),
                step_index=getattr(ctx, "run_step", None),
                attempt=getattr(request_context, "attempt", 1),
                reasoning_chars=len(reasoning),
                reasoning_sha256=_sha256_text(reasoning),
                text_chars=len(text),
                text_sha256=_sha256_text(text),
                tool_call_names=[call["name"] for call in tool_calls],
                tool_calls=tool_calls,
            )
        return response

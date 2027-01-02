"""Text-aware default loop guard for the minimal Pax launch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from pydantic_ai_harness.detect_loops import (
    DetectLoops,
    LoopDetector,
    Repetition,
    RepetitionDetector,
    StreamSample,
)
from pydantic_ai_pax.plugins import NoSettings, Plugin

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai import RunContext
    from pydantic_ai.capabilities import AgentCapability

TEXT_MIN_PERIOD = 4
TEXT_MAX_PERIOD = 2_000
TEXT_MIN_REPEATS = 8
TEXT_MIN_CHARS = 2_048
TEXT_MIN_DISTINCT_CHARS = 4


@dataclass(kw_only=True)
class _ChannelDetector(LoopDetector[None]):
    """Keep thinking defaults, catch short visible-text loops before they fill context."""

    thinking: RepetitionDetector[None] = field(default_factory=RepetitionDetector[None])
    text: RepetitionDetector[None] = field(
        default_factory=lambda: RepetitionDetector(
            min_period=TEXT_MIN_PERIOD,
            max_period=TEXT_MAX_PERIOD,
            min_repeats=TEXT_MIN_REPEATS,
            min_chars=TEXT_MIN_CHARS,
            min_distinct_chars=TEXT_MIN_DISTINCT_CHARS,
        )
    )

    @property
    @override
    def sample_chars(self) -> int:
        return max(self.thinking.sample_chars, self.text.sample_chars)

    @override
    async def detect(self, ctx: RunContext[None], sample: StreamSample) -> Repetition | None:
        detector = self.thinking if sample.channel == "thinking" else self.text
        return await detector.detect(ctx, sample)


class DS4LoopGuardPlugin(Plugin[NoSettings]):
    """Replace the thinking-only built-in detector with one that also rejects text loops."""

    @override
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (
            DetectLoops[None](
                action="nudge",
                stream_channels=("thinking", "text"),
                stream_detector=_ChannelDetector(),
            ),
        )


__all__ = ["DS4LoopGuardPlugin"]

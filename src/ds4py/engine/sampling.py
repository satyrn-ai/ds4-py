"""Family-aware sampling parameters and native-compatible random state."""

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from ds4py._native.protocol import EngineInfo
from ds4py._native.rng import rng_state


@dataclass(frozen=True)
class SamplingOverrides:
    """Original user values; ``None`` lets the current native mode fill a field."""

    temperature: float | None = None
    top_p: float | None = None
    min_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None
    seed: int | None = None


@dataclass(frozen=True)
class SamplingPolicy:
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.05
    top_k: int = 0
    seed: int | None = None
    presence_penalty: float = 0.0

    @classmethod
    def for_engine(  # noqa: PLR0913 - Sampling mirrors all native policy knobs.
        cls,
        info: EngineInfo,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        presence_penalty: float | None = None,
    ) -> SamplingPolicy:
        return cls(
            temperature=1.0 if temperature is None else temperature,
            top_p=(0.95 if info.is_glm_dsa else 1.0) if top_p is None else top_p,
            min_p=(0.0 if info.is_glm_dsa else 0.05) if min_p is None else min_p,
            top_k=0 if top_k is None else top_k,
            seed=seed,
            presence_penalty=0.0 if presence_penalty is None else presence_penalty,
        )


@dataclass(frozen=True)
class NativeSamplingArguments:
    """Exact sampler arguments passed for one native sampling call."""

    call: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float


@dataclass(frozen=True)
class SamplingDecision:
    """Immutable per-token effective sampling evidence from one sample call."""

    token_position: int
    round_token_index: int
    token_id: int | None
    model_family: str
    model_name: str
    is_bonsai2_9b: bool
    is_qwen4: bool
    is_qwen4_35b: bool
    is_mellum: bool
    think_mode: int | None
    in_think: bool
    think_tokens: int
    tool_parser_state: str | None
    parser_wants_structural_greedy: bool
    param_close_prefix: bool | None
    requested_policy: SamplingPolicy
    resolved_policy: SamplingPolicy
    effective_policy: SamplingPolicy
    override_reason: str | None
    presence_penalty: float
    presence_penalty_active: bool
    presence_penalty_initialized: bool
    presence_penalty_resumed: bool
    presence_penalty_supported: bool | None
    native_arguments: NativeSamplingArguments
    sampling_implementation_path: str


type SamplingObserver = Callable[[SamplingDecision], None]


class Rng:
    def __init__(self, seed: int | None) -> None:
        if seed is None or seed == 0:
            seed = int(time.time()) ^ (os.getpid() << 32) ^ time.process_time_ns()
            seed = (seed & ((1 << 64) - 1)) or 1
        self.state = rng_state(seed)

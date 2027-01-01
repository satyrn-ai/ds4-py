"""Teacher-forced numerical capture for independent fidelity qualification.

The capture evaluates ``input_token_ids + continuation_token_ids[:i]`` for
every continuation position ``i`` and records the raw distribution for the
forced token ``continuation_token_ids[i]``. It never samples, never feeds a
preferred token back into the prefix, never writes logits, and restores the
session snapshot before returning.

Native interface boundary
-------------------------
The current native boundary exposes raw logits (``ds4_session_copy_logits``),
fixed-prefix evaluation (``ds4_session_sync``/``ds4_session_eval``), and
session snapshots. It does not expose presence-window internals, native
presence-adjusted logits, log-softmax values, top candidates, or the final
sampler-filtered distribution. This module derives log-probabilities and
presence-adjusted values in Python from the documented presence rule and labels
them as derived. The final sampling distribution remains unavailable without a
new native query interface. The capture records those interface gaps.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from array import array
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ds4py.errors import NumericalCaptureError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ds4py._native.protocol import EngineHandle, SessionHandle, Snapshot
    from ds4py.engine.sampling import SamplingPolicy

CAPTURE_SCHEMA_VERSION = 1
DEFAULT_TOP_CANDIDATES = 5
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
NATIVE_INTERFACE_GAPS = (
    "presence_window_internal_state_not_exposed",
    "presence_adjusted_logits_not_exposed_derived_from_documented_rule",
    "sampler_filtered_distribution_not_exposed",
)


def token_array_sha256(token_ids: Sequence[int]) -> str:
    """Hash a token array with the cross-repository fixture convention."""
    return hashlib.sha256(json.dumps(list(token_ids), separators=(",", ":")).encode("ascii")).hexdigest()


def _float_array_sha256(values: Sequence[float]) -> str:
    payload = json.dumps(list(values), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _validate_sha256(label: str, value: str) -> None:
    if not _HEX64.fullmatch(value):
        raise NumericalCaptureError(f"{label} must be a lowercase 64-character SHA-256 digest")


def _validate_token_array(label: str, tokens: Sequence[int], *, vocab_size: int | None = None) -> None:
    if not tokens:
        raise NumericalCaptureError(f"{label} must not be empty")
    for token in tokens:
        if not isinstance(token, int) or isinstance(token, bool):
            raise NumericalCaptureError(f"{label} token ID must be an integer")
        if token < 0:
            raise NumericalCaptureError(f"{label} token ID must be non-negative: {token}")
        if vocab_size is not None and token >= vocab_size:
            raise NumericalCaptureError(f"{label} token ID {token} exceeds vocabulary size {vocab_size}")


def log_softmax(values: Sequence[float]) -> list[float]:
    """Return a numerically stable log-softmax over finite raw logits."""
    if not values:
        raise NumericalCaptureError("log_softmax requires non-empty values")
    for value in values:
        if not math.isfinite(value):
            raise NumericalCaptureError("log_softmax rejected a non-finite logit")
    maximum = max(values)
    total = math.fsum(math.exp(value - maximum) for value in values)
    offset = maximum + math.log(total)
    return [value - offset for value in values]


def presence_window_tokens(
    prefix: Sequence[int],
    *,
    window_size: int,
    excluded_token_ids: frozenset[int] = frozenset(),
) -> tuple[int, ...]:
    """Return the last ``window_size`` eligible prefix tokens in order."""
    if window_size <= 0:
        raise NumericalCaptureError("presence window size must be positive")
    selected: list[int] = []
    for token in reversed(prefix):
        if token in excluded_token_ids:
            continue
        selected.append(token)
        if len(selected) == window_size:
            break
    selected.reverse()
    return tuple(selected)


def presence_adjusted_logits(
    raw_logits: Sequence[float],
    window_tokens: Sequence[int],
    penalty: float,
) -> list[float]:
    """Subtract the presence penalty once for each token in the window."""
    if not math.isfinite(penalty):
        raise NumericalCaptureError("presence penalty must be finite")
    adjusted = [float(value) for value in raw_logits]
    for token in set(window_tokens):
        if token < 0 or token >= len(adjusted):
            raise NumericalCaptureError(f"presence window token {token} is outside the vocabulary")
        adjusted[token] -= penalty
    return adjusted


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    model_sha256: str
    template_sha256: str | None = None
    tokenizer_json_sha256: str | None = None

    def __post_init__(self) -> None:
        _validate_sha256("model_sha256", self.model_sha256)
        if self.template_sha256 is not None:
            _validate_sha256("template_sha256", self.template_sha256)
        if self.tokenizer_json_sha256 is not None:
            _validate_sha256("tokenizer_json_sha256", self.tokenizer_json_sha256)

    def to_dict(self) -> dict[str, object]:
        return {
            "model_sha256": self.model_sha256,
            "template_sha256": self.template_sha256,
            "tokenizer_json_sha256": self.tokenizer_json_sha256,
        }


@dataclass(frozen=True, slots=True)
class BackendIdentity:
    backend: str
    library_sha256: str
    source_commit: str | None
    implementation: str = "ds4py"

    def __post_init__(self) -> None:
        if not self.backend:
            raise NumericalCaptureError("backend must not be empty")
        _validate_sha256("library_sha256", self.library_sha256)
        if not self.implementation:
            raise NumericalCaptureError("implementation must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "library_sha256": self.library_sha256,
            "source_commit": self.source_commit,
            "implementation": self.implementation,
        }


@dataclass(frozen=True, slots=True)
class NumericalConfiguration:
    context_window: int
    threads: int = 0
    kv_type: str = "f16"
    prefill_chunking: str = "native"
    presence_penalty: float = 0.0
    penalty_window: int = 64
    repetition_penalty: float = 1.0
    think_mode: int | None = None
    evaluation_mode: str = "full_prefix"

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise NumericalCaptureError("context_window must be positive")
        if self.threads < 0:
            raise NumericalCaptureError("threads must be non-negative")
        if not self.kv_type or not self.prefill_chunking:
            raise NumericalCaptureError("kv_type and prefill_chunking must not be empty")
        if not math.isfinite(self.presence_penalty):
            raise NumericalCaptureError("presence_penalty must be finite")
        if self.penalty_window <= 0:
            raise NumericalCaptureError("penalty_window must be positive")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise NumericalCaptureError("repetition_penalty must be finite and positive")
        if self.evaluation_mode not in ("full_prefix", "incremental"):
            raise NumericalCaptureError(f"unsupported evaluation_mode: {self.evaluation_mode}")

    def to_dict(self) -> dict[str, object]:
        return {
            "context_window": self.context_window,
            "threads": self.threads,
            "kv_type": self.kv_type,
            "prefill_chunking": self.prefill_chunking,
            "presence_penalty": self.presence_penalty,
            "penalty_window": self.penalty_window,
            "repetition_penalty": self.repetition_penalty,
            "think_mode": self.think_mode,
            "evaluation_mode": self.evaluation_mode,
        }


@dataclass(frozen=True, slots=True)
class NumericalCaptureRequest:
    case_id: str
    input_token_ids: tuple[int, ...]
    continuation_token_ids: tuple[int, ...]
    effective_sampling_policy: SamplingPolicy
    artifact: ArtifactIdentity
    backend: BackendIdentity
    configuration: NumericalConfiguration
    top_candidates: int = DEFAULT_TOP_CANDIDATES
    include_full_distribution: bool = False

    def __post_init__(self) -> None:
        if not self.case_id:
            raise NumericalCaptureError("case_id must not be empty")
        _validate_token_array("input_token_ids", self.input_token_ids)
        _validate_token_array("continuation_token_ids", self.continuation_token_ids)
        if self.top_candidates <= 0:
            raise NumericalCaptureError("top_candidates must be positive")
        for value in (
            self.effective_sampling_policy.temperature,
            self.effective_sampling_policy.top_p,
            self.effective_sampling_policy.min_p,
            self.effective_sampling_policy.presence_penalty,
        ):
            if not math.isfinite(value):
                raise NumericalCaptureError("sampling policy values must be finite")


@dataclass(frozen=True, slots=True)
class CandidateCapture:
    token_id: int
    raw_logit: float
    raw_logprob: float
    presence_adjusted_logit: float
    presence_adjusted_logprob: float

    def to_dict(self) -> dict[str, object]:
        return {
            "token_id": self.token_id,
            "raw_logit": self.raw_logit,
            "raw_logprob": self.raw_logprob,
            "presence_adjusted_logit": self.presence_adjusted_logit,
            "presence_adjusted_logprob": self.presence_adjusted_logprob,
        }


@dataclass(frozen=True, slots=True)
class PresenceWindowState:
    penalty: float
    window_size: int
    window_token_ids: tuple[int, ...]
    active_token_ids: tuple[int, ...]
    window_sha256: str
    active_sha256: str
    source: str = "derived_from_prefix"
    native_state_exposed: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "penalty": self.penalty,
            "window_size": self.window_size,
            "window_token_ids": list(self.window_token_ids),
            "active_token_ids": list(self.active_token_ids),
            "window_sha256": self.window_sha256,
            "active_sha256": self.active_sha256,
            "source": self.source,
            "native_state_exposed": self.native_state_exposed,
        }


@dataclass(frozen=True, slots=True)
class TeacherForcedStep:
    position: int
    prefix_token_count: int
    prefix_sha256: str
    forced_token_id: int
    raw_selected_logit: float
    raw_selected_logprob: float
    presence_adjusted_selected_logit: float
    presence_adjusted_selected_logprob: float
    selected_raw_rank: int
    selected_presence_adjusted_rank: int
    top1_top2_margin: float
    presence_adjusted_top1_top2_margin: float
    raw_candidates: tuple[CandidateCapture, ...]
    presence_adjusted_candidates: tuple[CandidateCapture, ...]
    presence: PresenceWindowState
    full_raw_logprobs: tuple[float, ...] | None = None
    full_raw_logprobs_sha256: str | None = None
    full_presence_adjusted_logprobs: tuple[float, ...] | None = None
    full_presence_adjusted_logprobs_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "position": self.position,
            "prefix_token_count": self.prefix_token_count,
            "prefix_sha256": self.prefix_sha256,
            "forced_token_id": self.forced_token_id,
            "raw_selected_logit": self.raw_selected_logit,
            "raw_selected_logprob": self.raw_selected_logprob,
            "presence_adjusted_selected_logit": self.presence_adjusted_selected_logit,
            "presence_adjusted_selected_logprob": self.presence_adjusted_selected_logprob,
            "selected_raw_rank": self.selected_raw_rank,
            "selected_presence_adjusted_rank": self.selected_presence_adjusted_rank,
            "top1_top2_margin": self.top1_top2_margin,
            "presence_adjusted_top1_top2_margin": self.presence_adjusted_top1_top2_margin,
            "raw_candidates": [candidate.to_dict() for candidate in self.raw_candidates],
            "presence_adjusted_candidates": [candidate.to_dict() for candidate in self.presence_adjusted_candidates],
            "presence": self.presence.to_dict(),
            "full_raw_logprobs": None if self.full_raw_logprobs is None else list(self.full_raw_logprobs),
            "full_raw_logprobs_sha256": self.full_raw_logprobs_sha256,
            "full_presence_adjusted_logprobs": (
                None if self.full_presence_adjusted_logprobs is None else list(self.full_presence_adjusted_logprobs)
            ),
            "full_presence_adjusted_logprobs_sha256": self.full_presence_adjusted_logprobs_sha256,
        }


@dataclass(frozen=True, slots=True)
class TeacherForcedCapture:
    schema_version: int
    case_id: str
    input_token_ids: tuple[int, ...]
    input_token_ids_sha256: str
    continuation_token_ids: tuple[int, ...]
    continuation_token_ids_sha256: str
    effective_sampling_policy: SamplingPolicy
    sampling_executed: bool
    artifact: ArtifactIdentity
    backend: BackendIdentity
    configuration: NumericalConfiguration
    steps: tuple[TeacherForcedStep, ...]
    native_interface_gaps: tuple[str, ...]
    first_divergent_position: int | None = None

    def to_dict(self) -> dict[str, object]:
        policy = self.effective_sampling_policy
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "input_token_ids": list(self.input_token_ids),
            "input_token_ids_sha256": self.input_token_ids_sha256,
            "continuation_token_ids": list(self.continuation_token_ids),
            "continuation_token_ids_sha256": self.continuation_token_ids_sha256,
            "effective_sampling_policy": {
                "temperature": policy.temperature,
                "top_p": policy.top_p,
                "min_p": policy.min_p,
                "top_k": policy.top_k,
                "seed": policy.seed,
                "presence_penalty": policy.presence_penalty,
            },
            "sampling_executed": self.sampling_executed,
            "artifact": self.artifact.to_dict(),
            "backend": self.backend.to_dict(),
            "configuration": self.configuration.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "native_interface_gaps": list(self.native_interface_gaps),
            "first_divergent_position": self.first_divergent_position,
        }


def _row_rank(values: Sequence[float], token: int) -> int:
    value = values[token]
    better = 0
    for index, other in enumerate(values):
        if other > value or (other == value and index < token):
            better += 1
    return better + 1


def _top_tokens(values: Sequence[float], count: int) -> list[int]:
    return heapq.nlargest(count, range(len(values)), key=lambda token: (values[token], -token))


def _is_stop_token(engine: EngineHandle, token: int, think_mode: int | None) -> bool:
    if think_mode is None:
        return engine.is_stop(token)
    return engine.is_stop_for_think_mode(token, think_mode)


def _capture_presence(
    engine: EngineHandle,
    prefix: Sequence[int],
    configuration: NumericalConfiguration,
) -> tuple[int, ...]:
    selected: list[int] = []
    for token in reversed(prefix):
        if _is_stop_token(engine, token, configuration.think_mode):
            continue
        selected.append(token)
        if len(selected) == configuration.penalty_window:
            break
    selected.reverse()
    return tuple(selected)


def _capture_step(  # noqa: PLR0913 - one step needs engine, session, request, buffer, and prefix coordinates.
    engine: EngineHandle,
    session: SessionHandle,
    request: NumericalCaptureRequest,
    *,
    buffer: array[float],
    position: int,
    prefix: Sequence[int],
) -> TeacherForcedStep:
    session.copy_logits(buffer)
    raw = [float(value) for value in buffer]
    if any(not math.isfinite(value) for value in raw):
        raise NumericalCaptureError(f"step {position}: native logits contain a non-finite value")
    vocab_size = len(raw)
    forced = request.continuation_token_ids[position]
    if forced >= vocab_size:
        raise NumericalCaptureError(f"step {position}: forced token ID {forced} exceeds vocabulary size {vocab_size}")
    raw_logprobs = log_softmax(raw)
    window = _capture_presence(engine, prefix, request.configuration)
    adjusted = presence_adjusted_logits(raw, window, request.configuration.presence_penalty)
    adjusted_logprobs = log_softmax(adjusted)
    count = min(request.top_candidates, vocab_size)
    raw_top = _top_tokens(raw, count)
    adjusted_top = _top_tokens(adjusted, count)
    by_token = {
        token: CandidateCapture(
            token_id=token,
            raw_logit=raw[token],
            raw_logprob=raw_logprobs[token],
            presence_adjusted_logit=adjusted[token],
            presence_adjusted_logprob=adjusted_logprobs[token],
        )
        for token in {*raw_top, *adjusted_top}
    }
    raw_sorted = sorted(raw, reverse=True)
    adjusted_sorted = sorted(adjusted, reverse=True)
    active = tuple(sorted(set(window)))
    raw_full = tuple(raw_logprobs) if request.include_full_distribution else None
    adjusted_full = tuple(adjusted_logprobs) if request.include_full_distribution else None
    return TeacherForcedStep(
        position=position,
        prefix_token_count=len(prefix),
        prefix_sha256=token_array_sha256(prefix),
        forced_token_id=forced,
        raw_selected_logit=raw[forced],
        raw_selected_logprob=raw_logprobs[forced],
        presence_adjusted_selected_logit=adjusted[forced],
        presence_adjusted_selected_logprob=adjusted_logprobs[forced],
        selected_raw_rank=_row_rank(raw, forced),
        selected_presence_adjusted_rank=_row_rank(adjusted, forced),
        top1_top2_margin=raw_sorted[0] - raw_sorted[1] if len(raw_sorted) > 1 else 0.0,
        presence_adjusted_top1_top2_margin=(
            adjusted_sorted[0] - adjusted_sorted[1] if len(adjusted_sorted) > 1 else 0.0
        ),
        raw_candidates=tuple(by_token[token] for token in raw_top),
        presence_adjusted_candidates=tuple(by_token[token] for token in adjusted_top),
        presence=PresenceWindowState(
            penalty=request.configuration.presence_penalty,
            window_size=request.configuration.penalty_window,
            window_token_ids=window,
            active_token_ids=active,
            window_sha256=token_array_sha256(window),
            active_sha256=token_array_sha256(active),
        ),
        full_raw_logprobs=raw_full,
        full_raw_logprobs_sha256=None if raw_full is None else _float_array_sha256(raw_full),
        full_presence_adjusted_logprobs=adjusted_full,
        full_presence_adjusted_logprobs_sha256=(None if adjusted_full is None else _float_array_sha256(adjusted_full)),
    )


def capture_teacher_forced(
    engine: EngineHandle,
    session: SessionHandle,
    request: NumericalCaptureRequest,
) -> TeacherForcedCapture:
    """Capture forced-prefix distributions without sampling or state mutation."""
    vocab_size = engine.info().vocab_size
    _validate_token_array("input_token_ids", request.input_token_ids, vocab_size=vocab_size)
    _validate_token_array("continuation_token_ids", request.continuation_token_ids, vocab_size=vocab_size)
    _validate_token_array(
        "forced prefix", request.input_token_ids + request.continuation_token_ids, vocab_size=vocab_size
    )

    snapshot: Snapshot | None = None
    had_checkpoint = session.checkpoint_valid()
    if had_checkpoint:
        snapshot = session.save_snapshot()
    buffer = array("f", [0.0]) * vocab_size
    steps: list[TeacherForcedStep] = []
    try:
        mode = request.configuration.evaluation_mode
        if mode == "incremental":
            session.sync(request.input_token_ids)
        for position in range(len(request.continuation_token_ids)):
            prefix = request.input_token_ids + request.continuation_token_ids[:position]
            if mode == "full_prefix":
                session.sync(prefix)
            elif position > 0:
                session.eval(request.continuation_token_ids[position - 1])
            steps.append(
                _capture_step(
                    engine,
                    session,
                    request,
                    buffer=buffer,
                    position=position,
                    prefix=prefix,
                )
            )
    finally:
        if snapshot is not None:
            try:
                session.load_snapshot(snapshot)
            finally:
                snapshot.close()
        else:
            session.rewind(0)
            session.invalidate()
    return TeacherForcedCapture(
        schema_version=CAPTURE_SCHEMA_VERSION,
        case_id=request.case_id,
        input_token_ids=request.input_token_ids,
        input_token_ids_sha256=token_array_sha256(request.input_token_ids),
        continuation_token_ids=request.continuation_token_ids,
        continuation_token_ids_sha256=token_array_sha256(request.continuation_token_ids),
        effective_sampling_policy=request.effective_sampling_policy,
        sampling_executed=False,
        artifact=request.artifact,
        backend=request.backend,
        configuration=request.configuration,
        steps=tuple(steps),
        native_interface_gaps=NATIVE_INTERFACE_GAPS,
    )

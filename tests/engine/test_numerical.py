"""Teacher-forced numerical capture infrastructure with synthetic doubles."""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pytest

import ds4py
from ds4py._native.fake import FakeNative, reply
from ds4py._native.protocol import EngineInfo, Snapshot, SyncStatus
from ds4py.engine.numerical import (
    ArtifactIdentity,
    BackendIdentity,
    NumericalCaptureRequest,
    NumericalConfiguration,
    capture_teacher_forced,
    log_softmax,
    presence_adjusted_logits,
    presence_window_tokens,
    token_array_sha256,
)
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import NumericalCaptureError

VOCAB = 8
BASE_INFO = EngineInfo(
    name="synthetic-numerical",
    model_id=0,
    family="qwen",
    is_deepseek41=False,
    is_glm_dsa=False,
    is_qwen4=True,
    has_vision=False,
    routed_quant_bits=0,
    mtp_draft_tokens=1,
    vocab_size=VOCAB,
    is_bonsai2_9b=True,
)

ARTIFACT = ArtifactIdentity(model_sha256="a" * 64, template_sha256="b" * 64, tokenizer_json_sha256="c" * 64)
BACKEND = BackendIdentity(
    backend="metal",
    library_sha256="d" * 64,
    source_commit="synthetic-source-commit",
    implementation="ds4py",
)


class _Snapshot:
    def __init__(self, tokens: list[int], valid: bool, hook: Callable[[], None]) -> None:
        self.tokens = tokens
        self.valid = valid
        self.nbytes = 0
        self._hook = hook

    def close(self) -> None:
        self._hook()


class SyntheticSession:
    def __init__(self, logits_for: Callable[[Sequence[int]], Sequence[float]]) -> None:
        self._logits_for = logits_for
        self._tokens: list[int] = []
        self._valid = False
        self.sync_calls: list[list[int]] = []
        self.eval_calls: list[int] = []
        self.copy_calls = 0
        self.snapshot_saves = 0
        self.snapshot_loads = 0
        self.snapshot_closes = 0
        self.rewind_calls: list[int] = []
        self.invalidate_calls = 0
        self._snapshot: _Snapshot | None = None

    def sync(
        self,
        tokens: Sequence[int],
        *,
        progress: object = None,
        cancel: object = None,
    ) -> SyncStatus:
        del progress, cancel
        self._tokens = list(tokens)
        self._valid = True
        self.sync_calls.append(list(tokens))
        return SyncStatus.DONE

    def sample(self, *args: object) -> int:
        raise AssertionError("teacher-forced capture must not sample")

    def argmax(self) -> int:
        raise AssertionError("teacher-forced capture must not call argmax")

    def copy_logits(self, out: Any) -> None:
        if not self._valid:
            raise AssertionError("session is not synchronized")
        values = self._logits_for(self._tokens)
        assert len(values) == len(out)
        for index, value in enumerate(values):
            out[index] = value
        self.copy_calls += 1

    def set_logits(self, values: Sequence[float]) -> None:
        raise AssertionError("teacher-forced capture must not mutate logits")

    def eval(self, token: int) -> None:
        self._tokens.append(token)
        self.eval_calls.append(token)

    def note_output(self, token: int) -> None:
        raise AssertionError("teacher-forced capture must not note output")

    def begin_sampling(self, presence_penalty: float) -> None:
        raise AssertionError("teacher-forced capture must not begin sampling")

    def rewind(self, pos: int) -> None:
        self.rewind_calls.append(pos)
        del self._tokens[pos:]

    def pos(self) -> int:
        return len(self._tokens)

    def ctx(self) -> int:
        return 4096

    def tokens(self) -> list[int]:
        return list(self._tokens)

    def checkpoint_valid(self) -> bool:
        return self._valid

    def invalidate(self) -> None:
        self.invalidate_calls += 1
        self._valid = False

    def save_snapshot(self) -> Snapshot:
        self.snapshot_saves += 1
        snapshot = _Snapshot(list(self._tokens), self._valid, self._close_snapshot)
        self._snapshot = snapshot
        return snapshot

    def load_snapshot(self, snap: Snapshot) -> None:
        synthetic = cast("_Snapshot", snap)
        self._tokens = list(synthetic.tokens)
        self._valid = synthetic.valid
        self.snapshot_loads += 1

    def _close_snapshot(self) -> None:
        self.snapshot_closes += 1


class SyntheticEngine:
    def __init__(self, info: EngineInfo = BASE_INFO) -> None:
        self._info = info

    def info(self) -> EngineInfo:
        return self._info

    def is_stop(self, token: int) -> bool:
        return token == 0

    def is_stop_for_think_mode(self, token: int, mode: int) -> bool:
        del mode
        return token == 0


@dataclass(frozen=True)
class RequestFactory:
    policy: SamplingPolicy

    def __call__(
        self,
        *,
        input_tokens: tuple[int, ...] = (4, 5, 6),
        continuation: tuple[int, ...] = (1, 2, 1),
        presence_penalty: float = 1.5,
        include_full_distribution: bool = False,
    ) -> NumericalCaptureRequest:
        return NumericalCaptureRequest(
            case_id="synthetic-teacher-forced",
            input_token_ids=input_tokens,
            continuation_token_ids=continuation,
            effective_sampling_policy=self.policy,
            artifact=ARTIFACT,
            backend=BACKEND,
            configuration=NumericalConfiguration(
                context_window=4096,
                threads=0,
                kv_type="f16",
                prefill_chunking="native",
                presence_penalty=presence_penalty,
                penalty_window=64,
                repetition_penalty=1.0,
                think_mode=None,
                evaluation_mode="full_prefix",
            ),
            top_candidates=3,
            include_full_distribution=include_full_distribution,
        )


POLICY = SamplingPolicy(
    temperature=0.7,
    top_p=0.8,
    min_p=0.0,
    top_k=20,
    presence_penalty=1.5,
    seed=11,
)


def _logits_for(prefix: Sequence[int]) -> Sequence[float]:
    # Deterministic synthetic logits keyed by the last prefix token.
    last = prefix[-1] if prefix else 0
    return [0.25 * index + 0.1 * last for index in range(VOCAB)]


def test_capture_follows_exact_prefixes_and_computes_values() -> None:
    session = SyntheticSession(_logits_for)
    request = RequestFactory(POLICY)()
    capture = capture_teacher_forced(
        cast("Any", SyntheticEngine()),
        cast("Any", session),
        request,
    )

    assert session.sync_calls == [[4, 5, 6], [4, 5, 6, 1], [4, 5, 6, 1, 2]]
    assert session.eval_calls == []
    assert session.snapshot_saves == 0
    assert session.snapshot_loads == 0
    assert session.snapshot_closes == 0
    assert session.rewind_calls == [0]
    assert session.invalidate_calls == 1
    assert session.copy_calls == 3
    assert [step.position for step in capture.steps] == [0, 1, 2]
    assert [step.forced_token_id for step in capture.steps] == [1, 2, 1]
    assert capture.input_token_ids == (4, 5, 6)
    assert capture.continuation_token_ids == (1, 2, 1)
    assert capture.effective_sampling_policy == POLICY
    assert capture.sampling_executed is False

    for index, step in enumerate(capture.steps):
        prefix = (4, 5, 6, *request.continuation_token_ids[:index])
        assert step.prefix_sha256 == token_array_sha256(prefix)
        logits = list(_logits_for(prefix))
        logprobs = log_softmax(logits)
        selected = request.continuation_token_ids[index]
        assert step.raw_selected_logit == pytest.approx(logits[selected])
        assert step.raw_selected_logprob == pytest.approx(logprobs[selected])
        window = presence_window_tokens(prefix, window_size=64, excluded_token_ids=frozenset({0}))
        assert step.presence.window_token_ids == window
        adjusted = presence_adjusted_logits(logits, window, 1.5)
        adjusted_logprobs = log_softmax(adjusted)
        assert step.presence_adjusted_selected_logit == pytest.approx(adjusted[selected])
        assert step.presence_adjusted_selected_logprob == pytest.approx(adjusted_logprobs[selected])
        top = sorted(range(VOCAB), key=lambda token: (-logits[token], token))[:3]
        assert [candidate.token_id for candidate in step.raw_candidates] == top
        assert step.top1_top2_margin == pytest.approx(logits[top[0]] - logits[top[1]])
        assert step.presence.window_size == 64
        assert step.presence.source == "derived_from_prefix"
        assert step.presence.native_state_exposed is False
        assert step.presence.penalty == 1.5

    serialized = capture.to_dict()
    json.dumps(serialized, allow_nan=False)
    assert serialized["schema_version"] == 1
    first_step = cast("dict[str, object]", cast("list[object]", serialized["steps"])[0])
    assert first_step["forced_token_id"] == 1


def test_capture_restores_original_state_and_handles_invalid_checkpoint() -> None:
    session = SyntheticSession(_logits_for)
    request = RequestFactory(POLICY)()
    capture_teacher_forced(cast("Any", SyntheticEngine()), cast("Any", session), request)
    assert session.tokens() == []
    assert session.checkpoint_valid() is False
    assert session.sync_calls == [[4, 5, 6], [4, 5, 6, 1], [4, 5, 6, 1, 2]]


def test_capture_restores_existing_state_on_success_and_error() -> None:
    session = SyntheticSession(_logits_for)
    session.sync([9, 8])
    request = RequestFactory(POLICY)(input_tokens=(4, 5, 6), continuation=(1, 2))
    capture_teacher_forced(cast("Any", SyntheticEngine()), cast("Any", session), request)
    assert session.tokens() == [9, 8]
    assert session.checkpoint_valid() is True

    calls = 0

    def failing(prefix: Sequence[int]) -> Sequence[float]:
        nonlocal calls
        calls += 1
        if calls == 2:
            return [float("nan")] * VOCAB
        return [float(value) for value in _logits_for(prefix)]

    failing_session = SyntheticSession(failing)
    failing_session.sync([9, 8])
    with pytest.raises(NumericalCaptureError):
        capture_teacher_forced(
            cast("Any", SyntheticEngine()),
            cast("Any", failing_session),
            request,
        )
    assert failing_session.tokens() == [9, 8]
    assert failing_session.checkpoint_valid() is True
    assert failing_session.snapshot_loads == 1
    assert failing_session.snapshot_closes == 1


def test_capture_rejects_non_finite_logits_and_invalid_requests() -> None:
    bad = _logits_for((4, 5, 6))
    bad_values = [float("nan"), *list(bad)[1:]]
    session = SyntheticSession(lambda prefix: [float("nan")] * VOCAB if prefix == [4, 5, 6] else bad)
    request = RequestFactory(POLICY)(continuation=(1,))
    with pytest.raises(NumericalCaptureError, match="non-finite"):
        capture_teacher_forced(cast("Any", SyntheticEngine()), cast("Any", session), request)
    assert session.snapshot_loads == 0
    assert session.rewind_calls == [0]
    assert session.invalidate_calls == 1

    session = SyntheticSession(lambda prefix: bad_values)
    with pytest.raises(NumericalCaptureError, match="non-finite"):
        capture_teacher_forced(cast("Any", SyntheticEngine()), cast("Any", session), request)

    with pytest.raises(NumericalCaptureError, match="input_token_ids"):
        capture_teacher_forced(
            cast("Any", SyntheticEngine()),
            cast("Any", session),
            RequestFactory(POLICY)(input_tokens=(), continuation=(1,)),
        )
    with pytest.raises(NumericalCaptureError, match="continuation_token_ids"):
        capture_teacher_forced(
            cast("Any", SyntheticEngine()),
            cast("Any", session),
            RequestFactory(POLICY)(continuation=()),
        )
    with pytest.raises(NumericalCaptureError, match="token ID"):
        capture_teacher_forced(
            cast("Any", SyntheticEngine()),
            cast("Any", session),
            RequestFactory(POLICY)(continuation=(VOCAB,)),
        )


def test_capture_full_distribution_is_optional_and_digested() -> None:
    session = SyntheticSession(_logits_for)
    request = RequestFactory(POLICY)(continuation=(1,), include_full_distribution=True)
    capture = capture_teacher_forced(cast("Any", SyntheticEngine()), cast("Any", session), request)
    step = capture.steps[0]
    assert step.full_raw_logprobs is not None
    assert step.full_presence_adjusted_logprobs is not None
    assert len(step.full_raw_logprobs) == VOCAB
    assert (
        step.full_raw_logprobs_sha256
        == hashlib.sha256(json.dumps(list(step.full_raw_logprobs), separators=(",", ":")).encode("ascii")).hexdigest()
    )
    assert step.full_presence_adjusted_logprobs_sha256 is not None


def test_presence_window_presence_semantics_and_off_by_one_boundary() -> None:
    prefix = tuple(range(1000, 1000 + 65))
    window = presence_window_tokens(prefix, window_size=64, excluded_token_ids=frozenset())
    assert len(window) == 64
    assert window == prefix[1:]
    assert prefix[0] not in window
    assert presence_window_tokens(prefix[:64], window_size=64, excluded_token_ids=frozenset()) == prefix[:64]

    logits = [0.0] * VOCAB
    duplicate_window = (1, 1, 2, 2, 2)
    adjusted = presence_adjusted_logits(logits, duplicate_window, 1.5)
    assert adjusted[1] == pytest.approx(-1.5)
    assert adjusted[2] == pytest.approx(-1.5)
    assert adjusted[3] == pytest.approx(0.0)
    stop_window = presence_window_tokens((1, 0, 2), window_size=2, excluded_token_ids=frozenset({0}))
    assert stop_window == (1, 2)


def test_log_softmax_normalizes_and_rejects_non_finite() -> None:
    values = [1.0, 2.0, 3.0]
    logprobs = log_softmax(values)
    assert sum(math.exp(value) for value in logprobs) == pytest.approx(1.0)
    assert all(math.isfinite(value) for value in logprobs)
    with pytest.raises(NumericalCaptureError, match="non-finite"):
        log_softmax([0.0, float("inf")])
    with pytest.raises(NumericalCaptureError, match="empty"):
        log_softmax([])


def test_session_capture_uses_worker_and_does_not_sample_or_mutate_state() -> None:
    native = FakeNative(script=reply(b"ok"))
    with ds4py.open("f.gguf", ctx=512, native=native) as engine:
        session = engine.session()
        request = NumericalCaptureRequest(
            case_id="fake-native-capture",
            input_token_ids=(5, 6),
            continuation_token_ids=(8,),
            effective_sampling_policy=POLICY,
            artifact=ARTIFACT,
            backend=BACKEND,
            configuration=NumericalConfiguration(
                context_window=512,
                threads=0,
                kv_type="f16",
                prefill_chunking="native",
                presence_penalty=1.5,
                penalty_window=64,
                repetition_penalty=1.0,
                think_mode=None,
                evaluation_mode="full_prefix",
            ),
            top_candidates=2,
            include_full_distribution=False,
        )
        first = session.capture_teacher_forced(request)
        second = session.capture_teacher_forced(request)
        native_state = session._worker.call(
            lambda engine_handle, native_session: (
                cast("Any", native_session).samples,
                cast("Any", native_session).logit_sets,
                cast("Any", native_session).tokens(),
                cast("Any", native_session).checkpoint_valid(),
                cast("Any", native_session).calls,
            )
        ).result()

    assert first.to_dict() == second.to_dict()
    assert [step.forced_token_id for step in first.steps] == [8]
    samples, logit_sets, tokens, checkpoint_valid, calls = cast("Any", native_state)
    assert samples == []
    assert logit_sets == 0
    assert tokens == []
    assert checkpoint_valid is False
    assert any(call[0] == "sync" for call in calls)
    assert not any(call[0] in {"sample", "note_output", "begin_sampling"} for call in calls)


def test_incremental_evaluation_matches_full_prefix_capture() -> None:
    request = RequestFactory(POLICY)(input_tokens=(4, 5, 6), continuation=(1, 2, 1))
    full_session = SyntheticSession(_logits_for)
    full = capture_teacher_forced(cast("Any", SyntheticEngine()), cast("Any", full_session), request)
    incremental_request = NumericalCaptureRequest(
        case_id=request.case_id,
        input_token_ids=request.input_token_ids,
        continuation_token_ids=request.continuation_token_ids,
        effective_sampling_policy=request.effective_sampling_policy,
        artifact=request.artifact,
        backend=request.backend,
        configuration=NumericalConfiguration(
            context_window=request.configuration.context_window,
            threads=request.configuration.threads,
            kv_type=request.configuration.kv_type,
            prefill_chunking=request.configuration.prefill_chunking,
            presence_penalty=request.configuration.presence_penalty,
            penalty_window=request.configuration.penalty_window,
            repetition_penalty=request.configuration.repetition_penalty,
            think_mode=request.configuration.think_mode,
            evaluation_mode="incremental",
        ),
        top_candidates=request.top_candidates,
        include_full_distribution=request.include_full_distribution,
    )
    incremental_session = SyntheticSession(_logits_for)
    incremental = capture_teacher_forced(
        cast("Any", SyntheticEngine()), cast("Any", incremental_session), incremental_request
    )
    assert incremental_session.sync_calls == [[4, 5, 6]]
    assert incremental_session.eval_calls == [1, 2]
    assert incremental.to_dict()["steps"] == full.to_dict()["steps"]
    assert incremental_session.tokens() == []


def test_capture_token_array_digest_matches_fixture_convention() -> None:
    assert token_array_sha256((1, 2, 3)) == hashlib.sha256(b"[1,2,3]").hexdigest()
    assert array("f", [0.0]).typecode == "f"

"""Host-side presence-penalty call contract and simulated window boundaries.

The window arithmetic in this file models the pinned native implementation.
It is a deterministic test double, not native numerical evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import pytest

import ds4py
from ds4py._native.fake import FakeNative, reply
from ds4py._native.protocol import EngineInfo, StopClass
from ds4py.engine.decode import GenerateJob, generate
from ds4py.engine.events import Stopped
from ds4py.engine.sampling import Rng, SamplingPolicy
from ds4py.engine.transcript import Segment, Transcript, TranscriptReplacement

BASE_INFO = FakeNative()._info


class PresenceEngine:
    def __init__(self, info: EngineInfo = BASE_INFO) -> None:
        self._info = info

    def info(self) -> EngineInfo:
        return self._info

    def is_stop(self, token: int) -> bool:
        return token == 0

    def stop_class(self, token: int) -> StopClass:
        return StopClass.EOS if token == 0 else StopClass.NONE

    def is_thinking_control(self, token: int) -> bool:
        return False

    def token_text(self, token: int) -> bytes:
        return b"x"


class PresenceWindowSession:
    """Test double for the documented Bonsai 2 9B 64-token presence window."""

    def __init__(self, prompt: Sequence[int], scripted: Sequence[int]) -> None:
        self._tokens = list(prompt)
        self._scripted = list(scripted)
        self._window: list[int] = []
        self._bias: dict[int, float] = {}
        self._penalty = 0.0
        self._prompt_length = len(self._tokens)
        self.calls: list[tuple[Any, ...]] = []
        self.samples: list[tuple[float, int, float, float]] = []
        self.first_sample_biases: tuple[float, float, float] | None = None

    def __len__(self) -> int:
        return len(self._tokens)

    def pos(self) -> int:
        return len(self._tokens)

    def ctx(self) -> int:
        return 4096

    def presence_penalty_supported(self) -> bool:
        return True

    def _record(self, token: int) -> None:
        if self._penalty == 0.0:
            return
        self._window.append(token)
        self._bias[token] = self._penalty
        if len(self._window) > 64:
            old = self._window.pop(0)
            if old not in self._window:
                self._bias.pop(old, None)

    def bias(self, token: int) -> float:
        return self._bias.get(token, 0.0)

    def begin_sampling(self, presence_penalty: float) -> None:
        self.calls.append(("begin_sampling", presence_penalty))
        self._penalty = presence_penalty
        self._window.clear()
        self._bias.clear()
        if presence_penalty == 0.0:
            return
        for token in self._tokens[-64:]:
            self._record(token)

    def note_output(self, token: int) -> None:
        self.calls.append(("note_output", token))
        self._record(token)

    def sample(self, temperature: float, top_k: int, top_p: float, min_p: float, rng: Any) -> int:
        assert self._scripted, "script exhausted"
        token = self._scripted.pop(0)
        self.samples.append((temperature, top_k, top_p, min_p))
        if self.first_sample_biases is None and self._tokens:
            prompt = self._tokens[: self._prompt_length]
            self.first_sample_biases = (
                self.bias(prompt[-64]) if len(prompt) >= 64 else 0.0,
                self.bias(prompt[-64 + 1]) if len(prompt) >= 64 else 0.0,
                self.bias(prompt[-1]),
            )
        return token

    def eval(self, token: int) -> None:
        self._tokens.append(token)
        self.calls.append(("eval", token))

    def rewind(self, pos: int) -> None:
        self.calls.append(("rewind", pos))
        del self._tokens[pos:]


def run_generate(
    session: PresenceWindowSession,
    *,
    max_tokens: int,
    policy: SamplingPolicy,
    resume: bool = False,
) -> str:
    transcript = Transcript()
    if len(session) > session._prompt_length:
        transcript.append(list(session._tokens[session._prompt_length :]), "assistant")
    else:
        transcript.append(list(session._tokens), "user")
    return generate(
        cast("Any", PresenceEngine()),
        cast("Any", session),
        GenerateJob(
            policy,
            Rng(1),
            max_tokens,
            transcript,
            resume=resume,
        ),
        cancelled=lambda: False,
        emit=lambda event: None,
    )


def test_simulated_native_presence_window_prompt_seeding_and_first_token() -> None:
    prompt = list(range(100, 180))
    session = PresenceWindowSession(prompt, [2000])
    assert run_generate(session, max_tokens=1, policy=SamplingPolicy(presence_penalty=1.5)) == "max_tokens"
    assert session.first_sample_biases == (1.5, 1.5, 1.5)
    # The oldest seeded prompt token leaves after the first committed token.
    assert session.bias(116) == 0.0
    assert session.bias(117) == 1.5
    assert session.bias(2000) == 1.5
    assert session.calls.count(("begin_sampling", 1.5)) == 1
    assert ("note_output", 2000) in session.calls


@pytest.mark.parametrize(("length", "outside"), [(63, None), (64, None), (65, 0)])
def test_simulated_native_presence_window_63_64_65_boundaries(length: int, outside: int | None) -> None:
    prompt = list(range(1000, 1000 + length))
    session = PresenceWindowSession(prompt, [])
    assert run_generate(session, max_tokens=0, policy=SamplingPolicy(presence_penalty=1.5)) == "max_tokens"
    inside = 0 if length < 64 else length - 64
    assert session.bias(prompt[inside]) == 1.5
    if outside is not None:
        assert session.bias(prompt[outside]) == 0.0
    assert sum(1 for token in prompt if session.bias(token) == 1.5) == min(length, 64)


def test_simulated_native_presence_window_duplicate_semantics() -> None:
    session = PresenceWindowSession([], [])
    session.begin_sampling(1.5)
    session.note_output(7)
    session.note_output(7)
    for token in range(1000, 1062):
        session.note_output(token)
    assert session.bias(7) == 1.5
    session.note_output(2000)
    assert session.bias(7) == 1.5
    session.note_output(2001)
    assert session.bias(7) == 0.0


def test_host_posts_exact_committed_tokens_at_64_token_window_boundary() -> None:
    generated = [7, 7, *range(1000, 1063)]
    session = PresenceWindowSession([9999], generated)
    assert run_generate(session, max_tokens=len(generated), policy=SamplingPolicy(presence_penalty=1.5)) == "max_tokens"
    posted = [value for name, value in session.calls if name == "note_output"]
    assert posted == generated
    assert session._window == generated[-64:]
    assert session.bias(9999) == 0.0
    assert session.bias(7) == 1.5


def test_host_does_not_post_stop_tokens() -> None:
    session = PresenceWindowSession([9999], [7, 0, 8])
    assert run_generate(session, max_tokens=10, policy=SamplingPolicy(presence_penalty=1.5)) == "stop_token"
    posted = [value for name, value in session.calls if name == "note_output"]
    assert posted == [7]
    assert session.bias(0) == 0.0
    assert session.bias(8) == 0.0


def test_compaction_restores_explicit_sampling_and_restarts_presence() -> None:
    records = []
    with ds4py.open("f.gguf", ctx=4096, seed=3, native=FakeNative(script=reply(b"ok"))) as engine:
        engine.configure_sampling(
            temperature=0.9,
            top_p=0.9,
            min_p=0.02,
            top_k=5,
            presence_penalty=0.75,
        )
        session = engine.session()
        session.set_sampling_observer(records.append)
        session.append_tokens([5, 6], "user")
        first = SamplingPolicy(temperature=0.7, top_p=0.8, min_p=0.0, top_k=20, presence_penalty=1.5, seed=3)
        assert list(session.run_round(max_tokens=5, sampling=first))[-1] == Stopped("stop_token")
        first_count = len(records)
        calls_before_summary = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        session.prepare_summary(0)
        calls_after_summary = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        assert calls_after_summary.count(("begin_sampling", 1.5)) == calls_before_summary.count(("begin_sampling", 1.5))
        assert [call for call in calls_after_summary if call[0] == "note_output"] == [
            call for call in calls_before_summary if call[0] == "note_output"
        ]

        replacement = TranscriptReplacement((9, 10), (Segment(0, 2, "user", {}),))
        session.replace_transcript(replacement, reason="compaction")
        second = SamplingPolicy(temperature=0.0, top_p=0.0, min_p=0.0, top_k=0, presence_penalty=0.0, seed=3)
        assert list(session.run_round(max_tokens=5, sampling=second))[-1] == Stopped("stop_token")
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()

    assert calls.count(("begin_sampling", 1.5)) == 1
    assert calls.count(("begin_sampling", 0.0)) == 1
    second_round = records[first_count:]
    assert second_round
    assert all(record.effective_policy == second for record in second_round)
    assert all(record.requested_policy == second for record in second_round)
    assert all(record.native_arguments.temperature == 0.0 for record in second_round)
    assert all(record.presence_penalty == 0.0 for record in second_round)
    assert all(record.presence_penalty_initialized for record in second_round)


def test_explicit_zero_presence_override_reaches_native_begin() -> None:
    with ds4py.open("f.gguf", ctx=1024, seed=3, native=FakeNative(script=reply(b"ok"))) as engine:
        engine.configure_sampling(presence_penalty=1.5)
        session = engine.session()
        session.append_tokens([5, 6], "user")
        policy = SamplingPolicy(temperature=0.7, top_p=0.8, min_p=0.0, top_k=20, presence_penalty=0.0, seed=3)
        assert list(session.run_round(max_tokens=5, sampling=policy))[-1] == Stopped("stop_token")
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
    assert calls.count(("begin_sampling", 0.0)) == 1
    assert not any(call == ("begin_sampling", 1.5) for call in calls)

"""Optional effective-sampling telemetry and its read-only guarantees."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import Any, cast

import pytest

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative, reply
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.engine.events import Stopped, Token
from ds4py.engine.sampling import SamplingDecision, SamplingPolicy
from ds4py.errors import EngineError

BASE = FakeNative()._info
BONSAI2_9B = replace(BASE, family="qwen", is_qwen4=True, is_qwen4_35b=False, is_bonsai2_9b=True)
BONSAI25 = replace(BASE, family="qwen", is_qwen4=True, is_qwen4_35b=False, is_bonsai2_9b=False)
QWEN_CALL = "<tool_call><function=read><parameter=path>x</parameter></function></tool_call>"

POLICY = SamplingPolicy(
    temperature=0.7,
    top_p=0.8,
    min_p=0.0,
    top_k=20,
    presence_penalty=1.5,
    seed=11,
)


def scripted(text: str) -> Any:
    tokens = tuple(tokenize_rendered(text))

    def next_token(prompt: Any, generated: Any) -> int:
        return tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS

    return next_token


def test_sampling_observer_captures_per_token_decision_for_bonsai_tool_call() -> None:
    records: list[SamplingDecision] = []
    with ds4py.open(
        "f.gguf",
        ctx=2048,
        think=ThinkMode.NONE,
        seed=POLICY.seed,
        native=FakeNative(info=BONSAI2_9B, script=scripted(QWEN_CALL)),
    ) as engine:
        engine.configure_sampling(
            temperature=POLICY.temperature,
            top_p=POLICY.top_p,
            min_p=POLICY.min_p,
            top_k=POLICY.top_k,
            presence_penalty=POLICY.presence_penalty,
        )
        session = engine.session()
        session.set_sampling_observer(records.append)
        session.append_user("hi")
        events = list(session.run_round(max_tokens=100, sampling=POLICY))
        samples = session._worker.call(lambda e, s: list(cast("Any", s).samples)).result()

    tokens = [event.id for event in events if isinstance(event, Token)]
    assert events[-1] == Stopped("tool_call_complete")
    assert len(records) == len(samples)
    assert [record.token_id for record in records[: len(tokens)]] == tokens
    assert [record.round_token_index for record in records] == list(range(len(records)))
    assert {"SEARCH", "STRUCTURAL", "PARAM_VALUE"} <= {record.tool_parser_state for record in records}
    for record in records:
        assert record.model_family == "qwen"
        assert record.model_name == "fake"
        assert record.is_bonsai2_9b is True
        assert record.is_qwen4 is True
        assert record.is_qwen4_35b is False
        assert record.is_mellum is False
        assert record.think_mode == ThinkMode.NONE
        assert record.in_think is False
        assert record.parser_wants_structural_greedy is False
        assert record.requested_policy == POLICY
        assert record.resolved_policy == POLICY
        assert record.effective_policy == POLICY
        assert record.override_reason is None
        assert record.presence_penalty == 1.5
        assert record.presence_penalty_active is True
        assert record.presence_penalty_initialized is True
        assert record.presence_penalty_resumed is False
        assert record.presence_penalty_supported is True
        assert record.native_arguments.call == "ds4_session_sample"
        assert (
            record.native_arguments.temperature,
            record.native_arguments.top_k,
            record.native_arguments.top_p,
            record.native_arguments.min_p,
        ) == (POLICY.temperature, POLICY.top_k, POLICY.top_p, POLICY.min_p)
        assert record.sampling_implementation_path == ("PlainStep.sample->DecodeContext.sample->NativeSession.sample")
    json.dumps([asdict(record) for record in records])


def run_with_observer(observer: Any) -> tuple[Any, ...]:
    native = FakeNative(info=BONSAI2_9B, script=scripted(QWEN_CALL))
    with ds4py.open("f.gguf", ctx=2048, think=ThinkMode.NONE, seed=11, native=native) as engine:
        session = engine.session()
        if observer is not None:
            session.set_sampling_observer(observer)
        session.append_user("hi")
        events = list(session.run_round(max_tokens=100, sampling=POLICY))
        samples = session._worker.call(lambda e, s: list(cast("Any", s).samples)).result()
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        rng = session._rng.state.value
        return (
            events,
            session.transcript.tokens,
            session.transcript.segments,
            samples,
            calls,
            rng,
        )


def test_sampling_observer_is_side_effect_free_and_fail_open() -> None:
    baseline = run_with_observer(None)
    observed: list[SamplingDecision] = []
    assert run_with_observer(observed.append) == baseline
    assert observed

    def failing(record: SamplingDecision) -> None:
        raise RuntimeError(f"telemetry failed at {record.token_position}")

    assert run_with_observer(failing) == baseline

    def mutating(record: SamplingDecision) -> None:
        object.__setattr__(record, "token_position", -1)
        raise AssertionError("telemetry must not mutate generation state")

    assert run_with_observer(mutating) == baseline


def test_sampling_observer_preserves_requested_resolved_effective_and_zero_overrides() -> None:
    records: list[SamplingDecision] = []
    default = SamplingPolicy(temperature=0.9, top_p=0.9, min_p=0.02, top_k=5, presence_penalty=0.75, seed=3)
    explicit_zero = SamplingPolicy(
        temperature=0.0,
        top_p=0.0,
        min_p=0.0,
        top_k=0,
        presence_penalty=0.0,
        seed=3,
    )
    with ds4py.open("f.gguf", ctx=2048, think=ThinkMode.NONE, seed=3, native=FakeNative(script=reply(b"ok"))) as engine:
        engine.configure_sampling(
            temperature=default.temperature,
            top_p=default.top_p,
            min_p=default.min_p,
            top_k=default.top_k,
            presence_penalty=default.presence_penalty,
        )
        session = engine.session()
        session.set_sampling_observer(records.append)
        session.append_tokens([5, 6], "user")
        events = list(session.run_round(max_tokens=10, sampling=explicit_zero))
        samples = session._worker.call(lambda e, s: list(cast("Any", s).samples)).result()

    assert events[-1] == Stopped("stop_token")
    assert samples == [(0.0, 0, 0.0, 0.0)] * len(samples)
    assert records
    for record in records:
        assert record.requested_policy == explicit_zero
        assert record.resolved_policy == default
        assert record.effective_policy == explicit_zero
        assert record.override_reason is None
        assert record.tool_parser_state is None
        assert record.native_arguments.temperature == 0.0
        assert record.native_arguments.top_k == 0
        assert record.native_arguments.top_p == 0.0
        assert record.native_arguments.min_p == 0.0
        assert record.presence_penalty == 0.0
        assert record.presence_penalty_active is False


def test_sampling_observer_reports_documented_structural_override_for_other_families() -> None:
    records: list[SamplingDecision] = []
    policy = SamplingPolicy(temperature=0.6, top_k=4, top_p=0.9, min_p=0.03, presence_penalty=1.5)
    with ds4py.open(
        "f.gguf", ctx=2048, think=ThinkMode.NONE, native=FakeNative(info=BONSAI25, script=scripted(QWEN_CALL))
    ) as engine:
        session = engine.session()
        session.set_sampling_observer(records.append)
        session.append_user("hi")
        events = list(session.run_round(max_tokens=100, sampling=policy))

    assert events[-1] == Stopped("tool_call_complete")
    structural = [record for record in records if record.override_reason is not None]
    assert structural
    for record in structural:
        assert record.override_reason == "parser_structural_greedy"
        assert record.parser_wants_structural_greedy is True
        assert record.requested_policy == policy
        assert record.effective_policy == replace(policy, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0)
        assert record.native_arguments.temperature == 0.0
        assert record.native_arguments.top_p == 1.0
        assert record.native_arguments.min_p == 0.0


def test_sampling_policy_and_parser_state_do_not_leak_between_requests() -> None:
    first = SamplingPolicy(temperature=0.7, top_p=0.8, min_p=0.0, top_k=20, presence_penalty=1.5, seed=11)
    second = SamplingPolicy(temperature=1.0, top_p=0.95, min_p=0.0, top_k=20, presence_penalty=1.0, seed=11)
    records: list[SamplingDecision] = []
    with ds4py.open(
        "f.gguf", ctx=2048, think=ThinkMode.NONE, native=FakeNative(info=BONSAI2_9B, script=reply(b"ok"))
    ) as engine:
        session = engine.session()
        session.set_sampling_observer(records.append)
        session.append_user("first")
        assert list(session.run_round(max_tokens=10, sampling=first))[-1] == Stopped("stop_token")
        first_count = len(records)
        session.append_user("second")
        assert list(session.run_round(max_tokens=10, sampling=second))[-1] == Stopped("stop_token")
        second_count = len(records)
        session.set_sampling_observer(None)
        session.append_user("third")
        assert list(session.run_round(max_tokens=10, sampling=first))[-1] == Stopped("stop_token")

    assert first_count > 0 and second_count > first_count
    first_round = records[:first_count]
    second_round = records[first_count:second_count]
    assert all(record.effective_policy == first for record in first_round)
    assert all(record.effective_policy == second for record in second_round)
    assert first_round[0].tool_parser_state == "SEARCH"
    assert second_round[0].tool_parser_state == "SEARCH"
    assert second_round[0].token_position > first_round[-1].token_position


def test_sampling_observer_can_only_change_between_rounds() -> None:
    with ds4py.open("f.gguf", ctx=2048, think=ThinkMode.NONE, native=FakeNative(script=reply(b"ok"))) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        events = session.run_round(max_tokens=10)
        next(event for event in events if isinstance(event, Token))
        with pytest.raises(EngineError, match="a round is open"):
            session.set_sampling_observer(lambda record: None)
        events.close()

    with ds4py.open("f.gguf", ctx=2048, think=ThinkMode.NONE, native=FakeNative(script=reply(b"ok"))) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        events = session.run_round(max_tokens=10, stop_sequences=[b"ok"])
        assert list(events)[-1] == Stopped("stop_sequence")
        with pytest.raises(EngineError, match="paused round"):
            session.set_sampling_observer(lambda record: None)

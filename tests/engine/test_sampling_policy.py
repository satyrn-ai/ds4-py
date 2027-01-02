"""Family-specific structural sampling policy and Bonsai 2 9B correction."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import tokenize_rendered
from ds4py._native.protocol import EngineInfo
from ds4py.engine.events import Stopped, ToolCalls
from ds4py.engine.sampling import SamplingPolicy
from ds4py.engine.tool_syntax import make_parser
from ds4py.engine.tool_syntax.dsml import Dsml
from ds4py.engine.tool_syntax.glm import Glm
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
BONSAI25 = replace(
    BASE,
    family="qwen",
    is_qwen4=True,
    is_qwen4_35b=False,
    is_bonsai2_9b=False,
)
QWEN4_35B = replace(BASE, family="qwen", is_qwen4=True, is_qwen4_35b=True)
MELLUM = replace(BASE, model_id=10, family="hermes", is_qwen4=True, is_mellum=True)
GLM = replace(BASE, family="glm", is_glm_dsa=True)

QWEN_CALL = "<tool_call><function=read><parameter=path>/tmp/x</parameter></function></tool_call>"
QWEN_MALFORMED = (
    "<tool_call>\n<function=task-start>\n<parameter=path>\n"
    "docs/superpowers/plans/2026-12-31-add-complaint.md\n</parameter>\n<parameter>"
)
HERMES_CALL = '<tool_call>{"name":"read","arguments":{"path":"/tmp/x"}}</tool_call>'
DSML_CALL = (
    '<｜DSML｜tool_calls><｜DSML｜invoke name="read">'
    '<｜DSML｜parameter name="path" string="true">/tmp/x</｜DSML｜parameter>'
    "</｜DSML｜invoke></｜DSML｜tool_calls>"
)
GLM_CALL = "<tool_call>read<arg_key>path</arg_key><arg_value>/tmp/x</arg_value></tool_call>"

THINKING_POLICY = SamplingPolicy(
    temperature=1.0,
    top_p=0.95,
    min_p=0.0,
    top_k=20,
    presence_penalty=1.0,
    seed=1,
)
NON_THINKING_POLICY = SamplingPolicy(
    temperature=0.7,
    top_p=0.8,
    min_p=0.0,
    top_k=20,
    presence_penalty=1.5,
    seed=11,
)
GREEDY_POLICY = SamplingPolicy(
    temperature=0.0,
    top_p=1.0,
    min_p=0.0,
    top_k=0,
    presence_penalty=1.5,
    seed=1,
)


def scripted(text: str) -> Any:
    tokens = tuple(tokenize_rendered(text))

    def next_token(prompt: Any, generated: Any) -> int:
        return tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS

    return next_token


def sample_tuple(policy: SamplingPolicy) -> tuple[float, int, float, float]:
    return (policy.temperature, policy.top_k, policy.top_p, policy.min_p)


def run_text(
    info: EngineInfo,
    text: str,
    *,
    think: int = ThinkMode.NONE,
    sampling: SamplingPolicy,
    max_tokens: int = 1000,
) -> tuple[list[Any], list[tuple[float, int, float, float]]]:
    native = FakeNative(info=info, script=scripted(text))
    with ds4py.open("f.gguf", ctx=2048, think=think, native=native) as engine:
        session = engine.session()
        session.append_user("hi")
        events = list(session.run_round(max_tokens=max_tokens, sampling=sampling))
        samples = session._worker.call(
            lambda engine_handle, native_session: list(cast("Any", native_session).samples)
        ).result()
        return events, samples


def test_bonsai2_9b_uses_resolved_policy_through_structural_tool_generation() -> None:
    events, samples = run_text(BONSAI2_9B, QWEN_CALL, sampling=NON_THINKING_POLICY)
    assert events[-1] == Stopped("tool_call_complete")
    assert any(isinstance(event, ToolCalls) for event in events)
    assert samples == [sample_tuple(NON_THINKING_POLICY)] * len(samples)


def test_bonsai2_9b_preserves_thinking_profile_through_tool_generation() -> None:
    events, samples = run_text(
        BONSAI2_9B,
        "</think>" + QWEN_CALL,
        think=ThinkMode.HIGH,
        sampling=THINKING_POLICY,
    )
    assert events[-1] == Stopped("tool_call_complete")
    assert samples == [sample_tuple(THINKING_POLICY)] * len(samples)


def test_bonsai2_9b_malformed_call_keeps_policy_and_strict_parser_error() -> None:
    events, samples = run_text(BONSAI2_9B, QWEN_MALFORMED, sampling=NON_THINKING_POLICY)
    assert events[-1] == Stopped("parser_error")
    assert not any(isinstance(event, ToolCalls) for event in events)
    assert samples == [sample_tuple(NON_THINKING_POLICY)] * len(samples)


def test_bonsai2_9b_explicit_greedy_policy_is_preserved() -> None:
    events, samples = run_text(BONSAI2_9B, QWEN_CALL, sampling=GREEDY_POLICY)
    assert events[-1] == Stopped("tool_call_complete")
    assert samples == [sample_tuple(GREEDY_POLICY)] * len(samples)


def test_bonsai2_9b_parser_never_requests_structural_greedy_across_states() -> None:
    parser = make_parser(BONSAI2_9B)
    assert isinstance(parser, Qwen)
    states: set[str] = set()
    data = QWEN_CALL.encode() + b" " + QWEN_CALL.encode()
    for byte in data:
        parser.feed(bytes([byte]))
        states.add(parser.state)
        assert not parser.wants_greedy_sampling()
    snapshot = parser.finish()
    assert snapshot.state == "DONE"
    assert len(snapshot.calls) == 2
    assert not parser.wants_greedy_sampling()
    assert {"SEARCH", "STRUCTURAL", "PARAM_VALUE"} <= states

    malformed = make_parser(BONSAI2_9B)
    malformed.feed(QWEN_MALFORMED.encode())
    assert malformed.state == "ERROR"
    assert not malformed.wants_greedy_sampling()
    assert malformed.finish().error == "expected <parameter=...> or </function> in Qwen tool call"

    next_turn = make_parser(BONSAI2_9B)
    assert next_turn.state == "SEARCH"
    assert not next_turn.wants_greedy_sampling()


def test_bonsai2_9b_partial_opener_and_closing_transitions_do_not_override() -> None:
    parser = make_parser(BONSAI2_9B)
    for prefix in (b"<", b"<t", b"<to", b"<tool_call>", b"<tool_call><function=read><parameter=path>x</param"):
        parser.feed(prefix)
        assert not parser.wants_greedy_sampling()


def test_make_parser_preserves_other_family_sampling_policy() -> None:
    bonsai25 = make_parser(BONSAI25)
    assert isinstance(bonsai25, Qwen)
    bonsai25.feed(b"<tool_call>")
    assert bonsai25.wants_greedy_sampling()
    assert isinstance(make_parser(QWEN4_35B), Qwen)
    qwen4 = make_parser(QWEN4_35B)
    qwen4.feed(b"<tool_call>")
    assert not qwen4.wants_greedy_sampling()
    assert isinstance(make_parser(MELLUM), Hermes)
    mellum = make_parser(MELLUM)
    mellum.feed(b"<tool_call>")
    assert mellum.wants_greedy_sampling()
    assert isinstance(make_parser(BASE), Dsml)
    assert isinstance(make_parser(GLM), Glm)


@pytest.mark.parametrize(
    ("info", "text", "expect_greedy"),
    [
        (BONSAI2_9B, QWEN_CALL, False),
        (BONSAI25, QWEN_CALL, True),
        (QWEN4_35B, QWEN_CALL, False),
        (MELLUM, HERMES_CALL, True),
        (BASE, DSML_CALL, True),
        (GLM, GLM_CALL, True),
    ],
    ids=["bonsai2.9b", "bonsai2.5", "qwen4-35b", "mellum", "deepseek4", "glm"],
)
def test_structural_sampling_family_isolation(info: EngineInfo, text: str, expect_greedy: bool) -> None:
    policy = SamplingPolicy(temperature=0.6, top_k=4, top_p=0.9, min_p=0.03, presence_penalty=1.5)
    events, samples = run_text(info, text, sampling=policy)
    assert events[-1] == Stopped("tool_call_complete")
    normal = sample_tuple(policy)
    greedy = (0.0, 0, 1.0, 0.0)
    if expect_greedy:
        assert greedy in samples
        assert samples[0] == normal
    else:
        assert greedy not in samples
        assert samples == [normal] * len(samples)

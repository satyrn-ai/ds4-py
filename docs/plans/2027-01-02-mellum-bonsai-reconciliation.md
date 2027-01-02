# Mellum/Bonsai ds4-py reconciliation design and plan

| | |
| --- | --- |
| Date | 2027-01-02 |
| Work package | Mellum Work 2A |
| Branch | `integration/mellum-bonsai-2a` |
| Base | published `origin/main` `a7b120aabbe7a9ab58d08fa913ddfe4599b2d555` |
| Preserved integration | `integration/agentclinic-bonsai9b` `931f43f` |
| Scope | Reconcile both model families and resolve the native identity contract |

No push, publication, PR/issue edit, model download, live inference, hardware trial, or CUDA work was performed.

## Design

Merge the 36-commit preserved Bonsai integration onto published Mellum instead of dropping either side. Keep model-specific behavior behind resolved identity:

- Mellum: Hermes prompt/parser, thinking-history retention, stop classes, SSD streaming, restore close boundaries, compaction refusal, and host sampling profile.
- Bonsai 2 9B: Work 6 prompt/runtime rendering, capability/instruction projection, structural sampling policy, effective sampling telemetry, presence lifecycle, and restoration keys.
- Shared execution: Pax prompt sequences in one sandboxed conversation, Localpowers plugin activation and workflow/evidence settings, loop guard, context/instruction/capability/reserve recovery, capability composition seam, and teacher-forced numerical capture.

Conflict resolution combines both paths rather than selecting one: `PromptBuilder` keeps Hermes and Bonsai renderers, `MessageRenderer` keeps Hermes reasoning retention plus Bonsai capability/compaction projection, `binding_plan` keeps Hermes rewrite detection and Bonsai last-query rendering, and `tool_prompt` dispatches both families.

## Identity contract

Variant values remain native-owned: Qwen4-35B 7, Qwen3.5 8, Bonsai 2.5 9, Mellum 10, Bonsai 2 9B 11. `MODEL_VARIANT_BONSAI2_9B` is 11; `LEGACY_MODEL_VARIANT_BONSAI2_9B` is 10.

`NativeEngine._read_info` resolves and validates:

1. Positive `ds4_engine_is_mellum` selects Mellum, except model id/variant 11 is a contradiction and raises `AbiMismatch`.
2. Otherwise variant 11 is current Bonsai 2 9B; variant 10 is historical Bonsai 2 9B.
3. Present `model_id` and variant must agree, otherwise `AbiMismatch` before generation.
4. Missing variant binding resolves from a known `model_id` (including 10 and 11) or keeps the legacy Qwen fallback for older ids.
5. Contradictory Bonsai/Mellum signals fail before session generation.

## Verification plan

- Failing tests first for identity matrix, prompt renderer, parser/thinking controls, and compaction capabilities.
- Full portable suite with isolated `HOME` and static gate.
- Satyrn focused/model-free coverage/static/shell gates and native patch reconstruction verified separately against a temporary local install of this ds4-py worktree.

## Results

- Merge commit `a2c2ecd`; stop-class test-double alignment `56d307b`; identity contract `19ef13c`.
- Identity tests: `tests/native/test_api.py` identity cases and `tests/engine/test_model_identity.py` -> `8 passed` focused.
- Full portable suite: `3661 passed, 4 skipped, 19 deselected` with isolated `HOME`.
- Static gate: `prek run --all-files --show-diff-on-failure` passed; `git diff --check` clean.

## Deferred

- Publication and Satyrn dependency pin bump remain separate approval steps.
- Live native payload/numerical/hardware qualification remains deferred.
- Work 2B Localpowers/Pax rolling-context execution journey remains a separate package.

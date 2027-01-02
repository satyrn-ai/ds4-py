"""Commit a compaction: prepare provenance, replace natively, then assign state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from ds4py.async_session import run_session_operation
from ds4py.binding_provenance import _content_hash, _legacy_content_hash, prepare_provenance
from ds4py.engine.transcript import TranscriptReplacement
from ds4py.message_metadata import DS4_KEY

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.messages import ModelMessage

    from ds4py.binding import MessageBinder
    from ds4py.binding_provenance import PreparedProvenance
    from ds4py.engine.plan import Plan
    from ds4py.engine.reserve import ReserveOperations


@dataclass(frozen=True)
class CompactionMessages:
    """Separate binder validation messages from canonical history published to the caller."""

    bound: Sequence[ModelMessage]
    canonical: Sequence[ModelMessage]


def _prepare_canonical_publication(
    messages: CompactionMessages,
    replacement: TranscriptReplacement,
) -> tuple[PreparedProvenance, TranscriptReplacement]:
    """Validate wire tokens, then prepare matching canonical records and segment hashes."""
    loaded = len(replacement.tokens)
    prepared = prepare_provenance(messages.bound, replacement.segments, loaded=loaded)
    if all(bound is canonical for bound, canonical in zip(messages.bound, messages.canonical, strict=True)):
        return prepared, replacement
    canonical_identities = {
        key: (message, _content_hash(message))
        for message in messages.canonical
        if isinstance(key := (message.metadata or {}).get(DS4_KEY), str)
    }
    legacy_hashes: dict[str, str] = {}
    segments = []
    for segment in replacement.segments:
        key = segment.meta.get("key")
        if not isinstance(key, str):
            segments.append(segment)
            continue
        identity = canonical_identities.get(key)
        if identity is None:
            segments.append(segment)
            continue
        message, current_hash = identity
        saved_hash = segment.meta.get("content_hash")
        if saved_hash == current_hash:
            segments.append(segment)
            continue
        legacy_hash = legacy_hashes.get(key)
        if legacy_hash is None:
            legacy_hash = _legacy_content_hash(message)
            legacy_hashes[key] = legacy_hash
        if saved_hash == legacy_hash:
            segments.append(segment)
            continue
        metadata = dict(segment.meta)
        metadata["content_hash"] = current_hash
        segments.append(replace(segment, meta=MappingProxyType(metadata)))
    published = TranscriptReplacement(replacement.tokens, tuple(segments))
    return prepare_provenance(messages.canonical, published.segments, loaded=loaded), published


async def commit_compaction(
    binder: MessageBinder,
    messages: list[ModelMessage],
    compacted_messages: CompactionMessages,
    replacement: TranscriptReplacement,
    *,
    operations: ReserveOperations | None = None,
) -> Plan:
    """Commit one compaction so a native failure needs no rollback.

    Preparation is pure and deep-copies the records it will install. Native
    replacement is the only fallible mutation: when it raises, neither the
    binder's records nor ``messages`` have changed. The remaining steps assign
    the already prepared values.
    """
    prepared, replacement = _prepare_canonical_publication(compacted_messages, replacement)
    plan: Plan | None = None
    # Validate the strict owner on its loop, not inside an inherited executor.
    authority = operations.issue_authority("replacement") if operations is not None else None

    def replace() -> Plan:
        nonlocal plan
        plan = binder.session.replace_transcript(replacement, reason="compaction", authority=authority)
        return plan

    try:
        return await run_session_operation(binder.session, replace)
    finally:
        # run_session_operation drains before raising cancellation. A successful
        # native commit must publish its matching prepared state even then; a
        # failed replacement publishes nothing. There is no checkpoint here.
        if plan is not None:
            binder.apply_compaction(prepared)
            messages[:] = compacted_messages.canonical

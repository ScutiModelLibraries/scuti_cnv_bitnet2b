"""Public data types for scuti_cnv_bitnet2b."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChatReply:
    """The complete result of a chat."""

    text: str
    finish: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ChatChunk:
    """One piece of a streamed chat reply."""

    text: str = ""
    reply: ChatReply | None = None

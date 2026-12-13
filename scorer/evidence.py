"""Evidence check: every quote the AI gives must really appear in the message.

A quote that cannot be found is dropped and flagged, so a made-up reason never
reaches the agent as if it were fact.
"""
from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

from .models import Signal

_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    for a, b in _QUOTES.items():
        text = text.replace(a, b)
    text = text.lower()
    text = re.sub(r"[\"'`]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,!?;:")


def quote_found(quote: str, message: str) -> bool:
    q, m = normalise(quote), normalise(message)
    if not q:
        return False
    if q in m:
        return True
    # tolerate a quote that joins two nearby fragments with "..."
    parts = [p.strip(" .,") for p in re.split(r"\.\.\.|…", q) if p.strip(" .,")]
    return len(parts) > 1 and all(p in m for p in parts)


def check_evidence(signals: List[Signal], message: str) -> Tuple[List[Signal], List[Signal]]:
    verified, dropped = [], []
    for s in signals:
        (verified if quote_found(s.evidence, message) else dropped).append(s)
    return verified, dropped

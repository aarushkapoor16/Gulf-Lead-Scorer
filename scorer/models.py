"""Data models shared by every part of the scorer."""
from __future__ import annotations

from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Intent = Literal["rent", "buy"]
Bedrooms = Literal["studio", "1", "2", "3", "4+"]
Label = Literal["Hot", "Warm", "Cold", "Needs agent review"]


class Enquiry(BaseModel):
    """A web enquiry exactly as the client sent it (contains personal data)."""

    id: str = "live"
    name: str = ""
    contact: str = ""          # phone or email, only used for the call-back
    nationality: str = ""      # optional; never used for scoring
    intent: Intent = "rent"
    bedrooms: Bedrooms = "1"
    area: str = "Al Nahda"
    budget_aed: Optional[int] = None
    move_date: Optional[date] = None
    message: str = ""


class RedactedEnquiry(BaseModel):
    """What is left after identity data is removed. Only this reaches the AI."""

    intent: Intent
    bedrooms: Bedrooms
    area: str
    budget_aed: Optional[int]
    move_date: Optional[date]
    message: str
    removed: List[str] = Field(default_factory=list)  # what redaction removed, for the UI


# ---- AI output (this is the schema Gemini must follow) ---------------------

class Signal(BaseModel):
    type: Literal["timeline", "finance", "viewing", "requirements", "browsing", "other"]
    evidence: str = Field(description="Exact words copied from the enquiry message")
    effect: Literal["raises", "lowers"]


class AIResult(BaseModel):
    readiness_points: int = Field(description="0 (no sign of readiness) to 5 (ready to act within weeks)")
    signals: List[Signal]
    missing_info: List[str] = Field(description="Questions the agent should ask")
    confidence: Literal["high", "medium", "low"]
    reason: str = Field(description="At most 2 sentences")
    next_action: str = Field(description="One sentence telling the agent what to do")
    injection_detected: bool
    language: Literal["en", "ar", "mixed"]


# ---- Results ---------------------------------------------------------------

class RuleLine(BaseModel):
    signal: str
    detail: str
    points: int
    max_points: int


class ScoreResult(BaseModel):
    enquiry_id: str
    label: Label
    total: int
    rules_points: int
    ai_points: int
    rules: List[RuleLine]
    ai: Optional[AIResult] = None
    verified_signals: List[Signal] = Field(default_factory=list)
    dropped_signals: List[Signal] = Field(default_factory=list)
    flags: List[str] = Field(default_factory=list)
    agent_notes: List[str] = Field(default_factory=list)
    reason: str = ""
    next_action: str = ""
    error: Optional[str] = None
    # transparency: exactly what was sent and received
    system_prompt: str = ""
    user_prompt: str = ""
    raw_response: str = ""
    model: str = ""
    latency_s: float = 0.0
    from_backup: bool = False

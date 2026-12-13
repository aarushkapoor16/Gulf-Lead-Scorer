"""Combine rules points and AI points into the final label, and run the whole pipeline.

  Checked in this order:
  1. AI failed, confidence low, injection detected, or most evidence made up -> Needs agent review
  2. Total 7-10 -> Hot   (call today)
  3. Total 4-6  -> Warm  (call within 2-3 days)
  4. Total 0-3  -> Cold  (send listings by email, follow up later)
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from .ai import AICall, AIError, GeminiScorer, SYSTEM_PROMPT, build_user_prompt, from_backup
from .evidence import check_evidence
from .models import Enquiry, Label, ScoreResult
from .redact import redact
from .rules import score_rules

HOT_MIN, WARM_MIN = 7, 4

ACTIONS = {
    "Hot": "Call today and offer viewings.",
    "Warm": "Call within 2 to 3 days; send matching listings first.",
    "Cold": "Send listings by email and follow up later.",
    "Needs agent review": "Agent to read the enquiry and decide; ask the missing questions.",
}

PRIORITY = {"Hot": 0, "Warm": 1, "Needs agent review": 2, "Cold": 3}


def label_for(total: int) -> Label:
    if total >= HOT_MIN:
        return "Hot"
    if total >= WARM_MIN:
        return "Warm"
    return "Cold"


def score_enquiry(enquiry: Enquiry, scorer: Optional[GeminiScorer] = None, backup: bool = False,
                  today: Optional[date] = None) -> ScoreResult:
    """Full pipeline: redact -> rules -> AI -> evidence check -> combine."""
    today = today or date.today()
    red = redact(enquiry)
    rule_lines, rules_pts, notes = score_rules(red, today)
    user_prompt = build_user_prompt(red, today)

    base = dict(enquiry_id=enquiry.id, rules=rule_lines, rules_points=rules_pts, agent_notes=list(notes),
                system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)

    try:
        if backup:
            call: AICall = from_backup(red)
        else:
            if scorer is None:
                raise AIError("AI is not configured (no API key).", kind="auth")
            call = scorer.analyse(red, today)
    except AIError as e:
        return ScoreResult(**base, label="Needs agent review", total=rules_pts, ai_points=0,
                           flags=[f"AI unavailable: {e}"], reason="The AI could not score this enquiry, "
                           "so an agent should read it.", next_action=ACTIONS["Needs agent review"], error=str(e))

    ai = call.result
    verified, dropped = check_evidence(ai.signals, red.message)
    flags = []
    if dropped:
        flags.append(f"{len(dropped)} AI quote(s) not found in the message were removed")
    ai_pts = ai.readiness_points
    total = rules_pts + ai_pts
    label: Label = label_for(total)

    if ai.injection_detected:
        flags.append("Message tries to instruct the AI (possible manipulation)")
        label = "Needs agent review"
    if ai.confidence == "low":
        flags.append("AI confidence is low: too little information")
        label = "Needs agent review"
    if ai.signals and len(dropped) > len(ai.signals) / 2:
        flags.append("Most AI evidence could not be verified")
        label = "Needs agent review"

    next_action = ACTIONS[label]   # the AI's own suggestion is shown separately in the UI
    return ScoreResult(**base, label=label, total=total, ai_points=ai_pts, ai=ai, verified_signals=verified,
                       dropped_signals=dropped, flags=flags, reason=ai.reason, next_action=next_action,
                       raw_response=call.raw, model=call.model, latency_s=round(call.latency_s, 2),
                       from_backup=call.from_backup)

"""Rules engine: fixed, explainable points from the form fields (0 to 5).

  Move date   within 30 days = 3, 31-90 = 2, 91-180 = 1, later / not given = 0
  Budget fit  >= 85% of reference = 2, 60-84% = 1, < 60% = 0, not given = 1

A missing budget scores 1 (not 0) so people who leave it blank are not pushed
down, and a low budget never makes a lead Cold on its own: it adds a note.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from .models import RedactedEnquiry, RuleLine

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAX_RULE_POINTS = 5


@lru_cache(maxsize=1)
def load_areas() -> dict:
    with open(DATA_DIR / "areas.json", encoding="utf-8") as f:
        return json.load(f)


def area_names() -> List[str]:
    return list(load_areas()["areas"].keys())


def size_label(bedrooms: str) -> str:
    return "studio" if bedrooms == "studio" else f"{bedrooms}-bed"


def reference_price(area: str, intent: str, bedrooms: str) -> Optional[Tuple[int, str]]:
    """Reference annual rent or sale price for this area and size, with its basis."""
    data = load_areas()
    a = data["areas"].get(area)
    if not a:
        return None
    key = "rent" if intent == "rent" else "buy"
    base = a[f"{key}_1bed"]
    mult = data["bedroom_multipliers"][key].get(bedrooms, 1.0)
    return int(round(base * mult, -2)), a[f"{key}_basis"]


def move_date_points(move_date: Optional[date], today: Optional[date] = None) -> RuleLine:
    today = today or date.today()
    if move_date is None:
        return RuleLine(signal="Move date", detail="Not given", points=0, max_points=3)
    days = (move_date - today).days
    if days < 0:
        return RuleLine(signal="Move date", detail=f"{move_date:%d %b %Y} is in the past: treated as now, check with client",
                        points=3, max_points=3)
    if days <= 30:
        pts = 3
    elif days <= 90:
        pts = 2
    elif days <= 180:
        pts = 1
    else:
        pts = 0
    return RuleLine(signal="Move date", detail=f"{move_date:%d %b %Y} ({days} days away)", points=pts, max_points=3)


def budget_points(r: RedactedEnquiry) -> Tuple[RuleLine, List[str]]:
    notes: List[str] = []
    ref = reference_price(r.area, r.intent, r.bedrooms)
    what = "annual rent" if r.intent == "rent" else "price"
    if r.budget_aed is None or r.budget_aed <= 0:
        return RuleLine(signal="Budget fit", detail="Not given (not counted against the client)", points=1,
                        max_points=2), notes
    if ref is None:
        return RuleLine(signal="Budget fit", detail=f"No reference price for {r.area}", points=1,
                        max_points=2), notes
    ref_price, basis = ref
    ratio = r.budget_aed / ref_price
    if ratio >= 0.85:
        pts = 2
    elif ratio >= 0.60:
        pts = 1
    else:
        pts = 0
        notes.append(f"Budget is well below typical {r.area} prices: suggest nearby areas that fit the budget. "
                     "This is not a reason to drop the lead.")
    detail = (f"AED {r.budget_aed:,} vs reference {what} AED {ref_price:,} "
              f"for {size_label(r.bedrooms)} in {r.area} ({ratio:.0%}, reference is {basis})")
    return RuleLine(signal="Budget fit", detail=detail, points=pts, max_points=2), notes


def score_rules(r: RedactedEnquiry, today: Optional[date] = None) -> Tuple[List[RuleLine], int, List[str]]:
    date_line = move_date_points(r.move_date, today)
    budget_line, notes = budget_points(r)
    lines = [date_line, budget_line]
    return lines, sum(l.points for l in lines), notes

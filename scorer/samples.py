"""Load test cases and sample enquiries. Move dates are stored as 'days from today'
so the cases stay realistic whatever day the demo runs."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .models import Enquiry

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load(name: str) -> List[dict]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def load_test_cases() -> List[dict]:
    return _load("test_cases.json")


def load_samples() -> List[dict]:
    return _load("sample_enquiries.json")


def to_enquiry(d: dict, today: Optional[date] = None) -> Enquiry:
    today = today or date.today()
    move = d.get("move_date")
    if d.get("move_in_days") is not None:
        move = today + timedelta(days=int(d["move_in_days"]))
    fields = {k: d.get(k) for k in Enquiry.model_fields if k in d and k != "move_date"}
    fields = {k: v for k, v in fields.items() if v is not None}
    return Enquiry(**fields, move_date=move)


def enquiries_from_csv(df: pd.DataFrame) -> List[Enquiry]:
    """CSV columns: id,name,contact,nationality,intent,bedrooms,area,budget_aed,move_date,message"""
    out = []
    for i, row in df.fillna("").iterrows():
        d = {k: str(row[k]).strip() for k in df.columns}
        budget = d.get("budget_aed", "").replace(",", "")
        out.append(Enquiry(
            id=d.get("id") or f"CSV{i + 1}", name=d.get("name", ""), contact=d.get("contact", ""),
            nationality=d.get("nationality", ""), intent=(d.get("intent") or "rent").lower(),
            bedrooms=(d.get("bedrooms") or "1").lower(), area=d.get("area") or "Al Nahda",
            budget_aed=int(float(budget)) if budget else None,
            move_date=pd.to_datetime(d["move_date"]).date() if d.get("move_date") else None,
            message=d.get("message", "")))
    return out

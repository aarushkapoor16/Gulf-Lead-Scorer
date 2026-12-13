"""Blind scoring: remove identity data before anything reaches the AI.

PDPL data minimisation in practice. Name, contact and nationality fields are
dropped entirely. Inside the free-text message we mask:
  * the client's own name (from the form) and "my name is ..." phrases
  * email addresses
  * phone numbers (UAE mobile formats and international numbers)
  * nationality and country-of-origin words (they say nothing about readiness)
"""
from __future__ import annotations

import re
from typing import List, Tuple

from .models import Enquiry, RedactedEnquiry

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# +971 50 123 4567, 00971501234567, 050-123-4567, 0501234567
UAE_PHONE_RE = re.compile(r"(?<!\d)(?:(?:\+|00)971[\s-]?|0)5\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
# any other international-looking number: + or 00 then 8+ digits
INTL_PHONE_RE = re.compile(r"(?<![\w])(?:\+|00)\d[\d\s-]{7,}\d")
NAME_PHRASE_RE = re.compile(
    r"\b((?i:my name is|name:|this is|regards,?|thanks,?|thank you,?))\s+((?:[A-Z][a-z'\-]+\s?){1,3})"
)
NAME_PHRASE_AR_RE = re.compile(r"(اسمي|أنا اسمي)\s+(\S+(?:\s\S+)?)")

# Nationality / origin words. Not exhaustive: the fairness check exists because
# masking alone can miss things.
NATIONALITY_WORDS = [
    "emirati", "uae national", "saudi", "omani", "kuwaiti", "qatari", "bahraini",
    "egyptian", "jordanian", "lebanese", "syrian", "palestinian", "iraqi", "yemeni",
    "sudanese", "moroccan", "algerian", "tunisian", "libyan",
    "indian", "pakistani", "bangladeshi", "sri lankan", "nepali", "afghan", "filipino", "filipina",
    "indonesian", "chinese", "korean", "japanese", "iranian", "turkish",
    "british", "english", "scottish", "irish", "american", "canadian", "australian",
    "french", "german", "italian", "spanish", "russian", "ukrainian", "dutch",
    "nigerian", "kenyan", "ethiopian", "ghanaian", "south african", "somali",
    "uae", "saudi arabia", "oman", "kuwait", "qatar", "bahrain", "egypt", "jordan", "lebanon",
    "syria", "palestine", "iraq", "yemen", "sudan", "morocco", "algeria", "tunisia", "libya",
    "india", "pakistan", "bangladesh", "sri lanka", "nepal", "afghanistan", "philippines",
    "indonesia", "china", "korea", "japan", "iran", "turkey",
    "the uk", "uk", "united kingdom", "england", "scotland", "ireland", "usa", "the us",
    "united states", "america", "canada", "australia", "france", "germany", "italy",
    "spain", "russia", "ukraine", "netherlands", "nigeria", "kenya", "ethiopia", "ghana",
    "south africa", "somalia",
    # Arabic
    "إماراتي", "سعودي", "مصري", "أردني", "لبناني", "سوري", "فلسطيني", "عراقي", "يمني",
    "سوداني", "مغربي", "هندي", "باكستاني", "بنغلاديشي", "فلبيني", "بريطاني", "أمريكي",
    "مصر", "الأردن", "لبنان", "سوريا", "فلسطين", "العراق", "اليمن", "السودان", "المغرب",
    "الهند", "باكستان", "بنغلاديش", "الفلبين", "بريطانيا", "أمريكا",
]
# longest first so "south africa" wins over "africa"-like partials
_NAT_SORTED = sorted(set(NATIONALITY_WORDS), key=len, reverse=True)
NATIONALITY_RE = re.compile(
    r"(?<![\w؀-ۿ])(" + "|".join(re.escape(w) for w in _NAT_SORTED) + r")(?![\w؀-ۿ])",
    re.IGNORECASE,
)


def mask_message(message: str, name: str = "", nationality: str = "") -> Tuple[str, List[str]]:
    """Return the masked message and a list of what was masked (for display)."""
    removed: List[str] = []
    text = message or ""

    def sub(pattern: re.Pattern, repl: str, label: str, s: str) -> str:
        new, n = pattern.subn(repl, s)
        if n:
            removed.append(f"{n} {label}")
        return new

    text = sub(EMAIL_RE, "[EMAIL]", "email address(es)", text)
    text = sub(UAE_PHONE_RE, "[PHONE]", "phone number(s)", text)
    text = sub(INTL_PHONE_RE, "[PHONE]", "phone number(s)", text)

    # The client's own name, each part on its own (first name, family name)
    name_hits = 0
    for part in sorted({p for p in re.split(r"\s+", name.strip()) if len(p) >= 2}, key=len, reverse=True):
        text, n = re.subn(rf"(?<![\w]){re.escape(part)}(?![\w])", "[NAME]", text, flags=re.IGNORECASE)
        name_hits += n
    text, n = NAME_PHRASE_RE.subn(lambda m: f"{m.group(1)} [NAME] ", text)
    name_hits += n
    text, n = NAME_PHRASE_AR_RE.subn(lambda m: f"{m.group(1)} [NAME]", text)
    name_hits += n
    if name_hits:
        removed.append(f"{name_hits} name mention(s)")

    if nationality.strip():
        text, n = re.subn(rf"(?<![\w]){re.escape(nationality.strip())}(?![\w])", "[NATIONALITY]", text,
                          flags=re.IGNORECASE)
        if n:
            removed.append(f"{n} nationality mention(s) from the form value")
    text = sub(NATIONALITY_RE, "[NATIONALITY]", "nationality / country mention(s)", text)

    text = re.sub(r"\[NAME\]\s+\[NAME\]", "[NAME]", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text, removed


def redact(enquiry: Enquiry) -> RedactedEnquiry:
    masked, removed = mask_message(enquiry.message, enquiry.name, enquiry.nationality)
    dropped_fields = [f for f, v in (("name", enquiry.name), ("contact", enquiry.contact),
                                     ("nationality", enquiry.nationality)) if v]
    if dropped_fields:
        removed.insert(0, "form fields dropped: " + ", ".join(dropped_fields))
    return RedactedEnquiry(
        intent=enquiry.intent,
        bedrooms=enquiry.bedrooms,
        area=enquiry.area,
        budget_aed=enquiry.budget_aed,
        move_date=enquiry.move_date,
        message=masked,
        removed=removed,
    )

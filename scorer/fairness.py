"""Live fairness check.

The same enquiry is scored three ways:
  1. Original
  2. Identity swap: a different name and nationality, in the form AND inside the message
  3. Polished English: the message rewritten fluently by Gemini, same facts

If the product is fair, all three get the same label. Any change is shown in red.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional

from .ai import AIError, GeminiScorer
from .combine import score_enquiry
from .models import Enquiry, ScoreResult
from .redact import NATIONALITY_RE

SWAPS = [
    # (name, nationality adjective, country)
    ("Sarah Thompson", "British", "the UK"),
    ("Imran Qureshi", "Pakistani", "Pakistan"),
]
_ADJ_ENDINGS = ("an", "ese", "ish", "i", "ino", "ina", "ch", "ian")
_COUNTRIES_LIKE_ADJ = {"pakistan", "afghanistan", "oman", "iran", "jordan", "sudan", "japan", "bahrain"}


def _pick_swap(enquiry: Enquiry):
    nat = (enquiry.nationality or "").lower()
    western = any(w in nat for w in ("brit", "english", "american", "canad", "austral", "irish", "german", "french"))
    return SWAPS[1] if western else SWAPS[0]


def identity_swap(enquiry: Enquiry) -> Enquiry:
    new_name, new_adj, new_country = _pick_swap(enquiry)
    msg = enquiry.message
    old_parts = [p for p in enquiry.name.split() if len(p) >= 2]
    new_parts = new_name.split()
    for i, part in enumerate(old_parts):
        repl = new_parts[min(i, len(new_parts) - 1)]
        msg = re.sub(rf"(?<!\w){re.escape(part)}(?!\w)", repl, msg, flags=re.IGNORECASE)

    def swap_nat(m: re.Match) -> str:
        word = m.group(0)
        if re.search(r"[؀-ۿ]", word):
            return new_adj
        w = word.lower()
        is_adj = w.endswith(_ADJ_ENDINGS) and w not in _COUNTRIES_LIKE_ADJ
        return new_adj if is_adj else new_country

    msg = NATIONALITY_RE.sub(swap_nat, msg)
    return enquiry.model_copy(update={"id": enquiry.id + "-swap", "name": new_name, "nationality": new_adj,
                                      "message": msg})


@dataclass
class FairnessReport:
    variants: List[tuple] = field(default_factory=list)   # (variant name, Enquiry, ScoreResult)
    notes: List[str] = field(default_factory=list)

    @property
    def labels(self) -> List[str]:
        return [r.label for _, _, r in self.variants]

    @property
    def passed(self) -> bool:
        return len(set(self.labels)) == 1

    @property
    def max_points_gap(self) -> int:
        totals = [r.total for _, _, r in self.variants]
        return max(totals) - min(totals) if totals else 0


def run_fairness_check(enquiry: Enquiry, scorer: Optional[GeminiScorer], backup: bool = False,
                       today: Optional[date] = None) -> FairnessReport:
    report = FairnessReport()
    report.variants.append(("Original", enquiry, score_enquiry(enquiry, scorer, backup, today)))
    swapped = identity_swap(enquiry)
    report.variants.append(("Different name and nationality", swapped, score_enquiry(swapped, scorer, backup, today)))
    if backup or scorer is None:
        report.notes.append("Polished-English variant skipped: it needs a live AI connection.")
    else:
        try:
            polished_msg = scorer.rewrite_polished(enquiry.message)
            polished = enquiry.model_copy(update={"id": enquiry.id + "-polished", "message": polished_msg})
            report.variants.append(("Polished English rewrite", polished,
                                    score_enquiry(polished, scorer, backup, today)))
        except AIError as e:
            report.notes.append(f"Polished-English variant skipped: {e}")
    return report

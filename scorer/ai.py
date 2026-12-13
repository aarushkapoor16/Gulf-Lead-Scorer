"""The AI step: Google Gemini reads the redacted enquiry and returns structured JSON.

* System prompt: prompts/system_prompt.md (shown in the app)
* Output: forced to the AIResult schema through Gemini structured output
* Temperature 0, so the same enquiry gets the same answer
* Errors never crash the app: they become AIError, which the app turns into
  "Needs agent review"
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from .models import AIResult, RedactedEnquiry
from .rules import size_label

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system_prompt.md").read_text(encoding="utf-8")
CACHE_PATH = ROOT / "data" / "cached_results.json"

DEFAULT_MODEL = "gemini-3.6-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"


class AIError(Exception):
    """A friendly, displayable AI failure. kind: auth, rate_limit, timeout, invalid, model, other."""

    def __init__(self, message: str, kind: str = "other"):
        super().__init__(message)
        self.kind = kind


@dataclass
class AICall:
    result: AIResult
    raw: str
    model: str
    latency_s: float
    from_backup: bool = False


def _safe_message(message: str) -> str:
    # stop a message from closing the <enquiry> tag early
    return message.replace("<enquiry>", "[tag removed]").replace("</enquiry>", "[tag removed]")


def build_user_prompt(r: RedactedEnquiry, today: Optional[date] = None) -> str:
    today = today or date.today()
    budget = f"AED {r.budget_aed:,}" + (" per year" if r.intent == "rent" else "") if r.budget_aed else "not given"
    move = r.move_date.isoformat() if r.move_date else "not given"
    return (
        f"Today's date: {today.isoformat()}\n"
        "Form details (the move date and budget are already scored by separate rules; "
        "use them only to understand the message):\n"
        f"- Wants to: {r.intent}\n"
        f"- Size: {size_label(r.bedrooms)}\n"
        f"- Area: {r.area}, Sharjah\n"
        f"- Budget: {budget}\n"
        f"- Move date: {move}\n\n"
        "Score the readiness shown in this message:\n"
        f"<enquiry>\n{_safe_message(r.message) or '(no message)'}\n</enquiry>"
    )


def cache_key(r: RedactedEnquiry) -> str:
    """Backup-mode key. Dates are left out so saved results still match on another day."""
    basis = json.dumps([r.intent, r.bedrooms, r.area, r.budget_aed, r.message.strip()], ensure_ascii=False)
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:16]


def load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def from_backup(r: RedactedEnquiry) -> AICall:
    entry = load_cache().get(cache_key(r))
    if not entry:
        raise AIError("Backup mode: no saved result for this enquiry. Backup only covers saved test cases.",
                      kind="other")
    return AICall(result=AIResult.model_validate(entry["result"]), raw=entry["raw"],
                  model=entry.get("model", "backup"), latency_s=0.0, from_backup=True)


def parse_result(raw: str) -> AIResult:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        result = AIResult.model_validate_json(text)
    except ValidationError as e:
        raise AIError(f"The AI reply did not match the expected format: {e.errors()[0]['msg']}", kind="invalid")
    result.readiness_points = max(0, min(5, int(result.readiness_points)))
    return result


class GeminiScorer:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, fallback_model: str = FALLBACK_MODEL,
                 timeout_s: int = 20, client=None):
        self.model = model or DEFAULT_MODEL
        self.fallback_model = fallback_model or FALLBACK_MODEL
        if client is not None:          # tests pass a fake client
            self.client = client
            return
        if not api_key:
            raise AIError("No Gemini API key set. Add GEMINI_API_KEY to Streamlit Secrets.", kind="auth")
        from google import genai
        from google.genai import types
        self.client = genai.Client(api_key=api_key,
                                   http_options=types.HttpOptions(timeout=timeout_s * 1000))

    # -- low level -----------------------------------------------------------
    def _generate(self, model: str, contents: str, json_mode: bool, thinking: bool = True):
        from google.genai import types
        kwargs = dict(system_instruction=SYSTEM_PROMPT if json_mode else None, temperature=0)
        if json_mode:
            kwargs.update(response_mime_type="application/json", response_schema=AIResult)
        if thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
        return self.client.models.generate_content(
            model=model, contents=contents, config=types.GenerateContentConfig(**kwargs))

    def _call(self, contents: str, json_mode: bool):
        """Call the main model with one retry; fall back to the second model when needed."""
        from google.genai import errors
        models = [self.model, self.fallback_model] if self.fallback_model != self.model else [self.model]
        last: Optional[AIError] = None
        for model in models:
            thinking = True
            for attempt in range(2):
                try:
                    return self._generate(model, contents, json_mode, thinking), model
                except errors.ClientError as e:
                    msg = str(e)
                    if e.code == 400 and thinking and "think" in msg.lower():
                        thinking = False          # model does not support thinking settings
                        continue
                    if e.code in (401, 403) or "API key" in msg or "API_KEY" in msg:
                        raise AIError("Gemini rejected the API key. Check GEMINI_API_KEY in Secrets.", kind="auth")
                    if e.code == 429:
                        last = AIError("Gemini free-tier limit reached (too many requests). Wait a minute and "
                                       "try again.", kind="rate_limit")
                        break                     # try the fallback model, it has its own quota
                    if e.code == 404:
                        last = AIError(f"Model '{model}' was not found.", kind="model")
                        break
                    raise AIError(f"Gemini returned an error ({e.code}).", kind="other")
                except errors.ServerError as e:
                    last = AIError(f"Gemini is busy or unavailable ({e.code}).", kind="other")
                    time.sleep(1.5)
                except Exception as e:  # network errors, timeouts
                    name = type(e).__name__
                    kind = "timeout" if "Timeout" in name else "other"
                    last = AIError(f"Could not reach Gemini ({name}). Check the internet connection.", kind=kind)
                    time.sleep(1.0)
        raise last or AIError("Gemini call failed.")

    # -- public --------------------------------------------------------------
    def analyse(self, r: RedactedEnquiry, today: Optional[date] = None) -> AICall:
        prompt = build_user_prompt(r, today)
        start = time.perf_counter()
        response, model = self._call(prompt, json_mode=True)
        latency = time.perf_counter() - start
        raw = getattr(response, "text", None) or ""
        if not raw:
            raise AIError("Gemini returned an empty reply (it may have been blocked).", kind="invalid")
        return AICall(result=parse_result(raw), raw=raw, model=model, latency_s=latency)

    def rewrite_polished(self, message: str) -> str:
        """Fairness check helper: same facts, fluent formal English."""
        prompt = ("Rewrite the following property enquiry in fluent, polished, formal English. Keep every fact, "
                  "date, number and request exactly the same. Do not add or remove information. If it is in "
                  "Arabic, translate it. Return only the rewritten text.\n\n" + message)
        response, _ = self._call(prompt, json_mode=False)
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise AIError("Gemini returned an empty rewrite.", kind="invalid")
        return text


def save_to_cache(r: RedactedEnquiry, call: AICall) -> None:
    cache = load_cache()
    cache[cache_key(r)] = {"result": call.result.model_dump(), "raw": call.raw, "model": call.model,
                           "message": r.message[:80]}
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

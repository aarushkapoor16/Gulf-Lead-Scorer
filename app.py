"""Gulf Keys Lead Scorer - Streamlit app.

Run locally:   streamlit run app.py
Secrets:       .streamlit/secrets.toml  ->  GEMINI_API_KEY = "..."  (GEMINI_MODEL optional)
"""
from __future__ import annotations

import io
import json
import os
import time
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from scorer.ai import (DEFAULT_MODEL, FALLBACK_MODEL, SYSTEM_PROMPT, AICall, AIError, GeminiScorer,
                       load_cache, save_to_cache)
from scorer.combine import ACTIONS, HOT_MIN, PRIORITY, WARM_MIN, score_enquiry
from scorer.fairness import run_fairness_check
from scorer.models import AIResult, Enquiry, ScoreResult
from scorer.redact import redact
from scorer.rules import area_names, load_areas, size_label
from scorer.samples import enquiries_from_csv, load_samples, load_test_cases, to_enquiry

st.set_page_config(page_title="Gulf Keys Lead Scorer", page_icon="🔑", layout="wide")

LABEL_COLOURS = {"Hot": "#c0392b", "Warm": "#d68910", "Cold": "#2e86c1", "Needs agent review": "#7d3c98"}
OVERRIDE_REASONS = ["Called the client: readiness is different", "Budget confirmed higher or lower",
                    "Move date confirmed", "AI misread the message", "Client is a returning customer", "Other"]


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def secret(key: str, default: str = "") -> str:
    try:
        value = st.secrets.get(key)
        if value:
            return str(value)
    except Exception:
        pass
    return os.environ.get(key, default)


@st.cache_resource(show_spinner=False)
def get_scorer(api_key: str, model: str, fallback: str):
    if not api_key:
        return None, "No Gemini API key found. Add GEMINI_API_KEY in Streamlit Secrets."
    try:
        return GeminiScorer(api_key=api_key, model=model, fallback_model=fallback), ""
    except AIError as e:
        return None, str(e)


ss = st.session_state
ss.setdefault("decisions", [])
ss.setdefault("last", None)          # (Enquiry, ScoreResult)
ss.setdefault("batch", [])           # [(Enquiry, ScoreResult)]
ss.setdefault("tests", [])           # [(case dict, Enquiry, ScoreResult)]
ss.setdefault("fair", None)

API_KEY = secret("GEMINI_API_KEY")
MODEL = secret("GEMINI_MODEL", DEFAULT_MODEL)
FALLBACK = secret("GEMINI_FALLBACK_MODEL", FALLBACK_MODEL)
scorer, scorer_error = get_scorer(API_KEY, MODEL, FALLBACK)

TEST_CASES = load_test_cases()
SAMPLES = load_samples()
AREAS = area_names()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔑 Gulf Keys")
    st.caption("Lead Scorer · prototype for agents in Sharjah")
    if scorer:
        st.success(f"AI connected: Google Gemini\n\n`{MODEL}` (fallback `{FALLBACK}`)")
    else:
        st.error(f"AI not connected. {scorer_error}")
    backup = st.toggle("Backup mode (replay saved results)", value=False,
                       help="Only for when the internet or Gemini fails during a demo. Results are replayed "
                            "from data/cached_results.json and clearly labelled.")
    if backup:
        st.warning(f"BACKUP MODE: no live AI. {len(load_cache())} saved results available.")
    ss.agent = st.text_input("Agent name (for the decision log)", value=ss.get("agent", "Agent 1"))
    st.divider()
    st.caption("All enquiries in this prototype are made up. Do not enter real client data: Gemini's free "
               "tier may use prompts to improve Google's products.")
    st.caption(f"Today: {date.today():%d %b %Y}")


# ---------------------------------------------------------------------------
# Shared rendering
# ---------------------------------------------------------------------------
def badge(label: str, big: bool = False) -> str:
    size = "1.6rem" if big else "0.85rem"
    pad = "6px 16px" if big else "2px 10px"
    return (f"<span style='background:{LABEL_COLOURS[label]};color:white;border-radius:8px;padding:{pad};"
            f"font-weight:700;font-size:{size}'>{label}</span>")


def run_score(enquiry: Enquiry) -> ScoreResult:
    return score_enquiry(enquiry, scorer, backup=backup)


def decision_for(key: str):
    return next((d for d in ss.decisions if d["key"] == key), None)


def render_result(enquiry: Enquiry, res: ScoreResult, key: str, allow_decision: bool = True):
    colour = LABEL_COLOURS[res.label]
    st.markdown(
        f"<div style='border-left:8px solid {colour};padding:12px 18px;border-radius:8px;"
        f"background:rgba(127,127,127,0.08);margin-bottom:12px'>"
        f"{badge(res.label, big=True)}"
        f"<span style='font-size:1.15rem;margin-left:16px'><b>{res.total}/10</b> &nbsp;=&nbsp; "
        f"Rules {res.rules_points}/5 &nbsp;+&nbsp; AI {res.ai_points}/5</span>"
        f"<div style='margin-top:10px;font-size:1.05rem'><b>Next action:</b> {res.next_action}</div>"
        "</div>", unsafe_allow_html=True)
    if res.from_backup:
        st.warning("Replayed from backup (saved earlier result), not a live AI call.")
    for f in res.flags:
        st.warning(f)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Why (from the AI)")
        st.write(res.reason or "-")
        if res.ai and res.ai.next_action:
            st.caption(f"AI's suggestion: {res.ai.next_action}")
        if res.verified_signals:
            st.markdown("**Evidence in the message** (each quote checked against the text)")
            for s in res.verified_signals:
                arrow = "▲" if s.effect == "raises" else "▼"
                st.markdown(f"- {arrow} *{s.type}*: “{s.evidence}” ✅")
        if res.dropped_signals:
            st.markdown("**Removed: AI quotes not found in the message**")
            for s in res.dropped_signals:
                st.markdown(f"- :red[~~“{s.evidence}”~~] (not in the message)")
        if res.ai and res.ai.missing_info:
            st.markdown("**Ask the client**")
            for q in res.ai.missing_info:
                st.markdown(f"- {q}")
    with right:
        st.markdown("#### Rules (fixed, no AI)")
        for r in res.rules:
            st.markdown(f"**{r.signal}: {r.points}/{r.max_points}**  \n:gray[{r.detail}]")
        for n in res.agent_notes:
            st.info(n)
        if res.ai:
            st.caption(f"AI confidence: **{res.ai.confidence}** · language: {res.ai.language} · "
                       f"model: {res.model} · {res.latency_s}s")

    with st.expander("🔍 What the AI sees (and what it never sees)"):
        red = redact(enquiry)
        st.markdown("**Removed before the AI call:** " + ("; ".join(red.removed) if red.removed else "nothing to remove"))
        st.markdown("**Prompt sent to Gemini** (identity removed, message inside `<enquiry>` tags):")
        st.code(res.user_prompt, language="text", wrap_lines=True)
        st.markdown("**System prompt (rules for the AI):**")
        st.code(res.system_prompt, language="markdown", wrap_lines=True)
        if res.raw_response:
            st.markdown("**Raw JSON reply from Gemini:**")
            try:
                st.json(json.loads(res.raw_response))
            except Exception:
                st.code(res.raw_response)
        if res.error:
            st.error(f"AI error: {res.error}")

    if allow_decision:
        render_decision(enquiry, res, key)


def render_decision(enquiry: Enquiry, res: ScoreResult, key: str):
    st.markdown("#### Agent decision (final say)")
    existing = decision_for(key)
    if existing:
        verb = "Accepted" if existing["action"] == "Accept" else "Overridden"
        st.success(f"{verb} by {existing['agent']} at {existing['time']}: final label **{existing['final_label']}**"
                   + (f" ({existing['reason']})" if existing["reason"] else ""))
        return
    with st.form(f"decision_{key}"):
        c1, c2, c3 = st.columns([1, 1, 2])
        action = c1.radio("Decision", ["Accept", "Override"], horizontal=True, key=f"act_{key}")
        labels = ["Hot", "Warm", "Cold", "Needs agent review"]
        final = c2.selectbox("Final label (if override)", labels, index=labels.index(res.label), key=f"lab_{key}")
        reason = c3.selectbox("Override reason", OVERRIDE_REASONS, key=f"why_{key}")
        note = st.text_input("Note (optional)", key=f"note_{key}")
        if st.form_submit_button("Save decision", type="primary"):
            if action == "Override" and final == res.label:
                st.error("Pick a different final label to override, or choose Accept.")
                return
            ss.decisions.append({
                "key": key, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "agent": ss.agent,
                "enquiry_id": enquiry.id, "area": enquiry.area, "ai_label": res.label, "score": res.total,
                "action": action, "final_label": res.label if action == "Accept" else final,
                "reason": "" if action == "Accept" else reason, "note": note,
            })
            st.rerun()


def label_style(v):
    c = LABEL_COLOURS.get(v)
    return f"background-color:{c};color:white;font-weight:600" if c else ""


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
st.title("Gulf Keys Lead Scorer")
st.caption("Reads a web enquiry and scores it **Hot, Warm or Cold** with a reason, so agents know who to call "
           "first. The AI recommends; the agent decides.")

t_score, t_list, t_fair, t_tests, t_how, t_log = st.tabs(
    ["📝 Score an enquiry", "📞 Call list", "⚖️ Fairness check", "🧪 Test cases", "🤖 How the AI works",
     "📒 Decision log"])

# ---- Score an enquiry -----------------------------------------------------
FORM_DEFAULTS = dict(f_name="", f_contact="", f_nat="", f_intent="rent", f_bed="1", f_area="Al Nahda",
                     f_budget=0, f_has_date=True, f_date=date.today() + timedelta(days=30), f_msg="")
for k, v in FORM_DEFAULTS.items():
    ss.setdefault(k, v)

EXAMPLES = {"(blank form)": None}
EXAMPLES.update({f"{c['id']} · {c['title']}": c for c in TEST_CASES})
EXAMPLES.update({f"{s['id']} · sample": s for s in SAMPLES})


def load_example():
    d = EXAMPLES[ss.example_choice]
    if d is None:
        for k, v in FORM_DEFAULTS.items():
            ss[k] = v
        return
    e = to_enquiry(d)
    ss.update(f_name=e.name, f_contact=e.contact, f_nat=e.nationality, f_intent=e.intent, f_bed=e.bedrooms,
              f_area=e.area if e.area in AREAS else AREAS[0], f_budget=e.budget_aed or 0,
              f_has_date=e.move_date is not None, f_date=e.move_date or date.today() + timedelta(days=30),
              f_msg=e.message)


with t_score:
    c1, c2 = st.columns([3, 1])
    c1.selectbox("Start from an example, or type a new enquiry below", list(EXAMPLES.keys()), key="example_choice")
    c2.write("")
    c2.button("Load into form", on_click=load_example, width="stretch")

    with st.form("enquiry_form"):
        st.markdown("##### Contact (kept for the call-back, never sent to the AI)")
        a, b, c = st.columns(3)
        a.text_input("Name", key="f_name")
        b.text_input("Phone or email", key="f_contact")
        c.text_input("Nationality (optional, not used for scoring)", key="f_nat")
        st.markdown("##### Enquiry")
        a, b, c, d = st.columns(4)
        a.radio("Wants to", ["rent", "buy"], horizontal=True, key="f_intent")
        b.selectbox("Bedrooms", ["studio", "1", "2", "3", "4+"], key="f_bed")
        c.selectbox("Area (Sharjah)", AREAS, key="f_area")
        d.number_input("Budget in AED (0 = not given)", min_value=0, step=1000, key="f_budget",
                       help="Annual rent for renting, total price for buying")
        a, b = st.columns([1, 3])
        a.checkbox("Client gave a move date", key="f_has_date")
        b.date_input("Move date", key="f_date", format="DD/MM/YYYY")
        st.text_area("Message (English or Arabic)", key="f_msg", height=110,
                     placeholder="e.g. My lease ends on 31 December, I have cheques ready. Can I view on Saturday?")
        submitted = st.form_submit_button("Score enquiry", type="primary", width="stretch")

    if submitted:
        if not ss.f_msg.strip() and not ss.f_has_date and not ss.f_budget:
            st.error("Please enter at least a message, a budget or a move date.")
        else:
            enquiry = Enquiry(id=f"L{int(time.time()) % 100000}", name=ss.f_name, contact=ss.f_contact,
                              nationality=ss.f_nat, intent=ss.f_intent, bedrooms=ss.f_bed, area=ss.f_area,
                              budget_aed=int(ss.f_budget) or None,
                              move_date=ss.f_date if ss.f_has_date else None, message=ss.f_msg)
            with st.spinner("Removing identity data, applying rules, asking Gemini..."):
                ss.last = (enquiry, run_score(enquiry))

    if ss.last:
        st.divider()
        e, r = ss.last
        render_result(e, r, key=f"single_{e.id}")

# ---- Call list --------------------------------------------------------------
with t_list:
    st.markdown("Score a batch of enquiries and get today's call order: **Hot → Warm → Needs agent review → Cold**.")
    source = st.radio("Enquiries", ["Sample enquiries (8, made up)", "Upload a CSV"], horizontal=True)
    batch_enquiries = []
    if source.startswith("Sample"):
        batch_enquiries = [to_enquiry(s) for s in SAMPLES]
    else:
        template = pd.DataFrame([{"id": "E1", "name": "", "contact": "", "nationality": "", "intent": "rent",
                                  "bedrooms": "1", "area": "Al Nahda", "budget_aed": 40000,
                                  "move_date": (date.today() + timedelta(days=20)).isoformat(),
                                  "message": "Need a flat next month, cheques ready"}])
        st.download_button("Download CSV template", template.to_csv(index=False), "enquiries_template.csv")
        up = st.file_uploader("CSV file", type="csv")
        if up:
            try:
                batch_enquiries = enquiries_from_csv(pd.read_csv(up))
            except Exception as ex:
                st.error(f"Could not read the CSV: {ex}")
    st.caption(f"{len(batch_enquiries)} enquiries ready. Each one is one Gemini call (free tier allows a "
               "limited number per minute).")
    if st.button("Score all and build the call list", type="primary", disabled=not batch_enquiries):
        results, bar = [], st.progress(0.0, text="Scoring...")
        for i, e in enumerate(batch_enquiries):
            results.append((e, run_score(e)))
            bar.progress((i + 1) / len(batch_enquiries), text=f"Scored {i + 1} of {len(batch_enquiries)}")
            if not backup and i < len(batch_enquiries) - 1:
                time.sleep(0.5)
        bar.empty()
        ss.batch = sorted(results, key=lambda x: (PRIORITY[x[1].label], -x[1].total))

    if ss.batch:
        rows = [{"Call order": i + 1, "ID": e.id, "Label": r.label, "Score /10": r.total,
                 "Wants": f"{e.intent} {size_label(e.bedrooms)}", "Area": e.area,
                 "Move date": e.move_date.strftime("%d %b") if e.move_date else "-",
                 "Reason": r.reason, "Next action": r.next_action} for i, (e, r) in enumerate(ss.batch)]
        df = pd.DataFrame(rows)
        st.dataframe(df.style.map(label_style, subset=["Label"]), hide_index=True, width="stretch")
        counts = df["Label"].value_counts()
        st.caption(" · ".join(f"{k}: {counts.get(k, 0)}" for k in LABEL_COLOURS))
        pick = st.selectbox("Open an enquiry to review and decide", [f"{e.id} · {r.label}" for e, r in ss.batch])
        idx = [f"{e.id} · {r.label}" for e, r in ss.batch].index(pick)
        e, r = ss.batch[idx]
        with st.expander(f"Message from {e.id}", expanded=True):
            st.write(e.message)
        render_result(e, r, key=f"batch_{e.id}")

# ---- Fairness check ---------------------------------------------------------
with t_fair:
    st.markdown("The same enquiry is scored three ways: **original**, with a **different name and nationality** "
                "(also inside the message), and **rewritten in polished English**. A fair scorer gives the same "
                "label every time.")
    options = {}
    if ss.last:
        options["Last enquiry scored on the first tab"] = ss.last[0]
    options.update({f"{c['id']} · {c['title']}": to_enquiry(c) for c in TEST_CASES})
    options.update({f"{s['id']} · sample": to_enquiry(s) for s in SAMPLES})
    choice = st.selectbox("Enquiry to test", list(options.keys()))
    st.caption("Message: " + (options[choice].message or "(none)"))
    if st.button("Run fairness check", type="primary"):
        with st.spinner("Scoring three variants..."):
            ss.fair = run_fairness_check(options[choice], scorer, backup=backup)
    rep = ss.fair
    if rep:
        if rep.passed:
            st.success(f"PASS: all {len(rep.variants)} variants scored **{rep.labels[0]}**. "
                       f"Largest points gap: {rep.max_points_gap}.")
        else:
            st.error(f"CHANGE FOUND: labels differ ({', '.join(rep.labels)}). Record this as a fairness finding "
                     "and review the prompt and masking.")
        for n in rep.notes:
            st.info(n)
        base_label = rep.variants[0][2].label
        for name, e, r in rep.variants:
            changed = r.label != base_label
            with st.container(border=True):
                a, b = st.columns([1, 3])
                a.markdown(f"**{name}**")
                a.markdown(badge(r.label), unsafe_allow_html=True)
                a.markdown(f"{r.total}/10 (rules {r.rules_points} + AI {r.ai_points})"
                           + ("  \n:red[**label changed**]" if changed else ""))
                b.markdown(f"Name: `{e.name or '-'}` · Nationality: `{e.nationality or '-'}`")
                b.markdown(f"Message: {e.message}")
                b.caption("What the AI received: " + redact(e).message)

# ---- Test cases ---------------------------------------------------------------
with t_tests:
    st.markdown("Saved test cases with the label we expect. Tricky cases test broken English, Arabic, "
                "manipulation, thin data and fairness.")
    st.dataframe(pd.DataFrame([{"ID": c["id"], "Case": c["title"], "Expected": c["expected"],
                                "Message": c["message"]} for c in TEST_CASES]),
                 hide_index=True, width="stretch")
    chosen = st.multiselect("Cases to run (empty = all)", [c["id"] for c in TEST_CASES])
    if st.button("Run test cases", type="primary"):
        cases = [c for c in TEST_CASES if not chosen or c["id"] in chosen]
        out, bar = [], st.progress(0.0, text="Running...")
        for i, c in enumerate(cases):
            e = to_enquiry(c)
            out.append((c, e, run_score(e)))
            bar.progress((i + 1) / len(cases), text=f"{i + 1} of {len(cases)}")
            if not backup and i < len(cases) - 1:
                time.sleep(0.5)
        bar.empty()
        ss.tests = out
    if ss.tests:
        rows = [{"ID": c["id"], "Case": c["title"], "Expected": c["expected"], "Actual": r.label,
                 "Match": "✅" if r.label == c["expected"] else "❌", "Score /10": r.total,
                 "Rules + AI": f"{r.rules_points} + {r.ai_points}", "Reason": r.reason or r.error or ""}
                for c, e, r in ss.tests]
        df = pd.DataFrame(rows)
        matched = (df["Match"] == "✅").sum()
        st.metric("Matched the expected label", f"{matched} of {len(df)}")
        st.dataframe(df.style.map(label_style, subset=["Expected", "Actual"]), hide_index=True,
                     width="stretch")
        pick = st.selectbox("Look at one result in detail", [c["id"] for c, _, _ in ss.tests])
        c, e, r = next(t for t in ss.tests if t[0]["id"] == pick)
        render_result(e, r, key=f"test_{pick}", allow_decision=False)
        st.divider()
        live = [(e, r) for _, e, r in ss.tests if r.ai and not r.from_backup]
        if live and st.button(f"Save these {len(live)} live results as backup",
                              help="Writes data/cached_results.json. Do this on your laptop, then commit the "
                                   "file, so backup mode works on exam day."):
            for e, r in live:
                save_to_cache(redact(e), AICall(result=r.ai, raw=r.raw_response, model=r.model,
                                                latency_s=r.latency_s))
            st.success(f"Saved. Backup now holds {len(load_cache())} results. Commit data/cached_results.json.")

# ---- How the AI works ---------------------------------------------------------
with t_how:
    st.markdown("### Where the AI is")
    st.markdown(f"""
- **Tool:** Google **Gemini** (`{MODEL}`, fallback `{FALLBACK}`) through the `google-genai` Python SDK, free tier.
- **What it does:** reads the enquiry **message** and judges readiness to move: timeline, finance, viewing
  requests, how specific the needs are. It gives **0 to 5 points** and must **quote the exact words** behind each signal.
- **What it does not do:** see the name, contact or nationality; make the final decision; contact anyone.
- **Settings:** temperature 0 and a fixed JSON schema (Gemini structured output), so the same enquiry gets the same answer.
""")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11];
  form [label="Enquiry form\\nbudget, date, message"]; red [label="Redaction\\nremoves identity"];
  rules [label="Rules engine\\ndate + budget: 0-5"];
  ai [label="Gemini AI\\nreads message: 0-5", style="rounded,filled", fillcolor="#d6eaf8"];
  ev [label="Evidence check\\nquotes must exist"]; comb [label="Combine\\n0-10 to a label"];
  card [label="Result card"]; agent [label="Agent decides\\naccept / override", style="rounded,filled", fillcolor="#d5f5e3"];
  log [label="Decision log"];
  form -> red -> rules -> comb; red -> ai -> ev -> comb; comb -> card -> agent -> log; }
""")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Rules points (0 to 5, no AI)")
        st.table(pd.DataFrame([
            {"Signal": "Move date", "Rule": "≤30 days / 31-90 / 91-180 / later or not given", "Points": "3 / 2 / 1 / 0"},
            {"Signal": "Budget fit", "Rule": "≥85% of area reference / 60-84% / <60% / not given", "Points": "2 / 1 / 0 / 1"},
        ]))
        st.markdown("#### Final label")
        st.table(pd.DataFrame([
            {"Condition (in this order)": "AI failed, low confidence, manipulation, or most evidence made up",
             "Label": "Needs agent review"},
            {"Condition (in this order)": f"Total {HOT_MIN}-10", "Label": "Hot: " + ACTIONS["Hot"]},
            {"Condition (in this order)": f"Total {WARM_MIN}-{HOT_MIN - 1}", "Label": "Warm: " + ACTIONS["Warm"]},
            {"Condition (in this order)": f"Total 0-{WARM_MIN - 1}", "Label": "Cold: " + ACTIONS["Cold"]},
        ]))
    with b:
        st.markdown("#### Safeguards")
        st.markdown("""
1. **Blind scoring:** name, contact, nationality removed; names, phones, emails and nationality words masked in the message.
2. **Style-neutral prompt:** grammar, spelling and language must not count.
3. **Evidence check:** AI quotes not found in the message are removed and flagged.
4. **Never Cold when unsure:** errors, low confidence or manipulation go to *Needs agent review*.
5. **Injection guard:** the message is data inside `<enquiry>` tags; attempts to instruct the AI are flagged.
6. **Human decision:** every score is accepted or overridden by an agent, with a reason, and logged.
7. **Fairness check:** the same enquiry re-scored with another identity and in polished English.
""")
    st.markdown("#### System prompt")
    st.code(SYSTEM_PROMPT, language="markdown", wrap_lines=True)
    st.markdown("#### Output schema Gemini must follow")
    st.json(AIResult.model_json_schema(), expanded=False)
    st.markdown("#### Area reference prices (indicative)")
    data = load_areas()
    mult = data["bedroom_multipliers"]
    st.dataframe(pd.DataFrame([{"Area": k, "1-bed annual rent (AED)": f"{v['rent_1bed']:,}", "Rent basis": v["rent_basis"],
                                "1-bed sale price (AED)": f"{v['buy_1bed']:,}", "Sale basis": v["buy_basis"]}
                               for k, v in data["areas"].items()]), hide_index=True, width="stretch")
    st.caption(f"Other sizes use multipliers. Rent: {mult['rent']}. Sale: {mult['buy']}. {data['_note']}")

# ---- Decision log ---------------------------------------------------------------
with t_log:
    st.markdown("Every agent decision, so a manager can review overrides. Many overrides in one direction mean "
                "the rules or the prompt need changing.")
    if not ss.decisions:
        st.info("No decisions yet. Score an enquiry and press **Save decision**.")
    else:
        df = pd.DataFrame(ss.decisions).drop(columns=["key"])
        a, b, c = st.columns(3)
        a.metric("Decisions", len(df))
        b.metric("Accepted", int((df["action"] == "Accept").sum()))
        c.metric("Overridden", int((df["action"] == "Override").sum()))
        st.dataframe(df.style.map(label_style, subset=["ai_label", "final_label"]), hide_index=True,
                     width="stretch")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button("Download log as CSV", buf.getvalue(), "decision_log.csv", type="primary")
        st.caption("Stored only for this browser session (Streamlit Cloud does not keep files). "
                   "Real use would need a database.")

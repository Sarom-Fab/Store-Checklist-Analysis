from __future__ import annotations

import json
from typing import Any

import pandas as pd
from openai import OpenAI

from .config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL
from .metrics import (
    overall_kpis,
    person_kpis,
    breakdown,
    checklist_compliance_by_person,
    top_text_values,
    store_issues,
)
from .normalize import is_meaningful_value


def _client() -> OpenAI:
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)


def _chat(messages, max_tokens=700, temperature=0.2):
    client = _client()
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    choice = resp.choices[0]
    content = (choice.message.content or "").strip()
    finish = getattr(choice, "finish_reason", None)
    # If model hit token limit, ask for a tight continuation once (short).
    if finish == "length" and content:
        messages2 = list(messages) + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": "Continue briefly (max 3 bullets). Do not repeat."},
        ]
        resp2 = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages2,
            temperature=temperature,
            max_tokens=180,
        )
        content2 = (resp2.choices[0].message.content or "").strip()
        if content2:
            content = content + "\n" + content2
    return content or "(no response)"


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "(no rows)"
    d = df.head(max_rows).copy()
    # stringify
    for c in d.columns:
        d[c] = d[c].astype(str).str.slice(0, 120)
    try:
        return d.to_markdown(index=False)
    except Exception:
        # fallback when tabulate isn't installed
        header = "| " + " | ".join(map(str, d.columns)) + " |"
        sep = "| " + " | ".join(["---"] * len(d.columns)) + " |"
        rows = ["| " + " | ".join(map(str, row)) + " |" for row in d.values.tolist()]
        return "\n".join([header, sep] + rows)


def build_context(df: pd.DataFrame, question: str, person: str | None = None) -> str:
    """Build a compact, question-relevant data context for the LLM."""
    d = df.copy()
    parts = []
    # overall
    k = overall_kpis(d)
    parts.append("## Overall KPIs (current filtered dataset)\n" + json.dumps(k, indent=2, default=str))

    # per-person table
    pk = person_kpis(d)
    if not pk.empty:
        parts.append("## Per-person KPIs\n" + _df_to_markdown(pk, max_rows=40))

    # checklist compliance
    comp = checklist_compliance_by_person(d)
    if not comp.empty:
        parts.append("## Per-person checklist compliance (%)\n" + _df_to_markdown(comp, max_rows=40))

    # if question mentions a person name, include that person's rows
    qlow = question.lower()
    matched_person = person
    if not matched_person and "person" in d.columns:
        for p in d["person"].dropna().unique():
            if str(p).strip() and str(p).strip().lower() in qlow:
                matched_person = str(p).strip()
                break
    if matched_person and matched_person != "All" and "person" in d.columns:
        p_df = d[d["person"].str.lower() == matched_person.lower()].copy()
        if not p_df.empty:
            # show recent visits (key columns)
            cols = [c for c in [
                "Timestamp", "person", "Store name", "Area", "Zone",
                "payment_status_norm", "checklist_completion_pct",
                "Does the store have Sarom display?", "Store commitment received.",
                "Explained current incentive/discount scheme",
                "Proposed higher bedsheet/fabric order target",
                "Notes — payment status or issues",
                "Notes — competitor product, price, and fabric details",
                "Notes — proposed target and customer commitment",
                "Notes — collection name and feedback",
                "What is competitor's fast-moving collection?",
                "Which is Sarom's similar product compared with competitor's product.",
                "Did you explain?",
            ] if c in p_df.columns]
            parts.append(f"## Rows for person: {matched_person} (most recent first, up to 20)\n" + _df_to_markdown(p_df[cols].head(20), max_rows=20))

    # if question mentions a store, include those rows
    if "Store name" in d.columns:
        for store in d["Store name"].dropna().unique():
            s = str(store).strip()
            if len(s) >= 3 and s.lower() in qlow:
                s_df = d[d["Store name"].str.lower() == s.lower()]
                cols = [c for c in ["Timestamp","person","Store name","Area","Zone","payment_status_norm","checklist_completion_pct","Notes — payment status or issues","Notes — proposed target and customer commitment"] if c in s_df.columns]
                parts.append(f"## Rows for store: {s}\n" + _df_to_markdown(s_df[cols].head(20), max_rows=20))
                break

    # breakdowns helpful for common questions
    if any(w in qlow for w in ["zone", "area", "region"]):
        if "Zone" in d.columns:
            parts.append("## By Zone\n" + _df_to_markdown(breakdown(d, "Zone"), 20))
        if "Area" in d.columns:
            parts.append("## By Area\n" + _df_to_markdown(breakdown(d, "Area"), 20))
    if any(w in qlow for w in ["block", "payment", "issue"]):
        iss = store_issues(d)
        if not iss.empty:
            parts.append("## Payment issues / blocked / notes\n" + _df_to_markdown(iss, 25))
    if any(w in qlow for w in ["competitor", "collection", "product"]):
        for col in ["What is competitor's fast-moving collection?", "Which new collection reached the collection recently?", "Competitor Analysis in Bedding"]:
            tv = top_text_values(d, col, 15)
            if not tv.empty:
                parts.append(f"## Top values: {col}\n" + _df_to_markdown(tv, 15))

    # cap context size
    ctx = "\n\n".join(parts)
    if len(ctx) > 18000:
        ctx = ctx[:18000] + "\n\n...(context truncated)..."
    return ctx


SYSTEM_PROMPT = """You are a store-visit checklist analyst for SAROM (bedding/home-furnishing). 
Goal: help the manager review each marketing person's store visits and understand each customer.

Rules:
- Use ONLY the data in context. Do not invent.
- Do NOT repeat the KPI table or dump raw numbers. Interpret what the numbers mean.
- Be brief, specific, and actionable. Max ~180-220 words unless the user asks for detail.
- Use short bullets. No long intro.
- Focus on: checklist discipline, note quality (specific vs vague/NA), follow-through (scheme explained, target proposed, savings shown, commitment, display), customer needs (competitor/price/fabric gaps, payment blocks, refill/OOS), and coaching.
- When judging notes: "na/n/a/blank/very short" = poor; mentions product+price/fabric/qty/commitment/date = good.
- When asked "what did X answer", report actual recorded values briefly.
"""


def answer_question(df: pd.DataFrame, question: str, person: str | None = None, chat_history: list[dict] | None = None) -> str:
    if not GROQ_API_KEY:
        return (
            "GROQ_API_KEY is not set. Add it to .env (local) or to deployment Secrets (GROQ_API_KEY=...) and restart/redeploy. "
            "The dashboard/metrics still work without it; only the AI Q&A/summary needs the key."
        )
    context = build_context(df, question, person=person)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for m in chat_history[-4:]:
            messages.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    user_msg = (
        f"DATA CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\n"
        "Answer in brief. Interpret the data (don't repeat KPIs). "
        "Give: what it means, what is missing/weak, and 2-3 actions. Use bullets."
    )
    messages.append({"role": "user", "content": user_msg})
    try:
        return _chat(messages, max_tokens=700, temperature=0.2)
    except Exception as e:
        return f"Could not generate answer ({e}). Check GROQ_API_KEY/model and try again."


def generate_person_summary(df: pd.DataFrame, person: str) -> str:
    """Generate a grounded behaviour/performance summary for one person."""
    if not GROQ_API_KEY:
        return "GROQ_API_KEY not set — add it to .env (local) or deployment Secrets to generate AI summaries."
    p_df = df[df["person"] == person].copy() if "person" in df.columns else df.iloc[0:0].copy()
    if p_df.empty:
        return f"No data found for person: {person}"

    k = overall_kpis(p_df)
    comp = checklist_compliance_by_person(p_df)

    # note quality signal (small, helps judge "small answers / na" vs useful detail)
    note_cols = [c for c in [
        "Notes — competitor product, price, and fabric details",
        "Notes — proposed target and customer commitment",
        "Notes — collection name and feedback",
        "Notes — payment status or issues",
        "Did you explain?",
    ] if c in p_df.columns]
    note_examples = []
    missing_notes = 0
    for c in note_cols:
        vals = p_df[c].fillna("").astype(str).str.strip()
        blankish = vals.str.lower().isin(["", "na", "n/a", "n a", "nil", "-", "--"])
        missing_notes += int(blankish.sum())
        for v in vals[~blankish].head(2).tolist():
            note_examples.append(f"{c}: {v[:120]}")
    note_quality = {
        "rows": len(p_df),
        "missing_note_cells": missing_notes,
        "examples": note_examples[:6],
    }

    cols = [c for c in [
        "Timestamp","Store name","Area","Zone","payment_status_norm","checklist_completion_pct",
        "Does the store have Sarom display?","Store commitment received.",
        "Explained current incentive/discount scheme","Proposed higher bedsheet/fabric order target",
        "Confirmed stock refill quantity with the store",
        "Notes — payment status or issues","Notes — competitor product, price, and fabric details",
        "Notes — proposed target and customer commitment","Notes — collection name and feedback",
        "Did you explain?"
    ] if c in p_df.columns]
    recent = p_df.sort_values("timestamp_dt", ascending=False).head(5) if "timestamp_dt" in p_df.columns else p_df.head(5)

    context = (
        f"Person: {person}\n"
        f"KPI snapshot (reference, do not repeat): {json.dumps(k, default=str)}\n"
        f"Checklist compliance: {_df_to_markdown(comp, 1)}\n"
        f"Note quality: {json.dumps(note_quality, default=str, ensure_ascii=False)}\n"
        f"Recent visits: {_df_to_markdown(recent[cols], 5)}"
    )
    prompt = f"""DATA:\n{context}\n
Write a brief manager review for this SAROM marketing person (max 110 words). Use ONLY this data. Do NOT repeat KPI numbers.
Output exactly:
- **Doing well** (1 bullet)
- **Improve** (2 bullets) — include visit follow-through and note quality (na/short vs specific: competitor product+price+fabric, commitment qty/date, payment next step, collection feedback).
- **Next visit focus** (1 bullet, concrete)

Be specific and practical."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    try:
        return _chat(messages, max_tokens=260, temperature=0.2)
    except Exception as e:
        return f"Could not generate summary ({e}). Check GROQ_API_KEY/model and try again."

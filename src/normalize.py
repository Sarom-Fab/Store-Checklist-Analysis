from __future__ import annotations

import re
import pandas as pd
import numpy as np

YES_VALUES = {"yes", "y", "true", "1", "done", "available", "present"}
NO_VALUES = {"no", "n", "false", "0", "not available", "absent", "none"}
NA_VALUES = {"na", "n/a", "n.a", "n.a.", "nil", "-", "--", "not applicable", "not required"}


def clean_str(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_yes_no(val: str) -> str:
    """Return 'Yes', 'No', 'NA', or 'Other' (for free-text/non-empty that isn't yes/no/na)."""
    s = clean_str(val)
    if not s:
        return "Blank"
    low = s.lower().strip().rstrip(".")
    # exact/starts-with handling
    if low in NA_VALUES or low in {"n a", "na.", "n/a."}:
        return "NA"
    # common freeform NA
    if low in {"no dispatch", "furniture store"}:
        # domain-specific but keep as Other so we don't mislabel; handled separately where needed
        pass
    if low in YES_VALUES or low.startswith("yes"):
        # "yes checked removed discontinued coll" -> Yes
        return "Yes"
    if low in NO_VALUES or low == "no":
        return "No"
    # "n a" with spaces
    if re.fullmatch(r"n\s*/?\s*a\.?", low):
        return "NA"
    # some notes that clearly mean no
    if low in {"not done", "not yet"}:
        return "No"
    # if contains clear yes/no as token at start
    if re.match(r"^yes\b", low):
        return "Yes"
    if re.match(r"^no\b", low):
        # careful: "no issue" in notes is different, but this is for checklist cols
        return "No"
    return "Other"


def normalize_payment_status(val: str) -> str:
    s = clean_str(val)
    if not s:
        return "Blank"
    low = s.lower()
    if "block" in low:
        return "Blocked"
    if "active" in low or "clear" in low or "ok" in low:
        return "Active"
    if low in NA_VALUES or re.fullmatch(r"n\s*/?\s*a\.?", low):
        return "NA"
    return s.strip().title()


EXPLAIN_OPTIONS = [
    "Sarom Margin Calculation vs Other brands",
    "Free book policy or Reasonable book policy",
    "Sarom USP of Stock",
    "Wide Product Basket across price, design, product quality and category",
]


def explain_points(val: str) -> list[str]:
    """Return which of the 4 'Did you explain?' points were covered."""
    s = clean_str(val)
    if not s:
        return []
    low = s.lower()
    if low in NA_VALUES or re.fullmatch(r"n\s*/?\s*a\.?", low):
        return []
    # normalize separators
    parts = [p.strip().lower() for p in re.split(r",|;|\n|\|", s) if p.strip()]
    found = []
    for opt in EXPLAIN_OPTIONS:
        o = opt.lower()
        # direct containment (handles exact option in comma list)
        if o in low:
            found.append(opt)
            continue
        # fuzzy: key fragments
        key = o.split()[:4]
        if len(key) >= 3 and all(k in low for k in key[:3]):
            found.append(opt)
    # dedupe preserve order
    seen = set()
    out = []
    for f in found:
        if f not in seen:
            out.append(f); seen.add(f)
    return out


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()

    # clean all string cells
    for c in df.columns:
        df[c] = df[c].map(clean_str)

    # parse timestamp
    if "Timestamp" in df.columns:
        df["timestamp_dt"] = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=False)
        # try common formats if NaT
        mask = df["timestamp_dt"].isna() & df["Timestamp"].ne("")
        if mask.any():
            df.loc[mask, "timestamp_dt"] = pd.to_datetime(
                df.loc[mask, "Timestamp"], errors="coerce", dayfirst=True, infer_datetime_format=True
            )
    else:
        df["timestamp_dt"] = pd.NaT

    df["date"] = df["timestamp_dt"].dt.date
    df["week"] = df["timestamp_dt"].dt.to_period("W").astype(str)
    df["month"] = df["timestamp_dt"].dt.to_period("M").astype(str)
    df["day_name"] = df["timestamp_dt"].dt.day_name()

    # canonical person
    if "Your Name" in df.columns:
        df["person"] = df["Your Name"].str.strip()
        df.loc[df["person"] == "", "person"] = "(Unknown)"
    else:
        df["person"] = "(Unknown)"

    # normalize key categorical fields
    for col in ["Area", "Zone", "Store name", "Store Meeting Contact", "Email Address"]:
        if col in df.columns:
            df[col] = df[col].str.strip()

    # Canonicalize entity names so variants like "WS India", "W S India", "W s india"
    # and "Wnicon Furniture" / "WNICON FURNITURE" / "Wincon furniture" group together.
    def _name_key(x: str) -> str:
        s = clean_str(x).lower()
        s = s.replace("&", " and ")
        s = re.sub(r"[^a-z0-9]+", " ", s)  # ignore spaces/punctuation/case differences
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _canonicalize_column(frame: pd.DataFrame, col: str, out_raw: str | None = None, fuzzy: bool = False) -> None:
        if col not in frame.columns:
            return
        if out_raw:
            frame[out_raw] = frame[col]
        keys = frame[col].map(_name_key)
        # compact key collapses spacing/punctuation/case variants ("W S India" == "WS India")
        compact = keys.map(lambda k: re.sub(r"[^a-z0-9]+", "", k))

        # optional conservative fuzzy clustering (for store names with typos like wnicon/wincon)
        key_map = {}
        if fuzzy:
            unique = [k for k in compact.dropna().unique().tolist() if k]
            unique_sorted = sorted(unique, key=lambda x: (len(x), x))
            parent = {k: k for k in unique_sorted}
            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            def union(a,b):
                ra, rb = find(a), find(b)
                if ra == rb:
                    return
                # keep more frequent key as representative later via display; union by alpha for stability
                if ra <= rb: parent[rb] = ra
                else: parent[ra] = rb
            from difflib import SequenceMatcher
            for i, a in enumerate(unique_sorted):
                for b in unique_sorted[i+1:]:
                    if abs(len(a)-len(b)) > 2:
                        continue
                    if a[0] != b[0]:
                        continue
                    ratio = SequenceMatcher(None, a, b).ratio()
                    # conservative: high similarity only (catches wnicon/wincon)
                    if ratio >= 0.92:
                        union(a,b)
            for k in unique_sorted:
                key_map[k] = find(k)
        def mapped_key(k):
            if not k: return ""
            return key_map.get(k, k)

        norm_keys = compact.map(mapped_key)
        # choose display name per normalized key: most frequent raw; tie-break prefer "nicer" casing
        display = {}
        for key, grp in frame.loc[norm_keys != "", [col]].groupby(norm_keys[norm_keys != ""]):
            vals = grp[col].astype(str).str.strip()
            vals = vals[vals != ""]
            if vals.empty:
                continue
            counts = vals.value_counts()
            top_count = counts.iloc[0]
            candidates = counts[counts == top_count].index.tolist()
            def score(v: str):
                is_all_caps = v.upper() == v and any(c.isalpha() for c in v)
                is_all_lower = v.lower() == v and any(c.isalpha() for c in v)
                has_space = " " in v.strip()
                mixed = not is_all_caps and not is_all_lower
                only_alnum_space = not re.search(r"[^A-Za-z0-9 ]", v)
                clean_spacing = v.strip() == re.sub(r"\s+", " ", v.strip())
                # prefer clean alnum/space names, clean spacing, spaced words, then mixed case, then stable
                return (0 if only_alnum_space else 1, 0 if clean_spacing else 1, 0 if has_space else 1, 0 if mixed else 1, -len(v), v.lower())
            candidates = sorted(candidates, key=score)
            display[key] = candidates[0]
        frame[col] = norm_keys.map(lambda k: re.sub(r"\s+", " ", display.get(k, "")).strip() if k else "")
        frame.loc[norm_keys == "", col] = ""

    # Preserve raw store name for audit; canonicalize for grouping/filters
    _canonicalize_column(df, "Store name", out_raw="Store name (raw)", fuzzy=True)
    # Person names can also vary by casing
    _canonicalize_column(df, "person", out_raw="person (raw)", fuzzy=False)
    # Mild canonicalization for area/zone labels too
    _canonicalize_column(df, "Area", out_raw="Area (raw)", fuzzy=False)
    _canonicalize_column(df, "Zone", out_raw="Zone (raw)", fuzzy=False)

    # attendance
    if "Attendance" in df.columns:
        def _norm_att(v):
            s = clean_str(v).lower()
            if not s:
                return "Not recorded"
            if "customer" in s:
                return "At Customer"
            if "office" in s:
                return "Office"
            return clean_str(v)
        df["attendance_norm"] = df["Attendance"].map(_norm_att)
    else:
        df["attendance_norm"] = "Not recorded"

    # normalize yes/no checklist columns
    yes_no_cols = [
        "Reviewed fast-moving bedsheet since last visit",
        "Checked for out-of-stock colours or designs.",
        "Confirmed stock refill quantity with the store",
        "Explained current incentive/discount scheme",
        "Proposed higher bedsheet/fabric order target",
        "Showed the customer the additional savings from a higher order value.",
        "Store commitment received.",
        "Does the store have Sarom display?",
        "Checked customer response and sales movement.",
        "Did you share Sarom's USP stocks?",
        "Were Sarom catalogues present in the store",
        "Any missing fast moving catalogues?",
        "Are there any discontinued catalogues on the shelf?",
        "Did you train the staff on new catalogues?",
    ]
    for col in yes_no_cols:
        if col in df.columns:
            df[col + " (norm)"] = df[col].map(normalize_yes_no)

    if "Marked payment status" in df.columns:
        df["payment_status_norm"] = df["Marked payment status"].map(normalize_payment_status)

    # a generic "is answered meaningfully" helper: not blank and not NA
    def is_meaningful(val: str) -> bool:
        s = clean_str(val)
        if not s:
            return False
        low = s.lower()
        if low in NA_VALUES or re.fullmatch(r"n\s*/?\s*a\.?", low):
            return False
        return True

    # "Did you explain?" is a multi-choice (4 options). Score how many were covered.
    explain_col = "Did you explain?"
    if explain_col in df.columns:
        df["explain_points"] = df[explain_col].map(explain_points)
        df["explain_count"] = df["explain_points"].map(len)
        df["explain_total"] = len(EXPLAIN_OPTIONS)
        df["explain_pct"] = (df["explain_count"] / len(EXPLAIN_OPTIONS) * 100).round(1)
        df["explain_complete"] = df["explain_count"] == len(EXPLAIN_OPTIONS)
        # also expose per-option Yes/No for analysis (future-proof if form splits into columns)
        for opt in EXPLAIN_OPTIONS:
            short = opt
            if "Margin" in opt: short = "Explained: Margin vs other brands"
            elif "Free book" in opt: short = "Explained: Free/Reasonable book policy"
            elif "USP" in opt: short = "Explained: Sarom USP of Stock"
            elif "Wide Product Basket" in opt: short = "Explained: Wide Product Basket"
            df[short] = df["explain_points"].map(lambda pts, o=opt: "Yes" if o in pts else "No")
            df[short + " (norm)"] = df[short]
    else:
        # future form: individual columns may exist; derive summary if present
        df["explain_count"] = 0
        df["explain_total"] = len(EXPLAIN_OPTIONS)
        df["explain_pct"] = 0.0
        df["explain_complete"] = False

    # New detail columns that elaborate the 4 explain points.
    margin_detail_col = "Who did you explain the margins and what was his feedback?"
    book_policy_col = "What was the explanation given regarding Sarom’s free book and reasonable book policy?"
    usp_share_col = "Did you share Sarom's USP stocks?"
    wide_basket_col = "What specific examples demonstrate how Sarom offers a wide product basket across different price points, designs, qualities, and categories?"

    if margin_detail_col in df.columns:
        df["margin_detail_filled"] = df[margin_detail_col].map(is_meaningful)
    if book_policy_col in df.columns:
        df["book_policy_detail_filled"] = df[book_policy_col].map(is_meaningful)
    if usp_share_col in df.columns:
        usp_norm = df[usp_share_col + " (norm)"] if (usp_share_col + " (norm)") in df.columns else df[usp_share_col].map(normalize_yes_no)
        df["usp_shared_yes"] = usp_norm.eq("Yes")
        df["usp_detail_filled"] = df[usp_share_col].map(is_meaningful)
    if wide_basket_col in df.columns:
        df["wide_basket_detail_filled"] = df[wide_basket_col].map(is_meaningful)

    explain_detail_flags = [c for c in ["margin_detail_filled","book_policy_detail_filled","usp_detail_filled","wide_basket_detail_filled"] if c in df.columns]
    if explain_detail_flags:
        df["explain_detail_count"] = df[explain_detail_flags].sum(axis=1)
        df["explain_detail_total"] = len(explain_detail_flags)
        df["explain_detail_pct"] = (df["explain_detail_count"] / df["explain_detail_total"] * 100).round(1)
    else:
        df["explain_detail_count"] = 0
        df["explain_detail_total"] = 0
        df["explain_detail_pct"] = 0.0

    # checklist completion score per row.
    # For "Did you explain?" (multi-choice, 4 points) we count proportion covered.
    checklist_cols = [
        "Reviewed fast-moving bedsheet since last visit",
        "Checked for out-of-stock colours or designs.",
        "Confirmed stock refill quantity with the store",
        "Competitor Analysis in Bedding",
        "Marked payment status",
        "Explained current incentive/discount scheme",
        "Proposed higher bedsheet/fabric order target",
        "Showed the customer the additional savings from a higher order value.",
        "Store commitment received.",
        "Does the store have Sarom display?",
    ]
    present = [c for c in checklist_cols if c in df.columns]
    base_answered = df[present].map(is_meaningful).sum(axis=1) if present else pd.Series(0, index=df.index)
    base_total = len(present)

    # add explain as 4-point (or 1 if missing) component
    if "explain_count" in df.columns and "explain_total" in df.columns:
        explain_score = df["explain_count"].fillna(0)
        explain_total = float(len(EXPLAIN_OPTIONS))
    elif "Did you explain?" in df.columns:
        explain_score = df["Did you explain?"].map(lambda v: 1 if is_meaningful(v) else 0)
        explain_total = 1.0
    else:
        explain_score = pd.Series(0, index=df.index)
        explain_total = 0.0

    df["checklist_answered"] = base_answered + explain_score
    df["checklist_total"] = base_total + explain_total
    df["checklist_completion_pct"] = (df["checklist_answered"] / df["checklist_total"] * 100).round(1) if (base_total + explain_total) > 0 else 0.0

    # notes richness: number of note/detail fields filled meaningfully
    note_cols = [
        "Notes — payment status or issues",
        "What is competitor's fast-moving collection?",
        "Which is Sarom's similar product compared with competitor's product.",
        "Notes — competitor product, price, and fabric details",
        "Which new collection reached the collection recently?",
        "Notes — collection name and feedback",
        "Notes — proposed target and customer commitment",
        "Did you explain?",
        "Competitor Analysis in Bedding",
        "Who did you explain the margins and what was his feedback?",
        "What was the explanation given regarding Sarom’s free book and reasonable book policy?",
        "Did you share Sarom's USP stocks?",
        "What specific examples demonstrate how Sarom offers a wide product basket across different price points, designs, qualities, and categories?",
    ]
    note_present = [c for c in note_cols if c in df.columns]
    if note_present:
        df["notes_filled"] = df[note_present].map(is_meaningful).sum(axis=1)
        df["notes_total"] = len(note_present)
    else:
        df["notes_filled"] = 0
        df["notes_total"] = 0

    return df


def is_meaningful_value(val: str) -> bool:
    s = clean_str(val)
    if not s:
        return False
    low = s.lower()
    if low in NA_VALUES or re.fullmatch(r"n\s*/?\s*a\.?", low):
        return False
    return True

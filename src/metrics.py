from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Optional

from .normalize import is_meaningful_value


def filter_df(
    df: pd.DataFrame,
    person: Optional[str] = None,
    area: Optional[str] = None,
    zone: Optional[str] = None,
    store: Optional[str] = None,
    date_from=None,
    date_to=None,
    payment_status: Optional[str] = None,
    display: Optional[str] = None,
    commitment: Optional[str] = None,
    attendance: Optional[str] = None,
) -> pd.DataFrame:
    d = df.copy()
    if person and person != "All":
        d = d[d["person"] == person]
    if area and area != "All" and "Area" in d.columns:
        d = d[d["Area"] == area]
    if zone and zone != "All" and "Zone" in d.columns:
        d = d[d["Zone"] == zone]
    if store and store != "All" and "Store name" in d.columns:
        d = d[d["Store name"] == store]
    if date_from is not None and "date" in d.columns:
        d = d[d["date"].notna() & (d["date"] >= date_from)]
    if date_to is not None and "date" in d.columns:
        d = d[d["date"].notna() & (d["date"] <= date_to)]
    if payment_status and payment_status != "All" and "payment_status_norm" in d.columns:
        d = d[d["payment_status_norm"] == payment_status]
    if display and display != "All":
        col = "Does the store have Sarom display? (norm)"
        if col in d.columns:
            d = d[d[col] == display]
    if commitment and commitment != "All":
        col = "Store commitment received. (norm)"
        if col in d.columns:
            d = d[d[col] == commitment]
    if attendance and attendance != "All" and "attendance_norm" in d.columns:
        if attendance == "At Customer + Not recorded":
            d = d[d["attendance_norm"].isin(["At Customer", "Not recorded"])]
        else:
            d = d[d["attendance_norm"] == attendance]
    return d


def pct_yes(df: pd.DataFrame, norm_col: str) -> float:
    if norm_col not in df.columns or len(df) == 0:
        return 0.0
    s = df[norm_col]
    denom = (s != "Blank").sum()
    if denom == 0:
        return 0.0
    return round((s == "Yes").sum() / denom * 100, 1)


def pct_filled(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or len(df) == 0:
        return 0.0
    return round(df[col].map(is_meaningful_value).mean() * 100, 1)


def overall_kpis(df: pd.DataFrame) -> dict:
    total = len(df)
    k = {
        "total_visits": total,
        "unique_stores": df["Store name"].nunique() if "Store name" in df.columns else 0,
        "unique_persons": df["person"].nunique() if "person" in df.columns else 0,
        "avg_checklist_completion_pct": round(df["checklist_completion_pct"].mean(), 1) if total and "checklist_completion_pct" in df.columns else 0.0,
        "display_yes_pct": pct_yes(df, "Does the store have Sarom display? (norm)"),
        "scheme_explained_pct": pct_yes(df, "Explained current incentive/discount scheme (norm)"),
        "target_proposed_pct": pct_yes(df, "Proposed higher bedsheet/fabric order target (norm)"),
        "commitment_yes_pct": pct_yes(df, "Store commitment received. (norm)"),
        "stock_reviewed_pct": pct_yes(df, "Reviewed fast-moving bedsheet since last visit (norm)"),
        "oos_checked_pct": pct_yes(df, "Checked for out-of-stock colours or designs. (norm)"),
        "refill_confirmed_pct": pct_yes(df, "Confirmed stock refill quantity with the store (norm)"),
        "competitor_notes_filled_pct": pct_filled(df, "Notes — competitor product, price, and fabric details"),
        "payment_notes_filled_pct": pct_filled(df, "Notes — payment status or issues"),
    }
    # Attendance
    if "attendance_norm" in df.columns and total:
        k["at_customer_pct"] = round((df["attendance_norm"] == "At Customer").mean() * 100, 1)
        k["office_pct"] = round((df["attendance_norm"] == "Office").mean() * 100, 1)
        k["attendance_not_recorded_pct"] = round((df["attendance_norm"] == "Not recorded").mean() * 100, 1)
    else:
        k["at_customer_pct"] = 0.0
        k["office_pct"] = 0.0
        k["attendance_not_recorded_pct"] = 0.0

    # Did you explain? (multi-choice, 4 points)
    if "explain_count" in df.columns and total:
        k["explain_avg_points"] = round(df["explain_count"].mean(), 2)
        k["explain_full_pct"] = round((df["explain_count"] == df.get("explain_total", 4)).mean() * 100, 1)
        k["explain_avg_pct"] = round(df["explain_pct"].mean(), 1) if "explain_pct" in df.columns else 0.0
    else:
        k["explain_avg_points"] = 0.0
        k["explain_full_pct"] = 0.0
        k["explain_avg_pct"] = 0.0

    # New explain-detail questions
    if "explain_detail_pct" in df.columns and total:
        k["explain_detail_avg_pct"] = round(df["explain_detail_pct"].mean(), 1)
    else:
        k["explain_detail_avg_pct"] = 0.0
    k["margin_detail_filled_pct"] = round(df["margin_detail_filled"].mean() * 100, 1) if "margin_detail_filled" in df.columns and total else 0.0
    k["book_policy_detail_filled_pct"] = round(df["book_policy_detail_filled"].mean() * 100, 1) if "book_policy_detail_filled" in df.columns and total else 0.0
    k["usp_share_yes_pct"] = pct_yes(df, "Did you share Sarom's USP stocks? (norm)") if "Did you share Sarom's USP stocks? (norm)" in df.columns else (round(df["usp_shared_yes"].mean() * 100, 1) if "usp_shared_yes" in df.columns and total else 0.0)
    k["wide_basket_detail_filled_pct"] = round(df["wide_basket_detail_filled"].mean() * 100, 1) if "wide_basket_detail_filled" in df.columns and total else 0.0

    if "payment_status_norm" in df.columns and total:
        k["blocked_pct"] = round((df["payment_status_norm"] == "Blocked").mean() * 100, 1)
        k["active_pct"] = round((df["payment_status_norm"] == "Active").mean() * 100, 1)
    else:
        k["blocked_pct"] = 0.0
        k["active_pct"] = 0.0
    return k


def person_kpis(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "person" not in df.columns:
        return pd.DataFrame()
    rows = []
    for person, g in df.groupby("person"):
        r = {
            "Person": person,
            "Visits": len(g),
            "Unique stores": g["Store name"].nunique() if "Store name" in g.columns else 0,
            "Areas covered": g["Area"].nunique() if "Area" in g.columns else 0,
            "Zones covered": g["Zone"].nunique() if "Zone" in g.columns else 0,
            "Avg checklist completion %": round(g["checklist_completion_pct"].mean(), 1) if "checklist_completion_pct" in g.columns else 0.0,
            "Avg notes filled": round(g["notes_filled"].mean(), 1) if "notes_filled" in g.columns else 0.0,
            "Explain avg (of 4)": round(g["explain_count"].mean(), 2) if "explain_count" in g.columns else 0.0,
            "Explain full (all 4) %": round((g["explain_count"] == g.get("explain_total", 4)).mean() * 100, 1) if "explain_count" in g.columns else 0.0,
            "Explain detail %": round(g["explain_detail_pct"].mean(), 1) if "explain_detail_pct" in g.columns else 0.0,
            "Margin detail filled %": round(g["margin_detail_filled"].mean() * 100, 1) if "margin_detail_filled" in g.columns else 0.0,
            "Book policy detail filled %": round(g["book_policy_detail_filled"].mean() * 100, 1) if "book_policy_detail_filled" in g.columns else 0.0,
            "USP shared Yes %": pct_yes(g, "Did you share Sarom's USP stocks? (norm)"),
            "Wide basket detail filled %": round(g["wide_basket_detail_filled"].mean() * 100, 1) if "wide_basket_detail_filled" in g.columns else 0.0,
            "At customer %": round((g["attendance_norm"] == "At Customer").mean() * 100, 1) if "attendance_norm" in g.columns else 0.0,
            "Display Yes %": pct_yes(g, "Does the store have Sarom display? (norm)"),
            "Scheme explained %": pct_yes(g, "Explained current incentive/discount scheme (norm)"),
            "Target proposed %": pct_yes(g, "Proposed higher bedsheet/fabric order target (norm)"),
            "Commitment Yes %": pct_yes(g, "Store commitment received. (norm)"),
            "Stock reviewed %": pct_yes(g, "Reviewed fast-moving bedsheet since last visit (norm)"),
            "OOS checked %": pct_yes(g, "Checked for out-of-stock colours or designs. (norm)"),
            "Refill confirmed %": pct_yes(g, "Confirmed stock refill quantity with the store (norm)"),
            "Competitor notes filled %": pct_filled(g, "Notes — competitor product, price, and fabric details"),
            "Payment notes filled %": pct_filled(g, "Notes — payment status or issues"),
        }
        if "payment_status_norm" in g.columns:
            r["Active #"] = int((g["payment_status_norm"] == "Active").sum())
            r["Blocked #"] = int((g["payment_status_norm"] == "Blocked").sum())
            r["Blocked %"] = round((g["payment_status_norm"] == "Blocked").mean() * 100, 1)
        else:
            r["Active #"] = 0
            r["Blocked #"] = 0
            r["Blocked %"] = 0.0
        # last visit
        if "timestamp_dt" in g.columns and g["timestamp_dt"].notna().any():
            r["Last visit"] = g["timestamp_dt"].max().strftime("%d-%m-%Y")
            r["First visit"] = g["timestamp_dt"].min().strftime("%d-%m-%Y")
        else:
            r["Last visit"] = ""
            r["First visit"] = ""
        rows.append(r)
    out = pd.DataFrame(rows).sort_values(["Visits", "Avg checklist completion %"], ascending=[False, False])
    return out.reset_index(drop=True)


def timeseries(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """freq: 'D','W','M'"""
    if df.empty or "timestamp_dt" not in df.columns:
        return pd.DataFrame()
    d = df[df["timestamp_dt"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["period"] = d["timestamp_dt"].dt.to_period(freq).dt.start_time
    g = d.groupby("period").agg(
        visits=("person", "size"),
        unique_stores=("Store name", "nunique") if "Store name" in d.columns else ("person", "size"),
        avg_completion=("checklist_completion_pct", "mean"),
    ).reset_index()
    g["avg_completion"] = g["avg_completion"].round(1)
    return g


def timeseries_by_person(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    if df.empty or "timestamp_dt" not in df.columns:
        return pd.DataFrame()
    d = df[df["timestamp_dt"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["period"] = d["timestamp_dt"].dt.to_period(freq).dt.start_time
    g = d.groupby(["period", "person"]).size().reset_index(name="visits")
    return g


def breakdown(df: pd.DataFrame, col: str, top_n: int = 20) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return pd.DataFrame()
    g = df.groupby(col).agg(
        visits=("person", "size"),
        unique_stores=("Store name", "nunique") if "Store name" in df.columns else ("person", "size"),
        avg_completion=("checklist_completion_pct", "mean"),
    ).reset_index().sort_values("visits", ascending=False).head(top_n)
    g["avg_completion"] = g["avg_completion"].round(1)
    return g


def payment_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    col = "payment_status_norm"
    if df.empty or col not in df.columns:
        return pd.DataFrame()
    return df.groupby(col).size().reset_index(name="count").sort_values("count", ascending=False)


def checklist_compliance_by_person(df: pd.DataFrame) -> pd.DataFrame:
    """Per-person % Yes for each checklist norm column."""
    items = [
        ("Stock reviewed", "Reviewed fast-moving bedsheet since last visit (norm)"),
        ("OOS checked", "Checked for out-of-stock colours or designs. (norm)"),
        ("Refill confirmed", "Confirmed stock refill quantity with the store (norm)"),
        ("Scheme explained", "Explained current incentive/discount scheme (norm)"),
        ("Target proposed", "Proposed higher bedsheet/fabric order target (norm)"),
        ("Savings shown", "Showed the customer the additional savings from a higher order value. (norm)"),
        ("Commitment received", "Store commitment received. (norm)"),
        ("Display present", "Does the store have Sarom display? (norm)"),
        ("Customer response checked", "Checked customer response and sales movement. (norm)"),
    ]
    rows = []
    for person, g in df.groupby("person"):
        row = {"Person": person, "Visits": len(g)}
        for label, col in items:
            row[label + " %"] = pct_yes(g, col)
        # Did you explain? is multi-choice (4 points). Show as avg coverage %.
        if "explain_pct" in g.columns:
            row["Explained (4 pts) %"] = round(g["explain_pct"].mean(), 1)
            row["Explained all 4 %"] = round((g["explain_count"] == g.get("explain_total", 4)).mean() * 100, 1) if "explain_count" in g.columns else 0.0
        row["Avg completion %"] = round(g["checklist_completion_pct"].mean(), 1) if "checklist_completion_pct" in g.columns else 0.0
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Visits"], ascending=False).reset_index(drop=True)


def top_text_values(df: pd.DataFrame, col: str, top_n: int = 15) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return pd.DataFrame()
    s = df[col].fillna("").astype(str).str.strip()
    s = s[~s.str.lower().isin(["", "na", "n/a", "n a", "nil", "-", "--"])]
    if s.empty:
        return pd.DataFrame()
    vc = s.value_counts().head(top_n).reset_index()
    vc.columns = [col, "count"]
    return vc


def explain_option_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage for each of the 4 'Did you explain?' points."""
    opts = [
        ("Margin vs other brands", "Explained: Margin vs other brands (norm)"),
        ("Free/Reasonable book policy", "Explained: Free/Reasonable book policy (norm)"),
        ("Sarom USP of Stock", "Explained: Sarom USP of Stock (norm)"),
        ("Wide product basket", "Explained: Wide Product Basket (norm)"),
    ]
    rows = []
    total = len(df)
    for label, col in opts:
        if col in df.columns and total:
            yes = int((df[col] == "Yes").sum())
            rows.append({"Explain point": label, "Covered %": round(yes / total * 100, 1), "Covered": yes, "Missing": total - yes})
    return pd.DataFrame(rows)


def explain_detail_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Whether the 4 new explain-elaboration fields were captured."""
    items = [
        ("Margin explained - who/feedback", "margin_detail_filled"),
        ("Free/reasonable book policy explanation", "book_policy_detail_filled"),
        ("USP stocks shared", "usp_shared_yes"),
        ("Wide product basket examples", "wide_basket_detail_filled"),
    ]
    rows = []
    total = len(df)
    for label, col in items:
        if col in df.columns and total:
            yes = int(df[col].fillna(False).astype(bool).sum())
            rows.append({"Explain detail": label, "Captured %": round(yes / total * 100, 1), "Captured": yes, "Missing": total - yes})
    return pd.DataFrame(rows)


def attendance_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    col = "attendance_norm"
    if df.empty or col not in df.columns:
        return pd.DataFrame()
    return df.groupby(col).size().reset_index(name="count").sort_values("count", ascending=False)


def store_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that look like payment issues / blocked / notable follow-ups."""
    if df.empty:
        return pd.DataFrame()
    d = df.copy()
    mask = pd.Series(False, index=d.index)
    if "payment_status_norm" in d.columns:
        mask = mask | d["payment_status_norm"].eq("Blocked")
    note_col = "Notes — payment status or issues"
    if note_col in d.columns:
        mask = mask | d[note_col].map(is_meaningful_value)
    cols = [c for c in ["Timestamp", "person", "Store name", "Area", "Zone", "payment_status_norm",
                        "Notes — payment status or issues", "Notes — proposed target and customer commitment"] if c in d.columns]
    out = d.loc[mask, cols].copy()
    return out.sort_values("Timestamp", ascending=False) if "Timestamp" in out.columns else out


def person_detail(df: pd.DataFrame, person: str) -> pd.DataFrame:
    d = df[df["person"] == person].copy() if "person" in df.columns else df.copy()
    if "timestamp_dt" in d.columns:
        d = d.sort_values("timestamp_dt", ascending=False)
    return d


def performance_by_dimension(df: pd.DataFrame, dim: str) -> pd.DataFrame:
    """Aggregate performance by a dimension (person/Area/Zone)."""
    if df.empty or dim not in df.columns:
        return pd.DataFrame()
    rows = []
    for key, g in df.groupby(dim):
        rows.append({
            dim: key,
            "Visits": len(g),
            "Unique stores": g["Store name"].nunique() if "Store name" in g.columns else 0,
            "Avg completion %": round(g["checklist_completion_pct"].mean(), 1) if "checklist_completion_pct" in g.columns else 0.0,
            "Commitment %": pct_yes(g, "Store commitment received. (norm)"),
            "Display %": pct_yes(g, "Does the store have Sarom display? (norm)"),
            "Scheme %": pct_yes(g, "Explained current incentive/discount scheme (norm)"),
            "Blocked %": round((g["payment_status_norm"] == "Blocked").mean() * 100, 1) if "payment_status_norm" in g.columns else 0.0,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["Visits", "Avg completion %"], ascending=[False, False]).reset_index(drop=True)


def visits_by_weekday(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "timestamp_dt" not in df.columns:
        return pd.DataFrame()
    d = df[df["timestamp_dt"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["weekday"] = d["timestamp_dt"].dt.day_name()
    d["weekday_num"] = d["timestamp_dt"].dt.weekday
    g = d.groupby(["weekday_num", "weekday"]).size().reset_index(name="Visits")
    return g.sort_values("weekday_num")


def visits_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "timestamp_dt" not in df.columns:
        return pd.DataFrame()
    d = df[df["timestamp_dt"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["hour"] = d["timestamp_dt"].dt.hour
    g = d.groupby("hour").size().reset_index(name="Visits")
    return g.sort_values("hour")


def person_store_frequency(df: pd.DataFrame, person: str) -> pd.DataFrame:
    d = df[df["person"] == person].copy() if "person" in df.columns else pd.DataFrame()
    if d.empty or "Store name" not in d.columns:
        return pd.DataFrame()
    g = d.groupby("Store name").agg(
        Visits=("Store name", "size"),
        Last_visit=("timestamp_dt", "max") if "timestamp_dt" in d.columns else ("Store name", "size"),
    ).reset_index()
    if "Last_visit" in g.columns:
        g["Last visit"] = pd.to_datetime(g["Last_visit"], errors="coerce").dt.strftime("%d-%m-%Y")
        g = g.drop(columns=["Last_visit"])
    return g.sort_values("Visits", ascending=False).reset_index(drop=True)

"""Generate CSV exports + a timestamped Markdown report from the sheet (no UI).
Use this for scheduled runs (cron/launchd).

Usage:
  ./.venv/bin/python run_report.py
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import SHEET_ID, SHEET_TAB  # noqa: E402
from src.sheets_client import fetch_sheet  # noqa: E402
from src.normalize import normalize_dataframe  # noqa: E402
from src.metrics import (  # noqa: E402
    overall_kpis,
    person_kpis,
    breakdown,
    checklist_compliance_by_person,
    top_text_values,
    store_issues,
)


def main():
    out_dir = ROOT / "data" / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("Fetching sheet...")
    raw = fetch_sheet(SHEET_ID, SHEET_TAB)
    df = normalize_dataframe(raw)
    print(f"Rows: {len(df)}")

    # CSV exports
    df.to_csv(out_dir / "visits_clean.csv", index=False)
    pk = person_kpis(df)
    pk.to_csv(out_dir / "person_kpis.csv", index=False)
    breakdown(df, "Area").to_csv(out_dir / "by_area.csv", index=False)
    breakdown(df, "Zone").to_csv(out_dir / "by_zone.csv", index=False)
    checklist_compliance_by_person(df).to_csv(out_dir / "checklist_compliance_by_person.csv", index=False)
    top_text_values(df, "What is competitor's fast-moving collection?", 50).to_csv(out_dir / "competitor_fast_moving.csv", index=False)
    top_text_values(df, "Which is Sarom's similar product compared with competitor's product.", 50).to_csv(out_dir / "sarom_similar_product.csv", index=False)
    store_issues(df).to_csv(out_dir / "payment_issues.csv", index=False)

    k = overall_kpis(df)
    def to_md(df):
        if df is None or df.empty:
            return "(no data)"
        try:
            return df.to_markdown(index=False)
        except Exception:
            header = "| " + " | ".join(map(str, df.columns)) + " |"
            sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
            rows = ["| " + " | ".join(map(str, row)) + " |" for row in df.head(60).values.tolist()]
            return "\n".join([header, sep] + rows)

    # Markdown report
    lines = []
    lines.append(f"# SAROM Store Visit Report")
    lines.append(f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
    lines.append(f"Source: {SHEET_TAB} ({len(df)} rows)")
    lines.append("")
    lines.append("## Overall KPIs")
    for key, val in k.items():
        lines.append(f"- **{key}**: {val}")
    lines.append("")
    lines.append("## Per-person KPIs")
    if not pk.empty:
        lines.append(pk.to_markdown(index=False))
    else:
        lines.append("(no data)")
    lines.append("")
    lines.append("## Checklist compliance by person (%)")
    comp = checklist_compliance_by_person(df)
    lines.append(to_md(comp))
    lines.append("")
    lines.append("## Payment / blocked issues (top 30)")
    iss = store_issues(df).head(30)
    lines.append(to_md(iss))

    report = "\n".join(lines)
    report_path = out_dir / f"report_{ts}.md"
    report_path.write_text(report, encoding="utf-8")
    # also write a 'latest' copy
    (out_dir / "report_latest.md").write_text(report, encoding="utf-8")

    print(f"Exports written to: {out_dir}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

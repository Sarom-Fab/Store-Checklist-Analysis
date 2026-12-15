from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from google.oauth2 import service_account
from googleapiclient.discovery import build

from .config import BASE_DIR, GOOGLE_SERVICE_ACCOUNT_JSON, SHEET_ID, SHEET_TAB

SCOPES = ["https://www.googleapis.com/auth/spreadsheets.readonly"]


def _resolve_key_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute() and p.exists():
        return str(p)
    # try as-is (cwd)
    if p.exists():
        return str(p.resolve())
    # try relative to project base
    cand = BASE_DIR / p
    if cand.exists():
        return str(cand.resolve())
    return str(p)


def _get_credentials():
    # 1) Local/dev: service-account JSON file
    key_path = _resolve_key_path(GOOGLE_SERVICE_ACCOUNT_JSON)
    if Path(key_path).exists():
        return service_account.Credentials.from_service_account_file(key_path, scopes=SCOPES)

    # 2) Streamlit Cloud / hosted secrets
    try:
        import streamlit as st
        secrets = st.secrets
    except Exception:
        secrets = None

    if secrets:
        # Preferred: [gcp_service_account] table in .streamlit/secrets.toml
        if "gcp_service_account" in secrets:
            info = dict(secrets["gcp_service_account"])
            if "private_key" in info and isinstance(info["private_key"], str):
                info["private_key"] = info["private_key"].replace("\\n", "\n")
            return service_account.Credentials.from_service_account_info(info, scopes=SCOPES)

        # Also accept GOOGLE_SERVICE_ACCOUNT_JSON as dict or JSON string in secrets
        for key in ("GOOGLE_SERVICE_ACCOUNT_JSON", "google_service_account_json", "google_service_account"):
            if key not in secrets:
                continue
            val = secrets[key]
            if isinstance(val, str):
                v = val.strip()
                if v.startswith("{"):
                    return service_account.Credentials.from_service_account_info(json.loads(v), scopes=SCOPES)
                p = Path(v)
                if p.exists():
                    return service_account.Credentials.from_service_account_file(str(p), scopes=SCOPES)
            elif hasattr(val, "items"):
                return service_account.Credentials.from_service_account_info(dict(val), scopes=SCOPES)

    # 3) Env var containing raw JSON (useful for some hosts)
    raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if raw.startswith("{"):
        return service_account.Credentials.from_service_account_info(json.loads(raw), scopes=SCOPES)

    raise FileNotFoundError(
        "Google service account credentials not found. "
        f"Tried file path: {key_path}. "
        "For local runs, set GOOGLE_SERVICE_ACCOUNT_JSON to a valid JSON key file path. "
        "For Streamlit Cloud, add the service account in App Settings > Secrets as "
        "[gcp_service_account] (TOML table) or as GOOGLE_SERVICE_ACCOUNT_JSON."
    )


def get_service():
    creds = _get_credentials()
    return build("sheets", "v4", credentials=creds, cache_discovery=False)


def fetch_sheet(sheet_id: str = SHEET_ID, tab: str = SHEET_TAB) -> pd.DataFrame:
    """Fetch the full tab as a DataFrame (header = first row)."""
    svc = get_service()
    # Fetch a generous range; Sheets API returns only filled rows.
    rng = f"'{tab}'!A1:ZZ"
    res = svc.spreadsheets().values().get(spreadsheetId=sheet_id, range=rng).execute()
    values = res.get("values", [])
    if not values:
        return pd.DataFrame()
    header = values[0]
    rows = values[1:]
    # Pad rows to header length
    fixed = []
    for r in rows:
        r = list(r) + [""] * (len(header) - len(r))
        fixed.append(r[: len(header)])
    df = pd.DataFrame(fixed, columns=header)
    # drop completely empty rows
    df = df.replace(r"^\s*$", "", regex=True)
    if not df.empty:
        mask = df.astype(str).apply(lambda row: row.str.strip().ne("").any(), axis=1)
        df = df[mask].reset_index(drop=True)
    return df


def fetch_sheet_meta(sheet_id: str = SHEET_ID) -> dict:
    svc = get_service()
    meta = svc.spreadsheets().get(spreadsheetId=sheet_id).execute()
    return meta

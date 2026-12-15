from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd
from google.oauth2 import service_account
from googleapiclient.discovery import build

from .config import GOOGLE_SERVICE_ACCOUNT_JSON, SHEET_ID, SHEET_TAB

SCOPES = ["https://www.googleapis.com/auth/spreadsheets.readonly"]


def _resolve_key_path(path: str) -> str:
    p = Path(path)
    if not p.is_absolute():
        # resolve relative to project root (cwd) first, else as given
        if p.exists():
            return str(p.resolve())
    return str(p)


def get_service():
    key_path = _resolve_key_path(GOOGLE_SERVICE_ACCOUNT_JSON)
    creds = service_account.Credentials.from_service_account_file(key_path, scopes=SCOPES)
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

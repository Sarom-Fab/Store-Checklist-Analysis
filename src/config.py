import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _secret(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val not in (None, ""):
        return val
    try:
        import streamlit as st
        if name in st.secrets:
            s = st.secrets[name]
            return s if isinstance(s, str) else str(s)
    except Exception:
        pass
    return default


GOOGLE_SERVICE_ACCOUNT_JSON = _secret(
    "GOOGLE_SERVICE_ACCOUNT_JSON",
    str(BASE_DIR / "gen-lang-client-0264245985-c30997693a04.json"),
)
SHEET_ID = _secret("SHEET_ID", "1fjIR2Yot_VtdbVAlm9UQwQIwUWZ3SQOFBXl0WPCaL1A")
SHEET_TAB = _secret("SHEET_TAB", "Form Responses 1")

GROQ_API_KEY = _secret("GROQ_API_KEY", "")
GROQ_MODEL = _secret("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = _secret("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

# The checklist columns we expect (from the form). Used to compute compliance.
CHECKLIST_ITEMS = [
    "Did you explain?",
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

# "Did you explain?" is currently a multi-choice question (4 options in one cell).
# In future the form may split these into individual Yes/No columns.
EXPLAIN_OPTIONS = [
    "Sarom Margin Calculation vs Other brands",
    "Free book policy or Reasonable book policy",
    "Sarom USP of Stock",
    "Wide Product Basket across price, design, product quality and category",
]
EXPLAIN_COL = "Did you explain?"

# Attendance / visit context
ATTENDANCE_COL = "Attendance"

# New detail questions that elaborate the 4 "Did you explain?" points
EXPLAIN_DETAIL_COLS = [
    "Who did you explain the margins and what was his feedback?",
    "What was the explanation given regarding Sarom’s free book and reasonable book policy?",
    "Did you share Sarom's USP stocks?",
    "What specific examples demonstrate how Sarom offers a wide product basket across different price points, designs, qualities, and categories?",
]

# Columns that should be treated as Yes/No/NA style checklist responses
YES_NO_COLS = [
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

TEXT_NOTE_COLS = [
    "Notes — payment status or issues",
    "What is competitor's fast-moving collection?",
    "Which is Sarom's similar product compared with competitor's product.",
    "Notes — competitor product, price, and fabric details",
    "Which new collection reached the collection recently?",
    "Notes — collection name and feedback",
    "Notes — proposed target and customer commitment",
    "Who did you explain the margins and what was his feedback?",
    "What was the explanation given regarding Sarom’s free book and reasonable book policy?",
    "What specific examples demonstrate how Sarom offers a wide product basket across different price points, designs, qualities, and categories?",
    "Name of continued catalogues on the shelf",
    "Notes — Which new products pitched for display",
    "Name of Sarom products on display already.",
    "Where were the products positioned?",
]

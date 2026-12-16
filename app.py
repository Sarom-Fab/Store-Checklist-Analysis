import os
import sys
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root on path
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import SHEET_ID, SHEET_TAB, GOOGLE_SERVICE_ACCOUNT_JSON, GROQ_API_KEY, GROQ_MODEL
from src.sheets_client import fetch_sheet
from src.normalize import normalize_dataframe
from src.metrics import (
    filter_df,
    overall_kpis,
    person_kpis,
    timeseries,
    timeseries_by_person,
    breakdown,
    payment_breakdown,
    checklist_compliance_by_person,
    top_text_values,
    explain_option_breakdown,
    explain_detail_breakdown,
    attendance_breakdown,
    store_issues,
    person_detail,
    performance_by_dimension,
    visits_by_weekday,
)
from src.normalize import is_meaningful_value
from src.agent import answer_question, generate_person_summary

st.set_page_config(
    page_title="SAROM Store Visit Analyser",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------- theme / styles -----------------
PRIMARY = "#1E40AF"
PRIMARY_LIGHT = "#3B82F6"
ACCENT = "#F59E0B"
SUCCESS = "#16A34A"
DANGER = "#DC2626"
MUTED = "#64748B"

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=20, t=45, b=10),
    font=dict(family="Fira Sans, sans-serif", color="#1E293B"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    colorway=[PRIMARY, "#10B981", ACCENT, "#6366F1", "#EC4899", "#14B8A6", "#F97316", "#8B5CF6"],
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"]  { font-family: 'Fira Sans', sans-serif; }
h1, h2, h3, .stMetric label { font-family: 'Fira Sans', sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
[data-testid="stMetric"] { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; }
[data-testid="stMetricValue"] { font-size: 1.6rem; color: #1E40AF; }
div[data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 10px; overflow: hidden; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { padding: 10px 14px; border-radius: 8px 8px 0 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_data(sheet_id: str, tab: str, _key_mtime: float) -> pd.DataFrame:
    raw = fetch_sheet(sheet_id=sheet_id, tab=tab)
    return normalize_dataframe(raw)


def get_key_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except Exception:
        return 0.0


def style_fig(fig, height: int = 320, title: str = ""):
    layout = dict(PLOTLY_LAYOUT)
    layout["margin"] = dict(l=10, r=20, t=50 if title else 20, b=10)
    layout["height"] = height
    if title:
        layout["title"] = dict(text=title, font=dict(size=15, color="#0F172A"), x=0, xanchor="left")
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#E2E8F0")
    return fig


# ----------------- sidebar -----------------
with st.sidebar:
    st.title("SAROM Visit Analyser")
    st.caption("Store visit checklist performance & insights")

    st.subheader("Data source")
    st.text_input("Sheet ID", value=SHEET_ID, key="sheet_id")
    st.text_input("Tab name", value=SHEET_TAB, key="sheet_tab")
    key_path = st.text_input("Service account JSON", value=GOOGLE_SERVICE_ACCOUNT_JSON, key="key_path")

    refresh = st.button("Refresh data", use_container_width=True)
    if refresh:
        load_data.clear()
        st.rerun()

    st.divider()
    st.subheader("AI agent")
    st.caption(f"Model: {GROQ_MODEL}")
    if not GROQ_API_KEY:
        st.warning("GROQ_API_KEY not set. Add it in .env (local) or in deployment Secrets to enable Q&A and summaries.")
    else:
        st.success("Groq connected")

# ----------------- load -----------------
key_mtime = get_key_mtime(st.session_state.get("key_path", GOOGLE_SERVICE_ACCOUNT_JSON))
try:
    with st.spinner("Loading sheet data..."):
        df = load_data(
            st.session_state.get("sheet_id", SHEET_ID),
            st.session_state.get("sheet_tab", SHEET_TAB),
            key_mtime,
        )
except Exception as e:
    st.error(f"Could not load Google Sheet. {e}")
    st.info(
        "Check: (1) the service-account JSON path is correct, (2) the Sheet is shared with the service account email, "
        "(3) Google Sheets API is enabled for that project, (4) internet access is available."
    )
    st.stop()

if df.empty:
    st.warning("Sheet loaded but no data rows found.")
    st.stop()

# ----------------- filters -----------------
with st.sidebar:
    st.divider()
    st.subheader("Meeting presets")
    meeting_preset = st.selectbox(
        "Quick view",
        [
            "Custom",
            "Weekly review (last 7 days)",
            "Monthly review (this month)",
            "Blocked payments follow-up",
            "No commitment visits",
            "Missing display visits",
            "Low checklist completion (<70%)",
        ],
        index=0,
        help="Use presets during meetings, then drill down with filters below.",
    )

    st.subheader("Filters")

    min_date = df["date"].dropna().min() if "date" in df.columns else None
    max_date = df["date"].dropna().max() if "date" in df.columns else None

    preset_default = "Last 7 days" if meeting_preset == "Weekly review (last 7 days)" else ("This month" if meeting_preset == "Monthly review (this month)" else "All time")
    preset = st.selectbox(
        "Time period",
        ["All time", "Last 7 days", "Last 30 days", "This month", "Last month", "Custom range"],
        index=["All time", "Last 7 days", "Last 30 days", "This month", "Last month", "Custom range"].index(preset_default),
    )

    today = date.today()
    date_from, date_to = None, None
    if preset == "Last 7 days":
        date_from, date_to = today - timedelta(days=7), today
    elif preset == "Last 30 days":
        date_from, date_to = today - timedelta(days=30), today
    elif preset == "This month":
        date_from, date_to = today.replace(day=1), today
    elif preset == "Last month":
        first_this = today.replace(day=1)
        last_month_end = first_this - timedelta(days=1)
        date_from, date_to = last_month_end.replace(day=1), last_month_end
    elif preset == "Custom range":
        if min_date and max_date:
            dr = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
            if isinstance(dr, (list, tuple)) and len(dr) == 2:
                date_from, date_to = dr[0], dr[1]
            elif isinstance(dr, (list, tuple)) and len(dr) == 1:
                date_from, date_to = dr[0], dr[0]
        else:
            st.caption("No valid dates in data.")

    def _opts(series):
        return ["All"] + sorted({str(x).strip() for x in series.dropna().tolist() if str(x).strip()}, key=lambda s: s.lower())

    persons = _opts(df["person"]) if "person" in df.columns else ["All"]
    areas = _opts(df["Area"]) if "Area" in df.columns else ["All"]
    zones = _opts(df["Zone"]) if "Zone" in df.columns else ["All"]
    stores = _opts(df["Store name"]) if "Store name" in df.columns else ["All"]
    pay_statuses = _opts(df["payment_status_norm"]) if "payment_status_norm" in df.columns else ["All"]

    f_person = st.selectbox("Marketing person", persons)
    f_area = st.selectbox("Area", areas)
    f_zone = st.selectbox("Zone", zones)
    f_store = st.selectbox("Store", stores)
    f_pay = st.selectbox("Payment status", pay_statuses, index=pay_statuses.index("Blocked") if meeting_preset == "Blocked payments follow-up" and "Blocked" in pay_statuses else 0)
    display_options = ["All", "Yes", "No", "NA", "Blank", "Other"]
    commit_options = ["All", "Yes", "No", "NA", "Blank", "Other"]
    f_display = st.selectbox("Sarom display", display_options, index=(display_options.index("No") if meeting_preset == "Missing display visits" else 0))
    f_commit = st.selectbox("Commitment received", commit_options, index=(commit_options.index("No") if meeting_preset == "No commitment visits" else 0))
    attendance_base = sorted({str(x).strip() for x in df["attendance_norm"].dropna().tolist() if str(x).strip()}, key=lambda s: s.lower()) if "attendance_norm" in df.columns else []
    attendance_options = ["All", "At Customer + Not recorded"] + attendance_base
    seen=set(); attendance_options=[x for x in attendance_options if not (x in seen or seen.add(x))]
    f_attendance = st.selectbox("Attendance", attendance_options, help="Office entries may be submitted without checklist details by design.")

    show_deltas = st.checkbox("Show vs previous period", value=True)
    st.caption("Tip: in meetings, start with a preset, review KPI cards, then drill down person → store → visit notes.")

fdf = filter_df(
    df,
    person=f_person,
    area=f_area,
    zone=f_zone,
    store=f_store,
    date_from=date_from,
    date_to=date_to,
    payment_status=f_pay,
    display=f_display,
    commitment=f_commit,
    attendance=f_attendance,
)

# Apply meeting preset post-filters (data-driven)
if meeting_preset == "Low checklist completion (<70%)" and "checklist_completion_pct" in fdf.columns:
    fdf = fdf[fdf["checklist_completion_pct"].fillna(0) < 70].copy()

# Previous-period comparison (same duration, immediately before selected range)
prev_df = pd.DataFrame()
period_label = ""
if date_from and date_to:
    period_days = (date_to - date_from).days + 1
    prev_to = date_from - timedelta(days=1)
    prev_from = prev_to - timedelta(days=period_days - 1)
    prev_df = filter_df(
        df,
        person=f_person,
        area=f_area,
        zone=f_zone,
        store=f_store,
        date_from=prev_from,
        date_to=prev_to,
        payment_status=f_pay,
        display=f_display,
        commitment=f_commit,
        attendance=f_attendance,
    )
    if meeting_preset == "Low checklist completion (<70%)" and "checklist_completion_pct" in prev_df.columns:
        prev_df = prev_df[prev_df["checklist_completion_pct"].fillna(0) < 70].copy()
    period_label = f"Current: {date_from.strftime('%d-%m-%Y')} to {date_to.strftime('%d-%m-%Y')}  |  Previous: {prev_from.strftime('%d-%m-%Y')} to {prev_to.strftime('%d-%m-%Y')}"

# ----------------- header -----------------
last_loaded = datetime.now().strftime("%d-%m-%Y %H:%M")
st.title("Store Visit Checklist Performance")
st.caption(
    "Meeting-ready view: track marketing executive discipline, customer follow-up gaps, and next actions."
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows loaded", f"{len(df):,}")
m2.metric("Rows after filters", f"{len(fdf):,}")
m3.metric("Marketing persons", fdf["person"].nunique() if "person" in fdf.columns else 0)
m4.metric("Unique stores", fdf["Store name"].nunique() if "Store name" in fdf.columns else 0)
st.caption(f"Source: {SHEET_TAB}  •  Last loaded: {last_loaded}  •  Use 'Refresh data' in the sidebar to pull latest responses.")
if period_label and show_deltas:
    st.caption(period_label)

# ----------------- KPI row -----------------
k = overall_kpis(fdf)
pk_prev = overall_kpis(prev_df) if not prev_df.empty else None

def _delta(curr, prev, suffix="%", higher_is_better=True):
    if not show_deltas or prev is None:
        return None
    d = round(float(curr) - float(prev), 1)
    # Streamlit delta_color: normal means up=green, inverse means up=red
    color = "normal" if higher_is_better else "inverse"
    return {"value": f"{d:+.1f}{suffix}", "delta_color": color}

st.subheader("Key performance indicators")
r1 = st.columns(4)
r1[0].metric("Total visits", k["total_visits"], delta=(None if not pk_prev or not show_deltas else f"{k['total_visits'] - pk_prev['total_visits']:+d}"))
d = _delta(k["avg_checklist_completion_pct"], pk_prev["avg_checklist_completion_pct"] if pk_prev else None)
r1[1].metric("Avg checklist completion", f"{k['avg_checklist_completion_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["commitment_yes_pct"], pk_prev["commitment_yes_pct"] if pk_prev else None)
r1[2].metric("Commitment received", f"{k['commitment_yes_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["blocked_pct"], pk_prev["blocked_pct"] if pk_prev else None)
r1[3].metric("Blocked payments", f"{k['blocked_pct']}%", delta=None if not d else d["value"], delta_color="inverse")

r2 = st.columns(4)
d = _delta(k["display_yes_pct"], pk_prev["display_yes_pct"] if pk_prev else None)
r2[0].metric("Display present", f"{k['display_yes_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["scheme_explained_pct"], pk_prev["scheme_explained_pct"] if pk_prev else None)
r2[1].metric("Scheme explained", f"{k['scheme_explained_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["target_proposed_pct"], pk_prev["target_proposed_pct"] if pk_prev else None)
r2[2].metric("Target proposed", f"{k['target_proposed_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["competitor_notes_filled_pct"], pk_prev["competitor_notes_filled_pct"] if pk_prev else None)
r2[3].metric("Competitor notes filled", f"{k['competitor_notes_filled_pct']}%", delta=None if not d else d["value"], delta_color="normal")

r3 = st.columns(4)
d = _delta(k["stock_reviewed_pct"], pk_prev["stock_reviewed_pct"] if pk_prev else None)
r3[0].metric("Stock reviewed", f"{k['stock_reviewed_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["oos_checked_pct"], pk_prev["oos_checked_pct"] if pk_prev else None)
r3[1].metric("OOS checked", f"{k['oos_checked_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k["refill_confirmed_pct"], pk_prev["refill_confirmed_pct"] if pk_prev else None)
r3[2].metric("Refill confirmed", f"{k['refill_confirmed_pct']}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k.get("explain_full_pct", 0.0), (pk_prev or {}).get("explain_full_pct", 0.0) if pk_prev else None)
r3[3].metric("Explained all 4 points", f"{k.get('explain_full_pct', 0.0)}%", delta=None if not d else d["value"], delta_color="normal")

r4 = st.columns(4)
d = _delta(k.get("at_customer_pct", 0.0), (pk_prev or {}).get("at_customer_pct", 0.0) if pk_prev else None)
r4[0].metric("At customer (attendance)", f"{k.get('at_customer_pct', 0.0)}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k.get("explain_detail_avg_pct", 0.0), (pk_prev or {}).get("explain_detail_avg_pct", 0.0) if pk_prev else None)
r4[1].metric("Explain detail captured", f"{k.get('explain_detail_avg_pct', 0.0)}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k.get("margin_detail_filled_pct", 0.0), (pk_prev or {}).get("margin_detail_filled_pct", 0.0) if pk_prev else None)
r4[2].metric("Margin feedback captured", f"{k.get('margin_detail_filled_pct', 0.0)}%", delta=None if not d else d["value"], delta_color="normal")
d = _delta(k.get("usp_share_yes_pct", 0.0), (pk_prev or {}).get("usp_share_yes_pct", 0.0) if pk_prev else None)
r4[3].metric("USP shared (Yes)", f"{k.get('usp_share_yes_pct', 0.0)}%", delta=None if not d else d["value"], delta_color="normal")

st.divider()

# ----------------- meeting summary -----------------
st.divider()
st.subheader("Meeting view: who needs coaching + which customers need follow-up")
st.caption("Start here in reviews: pick the preset on the left, then use the person/store drill-down below.")

ms1, ms2 = st.columns(2, gap="large")
with ms1:
    st.markdown("**Marketing executive action board**")
    pk_meeting = person_kpis(fdf)
    if not pk_meeting.empty:
        def _action_flag(r):
            flags = []
            if r.get("Avg checklist completion %", 100) < 70: flags.append("Low completion")
            if r.get("Explain full (all 4) %", 100) < 60: flags.append("Explain gap")
            if r.get("Commitment Yes %", 100) < 30: flags.append("Low commitment")
            if r.get("Competitor notes filled %", 100) < 50: flags.append("Weak competitor notes")
            if r.get("Blocked #", 0) > 0: flags.append("Blocked cases")
            return ", ".join(flags) if flags else "On track"
        pk_meeting["Action flag"] = pk_meeting.apply(_action_flag, axis=1)
        show = pk_meeting[["Person","Visits","Avg checklist completion %","Explain full (all 4) %","Commitment Yes %","Blocked #","Competitor notes filled %","Action flag"]].copy()
        st.dataframe(show, use_container_width=True, hide_index=True, height=280)
    else:
        st.info("No person data for selected filters.")

with ms2:
    st.markdown("**Customer follow-up queue (latest store status)**")
    if not fdf.empty and "Store name" in fdf.columns:
        tmp = fdf.copy()
        if "timestamp_dt" in tmp.columns:
            tmp = tmp.sort_values("timestamp_dt")
        latest_store = tmp.drop_duplicates(subset=["Store name"], keep="last").copy()
        def _store_action(r):
            actions = []
            if str(r.get("payment_status_norm","")) == "Blocked": actions.append("Resolve payment")
            if str(r.get("Store commitment received. (norm)", "")) in ["No","Blank","Other","NA"]: actions.append("Get commitment")
            if str(r.get("Does the store have Sarom display? (norm)", "")) in ["No","Blank","Other","NA"]: actions.append("Check/fix display")
            if str(r.get("Explained current incentive/discount scheme (norm)", "")) in ["No","Blank","Other","NA"]: actions.append("Pitch scheme")
            if not is_meaningful_value(r.get("Notes — competitor product, price, and fabric details", "")): actions.append("Capture competitor detail")
            return ", ".join(actions) if actions else "Maintain / next order"
        latest_store["Next action"] = latest_store.apply(_store_action, axis=1)
        latest_store["Gap count"] = latest_store["Next action"].apply(lambda x: 0 if x == "Maintain / next order" else len(x.split(",")))
        qcols = [c for c in ["Store name","Area","Zone","person","Timestamp","payment_status_norm","checklist_completion_pct","Gap count","Next action"] if c in latest_store.columns]
        q = latest_store[qcols].sort_values(["Gap count","Timestamp"], ascending=[False, False]).head(15)
        st.dataframe(q, use_container_width=True, hide_index=True, height=280)
    else:
        st.info("No store data for selected filters.")

# ----------------- tabs -----------------
tab_overview, tab_person, tab_responses, tab_insights, tab_agent = st.tabs(
    ["Overview", "Person performance", "Visit responses", "Customer insights", "Ask the agent"]
)

# ---- Overview ----
with tab_overview:
    st.subheader("Overview: how visits and performance are trending")
    st.caption("Simple view for daily/weekly/monthly trends and how each area, zone, and person is doing.")

    # 1) Time trends (separate, easy charts)
    st.markdown("**Visit trend (Daily / Weekly / Monthly)**")
    freq_label = st.radio("Time view", ["Daily", "Weekly", "Monthly"], horizontal=True, key="ov_time")
    freq = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[freq_label]
    t1, t2 = st.columns(2, gap="large")
    with t1:
        ts = timeseries(fdf, freq=freq)
        if not ts.empty:
            fig = px.bar(ts, x="period", y="visits", labels={"period": "Period", "visits": "Visits"},
                         title=f"{freq_label} visits")
            fig.update_traces(marker_color=PRIMARY, hovertemplate="<b>%{x|%d-%m-%Y}</b><br>Visits: %{y}<extra></extra>")
            fig = style_fig(fig, height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No timestamped data for selected filters.")
    with t2:
        ts2 = timeseries(fdf, freq=freq)
        if not ts2.empty:
            fig = px.line(ts2, x="period", y="avg_completion", markers=True,
                          labels={"period": "Period", "avg_completion": "Avg completion %"},
                          title=f"{freq_label} avg checklist completion")
            fig.update_traces(line=dict(color=ACCENT, width=3), marker=dict(size=7),
                              hovertemplate="<b>%{x|%d-%m-%Y}</b><br>Avg completion: %{y}%<extra></extra>")
            fig = style_fig(fig, height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No completion trend data.")

    p_trend_col, day_col = st.columns([2, 1], gap="large")
    with p_trend_col:
        st.markdown(f"**Person visit trend ({freq_label.lower()})**")
        st.caption("Top 8 persons by visits shown for clarity.")
        ts_p = timeseries_by_person(fdf, freq=freq)
        if not ts_p.empty:
            top_people = fdf["person"].value_counts().head(8).index.tolist() if "person" in fdf.columns else []
            ts_p2 = ts_p[ts_p["person"].isin(top_people)] if top_people else ts_p
            fig = px.line(ts_p2, x="period", y="visits", color="person", markers=True,
                          labels={"period": "Period", "visits": "Visits", "person": "Person"},
                          title=f"{freq_label} visits by person (top 8)")
            fig.update_traces(line=dict(width=2.5), marker=dict(size=6))
            fig = style_fig(fig, height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No person trend data.")
    with day_col:
        st.markdown("**Visits by day of week**")
        st.caption("When the team is most active.")
        wd = visits_by_weekday(fdf)
        if not wd.empty:
            fig = px.bar(wd, x="weekday", y="Visits", title="Visits by day of week",
                         category_orders={"weekday": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]})
            fig.update_traces(marker_color=PRIMARY_LIGHT)
            fig.update_layout(xaxis_tickangle=-30)
            fig = style_fig(fig, height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No weekday data.")

    st.divider()
    # 2) Person performance (clear, split charts)
    st.markdown("**Person performance (who is doing well / where to improve)**")
    pk = person_kpis(fdf)
    if not pk.empty:
        p1, p2 = st.columns(2, gap="large")
        with p1:
            topv = pk.sort_values("Visits", ascending=True).tail(15)
            fig = px.bar(topv, x="Visits", y="Person", orientation="h", title="Visits by person (top 15)",
                         text="Visits")
            fig.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False,
                              hovertemplate="<b>%{y}</b><br>Visits: %{x}<extra></extra>")
            fig = style_fig(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)
        with p2:
            comp_df = pk.sort_values("Avg checklist completion %", ascending=True)
            fig = px.bar(comp_df, x="Avg checklist completion %", y="Person", orientation="h",
                         title="Checklist completion % by person", text="Avg checklist completion %")
            fig.update_traces(marker_color=ACCENT, texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False,
                              hovertemplate="<b>%{y}</b><br>Completion: %{x}%<extra></extra>")
            fig.update_xaxes(range=[0, 100])
            fig = style_fig(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        p3, p4 = st.columns(2, gap="large")
        with p3:
            ex_sum = explain_option_breakdown(fdf)
            if not ex_sum.empty:
                fig = px.bar(ex_sum.sort_values("Covered %", ascending=True), x="Covered %", y="Explain point", orientation="h",
                             title="Did you explain? 4-point coverage (overall)", text="Covered %")
                fig.update_traces(marker_color="#0EA5A4", texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False)
                fig.update_xaxes(range=[0, 100], ticksuffix="%")
                fig = style_fig(fig, height=320)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No explain-point data.")
        with p4:
            risk = pk[pk["Blocked #"] > 0].sort_values("Blocked #", ascending=True)
            if not risk.empty:
                fig = px.bar(risk, x="Blocked #", y="Person", orientation="h", title="Blocked payment cases by person",
                             text="Blocked #")
                fig.update_traces(marker_color="#DC2626", textposition="outside", cliponaxis=False)
                fig = style_fig(fig, height=320)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("No blocked payment cases in current filter.")
    else:
        st.info("No person data for selected filters.")

    st.divider()
    # 3) Area / Zone performance
    st.markdown("**Area & Zone performance**")
    az1, az2 = st.columns(2, gap="large")
    with az1:
        area_df = performance_by_dimension(fdf, "Area")
        if not area_df.empty:
            fig = px.bar(area_df.sort_values("Visits", ascending=True), x="Visits", y="Area", orientation="h",
                         title="Visits by area", hover_data=["Avg completion %", "Blocked %"], text="Visits")
            fig.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False)
            fig = style_fig(fig, height=max(300, 34 * len(area_df)))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No area data.")
    with az2:
        zone_df = performance_by_dimension(fdf, "Zone")
        if not zone_df.empty:
            fig = px.bar(zone_df.sort_values("Visits", ascending=True), x="Visits", y="Zone", orientation="h",
                         title="Visits by zone", hover_data=["Avg completion %", "Blocked %"], text="Visits")
            fig.update_traces(marker_color=PRIMARY_LIGHT, textposition="outside", cliponaxis=False)
            fig = style_fig(fig, height=max(300, 34 * len(zone_df)))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No zone data.")

    az3, az4 = st.columns(2, gap="large")
    with az3:
        if not area_df.empty:
            fig = px.bar(area_df.sort_values("Avg completion %", ascending=True), x="Avg completion %", y="Area",
                         orientation="h", title="Avg checklist completion by area", text="Avg completion %")
            fig.update_traces(marker_color=ACCENT, texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False)
            fig.update_xaxes(range=[0, 100], ticksuffix="%")
            fig = style_fig(fig, height=max(300, 34 * len(area_df)))
            st.plotly_chart(fig, use_container_width=True)
    with az4:
        if not zone_df.empty:
            fig = px.bar(zone_df.sort_values("Avg completion %", ascending=True), x="Avg completion %", y="Zone",
                         orientation="h", title="Avg checklist completion by zone", text="Avg completion %")
            fig.update_traces(marker_color="#10B981", texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False)
            fig.update_xaxes(range=[0, 100], ticksuffix="%")
            fig = style_fig(fig, height=max(300, 34 * len(zone_df)))
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    # 4) Customer / store signals
    st.markdown("**Customer / store coverage**")
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        store_df = breakdown(fdf, "Store name", top_n=15)
        if not store_df.empty:
            fig = px.bar(store_df.sort_values("visits", ascending=True), x="visits", y="Store name", orientation="h",
                         title="Most visited stores (top 15)", labels={"visits": "Visits", "Store name": "Store"},
                         text="visits")
            fig.update_traces(marker_color="#6366F1", textposition="outside", cliponaxis=False)
            fig = style_fig(fig, height=max(360, 28 * len(store_df)))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No store data.")
    with c2:
        pb = payment_breakdown(fdf)
        if not pb.empty:
            color_map = {"Active": "#059669", "Blocked": "#DC2626", "Blank": "#94A3B8", "NA": "#CBD5E1"}
            figp = px.pie(pb, names="payment_status_norm", values="count", hole=0.55,
                          color="payment_status_norm", color_discrete_map=color_map, title="Payment status mix")
            figp.update_traces(textposition="inside", textinfo="percent+label")
            figp = style_fig(figp, height=360)
            st.plotly_chart(figp, use_container_width=True)
        else:
            st.info("No payment status data.")

    c3, c4 = st.columns(2, gap="large")
    with c3:
        ab = attendance_breakdown(fdf)
        if not ab.empty:
            fig = px.bar(ab, x="attendance_norm", y="count", title="Attendance (visit context)",
                         labels={"attendance_norm":"Attendance","count":"Entries"}, text="count")
            fig.update_traces(marker_color="#0EA5A4", textposition="outside", cliponaxis=False)
            fig = style_fig(fig, height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No attendance data.")
    with c4:
        ed = explain_detail_breakdown(fdf)
        if not ed.empty:
            fig = px.bar(ed.sort_values("Captured %", ascending=True), x="Captured %", y="Explain detail", orientation="h",
                         title="New explain-detail capture (4 follow-up questions)", text="Captured %")
            fig.update_traces(marker_color="#8B5CF6", texttemplate="%{text:.0f}%", textposition="outside", cliponaxis=False)
            fig.update_xaxes(range=[0,100])
            fig = style_fig(fig, height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No explain-detail data yet.")

    st.divider()
    st.subheader("Per-person summary (detailed)")
    st.caption("Detailed KPI table for the selected filters. Download for sharing/review.")
    if not pk.empty:
        st.dataframe(pk, use_container_width=True, hide_index=True, height=360)
        csv = pk.to_csv(index=False).encode("utf-8")
        st.download_button("Download person KPIs (CSV)", csv, file_name="person_kpis.csv", mime="text/csv")
    else:
        st.info("No person data for selected filters.")

# ---- Person performance ----
with tab_person:
    st.subheader("Checklist compliance by person")
    st.caption("Percent of visits where each checklist item was marked Yes (of answered). Use this to see who is doing the checklist properly.")
    comp = checklist_compliance_by_person(fdf)
    if not comp.empty:
        st.dataframe(comp, use_container_width=True, hide_index=True, height=320)

        items = [c for c in comp.columns if c.endswith(" %") and c not in ["Avg completion %"]]
        if items:
            melt = comp.melt(id_vars=["Person"], value_vars=items, var_name="Checklist item", value_name="Yes %")
            melt["Checklist item"] = melt["Checklist item"].str.replace(" %", "", regex=False)
            fig_h = px.density_heatmap(
                melt, x="Checklist item", y="Person", z="Yes %",
                color_continuous_scale=["#FEE2E2", "#FEF3C7", "#D1FAE5", "#059669"],
                text_auto=True,
            )
            fig_h.update_traces(hovertemplate="<b>%{y}</b><br>%{x}: %{z}%<extra></extra>")
            fig_h = style_fig(fig_h, height=max(320, 42 * len(comp["Person"].unique())))
            fig_h.update_layout(xaxis=dict(tickangle=-25))
            st.plotly_chart(fig_h, use_container_width=True)
    else:
        st.info("No data.")

    st.divider()
    st.subheader("Individual person drill-down")
    st.caption("Pick a person to review their actual responses and generate an evidence-based behaviour summary.")
    person_list = sorted({str(p).strip() for p in df["person"].dropna().tolist() if str(p).strip()}, key=lambda s: s.lower())
    sel_person = st.selectbox("Select person", person_list, key="drill_person")
    if sel_person:
        p_df = filter_df(
            df, person=sel_person,
            area=f_area if f_area != "All" else None,
            zone=f_zone if f_zone != "All" else None,
            store=None,
            date_from=date_from, date_to=date_to,
            payment_status=f_pay if f_pay != "All" else None,
            display=f_display, commitment=f_commit,
        )

        pk_one = person_kpis(p_df)
        if not pk_one.empty:
            row = pk_one.iloc[0].to_dict()
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Visits", int(row.get("Visits", 0)))
            m2.metric("Avg completion", f"{row.get('Avg checklist completion %', 0)}%")
            m3.metric("Commitment %", f"{row.get('Commitment Yes %', 0)}%")
            m4.metric("Display %", f"{row.get('Display Yes %', 0)}%")
            m5.metric("Scheme explained %", f"{row.get('Scheme explained %', 0)}%")
            m6.metric("Blocked #", int(row.get("Blocked #", 0)))
            with st.expander("Full KPI row", expanded=False):
                st.dataframe(pk_one, use_container_width=True, hide_index=True)

        st.markdown("**Visit trend (Daily / Weekly / Monthly)**")
        p_freq_label = st.radio("Time view", ["Daily", "Weekly", "Monthly"], horizontal=True, key="person_time")
        p_freq = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[p_freq_label]
        tp1, tp2 = st.columns(2, gap="large")
        with tp1:
            ts_one = timeseries(p_df, freq=p_freq)
            if not ts_one.empty:
                fig_t = px.bar(ts_one, x="period", y="visits", labels={"period": "Period", "visits": "Visits"},
                               title=f"{p_freq_label} visits — {sel_person}")
                fig_t.update_traces(marker_color=PRIMARY, hovertemplate="<b>%{x|%d-%m-%Y}</b><br>Visits: %{y}<extra></extra>")
                fig_t = style_fig(fig_t, height=280)
                st.plotly_chart(fig_t, use_container_width=True)
            else:
                st.info("No timestamped data for this person.")
        with tp2:
            ts_one2 = timeseries(p_df, freq=p_freq)
            if not ts_one2.empty:
                fig_c = px.line(ts_one2, x="period", y="avg_completion", markers=True,
                                labels={"period": "Period", "avg_completion": "Avg completion %"},
                                title=f"{p_freq_label} avg checklist completion — {sel_person}")
                fig_c.update_traces(line=dict(color=ACCENT, width=3), marker=dict(size=7),
                                    hovertemplate="<b>%{x|%d-%m-%Y}</b><br>Completion: %{y}%<extra></extra>")
                fig_c = style_fig(fig_c, height=280)
                st.plotly_chart(fig_c, use_container_width=True)
            else:
                st.info("No completion trend data.")

            st.markdown("**When this person visits (day of week)**")
        wd = visits_by_weekday(p_df)
        if not wd.empty:
            fig = px.bar(wd, x="weekday", y="Visits", title="Visits by day of week",
                         category_orders={"weekday": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]},
                         text="Visits")
            fig.update_traces(marker_color=PRIMARY_LIGHT, textposition="outside", cliponaxis=False)
            fig = style_fig(fig, height=280)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No weekday data.")

        st.markdown("**Customer visit frequency**")
        st.caption("How often each customer was visited by the selected person (all customers shown).")
        if "Store name" in p_df.columns:
            vdf = p_df.copy()
            grp = vdf.groupby("Store name", dropna=False)
            freq = grp.size().reset_index(name="Visit count")
            if "timestamp_dt" in vdf.columns:
                dates = grp["timestamp_dt"].apply(
                    lambda s: sorted([d for d in pd.to_datetime(s, errors="coerce").dropna()])
                ).reset_index(name="dates")
                freq = freq.merge(dates, on="Store name", how="left")
                freq["Visit dates"] = freq["dates"].apply(
                    lambda ds: ", ".join([pd.Timestamp(d).strftime("%d-%m-%Y") for d in ds]) if isinstance(ds, list) and len(ds) > 0 else "Date not available"
                )
                freq["Last visit dt"] = freq["dates"].apply(lambda ds: ds[-1] if isinstance(ds, list) and len(ds) > 0 else pd.NaT)
                freq["Last visit"] = pd.to_datetime(freq["Last visit dt"], errors="coerce").dt.strftime("%d-%m-%Y").fillna("N/A")
            else:
                freq["Visit dates"] = "Date not available"
                freq["Last visit"] = "N/A"
            freq = freq.sort_values(["Visit count", "Store name"], ascending=[False, True]).reset_index(drop=True)

            freq_chart = freq.sort_values(["Visit count", "Store name"], ascending=[True, True])
            if not freq_chart.empty:
                fig_v = px.bar(
                    freq_chart, x="Visit count", y="Store name", orientation="h",
                    title=f"Visit frequency by customer (all {len(freq_chart)})",
                    labels={"Store name": "Customer / store"},
                    text="Visit count",
                )
                fig_v.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False)
                fig_v = style_fig(fig_v, height=max(420, 32 * len(freq_chart)))
                fig_v.update_layout(margin=dict(l=10, r=30, t=50, b=10))
                st.plotly_chart(fig_v, use_container_width=True)
            else:
                st.info("No customer visit data.")

            with st.expander("Customer visit summary table (all visit dates)", expanded=False):
                st.dataframe(
                    freq[["Store name", "Visit count", "Visit dates"]].rename(columns={"Store name": "Customer / store"}),
                    use_container_width=True, hide_index=True, height=260
                )
        else:
            st.info("Store name column not available.")

        st.markdown("**'Did you explain?' coverage (4-point pitch) + new detail answers**")
        st.caption("Multi-choice coverage plus the 4 new detail questions (margin feedback, book-policy explanation, USP shared, wide-basket examples).")
        ex = explain_option_breakdown(p_df)
        ex_cols = st.columns(2, gap="large")
        with ex_cols[0]:
            if not ex.empty:
                st.dataframe(ex, use_container_width=True, hide_index=True, height=180)
            else:
                st.info("No explain-point data.")
        with ex_cols[1]:
            detail_rows = []
            if "margin_detail_filled" in p_df.columns:
                detail_rows.append({"Detail question": "Margin explained + feedback", "Filled %": round(p_df["margin_detail_filled"].mean()*100,1)})
            if "book_policy_detail_filled" in p_df.columns:
                detail_rows.append({"Detail question": "Free/reasonable book policy explained", "Filled %": round(p_df["book_policy_detail_filled"].mean()*100,1)})
            if "Did you share Sarom's USP stocks? (norm)" in p_df.columns:
                detail_rows.append({"Detail question": "USP stocks shared (Yes)", "Filled %": round((p_df["Did you share Sarom's USP stocks? (norm)"]=="Yes").mean()*100,1)})
            elif "usp_detail_filled" in p_df.columns:
                detail_rows.append({"Detail question": "USP stocks shared (answered)", "Filled %": round(p_df["usp_detail_filled"].mean()*100,1)})
            if "wide_basket_detail_filled" in p_df.columns:
                detail_rows.append({"Detail question": "Wide product-basket example given", "Filled %": round(p_df["wide_basket_detail_filled"].mean()*100,1)})
            if detail_rows:
                ddf = pd.DataFrame(detail_rows)
                st.dataframe(ddf, use_container_width=True, hide_index=True, height=180)
            else:
                st.info("No new explain-detail columns found in data.")

        # show recent actual detail answers
        detail_cols = [c for c in [
            "Who did you explain the margins and what was his feedback?",
            "What was the explanation given regarding Sarom’s free book and reasonable book policy?",
            "Did you share Sarom's USP stocks?",
            "What specific examples demonstrate how Sarom offers a wide product basket across different price points, designs, qualities, and categories?",
        ] if c in p_df.columns]
        if detail_cols:
            with st.expander("Recent explain-detail answers", expanded=False):
                dd = p_df[[c for c in ["Timestamp","Store name"] if c in p_df.columns] + detail_cols].copy()
                if "Timestamp" in dd.columns:
                    dd = dd.sort_values("Timestamp", ascending=False)
                st.dataframe(dd.head(20), use_container_width=True, hide_index=True, height=260)

        st.markdown("**Performance review (from form responses)**")
        st.caption("Brief, evidence-based points from actual visit responses (not just KPIs).")

        def _is_blankish(v):
            s = str(v).strip().lower()
            return s in ["", "na", "n/a", "n a", "nil", "-", "--", "none", "nan"]

        def _note_stat(col):
            if col not in p_df.columns or len(p_df) == 0:
                return None
            s = p_df[col].fillna("").astype(str).str.strip()
            blank = s.str.lower().isin(["", "na", "n/a", "n a", "nil", "-", "--", "none", "nan"])
            filled = p_df.loc[~blank, col].astype(str).str.strip()
            examples = filled.head(2).tolist()
            return {"filled": int((~blank).sum()), "total": int(len(p_df)), "examples": examples}

        total = len(p_df)
        doing_well = []
        improve = []
        next_focus = []

        # explain points
        missed_points = []
        if not ex.empty:
            for _, er in ex.iterrows():
                if float(er.get("Covered %", 100)) < 90:
                    missed_points.append(f"{er['Explain point']} ({er.get('Covered %',0)}% covered)")
        if "explain_count" in p_df.columns and total:
            full4 = int((p_df["explain_count"] == p_df.get("explain_total", 4)).sum())
            if full4 == total:
                doing_well.append("Covers all 4 pitch points in every visit (margin, book policy, USP, product basket).")
            elif full4 > 0:
                if missed_points:
                    improve.append("Misses some pitch points: " + "; ".join(missed_points[:2]) + ".")
        if missed_points and not any("pitch points" in x.lower() for x in improve):
            improve.append("Pitch gap: " + "; ".join(missed_points[:2]) + ".")

        # follow-through
        def _yes_pct(col):
            n = col + " (norm)"
            if n not in p_df.columns or total == 0: return None
            return round((p_df[n] == "Yes").mean() * 100, 1)
        disp = _yes_pct("Does the store have Sarom display?")
        comm = _yes_pct("Store commitment received.")
        scheme = _yes_pct("Explained current incentive/discount scheme")
        target = _yes_pct("Proposed higher bedsheet/fabric order target")
        refill = _yes_pct("Confirmed stock refill quantity with the store")
        oos = _yes_pct("Checked for out-of-stock colours or designs.")
        if disp is not None and disp >= 80:
            doing_well.append(f"Usually confirms Sarom display presence during visits ({disp}% yes).")
        elif disp is not None and disp < 50:
            improve.append(f"Display check/follow-up is weak ({disp}% yes) — confirm display and act where missing.")
            next_focus.append("Check Sarom display at every store and record next action where absent.")
        if comm is not None and comm >= 50:
            doing_well.append(f"Gets customer commitment in a good share of visits ({comm}% yes).")
        elif comm is not None and comm < 20:
            improve.append(f"Commitment is rarely captured ({comm}% yes) — visits end without a clear order commitment.")
            next_focus.append("Close each visit with a clear commitment (qty/value/date) and write it in notes.")
        if scheme is not None and scheme < 60:
            improve.append(f"Scheme/incentive not explained consistently ({scheme}% yes).")
            next_focus.append("Pitch the current scheme/incentive and note which one was offered.")
        if target is not None and target < 60:
            improve.append(f"Higher-order target not proposed consistently ({target}% yes).")
        if refill is not None and refill < 60:
            improve.append(f"Refill quantity not confirmed consistently ({refill}% yes).")
        if oos is not None and oos >= 80:
            doing_well.append(f"Regularly checks OOS colours/designs ({oos}% yes).")

        # note quality from actual responses
        comp_note = _note_stat("Notes — competitor product, price, and fabric details")
        commit_note = _note_stat("Notes — proposed target and customer commitment")
        pay_note = _note_stat("Notes — payment status or issues")
        fb_note = _note_stat("Notes — collection name and feedback")

        def _has_detail(texts, keywords):
            joined = " ".join(texts).lower()
            return any(k in joined for k in keywords)

        if comp_note:
            if comp_note["filled"] == 0:
                improve.append("Competitor notes are mostly NA/blank — no usable product/price/fabric intel captured.")
                next_focus.append("Capture competitor product + price + fabric in every visit (specific, not NA).")
            else:
                if _has_detail(comp_note["examples"], ["price", "rs", "₹", "gsm", "fabric", "cotton", "velvet", "micro"]):
                    doing_well.append("Competitor notes sometimes include useful detail (product/price/fabric).")
                else:
                    improve.append("Competitor notes are brief/vague — add product name, price, and fabric.")
                    next_focus.append("Write competitor details as: product + price + fabric.")
        if commit_note:
            if commit_note["filled"] == 0:
                improve.append("Commitment/target notes are blank — no record of what customer agreed.")
            else:
                if not _has_detail(commit_note["examples"], ["lakh", "lac", "rs", "₹", "qty", "piece", "order", "month", "week", "date"]):
                    improve.append("Commitment notes lack clear qty/value/date; make the next step measurable.")
                    next_focus.append("Record commitment with qty/value and expected date.")
        if pay_note and pay_note["filled"] > 0:
            doing_well.append("Records payment issues/notes when present (useful for follow-up).")
        # payment blocked but no note
        if "payment_status_norm" in p_df.columns:
            blocked = p_df[p_df["payment_status_norm"] == "Blocked"]
            if len(blocked) > 0:
                blocked_no_note = 0
                if "Notes — payment status or issues" in p_df.columns:
                    blocked_no_note = int(blocked["Notes — payment status or issues"].fillna("").astype(str).str.strip().str.lower().isin(["","na","n/a","n a","nil","-","--"]).sum())
                if blocked_no_note > 0:
                    improve.append(f"{blocked_no_note} blocked-payment visit(s) have no clear payment note/next step.")
                    next_focus.append("For blocked payments, note reason + next follow-up owner/date.")

        # dedupe and cap
        def _dedupe(items):
            out=[]; seen=set()
            for x in items:
                k=x.strip().lower()
                if k and k not in seen:
                    out.append(x); seen.add(k)
            return out
        doing_well = _dedupe(doing_well)[:3]
        improve = _dedupe(improve)[:4]
        next_focus = _dedupe(next_focus)[:3]
        if not doing_well:
            doing_well = ["Visits are being logged; use the points below to improve quality and follow-through."]
        if not improve:
            improve = ["No major gaps detected in the selected period. Keep notes specific and actionable."]
        if not next_focus:
            next_focus = ["Keep capturing competitor price/fabric and close each visit with a clear commitment."]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Doing well**")
            for x in doing_well:
                st.markdown(f"- {x}")
        with c2:
            st.markdown("**Needs improvement**")
            for x in improve:
                st.markdown(f"- {x}")
        with c3:
            st.markdown("**Next visit focus**")
            for i, x in enumerate(next_focus, 1):
                st.markdown(f"{i}. {x}")

        # evidence from actual responses
        with st.expander("Evidence from form responses (examples)", expanded=False):
            ev_cols = [
                ("Competitor detail note", "Notes — competitor product, price, and fabric details"),
                ("Commitment/target note", "Notes — proposed target and customer commitment"),
                ("Payment note", "Notes — payment status or issues"),
                ("Collection/feedback note", "Notes — collection name and feedback"),
            ]
            for label, col in ev_cols:
                if col in p_df.columns:
                    vals = p_df[col].fillna("").astype(str).str.strip()
                    real = vals[~vals.str.lower().isin(["","na","n/a","n a","nil","-","--"])].head(2).tolist()
                    if real:
                        st.markdown(f"**{label}**")
                        for v in real:
                            st.markdown(f"- {v[:220]}")
                    else:
                        st.markdown(f"**{label}:** mostly NA/blank")

        st.markdown("**Recent visits (what this person answered)**")
        show_cols = [c for c in [
            "Timestamp", "Store name", "Area", "Zone", "payment_status_norm", "checklist_completion_pct",
            "Did you explain?", "Reviewed fast-moving bedsheet since last visit", "Checked for out-of-stock colours or designs.",
            "Confirmed stock refill quantity with the store", "Explained current incentive/discount scheme",
            "Proposed higher bedsheet/fabric order target", "Showed the customer the additional savings from a higher order value.",
            "Store commitment received.", "Does the store have Sarom display?",
            "Competitor Analysis in Bedding", "Notes — payment status or issues",
            "Notes — competitor product, price, and fabric details", "Notes — proposed target and customer commitment",
            "Notes — collection name and feedback"
        ] if c in p_df.columns]
        st.dataframe(p_df[show_cols].head(50), use_container_width=True, hide_index=True, height=360)

# ---- Visit responses ----
with tab_responses:
    st.subheader("Visit responses — who answered what")
    st.caption("Actual form responses for the selected filters. Use column picker to focus on what matters.")
    default_cols = [c for c in [
        "Timestamp", "person", "Store name", "Area", "Zone", "payment_status_norm", "checklist_completion_pct",
        "Did you explain?", "Reviewed fast-moving bedsheet since last visit", "Checked for out-of-stock colours or designs.",
        "Confirmed stock refill quantity with the store", "Competitor Analysis in Bedding", "Marked payment status",
        "Explained current incentive/discount scheme", "Proposed higher bedsheet/fabric order target",
        "Store commitment received.", "Does the store have Sarom display?", "Notes — payment status or issues",
        "Notes — proposed target and customer commitment"
    ] if c in fdf.columns]
    all_cols = sorted([c for c in fdf.columns if c not in ["timestamp_dt", "date", "week", "month", "day_name"] and not c.endswith(" (norm)")], key=lambda s: s.lower())
    default_cols = [c for c in default_cols if c in all_cols]
    cols = st.multiselect("Columns to show", options=all_cols, default=default_cols)
    show_df = fdf.copy()
    if "timestamp_dt" in show_df.columns:
        show_df = show_df.sort_values("timestamp_dt", ascending=False)
    st.dataframe(show_df[cols] if cols else show_df, use_container_width=True, hide_index=True, height=520)
    st.download_button("Download filtered visits (CSV)", show_df.to_csv(index=False).encode("utf-8"),
                       file_name="visits_filtered.csv", mime="text/csv")

    st.divider()
    st.subheader("Payment issues / blocked / follow-up notes")
    st.caption("Visits flagged as blocked or carrying payment/issue notes.")
    issues = store_issues(fdf)
    if not issues.empty:
        st.dataframe(issues, use_container_width=True, hide_index=True, height=320)
    else:
        st.info("No blocked/payment-issue rows in current filter.")

# ---- Customer insights ----
with tab_insights:
    st.subheader("Customer insights: what they have, what's missing, what they need")
    st.caption(
        "Goal: understand each customer/store from visit responses — what is missing at the store, what they asked for, "
        "where competitors are winning, and what marketing/sales should do next."
    )

    def _meaningful(series):
        return series.fillna("").astype(str).str.strip().str.lower().replace(
            {"na": "", "n/a": "", "n.a": "", "n.a.": "", "nil": "", "-": "", "--": "", "n a": ""}, regex=False
        ).ne("")

    def _norm_col(df_in, col):
        n = col + " (norm)"
        return n if n in df_in.columns else None

    # Build per-store latest-visit view (within current filters)
    base = fdf.copy()
    if "timestamp_dt" in base.columns:
        base = base.sort_values("timestamp_dt")
    else:
        base = base.copy()

    if not base.empty and "Store name" in base.columns:
        latest_idx = base.groupby("Store name", dropna=False)["timestamp_dt"].idxmax() if "timestamp_dt" in base.columns else base.groupby("Store name", dropna=False).tail(1).index
        latest = base.loc[latest_idx].copy() if "timestamp_dt" in base.columns else base.drop_duplicates(subset=["Store name"], keep="last").copy()

        def gap_list(row):
            gaps = []
            checks = [
                ("No Sarom display", "Does the store have Sarom display?", "No"),
                ("No commitment received", "Store commitment received.", "No"),
                ("Scheme not explained", "Explained current incentive/discount scheme", "No"),
                ("Higher-order target not proposed", "Proposed higher bedsheet/fabric order target", "No"),
                ("Savings not shown", "Showed the customer the additional savings from a higher order value.", "No"),
                ("Stock not reviewed", "Reviewed fast-moving bedsheet since last visit", "No"),
                ("OOS not checked", "Checked for out-of-stock colours or designs.", "No"),
                ("Refill qty not confirmed", "Confirmed stock refill quantity with the store", "No"),
            ]
            for label, col, bad in checks:
                ncol = _norm_col(latest, col)
                if ncol and str(row.get(ncol, "")) == bad:
                    gaps.append(label)
                elif ncol and str(row.get(ncol, "")) in ["Blank", "NA", "Other"]:
                    # treat missing/unclear as gap for key commercial items
                    if col in ["Does the store have Sarom display?", "Store commitment received.", "Explained current incentive/discount scheme", "Proposed higher bedsheet/fabric order target"]:
                        gaps.append(label.replace("No ", "Unclear: ").replace("not ", "unclear: "))
            if str(row.get("payment_status_norm", "")) == "Blocked":
                gaps.append("Payment blocked")
            # missing insight capture
            if "Notes — competitor product, price, and fabric details" in row.index:
                v = str(row.get("Notes — competitor product, price, and fabric details", "")).strip().lower()
                if v in ["", "na", "n/a", "n a", "nil", "-", "--"]:
                    gaps.append("Competitor details missing")
            if "Notes — proposed target and customer commitment" in row.index:
                v = str(row.get("Notes — proposed target and customer commitment", "")).strip().lower()
                if v in ["", "na", "n/a", "n a", "nil", "-", "--"]:
                    gaps.append("Commitment/target notes missing")
            return "; ".join(gaps)

        latest["Gaps / missing"] = latest.apply(gap_list, axis=1)
        latest["Gap count"] = latest["Gaps / missing"].apply(lambda x: 0 if not str(x).strip() else len([p for p in str(x).split(";") if p.strip()]))

        # ---- Customer behavior charts ----
        st.markdown("**Customer behaviour over visits (all filtered visits)**")
        st.caption("How stores are behaving across visits: repeat coverage, follow-through, and visit quality trends.")

        store_agg = fdf.groupby("Store name").agg(
            Visits=("Store name","size"),
            Unique_persons=("person","nunique") if "person" in fdf.columns else ("Store name","size"),
            Avg_completion=("checklist_completion_pct","mean") if "checklist_completion_pct" in fdf.columns else ("Store name","size"),
            Commitment_yes_pct=("Store commitment received. (norm)", lambda s: round((s=="Yes").mean()*100,1)) if "Store commitment received. (norm)" in fdf.columns else ("Store name","size"),
            Display_yes_pct=("Does the store have Sarom display? (norm)", lambda s: round((s=="Yes").mean()*100,1)) if "Does the store have Sarom display? (norm)" in fdf.columns else ("Store name","size"),
            Blocked_pct=("payment_status_norm", lambda s: round((s=="Blocked").mean()*100,1)) if "payment_status_norm" in fdf.columns else ("Store name","size"),
            Last_visit=("timestamp_dt","max") if "timestamp_dt" in fdf.columns else ("Store name","size"),
        ).reset_index()
        if "Avg_completion" in store_agg.columns:
            store_agg["Avg_completion"] = pd.to_numeric(store_agg["Avg_completion"], errors="coerce").round(1)

        cb1, cb2 = st.columns(2, gap="large")
        with cb1:
            if not store_agg.empty:
                top_freq = store_agg.sort_values(["Visits","Store name"], ascending=[True, True]).tail(15)
                fig = px.bar(top_freq, x="Visits", y="Store name", orientation="h",
                             title="Most visited customers/stores (top 15)", text="Visits",
                             labels={"Store name":"Customer / store"})
                fig.update_traces(marker_color="#6366F1", textposition="outside", cliponaxis=False)
                fig = style_fig(fig, height=max(320, 28*len(top_freq)))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No store visit data.")
        with cb2:
            if "timestamp_dt" in fdf.columns and fdf["timestamp_dt"].notna().any():
                ts_store = timeseries(fdf, freq="M")
                if not ts_store.empty:
                    fig = px.line(ts_store, x="period", y="visits", markers=True,
                                  title="Customer visit volume over time (monthly)",
                                  labels={"period":"Month","visits":"Visits"})
                    fig.update_traces(line=dict(color=PRIMARY, width=3), marker=dict(size=7))
                    fig = style_fig(fig, height=320)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No time trend data.")
            else:
                st.info("No timestamp data.")

        cb3, cb4 = st.columns(2, gap="large")
        with cb3:
            if not store_agg.empty:
                fig = px.scatter(
                    store_agg, x="Visits", y="Avg_completion", hover_name="Store name",
                    size="Visits", color="Blocked_pct",
                    title="Store behaviour: visit frequency vs checklist completion",
                    labels={"Avg_completion":"Avg checklist completion %","Blocked_pct":"Blocked %"},
                )
                fig.update_traces(marker=dict(opacity=0.8, line=dict(width=1, color="#FFFFFF")))
                fig.update_yaxes(range=[0,100], ticksuffix="%")
                fig = style_fig(fig, height=340)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No store behaviour data.")
        with cb4:
            # follow-through across all visits (overall customer response signals)
            signals = []
            sig_map = [
                ("Commitment received", "Store commitment received. (norm)"),
                ("Sarom display present", "Does the store have Sarom display? (norm)"),
                ("Scheme explained", "Explained current incentive/discount scheme (norm)"),
                ("Target proposed", "Proposed higher bedsheet/fabric order target (norm)"),
                ("Refill confirmed", "Confirmed stock refill quantity with the store (norm)"),
                ("OOS checked", "Checked for out-of-stock colours or designs. (norm)"),
            ]
            for label, col in sig_map:
                if col in fdf.columns:
                    s = fdf[col]
                    denom = len(s)
                    if denom:
                        signals.append({"Signal": label, "Yes %": round((s=="Yes").mean()*100,1), "No %": round((s=="No").mean()*100,1), "Blank/Other %": round(((~s.isin(["Yes","No"]))).mean()*100,1)})
            sig_df = pd.DataFrame(signals)
            if not sig_df.empty:
                melt = sig_df.melt(id_vars=["Signal"], value_vars=["Yes %","No %","Blank/Other %"], var_name="Response", value_name="Percent")
                fig = px.bar(melt, x="Percent", y="Signal", color="Response", orientation="h", barmode="stack",
                             title="Customer follow-through signals (all visits)",
                             color_discrete_map={"Yes %":"#16A34A","No %":"#DC2626","Blank/Other %":"#CBD5E1"})
                fig.update_xaxes(range=[0,100], ticksuffix="%")
                fig = style_fig(fig, height=340)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No follow-through signal data.")

        st.markdown("**Single-visit / latest-visit behaviour signals**")
        st.caption("These focus on the latest visit per store to show the current state of each customer.")

        # ---- Gap overview ----
        st.markdown("**Where customers/stores need attention (latest visit per store)**")
        gap_counts = {
            "No Sarom display": 0,
            "No commitment": 0,
            "Scheme not explained": 0,
            "Target not proposed": 0,
            "Payment blocked": 0,
            "Refill not confirmed": 0,
            "Competitor details missing": 0,
        }
        def _count_norm(col, val):
            ncol = _norm_col(latest, col)
            if not ncol: return 0
            return int((latest[ncol] == val).sum())
        gap_counts["No Sarom display"] = _count_norm("Does the store have Sarom display?", "No")
        gap_counts["No commitment"] = _count_norm("Store commitment received.", "No")
        gap_counts["Scheme not explained"] = _count_norm("Explained current incentive/discount scheme", "No")
        gap_counts["Target not proposed"] = _count_norm("Proposed higher bedsheet/fabric order target", "No")
        gap_counts["Payment blocked"] = int((latest.get("payment_status_norm", pd.Series(dtype=str)) == "Blocked").sum()) if "payment_status_norm" in latest.columns else 0
        gap_counts["Refill not confirmed"] = _count_norm("Confirmed stock refill quantity with the store", "No")
        if "Notes — competitor product, price, and fabric details" in latest.columns:
            s = latest["Notes — competitor product, price, and fabric details"].fillna("").astype(str).str.strip().str.lower()
            gap_counts["Competitor details missing"] = int(s.isin(["", "na", "n/a", "n a", "nil", "-", "--"]).sum())

        gap_df = pd.DataFrame({"Gap / missing signal": list(gap_counts.keys()), "Stores (latest visit)": list(gap_counts.values())})
        gap_df = gap_df.sort_values("Stores (latest visit)", ascending=False)

        g1, g2 = st.columns([1, 2])
        with g1:
            st.dataframe(gap_df, use_container_width=True, hide_index=True, height=280)
        with g2:
            fig_gap = px.bar(gap_df, x="Stores (latest visit)", y="Gap / missing signal", orientation="h",
                             labels={"Stores (latest visit)": "Number of stores", "Gap / missing signal": ""})
            fig_gap.update_traces(marker_color="#DC2626")
            fig_gap = style_fig(fig_gap, height=280, title="Stores with missing signals (latest visit)")
            fig_gap.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_gap, use_container_width=True)

        sg1, sg2 = st.columns(2, gap="large")
        with sg1:
            # payment status on latest visit per store
            if "payment_status_norm" in latest.columns:
                pay = latest["payment_status_norm"].fillna("Blank").value_counts().reset_index()
                pay.columns = ["Payment status", "Stores"]
                color_map = {"Active":"#059669","Blocked":"#DC2626","Blank":"#94A3B8","NA":"#CBD5E1"}
                fig = px.bar(pay, x="Payment status", y="Stores", color="Payment status",
                             color_discrete_map=color_map, title="Latest payment status by store", text="Stores")
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig = style_fig(fig, height=300)
                st.plotly_chart(fig, use_container_width=True)
        with sg2:
            # stores by number of gaps (latest visit)
            if "Gap count" in latest.columns:
                gap_bins = latest["Gap count"].value_counts().sort_index().reset_index()
                gap_bins.columns = ["Gap count", "Stores"]
                gap_bins["Gap count"] = gap_bins["Gap count"].astype(str)
                fig = px.bar(gap_bins, x="Gap count", y="Stores", title="How many gaps stores have (latest visit)",
                             text="Stores", labels={"Gap count":"Number of gaps"})
                fig.update_traces(marker_color=ACCENT, textposition="outside", cliponaxis=False)
                fig = style_fig(fig, height=300)
                st.plotly_chart(fig, use_container_width=True)

        # ---- Store priority table ----
        st.markdown("**Store priority table (what is missing / needs action)**")
        st.caption("Sorted by gap count. Use this to decide which stores need display, follow-up, scheme pitch, commitment, or payment action.")
        show_cols = [c for c in [
            "Store name", "Area", "Zone", "person", "Timestamp", "payment_status_norm",
            "Does the store have Sarom display?", "Explained current incentive/discount scheme",
            "Proposed higher bedsheet/fabric order target", "Store commitment received.",
            "Confirmed stock refill quantity with the store",
            "Gap count", "Gaps / missing",
            "Notes — payment status or issues", "Notes — proposed target and customer commitment",
        ] if c in latest.columns]
        priority = latest[show_cols].sort_values(["Gap count", "Timestamp"] if "Timestamp" in show_cols else ["Gap count"], ascending=[False, False]).reset_index(drop=True)
        st.dataframe(priority, use_container_width=True, hide_index=True, height=360)
        st.download_button("Download store priority table (CSV)", priority.to_csv(index=False).encode("utf-8"),
                           file_name="store_priority_gaps.csv", mime="text/csv")

    else:
        st.info("No store data for current filters.")

    st.divider()
    # ---- What customers need / said ----
    st.subheader("What customers are saying / asking for")
    st.caption("Real captured notes — use these to understand customer needs, objections, and price/product gaps.")
    n1, n2 = st.columns(2, gap="large")
    with n1:
        st.markdown("**Customer commitment / target / objection notes**")
        note_col = "Notes — proposed target and customer commitment"
        if note_col in fdf.columns:
            t = fdf[["Timestamp","person","Store name","Area","Zone",note_col]].copy()
            t = t[_meaningful(t[note_col])].sort_values("Timestamp", ascending=False) if "Timestamp" in t.columns else t[_meaningful(t[note_col])]
            st.dataframe(t.head(50), use_container_width=True, hide_index=True, height=280)
        else:
            st.info("No data.")

        st.markdown("**Payment issues / follow-up needed**")
        pay_col = "Notes — payment status or issues"
        if pay_col in fdf.columns:
            t = fdf[["Timestamp","person","Store name","Area","Zone","payment_status_norm",pay_col]].copy()
            t = t[_meaningful(t[pay_col]) | (t.get("payment_status_norm","") == "Blocked")]
            t = t.sort_values("Timestamp", ascending=False) if "Timestamp" in t.columns else t
            st.dataframe(t.head(50), use_container_width=True, hide_index=True, height=260)
        else:
            st.info("No data.")

    with n2:
        st.markdown("**Collection / customer response feedback**")
        fb_col = "Notes — collection name and feedback"
        if fb_col in fdf.columns:
            t = fdf[["Timestamp","person","Store name","Area","Zone","Which new collection reached the collection recently?",fb_col]].copy()
            t = t[_meaningful(t[fb_col]) | _meaningful(t["Which new collection reached the collection recently?"]) if "Which new collection reached the collection recently?" in t.columns else _meaningful(t[fb_col])]
            t = t.sort_values("Timestamp", ascending=False) if "Timestamp" in t.columns else t
            st.dataframe(t.head(50), use_container_width=True, hide_index=True, height=280)
        else:
            st.info("No data.")

        st.markdown("**Competitor product/price/fabric details (what customer is comparing)**")
        comp_col = "Notes — competitor product, price, and fabric details"
        if comp_col in fdf.columns:
            cols_c = [c for c in ["Timestamp","person","Store name","Zone","Competitor Analysis in Bedding","What is competitor's fast-moving collection?","Which is Sarom's similar product compared with competitor's product.",comp_col] if c in fdf.columns]
            t = fdf[cols_c].copy()
            t = t[_meaningful(t[comp_col])]
            t = t.sort_values("Timestamp", ascending=False) if "Timestamp" in t.columns else t
            st.dataframe(t.head(50), use_container_width=True, hide_index=True, height=260)
        else:
            st.info("No data.")

    st.divider()
    # ---- Competitor signals ----
    st.subheader("Competitor & product signals")
    st.caption("What customers are buying/considering from competitors, and where Sarom maps against it.")
    i1, i2 = st.columns(2, gap="large")
    with i1:
        st.markdown("**Top competitor fast-moving collections (mentioned)**")
        tv = top_text_values(fdf, "What is competitor's fast-moving collection?", 20)
        if not tv.empty:
            st.dataframe(tv, use_container_width=True, hide_index=True, height=260)
        else:
            st.info("No data.")
        st.markdown("**Competitor analysis (Bedding) mentions**")
        tv2 = top_text_values(fdf, "Competitor Analysis in Bedding", 15)
        if not tv2.empty:
            st.dataframe(tv2, use_container_width=True, hide_index=True, height=220)
        else:
            st.info("No data.")
    with i2:
        st.markdown("**Sarom similar product vs competitor (mapping)**")
        tv3 = top_text_values(fdf, "Which is Sarom's similar product compared with competitor's product.", 20)
        if not tv3.empty:
            st.dataframe(tv3, use_container_width=True, hide_index=True, height=260)
        else:
            st.info("No data.")
        st.markdown("**New collections reached recently**")
        tv4 = top_text_values(fdf, "Which new collection reached the collection recently?", 20)
        if not tv4.empty:
            st.dataframe(tv4, use_container_width=True, hide_index=True, height=220)
        else:
            st.info("No data.")

    st.divider()
    # ---- Store deep dive / one-pager ----
    st.subheader("Customer profile (one-page report)")
    st.caption("Select a store to get a one-page brief: what the customer wants/needs, what's missing, and what to focus on in the next visit.")
    store_list = ["(select)"] + sorted({str(x).strip() for x in df["Store name"].dropna().tolist() if str(x).strip()}, key=lambda s: s.lower()) if "Store name" in df.columns else ["(select)"]
    store_pick = st.selectbox("Pick a store", store_list, key="ins_store")
    if store_pick and store_pick != "(select)":
        sdf = df[df["Store name"] == store_pick].copy()
        if "timestamp_dt" in sdf.columns:
            sdf = sdf.sort_values("timestamp_dt", ascending=False)
        latest_row = sdf.iloc[0] if not sdf.empty else None

        if latest_row is not None:
            def _val(row, col):
                v = str(row.get(col, "")).strip()
                if v.lower() in ["", "na", "n/a", "n a", "nil", "-", "--"]:
                    return ""
                return v

            def _norm(row, col):
                ncol = col + " (norm)"
                if ncol in row.index:
                    return str(row.get(ncol, ""))
                return ""

            last_dt = latest_row.get("timestamp_dt")
            last_visit = last_dt.strftime("%d-%m-%Y") if pd.notna(last_dt) else _val(latest_row, "Timestamp")[:10]
            contact = _val(latest_row, "Store Meeting Contact")
            area = _val(latest_row, "Area") or "-"
            zone = _val(latest_row, "Zone") or "-"
            last_by = _val(latest_row, "person") or "-"
            pay = str(latest_row.get("payment_status_norm", latest_row.get("Marked payment status", "-")))

            # header metrics
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Visits (all time)", len(sdf))
            d2.metric("Last visit", last_visit)
            d3.metric("Last met by", last_by)
            d4.metric("Payment status", pay)
            d5.metric("Checklist completion", f"{latest_row.get('checklist_completion_pct', 0)}%")
            st.caption(f"Store: {store_pick}  •  Area/Zone: {area} / {zone}  •  Contact: {contact or 'Not captured'}")

            # collect signals
            has_items = []
            missing_items = []
            next_focus = []

            def _status(label, col, action_if_missing=None, action_if_unclear=None):
                v = _norm(latest_row, col)
                if v == "Yes":
                    has_items.append(label)
                elif v == "No":
                    missing_items.append(label)
                    if action_if_missing:
                        next_focus.append(action_if_missing)
                elif v in ["Blank", "NA", "Other"]:
                    missing_items.append(f"{label} (unclear/not captured)")
                    if action_if_unclear:
                        next_focus.append(action_if_unclear)

            _status("Sarom display present", "Does the store have Sarom display?",
                    "Confirm display status; if missing, plan Sarom display install/refresh.", "Confirm display status and record it.")
            _status("Scheme/incentive explained", "Explained current incentive/discount scheme",
                    "Pitch the current scheme/incentive clearly and note which one was offered.", "Explain scheme/incentive and capture which one.")
            _status("Higher-order target proposed", "Proposed higher bedsheet/fabric order target",
                    "Propose a clear higher-order target (qty/value) based on store potential.", None)
            _status("Savings shown", "Showed the customer the additional savings from a higher order value.",
                    "Show savings from a higher order value (simple margin/amount example).", None)
            _status("Commitment received", "Store commitment received.",
                    "Close with a specific commitment (order qty/value/date) and record it.", "Get a clear commitment (qty/value/date) and record it.")
            _status("Fast-moving stock reviewed", "Reviewed fast-moving bedsheet since last visit",
                    "Review fast-moving bedsheets and note what is selling.", None)
            _status("OOS checked", "Checked for out-of-stock colours or designs.",
                    "Check OOS colours/designs and list what to refill.", None)
            _status("Refill quantity confirmed", "Confirmed stock refill quantity with the store",
                    "Confirm refill quantity with the store and note it.", None)

            if pay == "Blocked" or "block" in str(latest_row.get("Marked payment status", "")).lower():
                missing_items.append("Payment blocked / issue pending")
                next_focus.append("Resolve payment blocker first (align with accounts; agree next step/date).")

            # what customer wants / is comparing
            wants = []
            commitment_note = _val(latest_row, "Notes — proposed target and customer commitment")
            if commitment_note:
                wants.append(f"Commitment/target: {commitment_note}")
            payment_note = _val(latest_row, "Notes — payment status or issues")
            if payment_note:
                wants.append(f"Payment/issue: {payment_note}")
            collection = _val(latest_row, "Which new collection reached the collection recently?")
            collection_fb = _val(latest_row, "Notes — collection name and feedback")
            if collection or collection_fb:
                wants.append(f"Collection/feedback: {collection + (' — ' if collection and collection_fb else '') + collection_fb}")
            comp_fast = _val(latest_row, "What is competitor's fast-moving collection?")
            comp_note = _val(latest_row, "Notes — competitor product, price, and fabric details")
            sarom_similar = _val(latest_row, "Which is Sarom's similar product compared with competitor's product.")
            comp_bedding = _val(latest_row, "Competitor Analysis in Bedding")
            if comp_fast or comp_note or sarom_similar or comp_bedding:
                detail = " | ".join([x for x in [f"Competitor fast-moving: {comp_fast}" if comp_fast else "", f"Sarom similar: {sarom_similar}" if sarom_similar else "", f"Detail: {comp_note}" if comp_note else "", f"Bedding: {comp_bedding}" if comp_bedding else ""] if x])
                wants.append(detail)
                if not sarom_similar:
                    next_focus.append("Map Sarom equivalent to competitor fast-moving product and pitch it.")
                if not comp_note:
                    next_focus.append("Capture competitor product + price + fabric (specific details).")
            else:
                next_focus.append("Capture competitor/product comparison (what they sell, price, fabric).")

            # explain points (4-point pitch)
            missing_explain = []
            for label, col in [
                ("Margin vs other brands", "Explained: Margin vs other brands (norm)"),
                ("Free/Reasonable book policy", "Explained: Free/Reasonable book policy (norm)"),
                ("Sarom USP of Stock", "Explained: Sarom USP of Stock (norm)"),
                ("Wide product basket", "Explained: Wide Product Basket (norm)"),
            ]:
                if col in latest_row.index and str(latest_row.get(col, "")) != "Yes":
                    missing_explain.append(label)
            if missing_explain:
                next_focus.append("Cover missed pitch points: " + ", ".join(missing_explain) + ".")

            # dedupe next focus while preserving order
            seen = set()
            next_focus_clean = []
            for x in next_focus:
                if x not in seen:
                    next_focus_clean.append(x); seen.add(x)
            next_focus = next_focus_clean[:6]

            # ---- one-page report layout (single column) ----
            st.markdown("#### Customer one-pager (next visit brief)")
            st.markdown("**What the customer wants / is saying**")
            if wants:
                for w in wants[:6]:
                    st.markdown(f"- {w}")
            else:
                st.info("No clear customer ask captured. Next visit should focus on capturing needs (product/price/commitment).")

            st.markdown("**What is working / already covered**")
            if has_items:
                for x in has_items[:8]:
                    st.markdown(f"- {x}")
            else:
                st.info("No clear positive signals captured in latest visit.")

            st.markdown("**What's missing / blocking**")
            if missing_items:
                for m in missing_items[:8]:
                    st.markdown(f"- {m}")
            else:
                st.success("No major gaps detected on latest visit.")

            st.markdown("**Next visit focus (do this first)**")
            if next_focus:
                for i, a in enumerate(next_focus, 1):
                    st.markdown(f"{i}. {a}")
            else:
                st.success("Maintain relationship: review stock movement, refresh scheme, and confirm next order.")

            # evidence / notes
            with st.expander("Customer voice & evidence (latest visit)", expanded=True):
                note_fields = [
                    ("Commitment / target", "Notes — proposed target and customer commitment"),
                    ("Competitor price/fabric detail", "Notes — competitor product, price, and fabric details"),
                    ("Collection feedback", "Notes — collection name and feedback"),
                    ("Payment note", "Notes — payment status or issues"),
                    ("What was explained", "Did you explain?"),
                    ("Competitor fast-moving", "What is competitor's fast-moving collection?"),
                    ("Sarom similar product", "Which is Sarom's similar product compared with competitor's product."),
                ]
                shown = False
                for label, col in note_fields:
                    val = _val(latest_row, col)
                    if val:
                        st.markdown(f"- **{label}:** {val}")
                        shown = True
                if not shown:
                    st.caption("No detailed notes captured in the latest visit.")

            # downloadable one-pager (DOCX / PDF)
            from io import BytesIO
            fname_base = f"customer_one_pager_{store_pick.replace(' ','_')[:40]}"

            def _build_docx():
                from docx import Document
                from docx.shared import Pt
                doc = Document()
                style = doc.styles['Normal']
                style.font.name = 'Calibri'
                style.font.size = Pt(11)
                doc.add_heading(f"Customer One-Pager — {store_pick}", 0)
                meta = [
                    f"Area/Zone: {area} / {zone}",
                    f"Contact: {contact or 'Not captured'}",
                    f"Last visit: {last_visit} (by {last_by})",
                    f"Visits (all time): {len(sdf)}",
                    f"Payment status: {pay}",
                    f"Checklist completion: {latest_row.get('checklist_completion_pct', 0)}%",
                ]
                for m in meta:
                    p = doc.add_paragraph(m)
                    p.style = doc.styles['Normal']
                def add_section(title, items, numbered=False):
                    doc.add_heading(title, level=1)
                    if not items:
                        doc.add_paragraph("None noted.")
                        return
                    for i, it in enumerate(items, 1):
                        txt = f"{i}. {it}" if numbered else it
                        doc.add_paragraph(txt, style='List Bullet' if not numbered else 'List Number')
                add_section("What the customer wants / is saying", wants[:8] or ["No clear customer ask captured."])
                add_section("What is working / already covered", has_items[:10] or ["No clear positive signals captured."])
                add_section("What's missing / blocking", missing_items[:10] or ["No major gaps detected."])
                add_section("Next visit focus (do this first)", next_focus[:8] or ["Maintain relationship and confirm next order."], numbered=True)
                bio = BytesIO()
                doc.save(bio)
                bio.seek(0)
                return bio.getvalue()

            def _build_pdf():
                from reportlab.lib.pagesizes import A4
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.units import mm
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
                from reportlab.lib import colors
                bio = BytesIO()
                doc = SimpleDocTemplate(bio, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm)
                styles = getSampleStyleSheet()
                styles.add(ParagraphStyle(name='DocTitle', parent=styles['Title'], fontSize=16, leading=20, spaceAfter=8, textColor=colors.HexColor('#1E3A8A')))
                styles.add(ParagraphStyle(name='Sec', parent=styles['Heading2'], fontSize=11, leading=14, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor('#1F2937')))
                styles.add(ParagraphStyle(name='BodySmall', parent=styles['Normal'], fontSize=9.5, leading=12, spaceAfter=2))
                story = []
                story.append(Paragraph(f"Customer One-Pager — {store_pick}", styles['DocTitle']))
                meta = [
                    f"<b>Area/Zone:</b> {area} / {zone}",
                    f"<b>Contact:</b> {contact or 'Not captured'}",
                    f"<b>Last visit:</b> {last_visit} (by {last_by}) &nbsp; | &nbsp; <b>Visits:</b> {len(sdf)} &nbsp; | &nbsp; <b>Payment:</b> {pay} &nbsp; | &nbsp; <b>Checklist:</b> {latest_row.get('checklist_completion_pct', 0)}%",
                ]
                for m in meta:
                    story.append(Paragraph(m, styles['BodySmall']))
                story.append(Spacer(1, 4*mm))
                def add_sec(title, items, numbered=False):
                    story.append(Paragraph(title, styles['Sec']))
                    if not items:
                        story.append(Paragraph("None noted.", styles['BodySmall']))
                        return
                    flow = ListFlowable(
                        [ListItem(Paragraph(str(it), styles['BodySmall']), leftIndent=8) for it in items],
                        bulletType='1' if numbered else 'bullet', leftIndent=6, bulletFontSize=8
                    )
                    story.append(flow)
                add_sec("What the customer wants / is saying", wants[:8] or ["No clear customer ask captured."])
                add_sec("What is working / already covered", has_items[:10] or ["No clear positive signals captured."])
                add_sec("What's missing / blocking", missing_items[:10] or ["No major gaps detected."])
                add_sec("Next visit focus (do this first)", next_focus[:8] or ["Maintain relationship and confirm next order."], numbered=True)
                doc.build(story)
                bio.seek(0)
                return bio.getvalue()

            dcol1, dcol2 = st.columns(2)
            docx_err = None
            pdf_err = None
            with dcol1:
                try:
                    st.download_button("Download one-pager (DOCX)", _build_docx(),
                                       file_name=f"{fname_base}.docx",
                                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                except Exception as e:
                    docx_err = e
                    st.info("DOCX export needs: pip install python-docx")
            with dcol2:
                try:
                    st.download_button("Download one-pager (PDF)", _build_pdf(),
                                       file_name=f"{fname_base}.pdf", mime="application/pdf")
                except Exception as e:
                    pdf_err = e
                    st.info("PDF export needs: pip install reportlab")

        st.markdown("**Full visit history for this store**")
        cols_s = [c for c in ["Timestamp", "person", "Area", "Zone", "Marked payment status", "payment_status_norm",
                              "checklist_completion_pct","Did you explain?", "Competitor Analysis in Bedding",
                              "What is competitor's fast-moving collection?",
                              "Which is Sarom's similar product compared with competitor's product.",
                              "Notes — competitor product, price, and fabric details",
                              "Which new collection reached the collection recently?", "Notes — collection name and feedback",
                              "Explained current incentive/discount scheme", "Proposed higher bedsheet/fabric order target",
                              "Store commitment received.", "Notes — proposed target and customer commitment",
                              "Does the store have Sarom display?", "Notes — payment status or issues"] if c in sdf.columns]
        st.dataframe(sdf[cols_s], use_container_width=True, hide_index=True, height=340)

    st.divider()
    st.subheader("Actionable changes suggested (from data)")
    st.caption("Rule-based signals to help the team improve checklist discipline and customer outcomes.")
    suggestions = []
    if k["competitor_notes_filled_pct"] < 50:
        suggestions.append(f"- **Competitor detail notes** filled in only {k['competitor_notes_filled_pct']}% of visits — make competitor product/price/fabric capture mandatory for pricing & range decisions.")
    if k["commitment_yes_pct"] < 40:
        suggestions.append(f"- **Commitment received** is low ({k['commitment_yes_pct']}%) — coach reps to close every visit with a clear order/quantity commitment and record it.")
    if k["display_yes_pct"] < 60:
        suggestions.append(f"- **Sarom display** present in {k['display_yes_pct']}% of visits — prioritize display setup/refresh at stores without it and track follow-up.")
    if k["scheme_explained_pct"] < 70:
        suggestions.append(f"- **Scheme explained** in {k['scheme_explained_pct']}% of visits — make scheme explanation a mandatory checklist step and capture which scheme was pitched.")
    if k["blocked_pct"] > 10:
        suggestions.append(f"- **Blocked payments** at {k['blocked_pct']}% — route to accounts follow-up with a clear next action, owner, and due date.")
    pk_all = person_kpis(fdf)
    if not pk_all.empty:
        low = pk_all[pk_all["Avg checklist completion %"] < 60]
        for _, r in low.iterrows():
            suggestions.append(f"- **{r['Person']}** averages {r['Avg checklist completion %']}% checklist completion over {int(r['Visits'])} visits — review visit discipline and note quality.")
    if not suggestions:
        suggestions.append("- Metrics look healthy for the current filter. Keep monitoring competitor-note quality and commitment conversion.")
    st.markdown("\n".join(suggestions))

# ---- Agent ----
with tab_agent:
    st.subheader("Ask the agent")
    st.caption("Grounded on the currently filtered sheet data. Ask about a person, store, zone, or what to improve.")
    st.caption("Examples: “Which user answered what for store Paras sales?” · “How is HARDIK performing?” · “Which zone has most blocked payments?” · “What should we change based on competitor feedback?”")

    if "chat" not in st.session_state:
        st.session_state.chat = []

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    q = st.chat_input("Ask about visits, a person, a store, or what to improve...")
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Analysing data..."):
                ans = answer_question(
                    fdf,
                    q,
                    person=(f_person if f_person != "All" else None),
                    chat_history=st.session_state.chat[:-1],
                )
            st.markdown(ans)
        st.session_state.chat.append({"role": "assistant", "content": ans})

    if st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

st.divider()
st.caption(
    f"Data: {SHEET_TAB} · Rows loaded: {len(df)} · Filtered: {len(fdf)} · "
    f"Last loaded: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')} · Refresh to pull latest form responses."
)

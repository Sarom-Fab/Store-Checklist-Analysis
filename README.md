# SAROM Store Visit Checklist — Analyser & Agent

A local (deployable) Streamlit dashboard + Groq-powered Q&A agent that reads the **SAROM Store Visit Checklist (Responses)** Google Sheet and helps you understand:

- whether each marketing person is completing the store visit checklist properly,
- what data was captured per customer/store visit,
- per-person KPIs over time intervals and use-cases,
- per-user behaviour summaries and actionable changes.

## What it does

- **Connects to Google Sheets** via a service account (read-only).
- **Normalizes** messy form values (Yes/No/NA/blank, timestamps, names).
- **Dashboard (Streamlit)** with filters (person, date range, area, zone, store, payment status, display, commitment):
  - KPI cards (visits, unique stores, checklist completion, scheme/target/commitment/display, blocked payments, notes quality).
  - Visits over time (daily/weekly/monthly) and per-person trends.
  - Area/Zone/payment breakdowns.
  - Per-person KPI table + checklist-compliance heatmap.
  - "Who answered what" — full visit response table (filterable) + CSV download.
  - Per-store customer insight view (competitor/collection/payment/commitment notes).
  - Rule-based actionable suggestions.
- **AI agent (Groq, `openai/gpt-oss-120b`)**: grounded Q&A over the sheet data + per-person behaviour summary (uses computed metrics/rows, not guesses).
- **Scheduled exports**: `run_report.py` writes CSVs and a timestamped Markdown report.

## Project structure

```
.
├── app.py                  # Streamlit dashboard + chat
├── run_report.py           # Scheduled/headless export + report
├── requirements.txt
├── .env.example            # copy to .env and fill
├── .gitignore
├── src/
│   ├── config.py           # env/config + checklist definitions
│   ├── sheets_client.py    # Google Sheets read (service account)
│   ├── normalize.py         # cleaning & normalization
│   ├── metrics.py          # KPIs / aggregations
│   └── agent.py            # Groq Q&A + person summary (grounded)
└── data/exports/           # generated CSVs/reports
```

## 1) One-time setup

```bash
cd "/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here          # from https://console.groq.com
GROQ_MODEL=openai/gpt-oss-120b
GOOGLE_SERVICE_ACCOUNT_JSON=./gen-lang-client-0264245985-c30997693a04.json
SHEET_ID=1fjIR2Yot_VtdbVAlm9UQwQIwUWZ3SQOFBXl0WPCaL1A
SHEET_TAB=Form Responses 1
```

> **Security:** the service-account JSON and `.env` contain secrets — they are git-ignored. Never commit them or paste them into chat. The service account only needs read access to the sheet.

Make sure the Google Sheet is shared with the service account email (the `client_email` inside the JSON) and the Sheets API is enabled for that Google project.

## 2) Run the dashboard (whenever you want)

```bash
cd "/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis"
source .venv/bin/activate
streamlit run app.py
```

Then open the URL shown (usually http://localhost:8501). Use the **🔄 Refresh data** button in the sidebar to pull the latest form responses. Stop with `Ctrl+C`.

## 3) Run it "every now and then" (options)

### A. Manual (recommended for day-to-day)
Just run the command above whenever you need it. Hit **Refresh data** inside the app to re-pull the sheet.

### B. Generate a fresh report/CSVs on demand
```bash
cd "/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis"
source .venv/bin/activate
python run_report.py
```
Outputs go to `data/exports/` (cleaned visits, per-person KPIs, by-area/zone, compliance, competitor lists, payment issues, and a timestamped `report_*.md` + `report_latest.md`).

### C. Schedule automatic report generation (macOS launchd)
Create `~/Library/LaunchAgents/com.sarom.storevisit.report.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.sarom.storevisit.report</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis/.venv/bin/python</string>
    <string>/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis/run_report.py</string>
  </array>
  <key>WorkingDirectory</key>
  <string>/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis</string>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>9</integer><key>Minute</key><integer>0</integer></dict>
  <key>StandardOutPath</key><string>/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis/data/exports/run.log</string>
  <key>StandardErrorPath</key><string>/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis/data/exports/run.log</string>
</dict>
</plist>
```

Then load it:
```bash
launchctl load ~/Library/LaunchAgents/com.sarom.storevisit.report.plist
```
Unload to stop: `launchctl unload ~/Library/LaunchAgents/com.sarom.storevisit.report.plist`. Change `StartCalendarInterval` for a different time (or add multiple dicts). This generates fresh CSVs/reports; it does **not** need the Streamlit UI running.

### D. Cron alternative
```bash
crontab -e
# daily at 9:00
0 9 * * * cd "/Users/parthpsg/Documents/Work/Full Time/Sarom/Store Visit Analysis" && ./.venv/bin/python run_report.py >> data/exports/run.log 2>&1
```

## 4) Deploy on an inhouse server later

- Copy the project + `.env` + service-account JSON to the server (keep secrets out of git).
- `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Run under a process manager (systemd) so it stays up:
  ```bash
  .venv/bin/streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
  ```
- Restrict access to the internal network/VPN. Keep the Groq key and service-account JSON only on the server.

## Notes

- The agent answers are **grounded on computed sheet data** (KPIs + filtered rows). If the key is missing, the dashboard still works; only AI Q&A/summaries are disabled.
- The sheet is read-only; the tool never writes to it.
- If column names in the form change, update `CHECKLIST_ITEMS`/mappings in `src/config.py` and the normalizer.
# Store-Checklist-Analysis

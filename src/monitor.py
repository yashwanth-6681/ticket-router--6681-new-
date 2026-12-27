"""Evidently data-drift monitoring against the deployed TicketRouter API."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

REFERENCE_PATH = Path("reference_monitoring.csv")
REPORTS_DIR = Path("reports")


def fetch_current_tickets(api_base_url: str, limit: int = 200) -> pd.DataFrame:
    """Fetch recent tickets from the live API and compute privacy-conscious features."""
    url = f"{api_base_url.rstrip('/')}/api/tickets?limit={limit}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    payload = response.json()
    tickets = payload.get("tickets", payload) if isinstance(payload, dict) else payload

    rows = []
    for item in tickets:
        text = f"{item.get('subject', '')} {item.get('description', '')}".strip()
        rows.append(
            {
                "text_length": len(text),
                "word_count": len(text.split()) if text else 0,
                "queue": item.get("predicted_queue", "Unknown"),
            }
        )
    return pd.DataFrame(rows, columns=["text_length", "word_count", "queue"])


def run_monitoring() -> dict:
    api_url = os.getenv("TICKETROUTER_API_URL", "http://127.0.0.1:8000")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    reference_df = pd.read_csv(REFERENCE_PATH)[["text_length", "word_count", "queue"]]
    current_df = fetch_current_tickets(api_url)

    timestamp = datetime.now(timezone.utc).isoformat()
    summary: dict = {
        "timestamp": timestamp,
        "api_url": api_url,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "status": "ok",
    }

    if len(current_df) == 0:
        summary["status"] = "no_production_tickets"
        summary["note"] = (
            "No tickets found on the API yet. Submit sample tickets and re-run monitoring."
        )
        (REPORTS_DIR / "drift_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (REPORTS_DIR / "drift_report.html").write_text(
            f"<html><body><h1>TicketRouter Drift Monitor</h1><p>{summary['note']}</p></body></html>",
            encoding="utf-8",
        )
        print(json.dumps(summary, indent=2))
        return summary

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        eval_result = report.run(reference_data=reference_df, current_data=current_df)
        eval_result.save_html(str(REPORTS_DIR / "drift_report.html"))
        eval_result.save_json(str(REPORTS_DIR / "drift_report.json"))
        summary["evidently_version"] = "0.7.x"
        summary["report_generated"] = True
    except Exception as exc:
        summary["status"] = "evidently_fallback"
        summary["error"] = str(exc)
        summary["mean_text_length_ref"] = round(float(reference_df["text_length"].mean()), 2)
        summary["mean_text_length_cur"] = round(float(current_df["text_length"].mean()), 2)
        summary["mean_word_count_ref"] = round(float(reference_df["word_count"].mean()), 2)
        summary["mean_word_count_cur"] = round(float(current_df["word_count"].mean()), 2)
        (REPORTS_DIR / "drift_report.html").write_text(
            f"<html><body><h1>TicketRouter Drift Summary</h1><pre>{json.dumps(summary, indent=2)}</pre></body></html>",
            encoding="utf-8",
        )

    (REPORTS_DIR / "drift_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_monitoring()

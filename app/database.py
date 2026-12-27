"""SQLite database schema and CRUD helpers for TicketRouter."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_db_path() -> Path:
    """Resolve SQLite path from TICKETROUTER_DB env var or default local file."""
    return Path(os.getenv("TICKETROUTER_DB", "ticketrouter.db"))


def get_connection() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the tickets table if it does not already exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_number TEXT UNIQUE,
                subject TEXT NOT NULL,
                description TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                customer_email TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                predicted_queue TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_predictions TEXT NOT NULL DEFAULT '[]',
                assigned_queue TEXT NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                model_version TEXT NOT NULL,
                inference_latency_ms REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["needs_review"] = bool(data.get("needs_review", 0))
    raw_top = data.get("top_predictions", "[]")
    try:
        data["top_predictions"] = json.loads(raw_top) if isinstance(raw_top, str) else raw_top
    except json.JSONDecodeError:
        data["top_predictions"] = []
    return data


def create_ticket(record: dict[str, Any]) -> dict[str, Any]:
    """Insert a ticket and assign a formatted ticket_number (TKT-000001)."""
    created_at = datetime.now(timezone.utc).isoformat()
    top_json = json.dumps(record.get("top_predictions", []))

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                subject, description, customer_name, customer_email, priority,
                status, predicted_queue, confidence, top_predictions,
                assigned_queue, needs_review, model_version, inference_latency_ms,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["subject"],
                record["description"],
                record["customer_name"],
                record["customer_email"],
                record["priority"],
                record.get("status", "Pending"),
                record["predicted_queue"],
                float(record["confidence"]),
                top_json,
                record["assigned_queue"],
                1 if record.get("needs_review") else 0,
                record["model_version"],
                float(record.get("inference_latency_ms", 0.0)),
                created_at,
            ),
        )
        ticket_id = int(cursor.lastrowid)
        ticket_number = f"TKT-{ticket_id:06d}"
        conn.execute(
            "UPDATE tickets SET ticket_number = ? WHERE id = ?",
            (ticket_number, ticket_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return _row_to_dict(row)


def list_tickets(
    limit: int = 200,
    queue: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    values: list[Any] = []
    if queue:
        clauses.append("assigned_queue = ?")
        values.append(queue)
    if status:
        clauses.append("status = ?")
        values.append(status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    values.append(limit)
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM tickets {where_sql} ORDER BY id DESC LIMIT ?",
            values,
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_ticket(ticket_ref: str) -> dict[str, Any] | None:
    """Look up a ticket by ticket_number (e.g. TKT-000001) or numeric ID."""
    with get_connection() as conn:
        if ticket_ref.isdigit():
            row = conn.execute(
                "SELECT * FROM tickets WHERE id = ?", (int(ticket_ref),)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_number = ?", (ticket_ref,)
            ).fetchone()
    return _row_to_dict(row) if row else None


def update_ticket_status(ticket_ref: str, status: str) -> dict[str, Any] | None:
    existing = get_ticket(ticket_ref)
    if not existing:
        return None
    with get_connection() as conn:
        conn.execute(
            "UPDATE tickets SET status = ? WHERE id = ?",
            (status, existing["id"]),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (existing["id"],)
        ).fetchone()
    return _row_to_dict(row)


def get_stats() -> dict[str, Any]:
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE status = 'Pending'"
        ).fetchone()[0]
        resolved = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE status = 'Resolved'"
        ).fetchone()[0]
        needs_review = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE needs_review = 1"
        ).fetchone()[0]
        avg_conf_row = conn.execute(
            "SELECT AVG(confidence) FROM tickets"
        ).fetchone()[0]
        queue_rows = conn.execute(
            """
            SELECT assigned_queue, COUNT(*) AS count
            FROM tickets
            GROUP BY assigned_queue
            ORDER BY count DESC
            """
        ).fetchall()
    return {
        "total_tickets": int(total),
        "pending_tickets": int(pending),
        "resolved_tickets": int(resolved),
        "manual_review_tickets": int(needs_review),
        "average_confidence": round(float(avg_conf_row), 4) if avg_conf_row else 0.0,
        "queues": [
            {"queue": row["assigned_queue"], "count": int(row["count"])}
            for row in queue_rows
        ],
    }

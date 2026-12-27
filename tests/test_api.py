"""API integration tests using a temporary SQLite DB and a MockPredictor."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


class MockPredictor:
    is_loaded = True
    model_version = "test-model-v1"

    def predict(self, text: str) -> dict:
        return {
            "predicted_queue": "Technical Support",
            "confidence": 0.92,
            "top_predictions": [
                {"queue": "Technical Support", "confidence": 0.92},
                {"queue": "IT Support", "confidence": 0.05},
                {"queue": "Customer Service", "confidence": 0.03},
            ],
            "model_version": "test-model-v1",
            "inference_latency_ms": 1.2,
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "test_ticketrouter.db"
    monkeypatch.setenv("TICKETROUTER_DB", str(db_path))

    from app.database import init_db
    from app.main import app

    init_db()
    with TestClient(app) as test_client:
        # FastAPI lifespan has already run here; override with the mock now.
        app.state.predictor = MockPredictor()
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["service"] == "TicketRouter"
    assert body["model_loaded"] is True


def test_create_ticket(client: TestClient) -> None:
    payload = {
        "subject": "Unable to access account",
        "description": "I cannot log in to my account after resetting password.",
        "customer_name": "Demo Student",
        "customer_email": "student@example.com",
        "priority": "High",
    }
    resp = client.post("/api/tickets", json=payload)
    assert resp.status_code == 201
    body = resp.json()
    assert body["ticket_number"].startswith("TKT-")
    assert body["predicted_queue"] == "Technical Support"
    assert body["assigned_queue"] == "Technical Support"
    assert body["needs_review"] is False
    assert body["confidence"] == 0.92
    assert body["model_version"] == "test-model-v1"


def test_get_ticket(client: TestClient) -> None:
    created = client.post(
        "/api/tickets",
        json={
            "subject": "Login issue",
            "description": "Two factor code is not coming through.",
            "customer_name": "Alice",
            "customer_email": "alice@example.com",
            "priority": "Medium",
        },
    ).json()

    resp = client.get(f"/api/tickets/{created['ticket_number']}")
    assert resp.status_code == 200
    assert resp.json()["ticket_number"] == created["ticket_number"]


def test_list_tickets(client: TestClient) -> None:
    client.post(
        "/api/tickets",
        json={
            "subject": "Payment help",
            "description": "Double charge appeared on my card statement.",
            "customer_name": "Bob",
            "customer_email": "bob@example.com",
            "priority": "Low",
        },
    )
    resp = client.get("/api/tickets")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert len(body["tickets"]) == 1


def test_invalid_priority(client: TestClient) -> None:
    resp = client.post(
        "/api/tickets",
        json={
            "subject": "Bad priority",
            "description": "Testing schema validation for invalid priority.",
            "customer_name": "Charlie",
            "customer_email": "charlie@example.com",
            "priority": "CriticalExtreme",
        },
    )
    assert resp.status_code == 422


def test_missing_ticket(client: TestClient) -> None:
    resp = client.get("/api/tickets/TKT-999999")
    assert resp.status_code == 404

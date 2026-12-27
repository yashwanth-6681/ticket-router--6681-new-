"""FastAPI backend for TicketRouter support-ticket classification and routing."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.database import (
    create_ticket,
    get_stats,
    get_ticket,
    init_db,
    list_tickets,
    update_ticket_status,
)
from app.predictor import TicketPredictor

CONFIDENCE_THRESHOLD = float(os.getenv("TICKETROUTER_CONFIDENCE_THRESHOLD", "0.60"))

PriorityLevel = Literal["Low", "Medium", "High", "Urgent"]
TicketStatus = Literal["Pending", "In Progress", "Resolved"]


def _parse_cors_origins() -> list[str]:
    raw = os.getenv(
        "TICKETROUTER_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or ["*"]


class TicketCreateRequest(BaseModel):
    subject: str = Field(..., min_length=2, max_length=200)
    description: str = Field(..., min_length=5, max_length=5000)
    customer_name: str = Field(..., min_length=1, max_length=120)
    customer_email: str = Field(..., min_length=3, max_length=200)
    priority: PriorityLevel = "Medium"


class TicketStatusUpdate(BaseModel):
    status: TicketStatus


@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db()
    application.state.predictor = TicketPredictor()
    yield


app = FastAPI(
    title="TicketRouter API",
    description="End-to-end FDE + MLOps support-ticket classification and routing service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home() -> dict:
    return {
        "service": "TicketRouter",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health(request: Request) -> dict:
    predictor = getattr(request.app.state, "predictor", None)
    model_loaded = bool(
        predictor is not None and getattr(predictor, "is_loaded", True)
    )
    return {
        "status": "healthy",
        "service": "TicketRouter",
        "model_loaded": model_loaded,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "model_version": getattr(predictor, "model_version", "unavailable"),
    }


@app.post("/api/tickets", status_code=201)
def submit_ticket(payload: TicketCreateRequest, request: Request) -> dict:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None or not getattr(predictor, "is_loaded", True):
        raise HTTPException(
            status_code=503,
            detail="ML model is not loaded. Ensure model artifacts exist under models/.",
        )

    combined_text = f"{payload.subject.strip()} {payload.description.strip()}"
    prediction = predictor.predict(combined_text)

    needs_review = float(prediction["confidence"]) < CONFIDENCE_THRESHOLD
    assigned_queue = (
        "Manual Review" if needs_review else prediction["predicted_queue"]
    )

    record = {
        "subject": payload.subject.strip(),
        "description": payload.description.strip(),
        "customer_name": payload.customer_name.strip(),
        "customer_email": payload.customer_email.strip(),
        "priority": payload.priority,
        "status": "Pending",
        "predicted_queue": prediction["predicted_queue"],
        "confidence": float(prediction["confidence"]),
        "top_predictions": prediction.get("top_predictions", []),
        "assigned_queue": assigned_queue,
        "needs_review": needs_review,
        "model_version": prediction.get("model_version", "unknown"),
        "inference_latency_ms": float(prediction.get("inference_latency_ms", 0.0)),
    }
    return create_ticket(record)


@app.get("/api/tickets")
def get_all_tickets(
    limit: int = Query(default=200, ge=1, le=1000),
    queue: str | None = None,
    status: str | None = None,
) -> dict:
    tickets = list_tickets(limit=limit, queue=queue, status=status)
    return {"total": len(tickets), "tickets": tickets}


@app.get("/api/tickets/{ticket_ref}")
def get_single_ticket(ticket_ref: str) -> dict:
    ticket = get_ticket(ticket_ref)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_ref}' not found.")
    return ticket


@app.patch("/api/tickets/{ticket_ref}")
def change_ticket_status(ticket_ref: str, payload: TicketStatusUpdate) -> dict:
    updated = update_ticket_status(ticket_ref, payload.status)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_ref}' not found.")
    return updated


@app.get("/api/stats")
def dashboard_stats() -> dict:
    return get_stats()

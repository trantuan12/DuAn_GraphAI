"""Persistent, auditable alert-ticket state transitions."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from uuid import uuid4
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


TicketStatus = Literal["NEW", "APPROVED", "REJECTED", "INVESTIGATING"]


class TicketEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str
    actor: str
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    note: str = ""


class AlertTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str
    finding_id: str
    status: TicketStatus = "NEW"
    risk_score: float = Field(ge=0, le=100)
    summary: str
    events: list[TicketEvent] = Field(default_factory=list)


# ponytail: locks cover one server process; use SQLite transactions before multiple workers.
_STORE_LOCKS: dict[Path, RLock] = {}
_STORE_LOCKS_GUARD = Lock()


class TicketStore:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        with _STORE_LOCKS_GUARD:
            self._lock = _STORE_LOCKS.setdefault(self.path, RLock())

    def load(self) -> list[AlertTicket]:
        with self._lock:
            if not self.path.exists():
                return []
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return [AlertTicket.model_validate(item) for item in payload]


    def save(self, tickets: list[AlertTicket]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = [ticket.model_dump(mode="json") for ticket in tickets]
            fd, temporary_name = tempfile.mkstemp(prefix="tickets-", suffix=".json", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                os.replace(temporary_name, self.path)
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)


    def create(self, finding_id: str, risk_score: float, summary: str, *, actor: str = "SYSTEM") -> AlertTicket:
        with self._lock:
            tickets = self.load()
            ticket = AlertTicket(
                ticket_id=f"TCK-{uuid4().hex}", finding_id=finding_id, risk_score=risk_score, summary=summary,
                events=[TicketEvent(action="CREATED", actor=actor,
                                    note="Hệ thống tạo phiếu kiểm soát tự động từ finding")],
            )
            tickets.append(ticket)
            self.save(tickets)
            return ticket

    def upsert_from_assessments(self, assessments: list[dict]) -> list[AlertTicket]:
        with self._lock:
            tickets = {item.finding_id: item for item in self.load()}
            for assessment in assessments:
                finding_id = str(assessment["finding_id"])
                if finding_id not in tickets:
                    tickets[finding_id] = AlertTicket(
                        ticket_id=f"T-{assessment['assessment_id']}",
                        finding_id=finding_id,
                        risk_score=float(assessment["risk_score"]),
                        summary=str(assessment["explanation_vi"]),
                        events=[TicketEvent(action="CREATED", actor="SYSTEM")],
                    )
            result = sorted(tickets.values(), key=lambda item: (-item.risk_score, item.ticket_id))
            self.save(result)
            return result


    def transition(self, ticket_id: str, status: TicketStatus, actor: str, note: str = "") -> AlertTicket:
        allowed_transitions: dict[TicketStatus, set[TicketStatus]] = {
            "NEW": {"INVESTIGATING", "APPROVED", "REJECTED"},
            "INVESTIGATING": {"INVESTIGATING", "APPROVED", "REJECTED"},
            "APPROVED": set(),
            "REJECTED": set(),
        }
        with self._lock:
            tickets = self.load()
            for ticket in tickets:
                if ticket.ticket_id == ticket_id:
                    if status not in allowed_transitions.get(ticket.status, set()):
                        raise ValueError(
                            f"Invalid ticket transition: {ticket.status} -> {status} for {ticket_id}"
                        )
                    ticket.status = status
                    ticket.events.append(TicketEvent(action=f"STATUS:{status}", actor=actor, note=note))
                    self.save(tickets)
                    return ticket
            raise KeyError(f"Unknown ticket: {ticket_id}")

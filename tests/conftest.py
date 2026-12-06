"""Shared test setup.

Every test gets its OWN small throw-away dataset in a temporary folder, so your real data/ files are never
touched and the tests give the same result no matter what you did in the app.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so tests can import main, tools, schemas
sys.path.insert(0, str(Path(__file__).resolve().parent))         # so tests can import fake_llm

import main  # noqa: E402
import schemas  # noqa: E402
from fake_llm import FakeLLM  # noqa: E402

COLUMNS = ["id", "subject", "description", "category", "product", "priority", "status", "channel",
           "customer_id", "assignee_id", "created_at", "updated_at", "resolution"]


def _ticket(tid, subject, status, priority, customer, assignee=""):
    return [tid, subject, f"About: {subject}", "Account", "Orbit Laptop 14", priority, status, "Email", customer,
            assignee, "2026-11-20T09:00:00", "2026-11-20T09:00:00", "closed ok" if status == "closed" else ""]


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    """Small dataset: C-01 Priya has T-104 (unassigned), T-101, T-107 (open), T-090 (closed). Two staff named Rohan."""
    pd.DataFrame([["C-01", "Priya Nair", "p@example.com", "Hyderabad", ""], ["C-02", "Arjun Rao", "a@example.com", "Pune", ""]],
                 columns=["id", "name", "email", "city", "joined"]).to_csv(tmp_path / "customers.csv", index=False)
    pd.DataFrame([["S-01", "Maya Iyer", "m@h.example.com", "Billing"], ["S-02", "Dev Patel", "d@h.example.com", "Technical"],
                  ["S-04", "Rohan Mehta", "r1@h.example.com", "Technical"], ["S-08", "Rohan Verma", "r2@h.example.com", "General"]],
                 columns=["id", "name", "email", "role"]).to_csv(tmp_path / "staff.csv", index=False)
    pd.DataFrame([_ticket("T-104", "Cannot reset password", "open", "high", "C-01"),
                  _ticket("T-101", "Invoice shows wrong amount", "open", "medium", "C-01", "S-02"),
                  _ticket("T-107", "Request for data export", "open", "low", "C-01"),
                  _ticket("T-090", "Old login issue", "closed", "low", "C-01", "S-02"),
                  _ticket("T-102", "App crashes on launch", "open", "high", "C-02", "S-02"),
                  _ticket("T-110", "Update billing address", "pending", "medium", "C-02")],
                 columns=COLUMNS).to_csv(tmp_path / "tickets.csv", index=False)
    monkeypatch.setenv("TICKET_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-tests-123456")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(schemas, "load_dotenv", lambda *a, **k: None)  # never read the real .env during tests
    monkeypatch.setattr(main.time, "sleep", lambda s: None)            # never really wait between retries
    return tmp_path


@pytest.fixture
def csv(data_dir):
    """Call csv() to read tickets.csv right now (indexed by ticket id)."""
    return lambda: pd.read_csv(data_dir / "tickets.csv", dtype=str, keep_default_na=False).set_index("id")


@pytest.fixture
def agent():
    return main.build_agent(FakeLLM())


@pytest.fixture
def reply():
    """reply(agent, thread) -> the assistant's latest answer text."""
    return lambda a, t: [m for m in main.get_history(a, t) if m.role == "assistant" and m.content][-1].content

"""schemas.py: input checking, tidy-up of IDs, settings."""
import pytest
from pydantic import ValidationError

import schemas
from schemas import (AssignTicketInput, FindStaffInput, GetTicketInput, ListCustomerOpenTicketsInput, Settings,
                     error_result, ok_result)


@pytest.mark.parametrize("typed, expected", [("T-104", "T-104"), ("t104", "T-104"), (" t-104 ", "T-104"), ("T-4", "T-004")])
def test_ticket_id_is_tidied(typed, expected):
    assert GetTicketInput(ticket_id=typed).ticket_id == expected


@pytest.mark.parametrize("bad", ["banana", "", "104", "T-", "T-abc", "X-104"])
def test_bad_ticket_id_is_rejected(bad):
    with pytest.raises(ValidationError):
        GetTicketInput(ticket_id=bad)


def test_customer_and_staff_ids_are_tidied():
    assert ListCustomerOpenTicketsInput(customer_id="c1").customer_id == "C-01"
    assert AssignTicketInput(ticket_id="t104", staff_id="s1") .staff_id == "S-01"
    assert ListCustomerOpenTicketsInput(customer_id="C-01", exclude_ticket_id="t104").exclude_ticket_id == "T-104"
    assert ListCustomerOpenTicketsInput(customer_id="C-01", exclude_ticket_id="").exclude_ticket_id is None


@pytest.mark.parametrize("name", ["Maya", "Maya Iyer", "O'Brien", "Anne-Marie"])
def test_staff_names_accepted(name):
    assert FindStaffInput(name=name).name == name


@pytest.mark.parametrize("name", ["A", "", "Maya123", "x" * 61, "'; DROP TABLE"])
def test_staff_names_rejected(name):
    with pytest.raises(ValidationError):
        FindStaffInput(name=name)


def test_unexpected_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        GetTicketInput(ticket_id="T-104", delete_everything=True)


def test_result_helpers():
    assert ok_result({"a": 1}) == {"ok": True, "status": 200, "data": {"a": 1}, "error": None}
    assert error_result(404, "nope") == {"ok": False, "status": 404, "data": None, "error": "nope"}


def test_settings_reads_key_and_models(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "model-a, model-b")
    s = Settings.from_env()
    assert s.google_api_key.startswith("fake-key") and s.models == ["model-a", "model-b"] and s.model == "model-a"


def test_settings_default_model(monkeypatch):
    assert Settings.from_env().models == ["gemini-flash-latest"]


@pytest.mark.parametrize("key", ["", "your_api_key_here", "short"])
def test_settings_rejects_missing_or_placeholder_key(monkeypatch, key):
    monkeypatch.setenv("GOOGLE_API_KEY", key)
    with pytest.raises(ValueError, match="No valid Gemini API key"):
        Settings.from_env()


def test_settings_accepts_gemini_api_key_name(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "another-fake-key-123456")
    assert Settings.from_env().google_api_key == "another-fake-key-123456"

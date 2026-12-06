"""tools.py - the four ticket tools the LLM can call. They read and write the CSV files in data/ using pandas.

Read tools : get_ticket, list_customer_open_tickets, find_staff
Write tool : assign_ticket   (main.py asks the user for approval before this one runs)

Every tool returns {"ok": bool, "status": int, "data": ..., "error": ...} (see ToolResult in schemas.py).
"""
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from pydantic import ValidationError

from schemas import (AssignTicketInput, FindStaffInput, GetTicketInput, ListCustomerOpenTicketsInput, StaffMember,
                     Ticket, TicketList, TicketSummary, error_result, ok_result)


# ---------------------------------------------------------------- CSV helpers
def _file(name: str) -> Path:
    folder = Path(os.getenv("TICKET_DATA_DIR", Path(__file__).parent / "data"))
    return folder / f"{name}.csv"


def _load():
    """Read the three tables as text, so empty cells stay empty strings."""
    return tuple(pd.read_csv(_file(n), dtype=str, keep_default_na=False) for n in ("customers", "staff", "tickets"))


def _save_tickets(df: pd.DataFrame) -> None:
    tmp = _file("tickets").with_suffix(".csv.tmp")  # write a temp file, then swap it in, so a crash can't corrupt the CSV
    df.to_csv(tmp, index=False)
    os.replace(tmp, _file("tickets"))


def _blank_to_none(value: str) -> Optional[str]:
    return value if value != "" else None


def _to_ticket(row, customers: pd.DataFrame, staff: pd.DataFrame) -> Ticket:
    cust = customers[customers["id"] == row["customer_id"]]
    asg = staff[staff["id"] == row["assignee_id"]]
    return Ticket(
        id=row["id"], subject=row["subject"], description=row["description"], category=row["category"],
        product=row["product"], priority=row["priority"], status=row["status"], channel=row["channel"],
        customer_id=row["customer_id"], customer_name=cust.iloc[0]["name"] if not cust.empty else "Unknown",
        assignee_id=_blank_to_none(row["assignee_id"]), assignee_name=asg.iloc[0]["name"] if not asg.empty else None,
        created_at=row["created_at"], updated_at=row["updated_at"], resolution=_blank_to_none(row["resolution"]))


# ---------------------------------------------------------------- core logic (plain functions)
def _get_ticket(ticket_id: str) -> dict:
    customers, staff, tickets = _load()
    rows = tickets[tickets["id"] == ticket_id]
    if rows.empty:
        return error_result(404, f"Ticket {ticket_id} not found")
    return ok_result(_to_ticket(rows.iloc[0], customers, staff))


def _list_customer_open_tickets(customer_id: str, exclude_ticket_id: Optional[str] = None) -> dict:
    customers, staff, tickets = _load()
    cust = customers[customers["id"] == customer_id]
    if cust.empty:
        return error_result(404, f"Customer {customer_id} not found")
    rows = tickets[(tickets["customer_id"] == customer_id) & (tickets["status"] == "open")]
    if exclude_ticket_id:
        rows = rows[rows["id"] != exclude_ticket_id]
    items = []
    for _, r in rows.sort_values("id").iterrows():
        t = _to_ticket(r, customers, staff)
        items.append(TicketSummary(id=t.id, subject=t.subject, priority=t.priority, status=t.status,
                                   assignee_id=t.assignee_id, assignee_name=t.assignee_name))
    return ok_result(TicketList(customer_id=customer_id, customer_name=cust.iloc[0]["name"], count=len(items), tickets=items))


def _find_staff(name: str) -> dict:
    _, staff, _ = _load()
    found = staff[staff["name"].str.lower().str.contains(name.lower(), regex=False)].sort_values("name")
    matches = [StaffMember(id=r["id"], name=r["name"], role=r["role"]) for _, r in found.iterrows()]
    return ok_result({"count": len(matches), "matches": matches})


def _assign_ticket(ticket_id: str, staff_id: str) -> dict:
    """The only function that changes data. Safe to repeat: the same input always gives the same saved result."""
    customers, staff, tickets = _load()
    mask = tickets["id"] == ticket_id
    if not mask.any():
        return error_result(404, f"Ticket {ticket_id} not found")
    if tickets.loc[mask, "status"].iloc[0] == "closed":
        return error_result(409, f"Ticket {ticket_id} is closed and cannot be assigned")
    if not (staff["id"] == staff_id).any():
        return error_result(404, f"Staff {staff_id} not found")
    if tickets.loc[mask, "assignee_id"].iloc[0] == staff_id:
        return ok_result({"changed": False, "message": "Already assigned to this staff member; nothing changed",
                          "ticket": _get_ticket(ticket_id)["data"]})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tickets["assignee_id"] = np.where(mask, staff_id, tickets["assignee_id"])  # change only the matching row
    tickets["updated_at"] = np.where(mask, now, tickets["updated_at"])
    _save_tickets(tickets)
    return ok_result({"changed": True, "ticket": _get_ticket(ticket_id)["data"]})  # re-read from the saved file


def preview_assignment(args: dict) -> Optional[dict]:
    """Describe an assignment for the approval card. Returns None if there is nothing to approve
    (bad input, unknown ticket/staff, closed ticket, or already assigned) - the tool then reports that itself."""
    try:
        inp = AssignTicketInput(**args)
    except (ValidationError, TypeError):
        return None
    customers, staff, tickets = _load()
    t, s = tickets[tickets["id"] == inp.ticket_id], staff[staff["id"] == inp.staff_id]
    if t.empty or s.empty or t.iloc[0]["status"] == "closed" or t.iloc[0]["assignee_id"] == inp.staff_id:
        return None
    ticket = _to_ticket(t.iloc[0], customers, staff)
    return {"ticket_id": ticket.id, "ticket_subject": ticket.subject, "customer_name": ticket.customer_name,
            "current_assignee": ticket.assignee_name or "unassigned",
            "staff_id": s.iloc[0]["id"], "staff_name": s.iloc[0]["name"], "staff_role": s.iloc[0]["role"]}


def demo_reset_assignment(ticket_id: str = "T-104") -> bool:
    """Demo helper for the UI button (NOT an LLM tool): puts a ticket back to unassigned so you can repeat a test."""
    _, _, tickets = _load()
    mask = tickets["id"] == ticket_id
    if not mask.any():
        return False
    tickets["assignee_id"] = np.where(mask, "", tickets["assignee_id"])
    _save_tickets(tickets)
    return True


# ---------------------------------------------------------------- LangChain tools (what the LLM sees)
@tool("get_ticket", args_schema=GetTicketInput)
def get_ticket(ticket_id: str) -> dict:
    """Get one support ticket by its ID. Returns subject, description, status, priority, the customer's
    customer_id and customer_name, and the current assignee. Use this to answer questions about a ticket
    and to find which customer a ticket belongs to."""
    return _get_ticket(ticket_id)


@tool("list_customer_open_tickets", args_schema=ListCustomerOpenTicketsInput)
def list_customer_open_tickets(customer_id: str, exclude_ticket_id: Optional[str] = None) -> dict:
    """List the OPEN tickets of one customer. The customer_id must come from a get_ticket result.
    Pass exclude_ticket_id to leave out the ticket you started from."""
    return _list_customer_open_tickets(customer_id, exclude_ticket_id)


@tool("find_staff", args_schema=FindStaffInput)
def find_staff(name: str) -> dict:
    """Find support staff by name (first, last or full). Returns count and matches (id, name, role).
    count 0 means nobody matched; count above 1 means the name is ambiguous."""
    return _find_staff(name)


@tool("assign_ticket", args_schema=AssignTicketInput)
def assign_ticket(ticket_id: str, staff_id: str) -> dict:
    """Assign a ticket to a staff member and SAVE the change. Use the staff_id returned by find_staff.
    The user is asked to approve before this runs."""
    return _assign_ticket(ticket_id, staff_id)


TOOLS = [get_ticket, list_customer_open_tickets, find_staff, assign_ticket]
WRITE_TOOLS = {"assign_ticket"}  # tools that change data -> need user approval

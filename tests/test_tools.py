"""tools.py: the four tools and the CSV they read and write."""
import pytest

import tools as T


def test_get_ticket_tidies_id_and_includes_customer():
    r = T.get_ticket.invoke({"ticket_id": "t104"})
    assert r["ok"] and r["data"]["id"] == "T-104"
    assert (r["data"]["customer_id"], r["data"]["customer_name"]) == ("C-01", "Priya Nair")
    assert r["data"]["assignee_id"] is None and r["data"]["assignee_name"] is None


def test_get_ticket_shows_assignee_name():
    d = T.get_ticket.invoke({"ticket_id": "T-101"})["data"]
    assert (d["assignee_id"], d["assignee_name"]) == ("S-02", "Dev Patel")


def test_get_ticket_not_found():
    r = T.get_ticket.invoke({"ticket_id": "T-999"})
    assert (r["ok"], r["status"]) == (False, 404) and "T-999" in r["error"]


def test_invalid_tool_arguments_raise():
    with pytest.raises(Exception):
        T.get_ticket.invoke({"ticket_id": "banana"})


def test_list_open_tickets_only_open_and_can_exclude():
    r = T.list_customer_open_tickets.invoke({"customer_id": "C-01"})["data"]
    assert [t["id"] for t in r["tickets"]] == ["T-101", "T-104", "T-107"]  # T-090 is closed
    r = T.list_customer_open_tickets.invoke({"customer_id": "C-01", "exclude_ticket_id": "T-104"})["data"]
    assert [t["id"] for t in r["tickets"]] == ["T-101", "T-107"] and r["count"] == 2 and r["customer_name"] == "Priya Nair"


def test_list_skips_pending_tickets():
    ids = [t["id"] for t in T.list_customer_open_tickets.invoke({"customer_id": "C-02"})["data"]["tickets"]]
    assert ids == ["T-102"]  # T-110 is pending


def test_list_unknown_customer():
    r = T.list_customer_open_tickets.invoke({"customer_id": "C-77"})
    assert (r["ok"], r["status"]) == (False, 404)


@pytest.mark.parametrize("name, count", [("Maya", 1), ("maya iyer", 1), ("Rohan", 2), ("Zed", 0)])
def test_find_staff(name, count):
    assert T.find_staff.invoke({"name": name})["data"]["count"] == count


def test_assign_saves_to_csv_and_leaves_other_rows_alone(csv, data_dir):
    before = csv()
    r = T.assign_ticket.invoke({"ticket_id": "T-104", "staff_id": "S-01"})
    after = csv()
    assert r["ok"] and r["data"]["changed"] is True and r["data"]["ticket"]["assignee_name"] == "Maya Iyer"
    assert after.loc["T-104", "assignee_id"] == "S-01"
    assert after.loc["T-104", "updated_at"] != before.loc["T-104", "updated_at"]
    assert after.drop("T-104").equals(before.drop("T-104"))
    assert not list(data_dir.glob("*.tmp"))  # no temp file left behind


def test_assign_twice_changes_nothing_the_second_time(csv):
    T.assign_ticket.invoke({"ticket_id": "T-104", "staff_id": "S-01"})
    stamp = csv().loc["T-104", "updated_at"]
    r = T.assign_ticket.invoke({"ticket_id": "T-104", "staff_id": "S-01"})
    assert r["ok"] and r["data"]["changed"] is False and csv().loc["T-104", "updated_at"] == stamp


def test_assign_can_reassign_to_someone_else(csv):
    T.assign_ticket.invoke({"ticket_id": "T-101", "staff_id": "S-01"})
    assert csv().loc["T-101", "assignee_id"] == "S-01"


@pytest.mark.parametrize("ticket, staff, status", [("T-090", "S-01", 409), ("T-999", "S-01", 404), ("T-104", "S-77", 404)])
def test_assign_refuses_and_changes_nothing(csv, ticket, staff, status):
    before = csv()
    r = T.assign_ticket.invoke({"ticket_id": ticket, "staff_id": staff})
    assert (r["ok"], r["status"]) == (False, status) and csv().equals(before)


def test_preview_describes_a_real_change():
    p = T.preview_assignment({"ticket_id": "t104", "staff_id": "s1"})
    assert p["ticket_id"] == "T-104" and p["staff_name"] == "Maya Iyer" and p["staff_id"] == "S-01"
    assert p["current_assignee"] == "unassigned" and p["customer_name"] == "Priya Nair" and p["staff_role"] == "Billing"
    assert T.preview_assignment({"ticket_id": "T-101", "staff_id": "S-01"})["current_assignee"] == "Dev Patel"


@pytest.mark.parametrize("args", [
    {"ticket_id": "T-090", "staff_id": "S-01"},    # closed
    {"ticket_id": "T-101", "staff_id": "S-02"},    # already assigned to that person
    {"ticket_id": "T-999", "staff_id": "S-01"},    # unknown ticket
    {"ticket_id": "T-104", "staff_id": "S-77"},    # unknown staff
    {"ticket_id": "banana", "staff_id": "S-01"},   # invalid input
    {"ticket_id": "T-104"},                        # missing field
])
def test_preview_returns_none_when_nothing_to_approve(args):
    assert T.preview_assignment(args) is None


def test_demo_reset_unassigns_and_handles_unknown(csv):
    T.assign_ticket.invoke({"ticket_id": "T-104", "staff_id": "S-01"})
    assert T.demo_reset_assignment("T-104") is True and csv().loc["T-104", "assignee_id"] == ""
    assert T.demo_reset_assignment("T-999") is False


def test_only_assign_ticket_is_a_write_tool():
    assert T.WRITE_TOOLS == {"assign_ticket"}
    assert {t.name for t in T.TOOLS} == {"get_ticket", "list_customer_open_tickets", "find_staff", "assign_ticket"}

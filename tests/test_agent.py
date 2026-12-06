"""main.py: the LangGraph agent - tool use, history and the approval step (with a fake model instead of Gemini)."""
import main
from fake_llm import AllAtOnceLLM, BadArgsLLM


def ask(agent, text, thread=None):
    thread = thread or main.new_thread_id()
    main.send(agent, thread, text)
    return thread


def step_names(agent, thread):
    return [s.name for s in main.get_history(agent, thread)[-1].steps]


# ------------------------------------------------------------------ read-only questions
def test_show_ticket(agent, reply):
    t = ask(agent, "Show ticket T-104.")
    assert reply(agent, t) == "TICKET T-104 | Priya Nair (C-01) | open | unassigned"
    assert step_names(agent, t) == ["get_ticket"]


def test_lowercase_ticket_id_still_works(agent, reply):
    assert "Priya Nair" in reply(agent, ask(agent, "show t104"))


def test_who_is_the_customer(agent, reply):
    assert reply(agent, ask(agent, "Who is the customer for ticket T-104?")) == "CUSTOMER Priya Nair (C-01)"


def test_other_open_tickets_uses_customer_id_from_first_tool(agent, reply):
    t = ask(agent, "Show other open tickets for the customer of T-104")
    steps = main.get_history(agent, t)[-1].steps
    assert [s.name for s in steps] == ["get_ticket", "list_customer_open_tickets"]
    assert steps[1].args == {"customer_id": "C-01", "exclude_ticket_id": "T-104"}  # C-01 came from get_ticket's result
    assert reply(agent, t) == "OTHERS T-101,T-107"  # not T-104 itself, not closed T-090


def test_customer_id_is_not_hard_coded(agent, reply):
    t = ask(agent, "other open tickets for the customer of T-110")   # customer C-02
    assert main.get_history(agent, t)[-1].steps[1].args["customer_id"] == "C-02"
    assert reply(agent, t) == "OTHERS T-102"


def test_history_lets_a_follow_up_use_the_previous_ticket(agent, reply):
    t = ask(agent, "Show ticket T-104.")
    ask(agent, "Show that customer's other open tickets.", t)
    assert reply(agent, t) == "OTHERS T-101,T-107"
    assert [m.role for m in main.get_history(agent, t)] == ["user", "assistant", "user", "assistant"]
    ask(agent, "who raised it?", t)
    assert reply(agent, t) == "CUSTOMER Priya Nair (C-01)"


def test_missing_ticket_number_is_asked_for(agent, reply):
    t = ask(agent, "Show ticket")
    assert "Which ticket" in reply(agent, t) and main.get_history(agent, t)[-1].steps == []


def test_ticket_not_found_is_explained(agent, reply):
    t = ask(agent, "Show ticket T-999.")
    assert reply(agent, t) == "ERROR Ticket T-999 not found"
    assert main.get_history(agent, t)[-1].steps[0].ok is False


def test_unsupported_question_calls_no_tools(agent, reply):
    t = ask(agent, "What's the weather?")
    assert reply(agent, t).startswith("UNSUPPORTED") and main.get_history(agent, t)[-1].steps == []


def test_conversations_are_separate(agent):
    a, b = ask(agent, "Show ticket T-104."), ask(agent, "Show ticket T-102.")
    assert len(main.get_history(agent, a)) == 2 and len(main.get_history(agent, b)) == 2
    assert main.get_history(agent, a)[0].content != main.get_history(agent, b)[0].content


def test_bad_tool_arguments_are_returned_to_the_model_not_raised():
    a = main.build_agent(BadArgsLLM())
    t = ask(a, "x")
    step = main.get_history(a, t)[-1].steps[0]
    assert step.ok is False and main.get_history(a, t)[-1].content == "SAW ERROR"


# ------------------------------------------------------------------ the approval step
def test_assign_waits_for_approval_and_saves_nothing_yet(agent, csv):
    t = ask(agent, "Assign ticket T-104 to Maya.")
    pending = main.pending_approval(agent, t)
    assert pending is not None
    ch = pending.changes[0]
    assert (ch["ticket_id"], ch["staff_id"], ch["staff_name"], ch["current_assignee"]) == ("T-104", "S-01", "Maya Iyer", "unassigned")
    assert csv().loc["T-104", "assignee_id"] == ""  # nothing saved while waiting


def test_approve_saves_the_change(agent, csv, reply):
    t = ask(agent, "Assign ticket t-104 to maya")
    main.decide(agent, t, True)
    assert main.pending_approval(agent, t) is None
    assert csv().loc["T-104", "assignee_id"] == "S-01" and reply(agent, t) == "ASSIGNED Maya Iyer"
    assert step_names(agent, t) == ["get_ticket", "find_staff", "assign_ticket"]


def test_decline_saves_nothing(agent, csv, reply):
    t = ask(agent, "Assign ticket T-104 to Maya.")
    main.decide(agent, t, False)
    assert main.pending_approval(agent, t) is None and csv().loc["T-104", "assignee_id"] == ""
    assert "declined" in reply(agent, t)


def test_input_is_blocked_state_clears_after_decision(agent):
    t = ask(agent, "Assign ticket T-104 to Maya.")
    assert not main.can_retry(agent, t)  # waiting for approval is not a "failed" message
    main.decide(agent, t, True)
    assert not main.can_retry(agent, t)


def test_reassigning_asks_for_approval_and_shows_current_assignee(agent, csv):
    t = ask(agent, "Assign T-101 to Maya")
    assert main.pending_approval(agent, t).changes[0]["current_assignee"] == "Dev Patel"
    main.decide(agent, t, True)
    assert csv().loc["T-101", "assignee_id"] == "S-01"


def test_already_assigned_needs_no_approval(agent, csv, reply):
    t = ask(agent, "Assign T-102 to Dev")
    assert main.pending_approval(agent, t) is None and "(no change)" in reply(agent, t)


def test_closed_ticket_is_refused_without_approval(agent, csv, reply):
    before = csv()
    t = ask(agent, "Assign T-090 to Maya")
    assert main.pending_approval(agent, t) is None and "closed" in reply(agent, t) and csv().equals(before)


def test_ambiguous_staff_name_asks_instead_of_assigning(agent, csv, reply):
    t = ask(agent, "Assign T-104 to Rohan")
    assert main.pending_approval(agent, t) is None and reply(agent, t) == "AMBIGUOUS Rohan Mehta,Rohan Verma"
    assert csv().loc["T-104", "assignee_id"] == ""


def test_unknown_staff_and_unknown_ticket(agent, reply):
    assert reply(agent, ask(agent, "Assign T-104 to Zed")) == "NO STAFF zed"
    assert reply(agent, ask(agent, "Assign T-777 to Maya")) == "ERROR Ticket T-777 not found"


def test_missing_details_are_asked_for(agent, reply):
    assert "Who should" in reply(agent, ask(agent, "Assign ticket T-104"))
    assert "Which ticket" in reply(agent, ask(agent, "Assign this to Maya"))


def test_write_inside_a_message_with_read_calls_still_needs_approval(csv):
    a = main.build_agent(AllAtOnceLLM())
    t = ask(a, "go")
    assert main.pending_approval(a, t) is not None and csv().loc["T-104", "assignee_id"] == ""
    main.decide(a, t, True)
    assert csv().loc["T-104", "assignee_id"] == "S-01"


def test_declining_a_mixed_message_saves_nothing(csv):
    a = main.build_agent(AllAtOnceLLM())
    t = ask(a, "go")
    main.decide(a, t, False)
    assert csv().loc["T-104", "assignee_id"] == "" and main.get_history(a, t)[-1].content == "DECLINED"

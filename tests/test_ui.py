"""app.py: the Streamlit screen, driven by Streamlit's built-in test runner (with a fake model instead of Gemini)."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import main
from fake_llm import FakeLLM, Flaky

APP = str(Path(__file__).resolve().parent.parent / "app.py")
EXAMPLES = ["Show ticket T-104.", "Who is the customer for ticket T-104?", "Show that customer's other open tickets.",
            "Assign ticket T-104 to Maya.", "Show ticket T-999."]


@pytest.fixture(autouse=True)
def skip_slow_repl_check(monkeypatch):
    """Streamlit runs is_repl() once per process, and it calls inspect.stack(), which can take minutes on Windows
    when many libraries are loaded (so the FIRST UI test seemed to hang). The check is not needed in tests."""
    monkeypatch.setattr("streamlit.env_util.is_repl", lambda: False)


@pytest.fixture
def start(monkeypatch):
    def _start(model=None):
        monkeypatch.setattr(main, "make_llm", lambda: model or FakeLLM())
        st.cache_resource.clear()  # a new app instance gets a new agent (and an empty history)
        at = AppTest.from_file(APP, default_timeout=60).run()
        assert not at.exception
        return at
    yield _start
    st.cache_resource.clear()


def sidebar_click(at, label):
    [b for b in at.sidebar.button if b.label == label][0].click().run()
    assert not at.exception


def button(at, word):
    found = [b for b in at.button if word in b.label]
    return found[0] if found else None


def last_answer(at):
    return [m for m in at.chat_message if m.name == "assistant"][-1].markdown[0].value


def test_page_loads_with_all_examples(start):
    at = start()
    assert [b.label for b in at.sidebar.button if b.label in EXAMPLES] == EXAMPLES
    assert "Unassign T-104" in [b.label for b in at.sidebar.button] and "➕ New chat" in [b.label for b in at.sidebar.button]


def test_example_questions_show_answers(start):
    at = start()
    sidebar_click(at, EXAMPLES[0])
    assert "TICKET T-104" in last_answer(at)
    sidebar_click(at, EXAMPLES[1])
    assert "CUSTOMER Priya Nair (C-01)" in last_answer(at)
    sidebar_click(at, EXAMPLES[2])
    assert "OTHERS T-101,T-107" in last_answer(at)
    sidebar_click(at, EXAMPLES[4])
    assert "not found" in last_answer(at)


def test_approval_card_then_approve_saves(start, csv):
    at = start()
    sidebar_click(at, EXAMPLES[3])
    assert button(at, "Approve") and button(at, "Decline")
    assert at.chat_input[0].disabled                       # must answer the card first
    assert csv().loc["T-104", "assignee_id"] == ""         # nothing saved yet
    button(at, "Approve").click().run()
    assert not at.exception and "ASSIGNED Maya Iyer" in last_answer(at)
    assert csv().loc["T-104", "assignee_id"] == "S-01" and not button(at, "Approve") and not at.chat_input[0].disabled


def test_decline_saves_nothing(start, csv):
    at = start()
    sidebar_click(at, EXAMPLES[3])
    button(at, "Decline").click().run()
    assert "declined" in last_answer(at) and csv().loc["T-104", "assignee_id"] == ""


def test_typing_a_message_works(start):
    at = start()
    at.chat_input[0].set_value("show ticket t-102").run()
    assert not at.exception and "TICKET T-102" in last_answer(at)


def test_new_chat_clears_the_history(start):
    at = start()
    sidebar_click(at, EXAMPLES[0])
    assert len(at.chat_message) == 2
    sidebar_click(at, "➕ New chat")
    assert len(at.chat_message) == 0


def test_unassign_helper_button(start, csv):
    at = start()
    sidebar_click(at, EXAMPLES[3])
    button(at, "Approve").click().run()
    assert csv().loc["T-104", "assignee_id"] == "S-01"
    sidebar_click(at, "Unassign T-104")
    assert csv().loc["T-104", "assignee_id"] == ""


def test_busy_gemini_shows_message_and_retry_button(start):
    at = start(Flaky(fail_times=len(main.RETRY_DELAYS) + 1))
    sidebar_click(at, EXAMPLES[0])
    assert at.error and "busy" in at.error[0].value.lower()
    assert button(at, "Retry")
    button(at, "Retry").click().run()
    assert not at.exception and "TICKET T-104" in last_answer(at) and not button(at, "Retry")


def test_missing_api_key_shows_a_clear_message(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "your_api_key_here")
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and "No valid Gemini API key" in at.error[0].value
    assert not at.chat_input  # the chat is not shown without a key

"""Gemini being busy: automatic retries, fallback models, the Retry button logic and friendly error messages."""
import pytest

import main
from fake_llm import BUSY_503, FakeLLM, Flaky


def ask(agent, text):
    thread = main.new_thread_id()
    main.send(agent, thread, text)
    return thread


def test_busy_errors_are_retried_automatically(reply):
    model = Flaky(fail_times=2)
    agent = main.build_agent(model)
    assert "Priya Nair" in reply(agent, ask(agent, "Show ticket T-104"))
    assert len(model.calls) >= 3  # 2 failures, then success


def test_fallback_model_takes_over(reply):
    main_model, backup = Flaky(fail_times=999), Flaky(fail_times=0)
    agent = main.build_agent([main_model, backup])
    assert "Priya Nair" in reply(agent, ask(agent, "Show ticket T-104"))
    assert len(main_model.calls) >= 1 and len(backup.calls) >= 1


def test_a_single_model_is_accepted_as_well_as_a_list(reply):
    for models in (FakeLLM(), [FakeLLM()]):
        agent = main.build_agent(models)
        assert "Priya Nair" in reply(agent, ask(agent, "Show ticket T-104"))


def test_errors_that_are_not_busy_are_not_retried():
    model = Flaky(fail_times=999, message="invalid argument")
    agent = main.build_agent(model)
    with pytest.raises(Exception, match="invalid argument"):
        ask(agent, "Show ticket T-104")
    assert len(model.calls) == 1


def test_gives_up_after_the_retries_and_can_be_retried(reply):
    model = Flaky(fail_times=len(main.RETRY_DELAYS) + 1)  # fails every automatic attempt of the first message
    agent = main.build_agent(model)
    thread = main.new_thread_id()
    with pytest.raises(Exception, match="503"):
        main.send(agent, thread, "Show ticket T-104")
    assert main.can_retry(agent, thread)
    main.retry(agent, thread)                              # continues the SAME message
    history = main.get_history(agent, thread)
    assert [m.role for m in history] == ["user", "assistant"]  # no duplicated user message
    assert "Priya Nair" in history[-1].content and not main.can_retry(agent, thread)


def test_retry_after_a_failure_in_the_middle_of_an_assignment(csv):
    # the first model call works (asks for get_ticket + find_staff); every automatic attempt of the next call fails
    model = Flaky(fail_after=1, fail_times=len(main.RETRY_DELAYS) + 1)
    agent = main.build_agent(model)
    thread = main.new_thread_id()
    with pytest.raises(Exception, match="503"):
        main.send(agent, thread, "Assign ticket T-104 to Maya")
    assert main.can_retry(agent, thread) and csv().loc["T-104", "assignee_id"] == ""
    main.retry(agent, thread)
    pending = main.pending_approval(agent, thread)
    assert pending and pending.changes[0]["staff_id"] == "S-01"  # the right person after the retry
    main.decide(agent, thread, True)
    assert csv().loc["T-104", "assignee_id"] == "S-01"


@pytest.mark.parametrize("error, word", [
    (Exception(BUSY_503), "busy"),
    (Exception("429 RESOURCE_EXHAUSTED quota exceeded"), "rate limit"),
    (Exception("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier"), "daily quota"),
    (Exception("Request timed out"), "longer than"),
    (Exception("API key not valid"), "api key"),
    (Exception("404 model not found"), "model name"),
    (Exception("something odd"), "try again"),
])
def test_friendly_error_messages(error, word):
    assert word in main.friendly_error(error).lower()


def test_generatecontent_is_not_mistaken_for_a_rate_limit():
    assert "rate limit" not in main.friendly_error(Exception("generateContent failed")).lower()


@pytest.mark.parametrize("text, busy", [("503 UNAVAILABLE", True), ("429 RESOURCE_EXHAUSTED", True), ("Timeout", False), ("Request timed out", False),
                                        ("429 RESOURCE_EXHAUSTED Generate content requests per day limit exceeded", False),
                                        ("429 RESOURCE_EXHAUSTED too many requests per minute", True),
                                        ("invalid argument", False), ("API key not valid", False)])
def test_is_busy_error(text, busy):
    assert main.is_busy_error(Exception(text)) is busy


@pytest.mark.parametrize("message", ["429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier", "Request timed out"])
def test_daily_quota_and_timeouts_are_not_retried_on_the_same_model(message):
    model = Flaky(fail_times=999, message=message)
    agent = main.build_agent(model)
    with pytest.raises(Exception):
        ask(agent, "Show ticket T-104")
    assert len(model.calls) == 1  # no waiting and retrying; a fallback model (if any) takes over instead


def test_exhausted_model_hands_over_to_the_backup_at_once(reply):
    exhausted, backup = Flaky(fail_times=999, message="429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"), Flaky()
    agent = main.build_agent([exhausted, backup])
    assert "Priya Nair" in reply(agent, ask(agent, "Show ticket T-104"))
    assert len(exhausted.calls) >= 1 and len(backup.calls) >= 1


def test_short_rate_limit_is_still_retried():
    model = Flaky(fail_times=2, message="429 RESOURCE_EXHAUSTED too many requests per minute")
    agent = main.build_agent(model)
    ask(agent, "Show ticket T-104")
    assert len(model.calls) >= 3


def test_every_gemini_model_gets_a_timeout(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "model-a,model-b")
    models = main.make_llm()
    assert len(models) == 2 and all(m.timeout == main.REQUEST_TIMEOUT for m in models)


def test_traces_are_labelled_with_the_chat_thread():
    config = main._config("abc123")
    assert config["configurable"]["thread_id"] == config["metadata"]["thread_id"] == "abc123"
    assert config["run_name"] == "ticket-agent" and "ticket-agent" in config["tags"]

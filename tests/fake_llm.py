"""Stand-in 'models' for the tests. They replace Gemini, so tests are free, fast and always give the same result.

FakeLLM       : reads the conversation like Gemini would, then calls tools or answers (simple rules).
Flaky         : a FakeLLM that fails with a "503 busy" error a set number of times first.
AllAtOnceLLM  : asks for get_ticket + find_staff + assign_ticket in ONE message (tests the approval step with mixed calls).
BadArgsLLM    : calls get_ticket with an invalid ticket ID (tests that bad arguments don't crash the app).
"""
import json
import re
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

TICKET_RE = re.compile(r"\bt-?\d+\b", re.IGNORECASE)
BUSY_503 = "503 UNAVAILABLE. This model is currently experiencing high demand."


def call(tool_name: str, **args) -> dict:
    return {"name": tool_name, "args": args, "id": uuid.uuid4().hex}


def ai(text: str = "", calls: list | None = None) -> AIMessage:
    return AIMessage(content=text, tool_calls=calls or [])


class FakeLLM(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake-gemini"

    def bind_tools(self, tools, **kwargs):  # the tools are not needed; the rules below know them
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.decide(messages))])

    # ------------------------------------------------------------ the "thinking"
    def decide(self, messages) -> AIMessage:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        text = messages[last_human].content.lower()
        results, errors = {}, []
        for m in messages[last_human + 1:]:  # tool results of the current question
            if isinstance(m, ToolMessage):
                try:
                    results[m.name] = json.loads(m.content)
                except ValueError:
                    errors.append(m.content)
        if errors:
            return ai("TOOL ERROR: " + errors[0][:100])

        # ticket id typed by the user (exactly as typed), or the last ticket of an earlier question ("it", "that")
        found = TICKET_RE.search(text)
        ticket = found.group(0) if found else None
        if not ticket and re.search(r"\b(it|that|this)\b", text):
            earlier = [json.loads(m.content) for m in messages[:last_human]
                       if isinstance(m, ToolMessage) and m.name == "get_ticket" and m.content.startswith("{")]
            earlier = [r for r in earlier if r.get("ok")]
            ticket = earlier[-1]["data"]["id"] if earlier else None

        if "assign" in text:
            return self._assign(text, ticket, results)
        if "other open" in text:
            return self._other_open(ticket, results)
        if "customer" in text or "who" in text:
            return self._lookup(ticket, results, customer_only=True)
        if ticket or "show" in text:
            return self._lookup(ticket, results, customer_only=False)
        return ai("UNSUPPORTED: I can only help with support tickets.")

    def _lookup(self, ticket, results, customer_only):
        if not ticket:
            return ai("Which ticket number do you mean?")
        if "get_ticket" not in results:
            return ai(calls=[call("get_ticket", ticket_id=ticket)])
        r = results["get_ticket"]
        if not r["ok"]:
            return ai("ERROR " + r["error"])
        d = r["data"]
        if customer_only:
            return ai(f"CUSTOMER {d['customer_name']} ({d['customer_id']})")
        return ai(f"TICKET {d['id']} | {d['customer_name']} ({d['customer_id']}) | {d['status']} | {d['assignee_name'] or 'unassigned'}")

    def _other_open(self, ticket, results):
        if not ticket:
            return ai("Which ticket number do you mean?")
        if "get_ticket" not in results:
            return ai(calls=[call("get_ticket", ticket_id=ticket)])
        r = results["get_ticket"]
        if not r["ok"]:
            return ai("ERROR " + r["error"])
        if "list_customer_open_tickets" not in results:
            d = r["data"]  # the customer id is read from the first tool's result, never typed in
            return ai(calls=[call("list_customer_open_tickets", customer_id=d["customer_id"], exclude_ticket_id=d["id"])])
        ids = [t["id"] for t in results["list_customer_open_tickets"]["data"]["tickets"]]
        return ai("OTHERS " + (",".join(ids) or "none"))

    def _assign(self, text, ticket, results):
        if not ticket:
            return ai("Which ticket number do you mean?")
        who = re.search(r"\bto (\w+)", text)
        if not who:
            return ai("Who should it be assigned to?")
        if "find_staff" not in results:  # asks for both at once, like Gemini often does
            return ai(calls=[call("get_ticket", ticket_id=ticket), call("find_staff", name=who.group(1))])
        if "assign_ticket" not in results:
            if not results["get_ticket"]["ok"]:
                return ai("ERROR " + results["get_ticket"]["error"])
            matches = results["find_staff"]["data"]["matches"]
            if not matches:
                return ai("NO STAFF " + who.group(1))
            if len(matches) > 1:
                return ai("AMBIGUOUS " + ",".join(m["name"] for m in matches))
            return ai(calls=[call("assign_ticket", ticket_id=ticket, staff_id=matches[0]["id"])])
        r = results["assign_ticket"]
        if r["ok"]:
            data = r["data"]
            return ai("ASSIGNED " + data["ticket"]["assignee_name"] + ("" if data["changed"] else " (no change)"))
        return ai("NOT ASSIGNED " + (r.get("error") or ""))


class Flaky(FakeLLM):
    """Works for `fail_after` calls, then fails with a 'busy' error `fail_times` times, then behaves like FakeLLM."""
    fail_times: int = 0
    fail_after: int = 0
    message: str = BUSY_503
    calls: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(1)
        if self.fail_after < len(self.calls) <= self.fail_after + self.fail_times:
            raise Exception(self.message)
        return super()._generate(messages, stop, run_manager, **kwargs)


class AllAtOnceLLM(FakeLLM):
    def decide(self, messages) -> AIMessage:
        if not isinstance(messages[-1], ToolMessage):
            return ai(calls=[call("get_ticket", ticket_id="T-104"), call("find_staff", name="Maya"),
                             call("assign_ticket", ticket_id="T-104", staff_id="S-01")])
        results = {m.name: json.loads(m.content) for m in messages if isinstance(m, ToolMessage)
                   and m.content.startswith("{") and m.tool_call_id}
        return ai("DONE" if results["assign_ticket"]["ok"] else "DECLINED")


class BadArgsLLM(FakeLLM):
    def decide(self, messages) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return ai("SAW ERROR")
        return ai(calls=[call("get_ticket", ticket_id="banana")])

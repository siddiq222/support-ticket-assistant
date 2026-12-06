"""main.py - connects the Gemini LLM to the tools, with conversation history and an approval step before changes.

The flow is a small LangGraph:

   START -> agent --(no tool calls)--> END
              |
              +--(read tools only)----------------> tools -> agent
              +--(assign_ticket requested)-> approval --approved--> tools -> agent
                                                  +----declined---> agent

  agent     : Gemini decides what to say or which tool(s) to call
  approval  : pauses the graph and asks the USER to approve; nothing is saved until they do
  tools     : runs the tool calls (tools.py) and feeds the results back to Gemini

History: a MemorySaver checkpointer keeps every message of a conversation under its thread_id.
"""
import json
import time
import uuid
from typing import Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

import tools as T
from schemas import ChatMessage, PendingApproval, Settings, ToolStep

SYSTEM_PROMPT = """You are a support ticket assistant. Use your tools to look up and change tickets. Never invent ticket, customer or staff data.

Rules:
- A ticket's customer_id and customer_name come from get_ticket.
- For "other open tickets of this customer": call get_ticket first, then call list_customer_open_tickets with the customer_id from that result and exclude_ticket_id set to the ticket.
- To assign a ticket: call get_ticket for the ticket and find_staff for the person (you may call both at once). If find_staff finds nobody, say so and ask who they meant. If it finds several people, list them and ask which one. Then call assign_ticket with the ticket_id and the staff id returned by find_staff.
- Do NOT ask the user to confirm an assignment in text. The app asks for approval itself before assign_ticket runs. If the result says the user declined, say that nothing was changed.
- If the ticket number or staff name is missing, ask for it. Do not guess.
- Use earlier messages: "that ticket", "it" and "that customer" refer to the most recent ticket discussed.
- If a tool returns ok=false, explain the problem in plain words (for example: ticket not found, ticket is closed).
- Keep answers short and use ticket IDs, names, statuses and dates exactly as returned by the tools.
- You only handle support-ticket requests. For anything else, say what you can do."""


RETRY_DELAYS = (2, 5, 10)  # seconds to wait between attempts when Gemini is busy
REQUEST_TIMEOUT = 45       # seconds one Gemini call may take before it is given up (the next model is then tried)
BUSY_WORDS = ("503", "unavailable", "overloaded", "high demand", "429", "resource_exhausted", "rate limit", "quota")
DAILY_QUOTA_WORDS = ("perday", "per day", "daily")   # a used-up daily quota will not recover in a few seconds
TIMEOUT_WORDS = ("timeout", "timed out", "deadline")


def is_busy_error(error: Exception) -> bool:
    """True for temporary problems (Gemini overloaded / short rate limit) that are worth retrying after a short wait.
    A used-up DAILY quota or a timeout is not retried: the next model in GEMINI_MODEL is tried instead."""
    low = str(error).lower()
    if any(word in low for word in DAILY_QUOTA_WORDS + TIMEOUT_WORDS):
        return False
    return any(word in low for word in BUSY_WORDS)


def make_llm() -> list:
    """Create the Gemini chat model(s) from .env. GEMINI_MODEL may list several names separated by commas:
    the first is used, and the others are fallbacks if it fails."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    s = Settings.from_env()
    return [ChatGoogleGenerativeAI(model=name, google_api_key=s.google_api_key, temperature=0, max_retries=1, timeout=REQUEST_TIMEOUT)
            for name in s.models]


def build_agent(llm=None):
    """Build the LangGraph agent. Pass your own llm (or a list of them) only for testing; by default Gemini is used."""
    models = make_llm() if llm is None else llm
    models = models if isinstance(models, list) else [models]  # accept one model or a list
    bound = [model.bind_tools(T.TOOLS) for model in models]
    llm_with_tools = bound[0].with_fallbacks(bound[1:]) if len(bound) > 1 else bound[0]  # next model if one fails
    tool_node = ToolNode(T.TOOLS, handle_tool_errors=True)  # bad arguments come back to the LLM as an error message

    def agent_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        for attempt in range(len(RETRY_DELAYS) + 1):  # if Gemini is busy, wait a little and try again
            try:
                return {"messages": [llm_with_tools.invoke(messages)]}
            except Exception as e:  # noqa: BLE001
                if attempt == len(RETRY_DELAYS) or not is_busy_error(e):
                    raise
                time.sleep(RETRY_DELAYS[attempt])

    def route_after_agent(state: MessagesState) -> str:
        calls = getattr(state["messages"][-1], "tool_calls", None) or []
        if not calls:
            return END
        return "approval" if any(c["name"] in T.WRITE_TOOLS for c in calls) else "tools"

    def approval_node(state: MessagesState) -> Command[Literal["tools", "agent"]]:
        """Pause and ask the user before any data-changing tool runs."""
        calls = state["messages"][-1].tool_calls
        changes = [p for c in calls if c["name"] in T.WRITE_TOOLS and (p := T.preview_assignment(c["args"]))]
        if changes:  # (nothing to approve if the request is invalid / already done - the tool explains that itself)
            approved = interrupt({"changes": changes})  # graph stops here until main.decide() resumes it
            if not approved:
                declined = json.dumps({"ok": False, "status": 0, "error": "The user declined this change. Nothing was changed."})
                msgs = [ToolMessage(content=declined, tool_call_id=c["id"], name=c["name"]) for c in calls]
                return Command(goto="agent", update={"messages": msgs})
        return Command(goto="tools")

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("approval", approval_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"approval": "approval", "tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------- using the agent (used by app.py and the terminal chat)
def new_thread_id() -> str:
    return uuid.uuid4().hex


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 15,
            # these only label the traces in LangSmith (a chat's traces are grouped by thread_id)
            "run_name": "ticket-agent", "tags": ["ticket-agent"], "metadata": {"thread_id": thread_id}}


def send(agent, thread_id: str, text: str) -> None:
    """Send one user message. The reply is stored in the conversation history."""
    agent.invoke({"messages": [HumanMessage(content=text)]}, _config(thread_id))


def pending_approval(agent, thread_id: str) -> Optional[PendingApproval]:
    """If the agent is waiting for the user to approve a change, return it; otherwise None."""
    for task in agent.get_state(_config(thread_id)).tasks:
        for item in task.interrupts:
            return PendingApproval(changes=item.value["changes"])
    return None


def decide(agent, thread_id: str, approved: bool) -> None:
    """Approve (True) or decline (False) the pending change; the agent then continues."""
    agent.invoke(Command(resume=approved), _config(thread_id))


def can_retry(agent, thread_id: str) -> bool:
    """True if the last message stopped half-way (for example Gemini was overloaded) and can be continued."""
    return bool(agent.get_state(_config(thread_id)).next) and pending_approval(agent, thread_id) is None


def retry(agent, thread_id: str) -> None:
    """Continue the interrupted message from where it stopped, without sending it again."""
    agent.invoke(None, _config(thread_id))


def text_of(message) -> str:
    """Message text as a plain string (Gemini sometimes returns a list of content blocks)."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = [b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, (str, dict))]
    return "".join(parts).strip()


def get_history(agent, thread_id: str) -> list[ChatMessage]:
    """The whole conversation as simple messages; each assistant answer carries the tool calls that produced it."""
    messages = agent.get_state(_config(thread_id)).values.get("messages", [])
    history, steps, by_id = [], [], {}
    for m in messages:
        if isinstance(m, HumanMessage):
            history.append(ChatMessage(role="user", content=text_of(m)))
            steps, by_id = [], {}
        elif isinstance(m, AIMessage):
            for c in m.tool_calls or []:
                step = ToolStep(call_id=c["id"], name=c["name"], args=c["args"])
                steps.append(step)
                by_id[c["id"]] = step
            if not m.tool_calls and text_of(m):
                history.append(ChatMessage(role="assistant", content=text_of(m), steps=steps))
                steps, by_id = [], {}
        elif isinstance(m, ToolMessage) and m.tool_call_id in by_id:
            step = by_id[m.tool_call_id]
            try:
                result = json.loads(text_of(m))
            except ValueError:
                result = {"ok": False, "error": text_of(m)}
            if isinstance(result, dict):
                step.ok, step.status = result.get("ok"), result.get("status")
            else:
                step.ok = True
            step.result = result
    if steps:  # a turn still in progress (for example waiting for approval)
        history.append(ChatMessage(role="assistant", content="", steps=steps))
    return history


def friendly_error(error: Exception) -> str:
    msg, low = str(error), str(error).lower()
    if "api key" in low or "api_key" in low or "permission" in low or "unauthenticated" in low:
        hint = "Check the API key in your .env file."
    elif any(w in low for w in DAILY_QUOTA_WORDS):
        hint = ("This model's free DAILY quota is used up, and waiting a few minutes will not fix it. Put another model "
                "first in GEMINI_MODEL in .env (separate several with commas), or try again after the daily reset.")
    elif any(w in low for w in TIMEOUT_WORDS):
        hint = (f"Gemini took longer than {REQUEST_TIMEOUT} seconds to answer. Click Retry, or add a second model to "
                "GEMINI_MODEL in .env so the app can switch when one is slow.")
    elif any(w in low for w in ("429", "quota", "resource_exhausted", "rate limit")):
        hint = ("Gemini's rate limit or quota was reached. Wait a minute, then click Retry. "
                "You can also add a second model to GEMINI_MODEL in .env (separated by a comma).")
    elif is_busy_error(error):
        hint = ("Gemini is busy right now (the app already retried automatically). Click Retry in a moment, or add a "
                "second model to GEMINI_MODEL in .env, for example GEMINI_MODEL=model-a,model-b")
    elif "not found" in low or "404" in low:
        hint = "The model name may be wrong or unavailable. Change GEMINI_MODEL in .env."
    else:
        hint = "Please try again."
    return f"{hint}\n\nDetails: {type(error).__name__}: {msg[:200]}"


# ---------------------------------------------------------------- optional: chat in the terminal (python main.py)
if __name__ == "__main__":
    agent, thread = build_agent(), new_thread_id()
    print("Support Ticket Assistant (type 'quit' to exit)")
    while (user := input("\nYou: ").strip()).lower() not in {"quit", "exit"}:
        if not user:
            continue
        try:
            send(agent, thread, user)
            while pending := pending_approval(agent, thread):
                for ch in pending.changes:
                    print(f"\nApproval needed: assign {ch['ticket_id']} ({ch['ticket_subject']}) to {ch['staff_name']} ({ch['staff_id']})")
                decide(agent, thread, input("Approve? (y/n): ").strip().lower() in {"y", "yes"})
        except Exception as e:  # noqa: BLE001 - show any API problem instead of crashing
            print(friendly_error(e))
            continue
        last = [m for m in get_history(agent, thread) if m.role == "assistant" and m.content]
        print("\nAssistant:", last[-1].content if last else "(no reply)")

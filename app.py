"""app.py - Streamlit UI for the support ticket assistant.

Run:  streamlit run app.py
The chat history, tool calls and the approval step all come from main.py; this file only draws them.
"""
import streamlit as st

import main
import tools
from schemas import Settings

st.set_page_config(page_title="Support Ticket Assistant", page_icon="🎫", layout="centered")

EXAMPLES = [
    "Show ticket T-104.",
    "Who is the customer for ticket T-104?",
    "Show that customer's other open tickets.",
    "Assign ticket T-104 to Maya.",
    "Show ticket T-999.",
]

# ---- settings and agent (built once and shared by all browser sessions)
try:
    settings = Settings.from_env()
except ValueError as err:
    st.title("🎫 Support Ticket Assistant")
    st.error(str(err))
    st.stop()


@st.cache_resource
def get_agent():
    return main.build_agent()


agent = get_agent()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = main.new_thread_id()
thread_id = st.session_state.thread_id


def run(fn, *args):
    """Run an agent action; show any API problem as a friendly message instead of crashing."""
    try:
        with st.spinner("Working..."):
            fn(agent, thread_id, *args)
    except Exception as e:  # noqa: BLE001
        st.session_state.error = main.friendly_error(e)


def md(text: str) -> str:  # keep line breaks; stop "$" being read as math
    return text.replace("$", "\\$").replace("\n", "  \n")


def show_steps(steps):
    with st.expander(f"Tool calls ({len(steps)})"):
        for s in steps:
            icon = "⏳" if s.ok is None else ("✅" if s.ok else "❌")
            st.markdown(f"{icon} **{s.name}**" + (f" · status `{s.status}`" if s.status is not None else ""))
            st.json(s.args, expanded=False)
            if s.result is not None:
                st.json(s.result, expanded=False)


# ---- sidebar
with st.sidebar:
    st.title("🎫 Ticket Assistant")
    st.caption("Model: " + ", ".join(f"`{name}`" for name in settings.models) + (" (first = main, others = fallback)" if len(settings.models) > 1 else ""))
    if st.button("➕ New chat", width="stretch"):
        st.session_state.thread_id = main.new_thread_id()
        st.rerun()
    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, width="stretch", key=f"ex-{ex}"):
            st.session_state.queued = ex
    st.subheader("Demo helper")
    if st.button("Unassign T-104", width="stretch", help="Puts T-104 back to unassigned so you can repeat the assign test"):
        st.toast("T-104 is unassigned again" if tools.demo_reset_assignment("T-104") else "T-104 not found")

# ---- main area
st.title("🎫 Support Ticket Assistant")
st.caption("Ask in plain English. Changes are only saved after you approve them.")

if "queued" in st.session_state:
    run(main.send, st.session_state.pop("queued"))
    st.rerun()

if error := st.session_state.pop("error", None):
    st.error(error)

history = main.get_history(agent, thread_id)
if not history:
    st.info("Try: “Show ticket T-104”, “Who is the customer for T-104?”, or “Assign ticket T-104 to Maya”.")
for message in history:
    with st.chat_message(message.role):
        if message.content:
            st.markdown(md(message.content))
        if message.steps:
            show_steps(message.steps)

pending = main.pending_approval(agent, thread_id)
if pending:
    with st.container(border=True):
        st.subheader("⚠️ Approval needed")
        for ch in pending.changes:
            st.markdown(f"Assign **{ch['ticket_id']}** — {ch['ticket_subject']}  \n"
                        f"Customer: {ch['customer_name']}  \n"
                        f"Now assigned to: {ch['current_assignee']}  \n"
                        f"Change to: **{ch['staff_name']}** ({ch['staff_id']}, {ch['staff_role']})")
        st.caption("Nothing has been saved yet.")
        yes_col, no_col = st.columns(2)
        if yes_col.button("✅ Approve", type="primary", width="stretch"):
            run(main.decide, True)
            st.rerun()
        if no_col.button("❌ Decline", width="stretch"):
            run(main.decide, False)
            st.rerun()

if not pending and main.can_retry(agent, thread_id):
    st.warning("The last message did not finish (for example Gemini was busy).")
    if st.button("🔁 Retry", type="primary"):
        run(main.retry)
        st.rerun()

if prompt := st.chat_input("e.g. Assign ticket T-104 to Maya", disabled=bool(pending)):
    run(main.send, prompt)
    st.rerun()

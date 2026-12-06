# 🎫 Support Ticket Assistant

A chat assistant for a support-ticket system. You type plain English ("Assign ticket T-104 to Maya"), **Gemini** decides which tools to call, and the app shows every tool call it made. **Nothing is saved until you press Approve.**

Built with Python, Streamlit, pandas, NumPy, Pydantic, LangChain, LangGraph and the Gemini API. Optional tracing with LangSmith. No database: the data is three CSV files.


## What you can ask

| Say | What happens |
|---|---|
| `Show ticket T-104` | Gemini calls `get_ticket` and answers from the saved data. |
| `Who is the customer for T-104?` | Uses the same ticket data. |
| `Show that customer's other open tickets` | Calls `get_ticket`, reads the `customer_id` from its result, then calls `list_customer_open_tickets` with that ID. Nothing is hard-coded. |
| `Assign ticket T-104 to Maya` | Calls `get_ticket` and `find_staff`, then asks for **approval**. Only after you click Approve does `assign_ticket` save the change to `tickets.csv`. |
| `Show ticket T-999` | Explains that the ticket was not found. |
| `assign it to Rohan` | Two staff match (Rohan Mehta, Rohan Verma), so it asks which one instead of guessing. |

It keeps the conversation history, so "that ticket", "it" and "that customer" work. It also copes with typos such as `asssign` or `t-104`.

## How it works

```mermaid
flowchart LR
  S([start]) --> A[agent: Gemini]
  A -->|no tool calls| E([end])
  A -->|read tools| T[tools]
  A -->|assign_ticket| P{approval}
  P -->|approved| T
  P -->|declined| A
  T --> A
```

- **agent** (`main.py`): Gemini reads the conversation and either answers or asks for tool calls.
- **tools** (`tools.py`): four tools read and write the CSV files with pandas: `get_ticket`, `list_customer_open_tickets`, `find_staff`, `assign_ticket`.
- **approval** (`main.py`): if Gemini asks for `assign_ticket`, the graph pauses (LangGraph `interrupt`). The Streamlit app shows an Approve / Decline card with the ticket, the customer, the current assignee and the proposed staff member. The tool only runs after Approve, so the model can never change data on its own.
- **schemas** (`schemas.py`): Pydantic models check every tool input (for example `t104` becomes `T-104`, and invalid IDs are rejected), define the tool results, and validate the settings.
- **history**: LangGraph's `MemorySaver` keeps each chat under a `thread_id`.
- **resilience**: every Gemini call has a 45-second timeout. Short "busy" errors (503 or a short rate limit) are retried automatically. A used-up daily quota or a timeout moves on to the next model in `GEMINI_MODEL`. If a message still fails, a **Retry** button continues it without retyping.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI: chat, tool-call panel, approval card, Retry button, example buttons. |
| `main.py` | LangGraph agent, history, approval step, retries and fallback models. Also a terminal chat: `python main.py`. |
| `tools.py` | The four ticket tools and the CSV reading and writing. |
| `schemas.py` | Pydantic input checks, result models and settings. |
| `data/` | `customers.csv`, `staff.csv`, `tickets.csv`, plus `test_requests.csv` / `.jsonl` (63 labelled example requests). |
| `tests/` | 114 automated tests that use a fake model (no API key, no quota). |
| `requirements.txt` | Libraries to install. |
| `.env` | **Your** keys (not in the repo; see Setup). |

## Setup

1. **Clone the repository** and open the folder:
   ```
   git clone https://github.com/siddiq222/support-ticket-assistant
   cd support-ticket-assistant
   ```
2. **Create and activate a virtual environment** (Python 3.11 or newer is recommended).

   Windows:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   macOS / Linux:
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install the libraries:**
   ```
   pip install -r requirements.txt
   ```
4. **Create a file named `.env`** in the project folder (it is not in the repository, because it holds your private key):
   ```
   GOOGLE_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-flash-latest
   ```
   - Get a key in Google AI Studio. Never commit it (`.env` is in `.gitignore`).
   - `GEMINI_MODEL` can list several models separated by commas, for example `GEMINI_MODEL=model-a,model-b`. The first is used, and the others are fallbacks when it is slow, busy or out of quota.
   - To see which models your key can use:
     ```
     python -c "import os,requests; from dotenv import load_dotenv; load_dotenv(); r=requests.get('https://generativelanguage.googleapis.com/v1beta/models', headers={'x-goog-api-key':os.getenv('GOOGLE_API_KEY')}, params={'pageSize':100}); print(r.status_code); [print(m['name']) for m in r.json().get('models',[]) if 'generateContent' in m.get('supportedGenerationMethods',[])]"
     ```
     Use the name without the `models/` prefix, and skip image, speech and similar models.

## Run

```
streamlit run app.py
```

Open http://localhost:8501. Use the example buttons in the sidebar, or type your own request. The sidebar button **Unassign T-104** puts T-104 back to unassigned so you can repeat the assignment demo.

Terminal version: `python main.py`.

## Tests

The tests do not call Gemini and do not touch your real `data/` files (each test gets its own temporary dataset).

```
pip install pytest
pytest -q
```

Expected: `114 passed` (the first run can take a minute while the UI tests start up). They cover input checking, the four tools, the approval flow (nothing is saved before Approve; Decline saves nothing), conversation history, retries and fallback models, error messages, and the Streamlit screen.

## Optional: LangSmith tracing

Add these lines to `.env`, restart the app, and every question appears as a trace with its Gemini and tool steps:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=ticket-agent
```

Accounts outside the US region also need `LANGSMITH_ENDPOINT` (see LangSmith's docs). Traces contain your prompts and ticket data and are sent to LangSmith's servers, so only use it with data you are allowed to share. The tests never send traces.

## Data

The `data/` folder holds a ready-to-use sample dataset: 45 customers, 9 staff and 300 tickets in three CSV files. Customer C-01 (Priya Nair) has several tickets, and T-104 starts unassigned. Two staff members are named Rohan, which is there to test ambiguous names.

`data/test_requests.csv` holds 63 labelled requests. Its expected results were calculated from the original data, so some go out of date after you assign tickets.

## Limitations

- **Free-tier quotas.** Free Gemini keys allow only a small number of requests per model per day, and one question can use 2 to 4 requests. Limits change, so check Google's rate-limit page.
- **Small "lite" models are fast but can be less reliable at choosing tools.** Check important cases with a stronger model.
- **CSV storage** has no locking: two people changing the same ticket at the same moment can overwrite each other. Close the CSV in Excel while the app runs.
- **History is in memory.** It is lost when the app restarts, and chats are separate per browser session.
- **Only assignment can change data.** There is no login or permission check.
- **Follow-up answers may come from the conversation** instead of a fresh tool call, so they can be stale if the data changed in between.
- There is no automatic accuracy score yet for real Gemini behaviour (the tests use a fake model).

## Troubleshooting

| Message | What it means | What to do |
|---|---|---|
| `429 RESOURCE_EXHAUSTED` (per day) | That model's free daily quota is used up. | Put another model first in `GEMINI_MODEL`, or wait for the reset. |
| `503 UNAVAILABLE` | Gemini is busy. | The app retries automatically; click Retry if it still fails. |
| `404 ... model not found` | The model name is wrong or no longer offered. | List your models (see Setup) and change `GEMINI_MODEL`. |
| "No valid Gemini API key" | `.env` is missing or still has the placeholder. | Put your key after `GOOGLE_API_KEY=` and restart. |

## Tech stack

Python · Streamlit · pandas · NumPy · Pydantic · LangChain · LangGraph · Gemini API (`langchain-google-genai`) · python-dotenv · LangSmith (optional) · pytest

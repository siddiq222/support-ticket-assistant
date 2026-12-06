"""schemas.py - Pydantic models.

1. Tool INPUT models   : check what the LLM sends to a tool (and tidy it, e.g. "t104" -> "T-104").
2. Tool OUTPUT models  : the exact shape of what tools return (Ticket, StaffMember, ToolResult ...).
3. App models          : Settings (API key / model name) and small models the UI uses (ChatMessage, ToolStep ...).
"""
import os
import re
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# ---------------------------------------------------------------- ID helpers
_TICKET_RE = re.compile(r"^T-?(\d{1,6})$", re.IGNORECASE)
_CUSTOMER_RE = re.compile(r"^C-?(\d{1,6})$", re.IGNORECASE)
_STAFF_RE = re.compile(r"^S-?(\d{1,6})$", re.IGNORECASE)


def _normalize(value: Any, prefix: str, pattern: re.Pattern, example: str, width: int) -> str:
    match = pattern.match(str(value).strip())
    if not match:
        raise ValueError(f"must look like {example}")
    return f"{prefix}-{int(match.group(1)):0{width}d}"


def normalize_ticket_id(value: Any) -> str:      # "t104", "T-104", " T-4 " -> "T-104", "T-004"
    return _normalize(value, "T", _TICKET_RE, "T-104", 3)


def normalize_customer_id(value: Any) -> str:    # "c1", "C-01" -> "C-01"
    return _normalize(value, "C", _CUSTOMER_RE, "C-01", 2)


def normalize_staff_id(value: Any) -> str:       # "s1", "S-01" -> "S-01"
    return _normalize(value, "S", _STAFF_RE, "S-01", 2)


# ---------------------------------------------------------------- 1. tool inputs
class GetTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(description="Ticket ID, for example T-104")

    @field_validator("ticket_id", mode="before")
    @classmethod
    def _check(cls, v):
        return normalize_ticket_id(v)


class ListCustomerOpenTicketsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(description="Customer ID returned by get_ticket, for example C-01")
    exclude_ticket_id: Optional[str] = Field(
        default=None, description="Ticket to leave out of the list, usually the ticket the customer was found from")

    @field_validator("customer_id", mode="before")
    @classmethod
    def _check_customer(cls, v):
        return normalize_customer_id(v)

    @field_validator("exclude_ticket_id", mode="before")
    @classmethod
    def _check_ticket(cls, v):
        return None if v in (None, "") else normalize_ticket_id(v)


class FindStaffInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Staff member's first name, last name or full name, for example Maya")

    @field_validator("name", mode="before")
    @classmethod
    def _check(cls, v):
        v = str(v).strip()
        if not (2 <= len(v) <= 60) or not re.match(r"^[A-Za-z][A-Za-z .'\-]*$", v):
            raise ValueError("must be a person's name using letters only (2-60 characters)")
        return v


class AssignTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(description="Ticket ID to assign, for example T-104")
    staff_id: str = Field(description="Staff ID returned by find_staff, for example S-01")

    @field_validator("ticket_id", mode="before")
    @classmethod
    def _check_ticket(cls, v):
        return normalize_ticket_id(v)

    @field_validator("staff_id", mode="before")
    @classmethod
    def _check_staff(cls, v):
        return normalize_staff_id(v)


# ---------------------------------------------------------------- 2. tool outputs
# Output models are deliberately lenient (plain str for status/priority) so a different dataset won't break the app.
class Ticket(BaseModel):
    id: str
    subject: str
    description: str = ""
    category: str = ""
    product: str = ""
    priority: str
    status: str
    channel: str = ""
    customer_id: str
    customer_name: str
    assignee_id: Optional[str] = None
    assignee_name: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""
    resolution: Optional[str] = None


class TicketSummary(BaseModel):  # shorter form used in lists
    id: str
    subject: str
    priority: str
    status: str
    assignee_id: Optional[str] = None
    assignee_name: Optional[str] = None


class TicketList(BaseModel):
    customer_id: str
    customer_name: str
    count: int
    tickets: list[TicketSummary]


class StaffMember(BaseModel):
    id: str
    name: str
    role: str


class ToolResult(BaseModel):
    """Every tool returns this shape, so the LLM always sees ok / status / data / error."""
    ok: bool
    status: int = 200
    data: Optional[Any] = None
    error: Optional[str] = None


def ok_result(data: Any = None) -> dict:
    return ToolResult(ok=True, status=200, data=data).model_dump(mode="json")


def error_result(status: int, error: str) -> dict:
    return ToolResult(ok=False, status=status, error=error).model_dump(mode="json")


# ---------------------------------------------------------------- 3. app models
class Settings(BaseModel):
    google_api_key: str = Field(min_length=10)
    models: list[str] = Field(default_factory=lambda: ["gemini-flash-latest"], min_length=1)  # first = main, rest = fallbacks

    @property
    def model(self) -> str:
        return self.models[0]

    @field_validator("google_api_key")
    @classmethod
    def _not_placeholder(cls, v: str) -> str:
        if "your_api_key" in v.lower():
            raise ValueError("placeholder key")
        return v

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
        raw = os.getenv("GEMINI_MODEL") or "gemini-flash-latest"
        models = [m.strip() for m in raw.split(",") if m.strip()]  # "model-a, model-b" -> ["model-a", "model-b"]
        try:
            return cls(google_api_key=key.strip(), models=models or ["gemini-flash-latest"])
        except ValidationError:
            raise ValueError("No valid Gemini API key found. Open the .env file, put your key after GOOGLE_API_KEY=, "
                             "save the file and restart the app.") from None


class ToolStep(BaseModel):
    """One tool call shown in the UI's 'API steps' panel."""
    call_id: str
    name: str
    args: dict = Field(default_factory=dict)
    ok: Optional[bool] = None       # None while the call has no result yet
    status: Optional[int] = None
    result: Any = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = ""
    steps: list[ToolStep] = Field(default_factory=list)


class PendingApproval(BaseModel):
    """A change the assistant wants to make, waiting for the user's Approve / Decline."""
    changes: list[dict]

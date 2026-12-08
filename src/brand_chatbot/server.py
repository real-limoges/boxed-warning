"""FastAPI app: the chat endpoint, the ISI, and the page.

Replies arrive whole because the output check has to see the full reply
before the visitor sees any of it.
"""

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anthropic import Anthropic
from anthropic.types.beta import BetaMessageParam
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from brand_chatbot.agent import AnthropicModel, run_turn
from brand_chatbot.content import load_passages
from brand_chatbot.screen import anthropic_classifier
from brand_chatbot.tools import AdverseEventFiled, Effect, EnrollmentStarted, HandoffRequested

ROOT = Path(__file__).resolve().parents[2]

PASSAGES = load_passages(ROOT / "content")

CLIENT = Anthropic()

MODEL = AnthropicModel(CLIENT)

CLASSIFY = anthropic_classifier(CLIENT)

LOG = logging.getLogger("brand_chatbot")


@dataclass(frozen=True, slots=True)
class Session:
    history: tuple[BetaMessageParam, ...]
    notes: tuple[str, ...]


EMPTY_SESSION = Session(history=(), notes=())

SESSIONS: dict[str, Session] = {}

SESSIONS_LOCK = threading.Lock()


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class Event(BaseModel):
    kind: Literal["adverse_event", "enrollment", "handoff"]
    detail: str


class ChatResponse(BaseModel):
    reply: str
    show_isi: bool
    events: tuple[Event, ...]


def event_for(effect: Effect) -> Event:
    match effect:
        case AdverseEventFiled(reference=ref):
            return Event(kind="adverse_event", detail=f"Side effect report {ref} sent to drug safety")
        case EnrollmentStarted(case_number=case):
            return Event(kind="enrollment", detail=f"Support enrollment started, case {case}")
        case HandoffRequested(reason=reason):
            return Event(kind="handoff", detail=f"A person has been asked to join ({reason.replace('_', ' ')})")


def log_effect(effect: Effect) -> None:
    # The visitor's words can be health information, and logs end up in places
    # the drug safety system doesn't, so only references and reasons go in.
    match effect:
        case AdverseEventFiled(reference=ref, source=source):
            LOG.warning("adverse event %s filed by %s", ref, source)
        case EnrollmentStarted(case_number=case):
            LOG.info("enrollment %s started", case)
        case HandoffRequested(reason=reason):
            LOG.warning("handoff requested: %s", reason)


def session_for(sessions: Mapping[str, Session], session_id: str) -> Session:
    return sessions.get(session_id, EMPTY_SESSION)


app = FastAPI(title="CAPLYTA Chat Practice")


@app.get("/")
def page() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/isi")
def isi() -> dict[str, str]:
    return {"markdown": (ROOT / "content" / "safety.md").read_text()}


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    with SESSIONS_LOCK:
        session = session_for(SESSIONS, request.session_id)
    turn = run_turn(MODEL, CLASSIFY, PASSAGES, session.history, session.notes, request.message)
    with SESSIONS_LOCK:
        SESSIONS[request.session_id] = Session(history=turn.history, notes=turn.notes)
    for effect in turn.effects:
        log_effect(effect)
    return ChatResponse(
        reply=turn.reply,
        show_isi=turn.show_isi,
        events=tuple(event_for(effect) for effect in turn.effects),
    )

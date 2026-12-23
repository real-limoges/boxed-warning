"""FastAPI app: the chat endpoint, the ISI, and the page.

Replies arrive whole because the output check has to see the full reply
before the visitor sees any of it.
"""

import logging
from pathlib import Path

from anthropic import Anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from boxed_warning.agent import AnthropicModel, Turn, run_turn
from boxed_warning.content import load_passages
from boxed_warning.screen import anthropic_classifier
from boxed_warning.sessions import Session, SessionBusy, SessionTable
from boxed_warning.tools import (
    AdverseEventFiled,
    Effect,
    EffectKind,
    EnrollmentStarted,
    HandoffRequested,
)

ROOT = Path(__file__).resolve().parents[2]

PASSAGES = load_passages(ROOT / "content")

CLIENT = Anthropic()

MODEL = AnthropicModel(CLIENT)

CLASSIFY = anthropic_classifier(CLIENT)

LOG = logging.getLogger("boxed_warning")


SESSIONS = SessionTable(capacity=1000, max_turns=20)


class Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class ChatRequest(Record):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class Event(Record):
    kind: EffectKind
    detail: str


class ChatResponse(Record):
    reply: str
    show_isi: bool
    events: tuple[Event, ...]


class IsiResponse(Record):
    markdown: str


def event_for(effect: Effect) -> Event:
    match effect:
        case AdverseEventFiled(reference=ref):
            return Event(kind="adverse_event", detail=f"Side effect report {ref} recorded")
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


def play(session: Session, message: str) -> tuple[Session, Turn]:
    turn = run_turn(MODEL, CLASSIFY, PASSAGES, session.history, session.notes, message)
    return Session(history=turn.history, notes=turn.notes), turn


app = FastAPI(title="CAPLYTA Chat Practice")


@app.get("/")
def page() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/isi")
def isi() -> IsiResponse:
    return IsiResponse(markdown=(ROOT / "content" / "safety.md").read_text())


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    turn = SESSIONS.run(request.session_id, lambda session: play(session, request.message))
    if isinstance(turn, SessionBusy):
        raise HTTPException(status_code=409, detail="This chat is still answering the previous message.")
    for effect in turn.effects:
        log_effect(effect)
    return ChatResponse(
        reply=turn.reply,
        show_isi=turn.show_isi,
        events=tuple(event_for(effect) for effect in turn.effects),
    )

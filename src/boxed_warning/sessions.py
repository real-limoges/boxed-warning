"""In-memory chat sessions with a size cap, a history window, and one turn at a time.

A session is idle or busy. A busy session is mid-turn, and a second request for it
is refused rather than run from the same starting history, which would drop one
of the two turns. Idle sessions past the cap are evicted least recently used first.

The history window drops whole visitor turns from the front, so every turn the
model still sees is exactly as it was written.
"""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from anthropic.types.beta import BetaMessageParam


@dataclass(frozen=True, slots=True)
class Session:
    history: tuple[BetaMessageParam, ...]
    notes: tuple[str, ...]


EMPTY_SESSION = Session(history=(), notes=())


@dataclass(frozen=True, slots=True)
class SessionBusy:
    session_id: str


@dataclass(frozen=True, slots=True)
class Store:
    idle: Mapping[str, Session]
    busy: frozenset[str]


EMPTY_STORE = Store(idle={}, busy=frozenset())


@dataclass(frozen=True, slots=True)
class Started:
    store: Store
    session: Session


def is_visitor_message(message: BetaMessageParam) -> bool:
    # Tool results also travel as user messages, but their content is a list of blocks.
    return message["role"] == "user" and isinstance(message["content"], str)


def recent_turns(history: tuple[BetaMessageParam, ...], max_turns: int) -> tuple[BetaMessageParam, ...]:
    starts = tuple(index for index, message in enumerate(history) if is_visitor_message(message))
    if len(starts) <= max_turns:
        return history
    return history[starts[-max_turns]:]


def begin(store: Store, session_id: str) -> Started | SessionBusy:
    if session_id in store.busy:
        return SessionBusy(session_id)
    return Started(
        store=Store(
            idle={key: value for key, value in store.idle.items() if key != session_id},
            busy=store.busy | {session_id},
        ),
        session=store.idle.get(session_id, EMPTY_SESSION),
    )


def finish(store: Store, session_id: str, session: Session, capacity: int) -> Store:
    if session_id not in store.busy:
        raise ValueError(f"session {session_id} is not mid-turn")
    busy = store.busy - {session_id}
    idle = (*store.idle.items(), (session_id, session))
    room = max(capacity - len(busy), 0)
    return Store(idle=dict(idle[max(len(idle) - room, 0):]), busy=busy)


class SessionTable:
    """Owns the store. The lock is held only to compute and swap it, never across a turn."""

    def __init__(self, capacity: int, max_turns: int) -> None:
        if capacity < 1 or max_turns < 1:
            raise ValueError(f"capacity and max_turns must be positive, got {capacity} and {max_turns}")
        self.capacity = capacity
        self.max_turns = max_turns
        self.lock = threading.Lock()
        self.store = EMPTY_STORE

    def run[T](self, session_id: str, step: Callable[[Session], tuple[Session, T]]) -> T | SessionBusy:
        with self.lock:
            started = begin(self.store, session_id)
            if isinstance(started, SessionBusy):
                return started
            self.store = started.store
        kept = started.session
        try:
            after, result = step(started.session)
            kept = Session(history=recent_turns(after.history, self.max_turns), notes=after.notes)
            return result
        finally:
            with self.lock:
                self.store = finish(self.store, session_id, kept, self.capacity)

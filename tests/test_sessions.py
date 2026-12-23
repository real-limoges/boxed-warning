import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest
from anthropic.types.beta import BetaMessageParam

from boxed_warning.sessions import EMPTY_SESSION, Session, SessionBusy, SessionTable, recent_turns

DEADLINE = 5


def visitor_turn(text: str) -> tuple[BetaMessageParam, ...]:
    return (
        {"role": "user", "content": text},
        {"role": "assistant", "content": [{"type": "tool_use", "id": f"call-{text}", "name": "search", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"call-{text}", "content": "found"}]},
        {"role": "assistant", "content": f"reply to {text}"},
    )


def append_turn(text: str) -> Callable[[Session], tuple[Session, str]]:
    def step(session: Session) -> tuple[Session, str]:
        return Session(history=(*session.history, *visitor_turn(text)), notes=()), text

    return step


def history_of(table: SessionTable, session_id: str) -> tuple[BetaMessageParam, ...]:
    history = table.run(session_id, lambda session: (session, session.history))
    assert not isinstance(history, SessionBusy)
    return history


def test_recent_turns_drops_whole_turns_from_the_front():
    history = (*visitor_turn("one"), *visitor_turn("two"), *visitor_turn("three"))
    assert recent_turns(history, 2) == (*visitor_turn("two"), *visitor_turn("three"))


def test_recent_turns_keeps_a_short_history_whole():
    history = visitor_turn("one")
    assert recent_turns(history, 5) == history


def test_a_long_chat_keeps_only_the_last_turns():
    table = SessionTable(capacity=10, max_turns=3)
    for index in range(50):
        table.run("chat", append_turn(f"message {index}"))
    history = history_of(table, "chat")
    assert history == tuple(message for index in (47, 48, 49) for message in visitor_turn(f"message {index}"))


def test_the_least_recently_used_session_is_evicted():
    table = SessionTable(capacity=2, max_turns=5)
    table.run("first", append_turn("a"))
    table.run("second", append_turn("b"))
    table.run("first", append_turn("c"))
    table.run("third", append_turn("d"))
    assert set(table.store.idle) == {"first", "third"}
    assert history_of(table, "second") == ()


def test_a_failed_turn_keeps_the_session_it_started_from():
    table = SessionTable(capacity=2, max_turns=5)
    table.run("chat", append_turn("a"))

    def fail(session: Session) -> tuple[Session, str]:
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError):
        table.run("chat", fail)
    assert history_of(table, "chat") == visitor_turn("a")
    assert table.store.busy == frozenset()


def test_a_second_turn_in_the_same_session_is_refused_while_the_first_runs():
    table = SessionTable(capacity=10, max_turns=5)
    entered = threading.Event()
    release = threading.Event()

    def slow(session: Session) -> tuple[Session, str]:
        entered.set()
        assert release.wait(DEADLINE)
        return append_turn("first")(session)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(table.run, "chat", slow)
        assert entered.wait(DEADLINE)
        assert table.run("chat", append_turn("second")) == SessionBusy("chat")
        assert table.run("other", append_turn("elsewhere")) == "elsewhere"
        release.set()
        assert first.result(timeout=DEADLINE) == "first"

    assert history_of(table, "chat") == visitor_turn("first")
    assert table.run("chat", append_turn("second")) == "second"


def test_an_empty_table_starts_sessions_empty():
    table = SessionTable(capacity=1, max_turns=1)
    assert table.run("new", lambda session: (session, session)) == EMPTY_SESSION


def test_limits_must_be_positive():
    with pytest.raises(ValueError):
        SessionTable(capacity=0, max_turns=1)

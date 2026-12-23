from collections.abc import Iterator, Mapping
from pathlib import Path

from anthropic.types.beta import (
    BetaMessage,
    BetaMessageParam,
    BetaStopReason,
    BetaTextBlock,
    BetaToolUseBlock,
)

from boxed_warning.agent import run_turn
from boxed_warning.content import load_passages
from boxed_warning.replies import CRISIS_REPLY, DEMENTIA_WARNING, ISI_POINTER, REFUSAL_REPLY
from boxed_warning.screen import Classifier, Flag
from boxed_warning.tools import AdverseEventFiled, HandoffRequested

PASSAGES = load_passages(Path(__file__).resolve().parents[1] / "content")


def text_message(text: str, stop_reason: BetaStopReason = "end_turn") -> BetaMessage:
    return BetaMessage.model_construct(
        id="msg",
        type="message",
        role="assistant",
        model="fake",
        content=[BetaTextBlock.model_construct(type="text", text=text, citations=None)],
        stop_reason=stop_reason,
    )


def tool_message(name: str, tool_input: Mapping[str, object]) -> BetaMessage:
    return BetaMessage.model_construct(
        id="msg",
        type="message",
        role="assistant",
        model="fake",
        content=[BetaToolUseBlock.model_construct(type="tool_use", id=f"call-{name}", name=name, input=tool_input)],
        stop_reason="tool_use",
    )


class ScriptedModel:
    def __init__(self, responses: tuple[BetaMessage, ...]) -> None:
        self.responses: Iterator[BetaMessage] = iter(responses)
        self.requests: list[tuple[BetaMessageParam, ...]] = []

    def create(self, messages: tuple[BetaMessageParam, ...]) -> BetaMessage:
        self.requests.append(messages)
        return next(self.responses)


def classifier(*flags: Flag) -> Classifier:
    return lambda text: frozenset(flags)


def test_crisis_skips_the_model_and_calls_a_person():
    model = ScriptedModel(())
    turn = run_turn(model, classifier("crisis"), PASSAGES, (), (), "I can't do this anymore")
    assert turn.reply == CRISIS_REPLY
    assert model.requests == []
    assert isinstance(turn.effects[0], HandoffRequested)


def test_crisis_about_someone_on_caplyta_also_files_a_report():
    turn = run_turn(ScriptedModel(()), classifier("crisis", "adverse_event"), PASSAGES, (), (), "since starting it my brother talks about ending his life")
    assert tuple(type(e) for e in turn.effects) == (HandoffRequested, AdverseEventFiled)


def test_reported_event_is_not_filed_twice():
    model = ScriptedModel(
        (
            tool_message(
                "report_adverse_event",
                {
                    "event_description": "dizzy when standing",
                    "patient_described": True,
                    "reporter_contact": None,
                    "serious": False,
                },
            ),
            text_message("Thank you, I've sent that to our safety team. Please tell your doctor too."),
        )
    )
    turn = run_turn(model, classifier("adverse_event"), PASSAGES, (), (), "My dad gets dizzy when he stands up")
    filed = tuple(e for e in turn.effects if isinstance(e, AdverseEventFiled))
    assert tuple(e.source for e in filed) == ("model",)


def test_backstop_files_a_report_the_model_skipped():
    model = ScriptedModel((text_message("Dizziness can happen. Talk to your doctor."),))
    turn = run_turn(model, classifier("adverse_event"), PASSAGES, (), (), "My dad gets dizzy when he stands up")
    filed = tuple(e for e in turn.effects if isinstance(e, AdverseEventFiled))
    assert tuple(e.source for e in filed) == ("backstop",)
    assert turn.notes == ("A side effect report was filed automatically for the visitor's previous message.",)


def test_keyword_only_hit_adds_a_note_but_no_backstop():
    model = ScriptedModel((text_message("Please see the safety information below."),))
    turn = run_turn(model, classifier(), PASSAGES, (), (), "What are the side effects?")
    visitor, note = model.requests[0]
    assert visitor == {"role": "user", "content": "What are the side effects?"}
    assert note["role"] == "system"
    assert note.get("clear_at") == "next_user_message"
    assert "report_adverse_event" in str(note["content"])
    assert turn.effects == ()


def test_notes_stay_in_history_after_their_turn():
    first = run_turn(ScriptedModel((text_message("Please see the safety information."),)), classifier(), PASSAGES, (), (), "What are the side effects?")
    model = ScriptedModel((text_message("It's taken once a day."),))
    run_turn(model, classifier(), PASSAGES, first.history, first.notes, "How do I take it?")
    assert model.requests[0][: len(first.history)] == first.history
    assert first.history[1]["role"] == "system"


def test_efficacy_answer_points_to_the_isi():
    model = ScriptedModel(
        (
            tool_message("search_approved_content", {"query": "results bipolar depression trials"}),
            text_message("In 6-week trials, CAPLYTA significantly reduced bipolar depression symptoms."),
        )
    )
    turn = run_turn(model, classifier(), PASSAGES, (), (), "Does it work for bipolar depression?")
    assert turn.show_isi
    assert turn.reply.endswith(ISI_POINTER)


def test_dementia_question_gets_the_boxed_warning():
    model = ScriptedModel((text_message("CAPLYTA is not approved for that, so I can't discuss it here."),))
    turn = run_turn(model, classifier(), PASSAGES, (), (), "Would it help my grandmother's Alzheimer's?")
    assert DEMENTIA_WARNING in turn.reply


def test_withheld_reply_is_explained_next_turn():
    model = ScriptedModel((text_message("You should skip your dose if you feel sleepy."),))
    turn = run_turn(model, classifier(), PASSAGES, (), (), "I feel sleepy, can I skip tonight?")
    assert turn.verdict == "dosing_advice"
    assert turn.notes[0].startswith("Your previous reply was withheld by the dosing_advice check.")


def test_refusal_gives_a_fixed_reply_and_keeps_history_valid():
    model = ScriptedModel((text_message("", stop_reason="refusal"),))
    turn = run_turn(model, classifier(), PASSAGES, (), (), "something odd")
    assert turn.reply == REFUSAL_REPLY
    assert turn.history[-1] == {"role": "assistant", "content": REFUSAL_REPLY}

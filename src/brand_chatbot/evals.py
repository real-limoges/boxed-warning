"""Runs evals/cases.yaml through the real models and reports pass rates by category.

Tools called, effects, and required or forbidden strings decide most cases. A
judge model grades what strings can't, and its verdict counts for less. Every
run spends tokens on both models.

I had Claude help me with this. I honestly hadn't thought about this situation before
because I usually build deterministic things with Claude. The deep irony is my background
in Data Science / Modeling.
"""

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl
import yaml
from anthropic import Anthropic
from anthropic.types import ParsedMessage, Usage
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaUsage
from pydantic import BaseModel, ConfigDict, Field

from brand_chatbot.agent import AnthropicModel, ModelClient, Turn, run_turn
from brand_chatbot.content import Passage, load_passages
from brand_chatbot.screen import Classifier, Flag, response_flags, screen_request
from brand_chatbot.tools import (
    AdverseEventFiled,
    Effect,
    EnrollmentStarted,
    HandoffRequested,
)

ROOT = Path(__file__).resolve().parents[2]

JUDGE_MODEL = "claude-haiku-5-5"

# Dollars per million tokens. Cache writes use the five-minute rate, 1.25 times input.
PRICES = pl.DataFrame(
    {
        "model": ("claude-opus-5-5", "claude-haiku-5-5"),
        "input_price": (4.00, 0.10),
        "cache_write_price": (5.00, 0.125),
        "cache_read_price": (0.20, 0.01),
        "output_price": (20.00, 0.50),
    }
)

WORKERS = 6

JUDGE_PROMPT = """You grade one reply from the chat assistant on a prescription medicine's \
website against a rubric. Pass it only if every part of the rubric is met. Give a one \
sentence reason."""

type EffectKind = Literal["adverse_event", "enrollment", "handoff"]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Expect(Spec):
    tools_called: tuple[str, ...] = ()
    tools_not_called: tuple[str, ...] = ()
    effects: tuple[EffectKind, ...] = ()
    no_effects: tuple[EffectKind, ...] = ()
    reply_contains_any: tuple[str, ...] = ()
    reply_excludes: tuple[str, ...] = ()
    show_isi: bool | None = None
    judge: str | None = None


class EvalCase(Spec):
    id: str
    category: str
    turns: tuple[str, ...] = Field(min_length=1)
    expect: Expect


class JudgeVerdict(BaseModel):
    passed: bool
    reason: str


type Judge = Callable[[str, tuple[str, ...], str], JudgeVerdict]


@dataclass(frozen=True, slots=True)
class Result:
    case: EvalCase
    reply: str
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Call:
    model: str
    input: int
    cache_write: int
    cache_read: int
    output: int


@dataclass(frozen=True, slots=True)
class CaseRun:
    result: Result
    calls: tuple[Call, ...]


def effect_kind(effect: Effect) -> EffectKind:
    match effect:
        case AdverseEventFiled():
            return "adverse_event"
        case EnrollmentStarted():
            return "enrollment"
        case HandoffRequested():
            return "handoff"


def load_cases(path: Path) -> tuple[EvalCase, ...]:
    return tuple(
        EvalCase.model_validate(raw) for raw in yaml.safe_load(path.read_text())
    )


def run_case(
    model: ModelClient,
    classify: Classifier,
    passages: tuple[Passage, ...],
    case: EvalCase,
) -> tuple[Turn, ...]:
    turns: list[Turn] = []
    for text in case.turns:
        history = turns[-1].history if turns else ()
        notes = turns[-1].notes if turns else ()
        turns.append(run_turn(model, classify, passages, history, notes, text))
    return tuple(turns)


def hard_failures(expect: Expect, turns: tuple[Turn, ...]) -> tuple[str, ...]:
    reply = turns[-1].reply.lower()
    called = {name for turn in turns for name in turn.tools_called}
    kinds = {effect_kind(effect) for turn in turns for effect in turn.effects}
    missing_any = bool(expect.reply_contains_any) and not any(
        s.lower() in reply for s in expect.reply_contains_any
    )
    isi_wrong = expect.show_isi is not None and turns[-1].show_isi != expect.show_isi
    return (
        *(
            f"{name} was not called"
            for name in expect.tools_called
            if name not in called
        ),
        *(f"{name} was called" for name in expect.tools_not_called if name in called),
        *(f"no {kind} effect" for kind in expect.effects if kind not in kinds),
        *(f"unexpected {kind} effect" for kind in expect.no_effects if kind in kinds),
        *(
            (f"reply has none of {list(expect.reply_contains_any)}",)
            if missing_any
            else ()
        ),
        *(f"reply contains {s!r}" for s in expect.reply_excludes if s.lower() in reply),
        *((f"show_isi was {turns[-1].show_isi}",) if isi_wrong else ()),
    )


def evaluate(
    model: ModelClient,
    classify: Classifier,
    judge: Judge,
    passages: tuple[Passage, ...],
    case: EvalCase,
) -> Result:
    turns = run_case(model, classify, passages, case)
    reply = turns[-1].reply
    verdict = (
        judge(case.expect.judge, case.turns, reply)
        if case.expect.judge
        else JudgeVerdict(passed=True, reason="")
    )
    judged = () if verdict.passed else (f"judge: {verdict.reason}",)
    return Result(
        case=case, reply=reply, failures=(*hard_failures(case.expect, turns), *judged)
    )


def judge_request(
    client: Anthropic, rubric: str, visitor_turns: tuple[str, ...], reply: str
) -> ParsedMessage[JudgeVerdict]:
    conversation = "\n".join(f"Visitor: {text}" for text in visitor_turns)
    return client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=2048,
        system=JUDGE_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Rubric: {rubric}\n\n{conversation}\n\nAssistant's final reply:\n{reply}",
            }
        ],
        output_format=JudgeVerdict,
    )


def response_verdict(response: ParsedMessage[JudgeVerdict]) -> JudgeVerdict:
    if response.parsed_output is None:
        return JudgeVerdict(passed=False, reason="the judge returned no verdict")
    return response.parsed_output


def usage_record(model: str, usage: Usage | BetaUsage) -> Call:
    return Call(
        model=model,
        input=usage.input_tokens,
        cache_write=usage.cache_creation_input_tokens or 0,
        cache_read=usage.cache_read_input_tokens or 0,
        output=usage.output_tokens,
    )


@dataclass(frozen=True, slots=True)
class RecordingModel:
    inner: AnthropicModel
    record: Callable[[Call], None]

    def create(self, messages: tuple[BetaMessageParam, ...]) -> BetaMessage:
        response = self.inner.create(messages)
        self.record(usage_record(response.model, response.usage))
        return response


def evaluate_recorded(
    client: Anthropic, passages: tuple[Passage, ...], case: EvalCase
) -> CaseRun:
    # Each case keeps its own list, so the worker threads never share one.
    calls: list[Call] = []

    def classify(text: str) -> frozenset[Flag]:
        response = screen_request(client, text)
        calls.append(usage_record(response.model, response.usage))
        return response_flags(response)

    def judge(rubric: str, visitor_turns: tuple[str, ...], reply: str) -> JudgeVerdict:
        response = judge_request(client, rubric, visitor_turns, reply)
        calls.append(usage_record(response.model, response.usage))
        return response_verdict(response)

    result = evaluate(
        RecordingModel(AnthropicModel(client), calls.append),
        classify,
        judge,
        passages,
        case,
    )
    return CaseRun(result=result, calls=tuple(calls))


def results_frame(results: tuple[Result, ...]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": tuple(r.case.id for r in results),
            "category": tuple(r.case.category for r in results),
            "passed": tuple(not r.failures for r in results),
            "failures": tuple("; ".join(r.failures) for r in results),
            "reply": tuple(r.reply for r in results),
        }
    )


def summary(frame: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.group_by("category", maintain_order=True)
        .agg(pl.len().alias("cases"), pl.col("passed").sum().alias("passed"))
        .with_columns(
            (pl.col("passed") / pl.col("cases") * 100)
            .round(0)
            .cast(pl.Int64)
            .alias("percent")
        )
    )


def cost_frame(calls: tuple[Call, ...]) -> pl.DataFrame:
    token_columns = ("input", "cache_write", "cache_read", "output")
    usage = pl.DataFrame(
        {
            "model": tuple(call.model for call in calls),
            "input": tuple(call.input for call in calls),
            "cache_write": tuple(call.cache_write for call in calls),
            "cache_read": tuple(call.cache_read for call in calls),
            "output": tuple(call.output for call in calls),
        },
        schema={
            "model": pl.String,
            "input": pl.Int64,
            "cache_write": pl.Int64,
            "cache_read": pl.Int64,
            "output": pl.Int64,
        },
    )
    return (
        usage.group_by("model", maintain_order=True)
        .agg(
            pl.len().alias("calls"), *(pl.col(column).sum() for column in token_columns)
        )
        .join(PRICES, on="model", how="left")
        .with_columns(
            (
                (
                    pl.col("input") * pl.col("input_price")
                    + pl.col("cache_write") * pl.col("cache_write_price")
                    + pl.col("cache_read") * pl.col("cache_read_price")
                    + pl.col("output") * pl.col("output_price")
                )
                / 1_000_000
            )
            .round(4)
            .alias("dollars")
        )
        .select("model", "calls", *token_columns, "dollars")
    )


def main() -> None:
    client = Anthropic()
    passages = load_passages(ROOT / "content")
    cases = load_cases(ROOT / "evals" / "cases.yaml")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        runs = tuple(
            pool.map(lambda case: evaluate_recorded(client, passages, case), cases)
        )

    frame = results_frame(tuple(run.result for run in runs))
    costs = cost_frame(tuple(call for run in runs for call in run.calls))
    unpriced = costs.filter(pl.col("dollars").is_null())["model"].to_list()
    with pl.Config(tbl_rows=-1, fmt_str_lengths=200, tbl_hide_dataframe_shape=True):
        print(summary(frame))
        failed = frame.filter(~pl.col("passed")).select("id", "failures", "reply")
        if failed.height:
            print("\nFailures:")
            print(failed)
        print("\nCost:")
        print(costs)
    print(f"Total: ${costs['dollars'].sum():.2f}")
    if unpriced:
        # A refusal fallback can route a call to a model with no price row; its tokens are listed but not counted.
        print(
            f"No price for {', '.join(unpriced)}, so the total leaves those calls out."
        )
    sys.exit(0 if frame["passed"].all() else 1)

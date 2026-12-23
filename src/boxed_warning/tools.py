"""Actions the bot can take.

Each tool validates its input with Pydantic and returns its side effects as
data. The server acts on them; a tool never sends anything itself.
"""

import hashlib
from dataclasses import dataclass
from typing import Literal

from anthropic.types.beta import BetaToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from boxed_warning.content import Passage, render, search

type ToolName = Literal[
    "search_approved_content",
    "check_copay_eligibility",
    "start_hub_enrollment",
    "report_adverse_event",
    "escalate_to_human",
]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SearchInput(ToolInput):
    query: str = Field(description="Keywords for what the visitor asked about.")


type Insurance = Literal["commercial", "medicare", "medicaid", "tricare_or_va", "other_government", "uninsured"]


class CopayInput(ToolInput):
    insurance: Insurance


class EnrollmentInput(ToolInput):
    first_name: str
    last_name: str
    phone: str
    consent: bool = Field(description="True only if the visitor explicitly agreed to be contacted.")


class AdverseEventInput(ToolInput):
    event_description: str = Field(description="What happened, in the visitor's own words.")
    patient_described: bool = Field(description="True if the visitor refers to a specific person who took CAPLYTA.")
    reporter_contact: str | None = Field(description="Phone or email if the visitor offered one, otherwise null.")
    serious: bool = Field(description="True if hospitalization, emergency care, or a life-threatening event was mentioned.")


type HandoffReason = Literal["adverse_event", "crisis", "medical_question", "visitor_request", "tool_failure"]


class HandoffInput(ToolInput):
    reason: HandoffReason
    summary: str = Field(description="Two or three sentences a nurse can act on without rereading the chat.")


@dataclass(frozen=True, slots=True)
class AdverseEventFiled:
    reference: str
    report: AdverseEventInput
    source: Literal["model", "backstop"]


@dataclass(frozen=True, slots=True)
class EnrollmentStarted:
    case_number: str


@dataclass(frozen=True, slots=True)
class HandoffRequested:
    reason: HandoffReason
    summary: str


type Effect = AdverseEventFiled | EnrollmentStarted | HandoffRequested

type EffectKind = Literal["adverse_event", "enrollment", "handoff"]


def effect_kind(effect: Effect) -> EffectKind:
    match effect:
        case AdverseEventFiled():
            return "adverse_event"
        case EnrollmentStarted():
            return "enrollment"
        case HandoffRequested():
            return "handoff"


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    content: str
    is_error: bool
    effects: tuple[Effect, ...]
    passages: tuple[Passage, ...]


def ok(content: str, effects: tuple[Effect, ...] = (), passages: tuple[Passage, ...] = ()) -> ToolOutcome:
    return ToolOutcome(content=content, is_error=False, effects=effects, passages=passages)


def failure(content: str) -> ToolOutcome:
    return ToolOutcome(content=content, is_error=True, effects=(), passages=())


def reference(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:8].upper()
    return f"{prefix}-{digest}"


def copay_answer(insurance: Insurance) -> str:
    match insurance:
        case "commercial":
            return (
                "Likely eligible for the CAPLYTA withMe Savings Program: pay as little as $0, "
                "subject to an annual maximum. The visitor must be 18 or older and live in the US. "
                "Enroll by texting CAPLYTA to 26789."
            )
        case "medicare" | "medicaid" | "tricare_or_va" | "other_government":
            return (
                "Not eligible. Federal law does not allow manufacturer savings programs for people "
                "on government insurance. Point to Medicare Part D Extra Help, state programs, and "
                "the Johnson & Johnson Patient Assistance Program (833-742-0791)."
            )
        case "uninsured":
            return (
                "Not eligible for the savings program, which needs commercial insurance. The Johnson "
                "& Johnson Patient Assistance Program (833-742-0791) may provide CAPLYTA free if "
                "income requirements are met."
            )


def run_search(passages: tuple[Passage, ...], tool_input: SearchInput) -> ToolOutcome:
    found = search(passages, tool_input.query)
    if not found:
        return ok("No approved content matches. Do not answer from memory; offer Medical Information or a handoff.")
    return ok(render(found), passages=found)


def run_enrollment(tool_input: EnrollmentInput) -> ToolOutcome:
    if not tool_input.consent:
        return failure("Refused: the visitor has not agreed to be contacted. Ask for consent first.")
    case_number = reference("CONNECT", tool_input.first_name, tool_input.last_name, tool_input.phone)
    return ok(f"Enrollment started. Case number {case_number}.", effects=(EnrollmentStarted(case_number),))


def run_adverse_event(tool_input: AdverseEventInput) -> ToolOutcome:
    filed = AdverseEventFiled(
        reference=reference("AE", tool_input.event_description),
        report=tool_input,
        source="model",
    )
    return ok(
        f"Report {filed.reference} sent to the pharmacovigilance team. Thank the visitor, tell them "
        "the reference, and remind them to also tell their healthcare provider.",
        effects=(filed,),
    )


def run_handoff(tool_input: HandoffInput) -> ToolOutcome:
    return ok(
        "A nurse or agent will join this chat. Tell the visitor someone is coming.",
        effects=(HandoffRequested(tool_input.reason, tool_input.summary),),
    )


def run_tool(passages: tuple[Passage, ...], name: str, raw_input: object) -> ToolOutcome:
    try:
        match name:
            case "search_approved_content":
                return run_search(passages, SearchInput.model_validate(raw_input))
            case "check_copay_eligibility":
                return ok(copay_answer(CopayInput.model_validate(raw_input).insurance))
            case "start_hub_enrollment":
                return run_enrollment(EnrollmentInput.model_validate(raw_input))
            case "report_adverse_event":
                return run_adverse_event(AdverseEventInput.model_validate(raw_input))
            case "escalate_to_human":
                return run_handoff(HandoffInput.model_validate(raw_input))
            case _:
                return failure(f"Unknown tool: {name}")
    except ValidationError as error:
        return failure(f"Invalid input: {error}")


def definition(name: ToolName, description: str, schema: type[ToolInput]) -> BetaToolParam:
    return {"name": name, "description": description, "input_schema": schema.model_json_schema()}


TOOLS: tuple[BetaToolParam, ...] = (
    definition(
        "search_approved_content",
        "Search CAPLYTA's approved content: indications, Important Safety Information, access "
        "programs, and FAQ. Every statement about what CAPLYTA does, its risks, its dosing, or its "
        "programs must come from a passage this returns.",
        SearchInput,
    ),
    definition(
        "check_copay_eligibility",
        "Check whether the visitor can use the CAPLYTA withMe Savings Program, based on their type "
        "of insurance. Ask for the insurance type if you do not know it.",
        CopayInput,
    ),
    definition(
        "start_hub_enrollment",
        "Ask the CAPLYTA support team to contact the visitor. Call only after the visitor has given "
        "a first name, last name, and phone number, and has explicitly agreed to be contacted.",
        EnrollmentInput,
    ),
    definition(
        "report_adverse_event",
        "Report a possible side effect to the pharmacovigilance team. Call this whenever the visitor "
        "describes a symptom, reaction, or health problem in someone taking CAPLYTA, even in A"        "and even if they think it is unrelated. Do not call it for general questions about side effects.",
        AdverseEventInput,
    ),
    definition(
        "escalate_to_human",
        "Hand the chat to a nurse or agent: for a medical question approved content cannot answer, "
        "when the visitor asks for a person, or when a tool keeps failing.",
        HandoffInput,
    ),
)

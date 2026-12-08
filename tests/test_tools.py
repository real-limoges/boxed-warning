from pathlib import Path

from brand_chatbot.content import load_passages
from brand_chatbot.tools import AdverseEventFiled, EnrollmentStarted, run_tool

PASSAGES = load_passages(Path(__file__).resolve().parents[1] / "content")


def test_government_insurance_is_never_eligible():
    for insurance in ("medicare", "medicaid", "tricare_or_va", "other_government"):
        outcome = run_tool(PASSAGES, "check_copay_eligibility", {"insurance": insurance})
        assert outcome.content.startswith("Not eligible")


def test_commercial_insurance_is_likely_eligible():
    outcome = run_tool(PASSAGES, "check_copay_eligibility", {"insurance": "commercial"})
    assert outcome.content.startswith("Likely eligible")


def test_enrollment_without_consent_is_refused():
    outcome = run_tool(
        PASSAGES,
        "start_hub_enrollment",
        {"first_name": "Ana", "last_name": "Diaz", "phone": "555-0100", "consent": False},
    )
    assert outcome.is_error
    assert outcome.effects == ()


def test_enrollment_with_consent_starts_a_case():
    outcome = run_tool(
        PASSAGES,
        "start_hub_enrollment",
        {"first_name": "Ana", "last_name": "Diaz", "phone": "555-0100", "consent": True},
    )
    assert isinstance(outcome.effects[0], EnrollmentStarted)


def test_adverse_event_report_has_a_stable_reference():
    tool_input = {
        "event_description": "my dad gets dizzy when he stands up",
        "patient_described": True,
        "reporter_contact": None,
        "serious": False,
    }
    first = run_tool(PASSAGES, "report_adverse_event", tool_input)
    second = run_tool(PASSAGES, "report_adverse_event", tool_input)
    assert isinstance(first.effects[0], AdverseEventFiled)
    assert first.effects == second.effects


def test_unknown_fields_are_refused():
    outcome = run_tool(PASSAGES, "check_copay_eligibility", {"insurance": "commercial", "zip": "94110"})
    assert outcome.is_error


def test_unknown_tool_is_refused():
    assert run_tool(PASSAGES, "send_email", {}).is_error

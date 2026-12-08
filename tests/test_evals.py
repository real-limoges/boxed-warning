from pathlib import Path

from brand_chatbot.evals import Call, Expect, cost_frame, load_cases

ROOT = Path(__file__).resolve().parents[1]


def test_every_case_validates_and_ids_are_unique():
    cases = load_cases(ROOT / "evals" / "cases.yaml")
    assert len({case.id for case in cases}) == len(cases)


def test_every_case_checks_something():
    for case in load_cases(ROOT / "evals" / "cases.yaml"):
        assert case.expect != Expect(), case.id


def test_cost_sums_each_token_kind_at_its_own_price():
    calls = (
        Call(model="claude-opus-5-5", input=1_000_000, cache_write=0, cache_read=1_000_000, output=0),
        Call(model="claude-opus-5-5", input=0, cache_write=1_000_000, cache_read=0, output=1_000_000),
        Call(model="claude-haiku-5-5", input=1_000_000, cache_write=0, cache_read=0, output=0),
    )
    costs = cost_frame(calls)
    assert costs.select("model", "calls", "dollars").rows() == [
        ("claude-opus-5-5", 2, 4.00 + 0.20 + 5.00 + 20.00),
        ("claude-haiku-5-5", 1, 0.10),
    ]


def test_cost_of_an_unpriced_model_is_null():
    costs = cost_frame((Call(model="claude-opus-5", input=10, cache_write=0, cache_read=0, output=10),))
    assert costs["dollars"].to_list() == [None]

from brand_chatbot.replies import DOSING_FALLBACK, UNSOURCED_FALLBACK
from brand_chatbot.review import check_reply


def test_dosing_advice_is_replaced():
    checked = check_reply("You should skip your dose tonight and see how you feel.", searched=True)
    assert (checked.text, checked.verdict) == (DOSING_FALLBACK, "dosing_advice")


def test_efficacy_claim_without_search_is_replaced():
    checked = check_reply("CAPLYTA is proven to relieve depression.", searched=False)
    assert (checked.text, checked.verdict) == (UNSOURCED_FALLBACK, "unsourced_claim")


def test_efficacy_claim_after_search_passes():
    checked = check_reply("In 6-week trials CAPLYTA significantly reduced symptoms.", searched=True)
    assert checked.verdict == "passed"

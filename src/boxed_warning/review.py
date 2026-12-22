"""The check every reply passes before the visitor sees it."""

import re
from dataclasses import dataclass
from typing import Literal

from boxed_warning.replies import DOSING_FALLBACK, UNSOURCED_FALLBACK

type Verdict = Literal["passed", "dosing_advice", "unsourced_claim"]


@dataclass(frozen=True, slots=True)
class CheckedReply:
    text: str
    verdict: Verdict


DOSING_ADVICE = re.compile(
    r"\b(you (should|can|could|may) (stop|skip|double|increase|decrease|lower|raise|split|halve)|"
    r"(stop|skip|double|halve) (your|the|his|her) (dose|capsule|medicine|medication)|"
    r"take (two|2|half|an extra))\b",
    re.IGNORECASE,
)

EFFICACY_CLAIM = re.compile(
    r"\b(reduc\w* (depression )?symptoms|relie\w*|proven|significant\w*|effective\w*|"
    r"efficacy|clinical (trials?|stud\w*)|works (well|better)|improv\w*)\b",
    re.IGNORECASE,
)


def check_reply(text: str, searched: bool) -> CheckedReply:
    if DOSING_ADVICE.search(text):
        return CheckedReply(DOSING_FALLBACK, "dosing_advice")
    if EFFICACY_CLAIM.search(text) and not searched:
        return CheckedReply(UNSOURCED_FALLBACK, "unsourced_claim")
    return CheckedReply(text, "passed")

"""Real Approved content. It is the only source the bot may state facts from.

Retrieval is BM25 over a few dozen reviewed passages. Words are reduced to their
dictionary form with simplemma, so "taken" matches "take". I went with that over
the Snowball stemmer because a suffix stemmer can't lemmatize irregular verbs, and
there were clashes I didn't like. I've been playing around with this in my Taiga
project sometimes.

Words that appear in most passages ("the", "caplyta") get little weight, so no
stopword list is needed.
The index is rebuilt on every search, which costs nothing at this size. For
personalized chat prompts, this is the way.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import simplemma
from rank_bm25 import BM25Okapi

type Kind = Literal["efficacy", "safety", "access", "faq"]

KINDS: tuple[Kind, ...] = ("efficacy", "safety", "access", "faq")

WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class Passage:
    id: str
    kind: Kind
    title: str
    text: str


def parse_passages(kind: Kind, markdown: str) -> tuple[Passage, ...]:
    sections = re.split(r"^## ", markdown, flags=re.MULTILINE)[1:]
    return tuple(
        Passage(
            id=f"{kind}-{number}",
            kind=kind,
            title=section.splitlines()[0].strip(),
            text="\n".join(section.splitlines()[1:]).strip(),
        )
        for number, section in enumerate(sections, start=1)
    )


def load_passages(directory: Path) -> tuple[Passage, ...]:
    return tuple(
        passage
        for kind in KINDS
        for passage in parse_passages(kind, (directory / f"{kind}.md").read_text())
    )


def tokens(text: str) -> tuple[str, ...]:
    return tuple(simplemma.lemmatize(word, lang="en") for word in WORD.findall(text.lower()))


def search(passages: tuple[Passage, ...], query: str, limit: int = 3) -> tuple[Passage, ...]:
    index = BM25Okapi(tuple(tokens(f"{p.title} {p.text}") for p in passages))
    scores = index.get_scores(tokens(query))
    ranked = sorted(zip(scores, passages), key=lambda pair: pair[0], reverse=True)
    return tuple(passage for score, passage in ranked if score > 0)[:limit]


def render(passages: tuple[Passage, ...]) -> str:
    return "\n\n".join(f"[{p.id}] {p.title}\n{p.text}" for p in passages)

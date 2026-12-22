from pathlib import Path

from boxed_warning.content import load_passages, parse_passages, search

CONTENT = Path(__file__).resolve().parents[1] / "content"


def test_passages_split_on_second_level_headings():
    passages = parse_passages("faq", "# Title\n\nintro\n\n## First\n\nOne.\n\n## Second\n\nTwo.\n")
    assert tuple((p.id, p.title, p.text) for p in passages) == (
        ("faq-1", "First", "One."),
        ("faq-2", "Second", "Two."),
    )


def test_every_content_file_loads():
    kinds = {p.kind for p in load_passages(CONTENT)}
    assert kinds == {"efficacy", "safety", "access", "faq"}


def test_side_effect_question_finds_common_side_effects():
    found = search(load_passages(CONTENT), "common side effects")
    assert found[0].title == "Common Side Effects"


def test_word_forms_match_across_query_and_passage():
    found = search(load_passages(CONTENT), "how to take CAPLYTA dosing")
    assert found[0].title == "How CAPLYTA Is Taken"


def test_unrelated_query_finds_nothing():
    assert search(load_passages(CONTENT), "xylophone") == ()

"""Offline tests for cutting sources into strips, and for the strip and citation helpers."""

from langchain_core.documents import Document

from recipeask.chunking.chunker import (
    MAX_STRIP_CHARS,
    MAX_STRIPS,
    decompose_to_sentences,
    make_strips,
    split_long,
)
from recipeask.retrieval.web_search import web_ids
from recipeask.utils.helpers import CITATION, format_strips, number_strips, sources_footer

RECIPE = Document(
    page_content="Red Lentil Soup (vegan, 35 min, everyday); allergens: none\n\n## Ingredients\n"
    "- red lentils: 200 g\n\n## Notes\nFreezes well.",
    metadata={"id": "red_lentil_soup"},
)
PAGE = Document(
    page_content="TITLE: Freezing soup\nCONTENT:\nLentil soup keeps for 3 months. Thaw it overnight.",
    metadata={"id": "web_a", "url": "https://example.com"},
)


def test_make_strips_keeps_recipe_lines_and_drops_headings():
    strips = make_strips([RECIPE])
    assert strips == [
        ("red_lentil_soup", "Red Lentil Soup (vegan, 35 min, everyday); allergens: none"),
        ("red_lentil_soup", "- red lentils: 200 g"),
        ("red_lentil_soup", "Freezes well."),
    ]


def test_make_strips_splits_web_content_into_sentences():
    assert make_strips([PAGE]) == [
        ("web_a", "Lentil soup keeps for 3 months."),
        ("web_a", "Thaw it overnight."),
    ]


def test_make_strips_is_capped():
    assert MAX_STRIPS == 40
    assert len(make_strips([RECIPE] * 20)) == MAX_STRIPS


def test_decompose_to_sentences_drops_very_short_pieces():
    assert decompose_to_sentences("Keep it cold.  Yes!\nThaw it overnight please.") == [
        "Keep it cold.",
        "Thaw it overnight please.",
    ]


def test_split_long_keeps_every_word_within_the_limit():
    text = " ".join(["word"] * 200)
    pieces = split_long(text)
    assert MAX_STRIP_CHARS == 300
    assert all(len(piece) <= MAX_STRIP_CHARS for piece in pieces)
    assert " ".join(pieces) == text


def test_split_long_short_text_unchanged():
    assert split_long("Short sentence.") == ["Short sentence."]


def test_web_ids():
    assert web_ids(3) == ["web_a", "web_b", "web_c"]
    assert web_ids(0) == []


def test_citation_pattern_ignores_numbers():
    assert CITATION.findall("300 g [palak_paneer]. See [2] and [web_a].") == [
        "palak_paneer",
        "web_a",
    ]


def test_number_strips():
    assert number_strips([("red_lentil_soup", "Freezes well."), ("web_a", "Keeps 3 months.")]) == (
        "1. [red_lentil_soup] Freezes well.\n2. [web_a] Keeps 3 months."
    )


def test_format_strips():
    assert format_strips([("red_lentil_soup", "Freezes well."), ("web_a", "Keeps 3 months.")]) == (
        "[red_lentil_soup] Freezes well.\n[web_a] Keeps 3 months."
    )


def test_sources_footer_lists_only_cited_web_pages():
    answer = "It freezes well [red_lentil_soup]. Keeps 3 months [web_a]."
    assert sources_footer(answer, [PAGE]) == "Sources:\n- web_a: https://example.com"
    assert sources_footer("300 g [palak_paneer].", [PAGE]) == ""

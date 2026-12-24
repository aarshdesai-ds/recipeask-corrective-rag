"""Offline tests for grading, routing and source selection. No model or web calls."""

import pytest
from langchain_core.documents import Document

from recipeask.graph.crag_graph import (
    NOT_FOUND,
    covered_note,
    not_found,
    pick_sources,
    route_after_grade,
    route_after_refine,
    verdict_for,
)


@pytest.mark.parametrize(
    ("scores", "verdict"),
    [
        ([0.9, 0.1, 0.0, 0.2], "CORRECT"),
        ([0.1, 0.2, 0.0, 0.25], "INCORRECT"),
        ([0.5, 0.4, 0.1, 0.0], "AMBIGUOUS"),
        ([0.7, 0.3, 0.3, 0.3], "AMBIGUOUS"),  # 0.7 is not above UPPER, 0.3 is not below LOWER
        ([0.71], "CORRECT"),
        ([0.29], "INCORRECT"),
        ([0.3], "AMBIGUOUS"),
    ],
)
def test_verdict_for(scores, verdict):
    assert verdict_for(scores) == verdict


def test_covered_note_uses_the_best_recipe_not_the_first():
    scores = [
        ("beef_chilli", 0.0, "unrelated"),
        ("red_lentil_soup", 0.5, "freezes well, not how long"),
    ]
    assert covered_note(scores) == "Recipe red_lentil_soup: freezes well, not how long"


@pytest.mark.parametrize("score", [0.0, 0.3])
def test_covered_note_nothing_above_lower(score):
    assert (
        covered_note([("duck_with_orange", score, "unrelated to turkey")]) == "No recipe covers it."
    )


@pytest.mark.parametrize(
    ("verdict", "route"),
    [("CORRECT", "refine"), ("AMBIGUOUS", "rewrite"), ("INCORRECT", "rewrite")],
)
def test_route_after_grade(verdict, route):
    assert route_after_grade({"verdict": verdict}) == route


def test_route_after_refine():
    assert route_after_refine({"kept_strips": []}) == "not_found"
    assert route_after_refine({"kept_strips": [("red_lentil_soup", "Freezes well.")]}) == "generate"


def test_not_found_answer():
    assert not_found({}) == {"answer": NOT_FOUND}
    assert NOT_FOUND == "That isn't in the recipe library."


RECIPE = Document(page_content="Red Lentil Soup", metadata={"id": "red_lentil_soup"})
PAGE = Document(
    page_content="TITLE: Freezing soup", metadata={"id": "web_a", "url": "https://example.com"}
)


def test_pick_sources_correct_uses_only_recipes():
    assert pick_sources({"verdict": "CORRECT", "good_docs": [RECIPE]}) == [RECIPE]


def test_pick_sources_ambiguous_uses_recipes_first_then_web():
    state = {"verdict": "AMBIGUOUS", "good_docs": [RECIPE], "web_docs": [PAGE]}
    assert pick_sources(state) == [RECIPE, PAGE]


def test_pick_sources_incorrect_uses_only_web():
    assert pick_sources({"verdict": "INCORRECT", "good_docs": [], "web_docs": [PAGE]}) == [PAGE]
    assert pick_sources({"verdict": "INCORRECT", "good_docs": []}) == []

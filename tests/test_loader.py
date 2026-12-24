"""Offline tests for reading the recipe files. No embedding calls."""

from recipeask.ingestion.loader import load_recipes, parse_front_matter


def test_parse_front_matter():
    assert parse_front_matter("---\nid: x\ntags: a, b\n---\nbody text") == (
        {"id": "x", "tags": "a, b"},
        "body text",
    )


def test_parse_front_matter_without_header():
    assert parse_front_matter("just text") == ({}, "just text")


def test_load_recipes():
    recipes = load_recipes()
    ids = [doc.metadata["id"] for doc in recipes]
    assert len(recipes) == 30
    assert len(set(ids)) == 30
    assert {"palak_paneer", "red_lentil_soup", "beef_chilli"} <= set(ids)


def test_recipe_text_starts_with_a_header_line():
    soup = next(doc for doc in load_recipes() if doc.metadata["id"] == "red_lentil_soup")
    first_line = soup.page_content.splitlines()[0]
    meta = soup.metadata
    assert first_line == (
        f"{meta['title']} ({meta['diet']}, {meta['time_minutes']} min, {meta['style']}); allergens: {meta['allergens']}"
    )

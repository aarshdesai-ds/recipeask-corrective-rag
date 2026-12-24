"""Offline tests for the evaluation's answer checks. No model or web calls."""

from evals.evaluate import PREFIX, check_row, cited_ids, separate_citations


def test_cited_ids_ignore_numbers_and_the_sources_footer():
    answer = (
        "Use 300 g [palak_paneer] and step [2].\n\nSources:\n- web_a: https://example.com [web_a]"
    )
    assert cited_ids(answer) == ["palak_paneer"]


def test_separate_citations():
    assert (
        separate_citations("It freezes well [red_lentil_soup]. It keeps 3 months [web_a].") is True
    )
    assert (
        separate_citations("It freezes well and keeps 3 months [red_lentil_soup] [web_a].") is False
    )


def test_check_row_half_group():
    row = {"group": "half", "expected_verdict": "AMBIGUOUS", "recipe_id": "red_lentil_soup"}
    result = {
        "verdict": "AMBIGUOUS",
        "answer": f"{PREFIX} it freezes well [red_lentil_soup]. It keeps 3 months [web_a].",
        "good_ids": ["red_lentil_soup"],
        "web_ids": ["web_a"],
    }
    assert check_row(row, result) == {
        "verdict": True,
        "no false citations": True,
        "right recipe": True,
        "cites the web": True,
        "prefix": True,
        "separate citations": True,
    }


def test_check_row_flags_a_made_up_citation():
    row = {"group": "library", "expected_verdict": "CORRECT", "recipe_id": "palak_paneer"}
    result = {
        "verdict": "CORRECT",
        "answer": "300 g [palak_paneer] [made_up]",
        "good_ids": ["palak_paneer"],
        "web_ids": [],
    }
    checks = check_row(row, result)
    assert checks["no false citations"] is False
    assert checks["library only"] is True

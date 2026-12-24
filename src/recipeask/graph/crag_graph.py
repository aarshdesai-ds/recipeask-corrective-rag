from typing import List, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from recipeask.chunking.chunker import (
    MAX_STRIP_CHARS,
    MAX_STRIPS,
    decompose_to_sentences,
    make_strips,
    split_long,
)
from recipeask.llm.llm_client import answer_chain, grading_chain, llm, refine_chain, rewrite_chain
from recipeask.retrieval.retriever import retriever, store
from recipeask.retrieval.web_search import tavily_tool, web_ids
from recipeask.utils.config import config
from recipeask.utils.helpers import (
    CITATION,
    format_docs,
    format_strips,
    number_strips,
    sources_footer,
)

load_dotenv()

UPPER = config["grading"]["upper"]
LOWER = config["grading"]["lower"]
NOT_FOUND = "That isn't in the recipe library."


class GraphState(TypedDict):
    question: str
    docs: List[Document]
    answer: str
    scores: list
    good_docs: List[Document]
    verdict: Literal["CORRECT", "INCORRECT", "AMBIGUOUS"]
    web_query: str
    web_docs: List[Document]
    strips: List[tuple[str, str]]
    kept_strips: List[tuple[str, str]]


def retrieve(state: GraphState):
    docs = retriever.invoke(state["question"])
    return {"docs": docs}


def verdict_for(scores) -> Literal["CORRECT", "INCORRECT", "AMBIGUOUS"]:
    if any(score > UPPER for score in scores):
        return "CORRECT"
    elif all(score < LOWER for score in scores):
        return "INCORRECT"
    return "AMBIGUOUS"


def grade(state: GraphState):
    good_docs = []
    numeric_scores = []
    scores = []
    docs = state["docs"]
    for doc in docs:
        grade_output = grading_chain.invoke(
            {"question": state["question"], "recipe": doc.page_content}
        )
        scores.append((doc.metadata["id"], grade_output.score, grade_output.reason))
        numeric_scores.append(grade_output.score)
        if grade_output.score > LOWER:
            good_docs.append(doc)
    verdict = verdict_for(numeric_scores)
    return {"scores": scores, "good_docs": good_docs, "verdict": verdict}


def generate(state: GraphState):
    context = format_strips(state["kept_strips"])
    result = answer_chain.invoke({"question": state["question"], "context": context}).content
    if state["verdict"] == "AMBIGUOUS":
        result = f"Partly covered by the recipes: {result}"
    footer = sources_footer(result, state.get("web_docs", []))
    if footer:
        result = f"{result}\n\n{footer}"

    return {"answer": result}


def not_found(state: GraphState):
    return {"answer": NOT_FOUND}


def route_after_grade(state: GraphState) -> Literal["refine", "rewrite"]:
    if state["verdict"] == "CORRECT":
        return "refine"
    return "rewrite"


def covered_note(scores):
    best_recipe = max(scores, key=lambda x: x[1])
    score = best_recipe[1]
    if score > LOWER:
        covered = f"Recipe {best_recipe[0]}: {best_recipe[2]}"
    else:
        covered = "No recipe covers it."
    return covered


def rewrite(state: GraphState):
    scores = state["scores"]
    covered = covered_note(scores)
    web_query = rewrite_chain.invoke({"question": state["question"], "covered": covered}).query
    return {"web_query": web_query}


def web_search(state: GraphState):
    q = state.get("web_query") or state["question"]
    response = tavily_tool.invoke({"query": q})
    if isinstance(response, dict) and response.get("error"):
        raise RuntimeError(f"Tavily search failed: {response['error']}")
    results = response.get("results", []) if isinstance(response, dict) else []

    web_docs: List[Document] = []
    for web_id, r in zip(web_ids(len(results)), results):
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        text = f"TITLE: {title}\nCONTENT:\n{content}"
        web_docs.append(Document(page_content=text, metadata={"url": url, "id": web_id}))
    return {"web_docs": web_docs}


def pick_sources(state: GraphState):
    if state["verdict"] == "CORRECT":
        return state["good_docs"]
    elif state["verdict"] == "INCORRECT":
        return state.get("web_docs", [])
    else:
        docs = state["good_docs"] + state.get("web_docs", [])
        return docs


def refine(state: GraphState):

    sources = pick_sources(state)
    strips = make_strips(sources)
    if not strips:
        return {"strips": [], "kept_strips": []}
    numbered = number_strips(strips)
    question = state["question"]
    keep = refine_chain.invoke({"question": question, "numbered": numbered}).keep
    kept_strips = []
    for i in range(1, len(strips) + 1):
        if i in keep:
            kept_strips.append(strips[i - 1])
    return {"strips": strips, "kept_strips": kept_strips}


def route_after_refine(state: GraphState) -> Literal["not_found", "generate"]:
    if not state["kept_strips"]:
        return "not_found"
    return "generate"


graph = StateGraph(GraphState)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_node("grade", grade)
graph.add_node("not_found", not_found)
graph.add_node("refine", refine)
graph.add_node("rewrite", rewrite)
graph.add_node("web_search", web_search)


graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "grade")
graph.add_conditional_edges("grade", route_after_grade, {"refine": "refine", "rewrite": "rewrite"})

graph.add_edge("rewrite", "web_search")
graph.add_edge("web_search", "refine")

graph.add_conditional_edges(
    "refine", route_after_refine, {"generate": "generate", "not_found": "not_found"}
)

graph.add_edge("not_found", END)
graph.add_edge("generate", END)

app = graph.compile()

if __name__ == "__main__":
    import sys

    print("--- graph (free) ---")
    print(sorted(app.get_graph().nodes))

    print("\n--- verdict_for (free) ---")
    for scores, expected in [
        ([0.9, 0.1, 0.0, 0.2], "CORRECT"),
        ([0.1, 0.2, 0.0, 0.25], "INCORRECT"),
        ([0.5, 0.4, 0.1, 0.0], "AMBIGUOUS"),
        ([0.7, 0.3, 0.3, 0.3], "AMBIGUOUS"),
    ]:
        verdict = verdict_for(scores)
        print("ok  " if verdict == expected else "FAIL", f"{scores} -> {verdict}")

    print("\n--- covered_note (free) ---")
    note = covered_note(
        [("beef_chilli", 0.0, "unrelated"), ("red_lentil_soup", 0.5, "freezes well, not how long")]
    )
    print(
        "ok  " if note == "Recipe red_lentil_soup: freezes well, not how long" else "FAIL",
        "uses the best recipe, not the first:",
        note,
    )
    note = covered_note([("duck_with_orange", 0.0, "unrelated to turkey")])
    print("ok  " if note == "No recipe covers it." else "FAIL", "nothing above LOWER:", note)

    print("\n--- web_ids (free) ---")
    print(
        "ok  " if web_ids(3) == ["web_a", "web_b", "web_c"] else "FAIL",
        "three letter ids:",
        web_ids(3),
    )
    print("ok  " if web_ids(0) == [] else "FAIL", "no results, no ids")

    print("\n--- make_strips (free) ---")
    recipe = Document(
        page_content="Red Lentil Soup (vegan, 35 min, everyday); allergens: none\n\n## Ingredients\n- red lentils: 200 g\n\n## Notes\nFreezes well.",
        metadata={"id": "red_lentil_soup"},
    )
    page = Document(
        page_content="TITLE: Freezing soup\nCONTENT:\nLentil soup keeps for 3 months. Thaw it overnight.",
        metadata={"id": "web_a", "url": "https://example.com"},
    )
    strips = make_strips([recipe, page])
    for strip in strips:
        print("  ", strip)
    print(
        "ok  "
        if ("red_lentil_soup", "Red Lentil Soup (vegan, 35 min, everyday); allergens: none")
        in strips
        else "FAIL",
        "header line with allergens kept",
    )
    print(
        "ok  " if ("red_lentil_soup", "- red lentils: 200 g") in strips else "FAIL",
        "ingredient lines kept whole",
    )
    print(
        "ok  " if ("red_lentil_soup", "Freezes well.") in strips else "FAIL",
        "short recipe lines kept",
    )
    print(
        "ok  " if not any(text.startswith("##") for _, text in strips) else "FAIL",
        "headings dropped",
    )
    print(
        "ok  "
        if ("web_a", "Lentil soup keeps for 3 months.") in strips
        and ("web_a", "Thaw it overnight.") in strips
        else "FAIL",
        "web content split into sentences",
    )
    print(
        "ok  "
        if not any(text.startswith(("TITLE:", "CONTENT:")) for _, text in strips)
        else "FAIL",
        "web labels dropped",
    )
    print(
        "ok  " if len(make_strips([recipe] * 20)) == MAX_STRIPS else "FAIL", "capped at MAX_STRIPS"
    )

    print("\n--- split_long (free) ---")
    long_text = " ".join(["word"] * 200)
    pieces = split_long(long_text)
    print(
        "ok  " if all(len(piece) <= MAX_STRIP_CHARS for piece in pieces) else "FAIL",
        "every piece within the limit:",
        len(pieces),
    )
    print("ok  " if " ".join(pieces) == long_text else "FAIL", "nothing lost or reordered")
    print(
        "ok  " if split_long("Short sentence.") == ["Short sentence."] else "FAIL",
        "short text unchanged",
    )

    print("\n--- pick_sources and number_strips (free) ---")
    correct_state = {"verdict": "CORRECT", "good_docs": [recipe]}
    print(
        "ok  " if pick_sources(correct_state) == [recipe] else "FAIL",
        "CORRECT uses only the recipes (no web_docs key needed)",
    )
    ambiguous_state = {"verdict": "AMBIGUOUS", "good_docs": [recipe], "web_docs": [page]}
    print(
        "ok  " if pick_sources(ambiguous_state) == [recipe, page] else "FAIL",
        "AMBIGUOUS uses recipes first, then the web",
    )
    print(
        "ok  "
        if pick_sources({"verdict": "INCORRECT", "good_docs": [], "web_docs": [page]}) == [page]
        else "FAIL",
        "INCORRECT uses only the web",
    )
    numbered = number_strips(
        [("red_lentil_soup", "Freezes well."), ("web_a", "Lentil soup keeps for 3 months.")]
    )
    print(numbered)
    print(
        "ok  " if numbered.splitlines()[0] == "1. [red_lentil_soup] Freezes well." else "FAIL",
        "numbered from 1, with the source id",
    )

    print("\n--- format_strips and sources_footer (free) ---")
    print(
        "ok  "
        if format_strips([("red_lentil_soup", "Freezes well."), ("web_a", "Keeps 3 months.")])
        == "[red_lentil_soup] Freezes well.\n[web_a] Keeps 3 months."
        else "FAIL",
        "strips formatted one per line",
    )
    footer = sources_footer("It freezes well [red_lentil_soup]. Keeps 3 months [web_a].", [page])
    print(
        "ok  " if footer == "Sources:\n- web_a: https://example.com" else "FAIL",
        "footer lists cited web pages:",
        repr(footer),
    )
    print(
        "ok  " if sources_footer("300 g [palak_paneer].", [page]) == "" else "FAIL",
        "no footer when no web id is cited",
    )

    if len(sys.argv) > 1 and sys.argv[1] == "grader":
        print("\n--- grader on 3 questions (about 15 model calls) ---")
        for question, expected in [
            ("How much spinach goes in the palak paneer?", "CORRECT"),
            ("What internal temperature should a roast turkey reach?", "INCORRECT"),
            (
                "Can I freeze the red lentil soup, and for how many months does it keep?",
                "AMBIGUOUS",
            ),
        ]:
            result = app.invoke(
                {"question": question},
                config={"run_name": "recipe-ask", "tags": ["recipe-ask", "test", "grader"]},
            )
            print(f"\nQ: {question}")
            for recipe_id, score, reason in result["scores"]:
                print(f"   {score:.2f}  {recipe_id:28} {reason}")
            print(
                "ok  " if result["verdict"] == expected else "FAIL",
                "verdict:",
                result["verdict"],
                "| expected:",
                expected,
            )
            print("answer:", result["answer"])

    if len(sys.argv) > 1 and sys.argv[1] == "web":
        print("\n--- rewrite + web_search, called directly (2 model calls, 2 web searches) ---")
        cases = [
            (
                "Can I freeze the red lentil soup, and for how many months does it keep?",
                [
                    ("red_lentil_soup", 0.5, "mentions it freezes well but not how long"),
                    ("beef_chilli", 0.0, "unrelated"),
                ],
            ),
            (
                "What internal temperature should a roast turkey reach?",
                [("duck_with_orange", 0.0, "a duck recipe, not turkey")],
            ),
        ]
        for question, scores in cases:
            query = rewrite({"question": question, "scores": scores})["web_query"]
            print(f"\nQ: {question}")
            print("covered:", covered_note(scores))
            print("query:", query, f"({len(query.split())} words)")
            web_docs = web_search({"question": question, "web_query": query})["web_docs"]
            print(
                "ok  "
                if web_docs
                and all(
                    doc.metadata["id"].startswith("web_") and doc.metadata["url"]
                    for doc in web_docs
                )
                else "FAIL",
                "results tagged with a web id and a url:",
                len(web_docs),
            )
            for doc in web_docs:
                print(f"   [{doc.metadata['id']}] {doc.metadata['url']}")
                print(f"        {doc.page_content[:120]!r}")

    if len(sys.argv) > 1 and sys.argv[1] == "step3":
        print("\n--- full graph on 3 questions (about 21 model calls, 2 web searches) ---")
        for question, expected in [
            ("How much spinach goes in the palak paneer?", "CORRECT"),
            ("What internal temperature should a roast turkey reach?", "INCORRECT"),
            (
                "Can I freeze the red lentil soup, and for how many months does it keep?",
                "AMBIGUOUS",
            ),
        ]:
            result = app.invoke(
                {"question": question},
                config={"run_name": "recipe-ask", "tags": ["recipe-ask", "test", "step3"]},
            )
            print(f"\nQ: {question}")
            print("verdict:", result["verdict"], "| expected:", expected)
            print("web query:", result.get("web_query", "(none)"))
            print(
                f"strips: {len(result.get('strips', []))}, kept: {len(result.get('kept_strips', []))}"
            )
            for source_id, text in result.get("kept_strips", []):
                print(f"   [{source_id}] {text[:90]}")
            print("answer:", result["answer"])

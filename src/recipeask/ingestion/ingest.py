from dotenv import load_dotenv

from recipeask.vectordb.vector_store import build_store, load_store

load_dotenv()

if __name__ == "__main__":
    store = build_store()
    print(f"Built the recipe store: {len(store.get()['ids'])} recipes in kb_db.")

    opened = load_store()
    print(
        "ok  " if len(opened.get()["ids"]) == 30 else "FAIL",
        "load_store sees the same 30, without adding",
    )

    for query, expected in [
        ("how much spinach in palak paneer", "palak_paneer"),
        ("what goes on the thai noodles", "thai_veggie_noodles"),
        ("roast turkey temperature", None),
    ]:
        hits = opened.similarity_search(query, k=3)
        top = [hit.metadata["id"] for hit in hits]
        if expected:
            print("ok  " if top[0] == expected else "FAIL", f"{query!r} -> {top}")
        else:
            print(
                "info", f"{query!r} -> {top}   (no turkey recipe: CRAG's grader must reject these)"
            )

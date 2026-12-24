import re

CITATION = re.compile(r"\[([a-z_]+)\]")


def format_docs(docs):
    blocks = []
    for doc in docs:
        block = f"[{doc.metadata['id']}]\n{doc.page_content}"
        blocks.append(block)
    return "\n\n---\n\n".join(blocks)


def format_strips(kept_strips):
    lines = []
    for strip in kept_strips:
        lines.append(f"[{strip[0]}] {strip[1]}")
    return "\n".join(lines)


def sources_footer(answer, web_docs):
    cited = set(CITATION.findall(answer))
    lines = [
        f"- {doc.metadata['id']}: {doc.metadata['url']}"
        for doc in web_docs
        if doc.metadata["id"] in cited
    ]
    if not lines:
        return ""
    return "Sources:\n" + "\n".join(lines)


def number_strips(strips):
    lines = []
    for idx, strip in enumerate(strips, start=1):
        lines.append(f"{idx}. [{strip[0]}] {strip[1]}")
    return "\n".join(lines)

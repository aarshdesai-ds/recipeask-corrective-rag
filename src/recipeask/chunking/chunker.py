import re
from typing import List

from recipeask.utils.config import config

MAX_STRIPS = config["chunking"]["max_strips"]
MAX_STRIP_CHARS = config["chunking"]["max_strip_chars"]


def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def split_long(text, limit=MAX_STRIP_CHARS):
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > limit:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def make_strips(docs):
    strips = []
    for doc in docs:
        source_id = doc.metadata["id"]
        if source_id.startswith("web_"):
            content = doc.page_content.split("CONTENT:", 1)[-1]
            for sentence in decompose_to_sentences(content):
                for piece in split_long(sentence):
                    strips.append((source_id, piece))
        else:
            for line in doc.page_content.splitlines():
                line = line.strip()
                if line and not line.startswith("##"):
                    strips.append((source_id, line))
    return strips[:MAX_STRIPS]

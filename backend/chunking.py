import re
from typing import List

CHUNK_TARGET_WORDS = 600


def chunk_text(text: str, target_words: int = CHUNK_TARGET_WORDS) -> List[str]:
    """Split text into paragraph-aware chunks of roughly `target_words` words each.

    Paragraphs are kept whole where possible; a paragraph longer than
    `target_words` on its own is split at word boundaries so no chunk grows
    unbounded.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    current_words: List[str] = []

    for paragraph in paragraphs:
        paragraph_words = paragraph.split()

        if len(paragraph_words) > target_words:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []
            for start in range(0, len(paragraph_words), target_words):
                chunks.append(" ".join(paragraph_words[start:start + target_words]))
            continue

        if len(current_words) + len(paragraph_words) > target_words and current_words:
            chunks.append(" ".join(current_words))
            current_words = []

        current_words.extend(paragraph_words)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks

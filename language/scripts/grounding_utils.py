# Shared grounding helpers: Plane context and format for LLM prompt.

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader


def get_plane_grounding_context(
    reader: "MDFReader",
    word_list: list[str],
    top_k: int = 5,
) -> list[tuple[int, str]]:
    """Get (sense_id, gloss) pairs for query words using Plane. Same shape as MatrixRetriever.get_grounding_context."""
    from plane.plane import Plane

    plane = Plane(reader)
    sense_ids = plane.narrow_by_context_ranked(word_list)
    out: list[tuple[int, str]] = []
    for sid in sense_ids[:top_k]:
        gloss = plane.get_gloss(sid)
        out.append((sid, gloss))
    return out


def format_context_for_llm(pairs: list[tuple[int, str]]) -> str:
    """Re-export for use in compare_grounding_methods."""
    from plane.matrix_retriever import format_context_for_llm as _fmt

    return _fmt(pairs)

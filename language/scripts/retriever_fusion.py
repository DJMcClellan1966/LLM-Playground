# Retriever fusion: combine Plane, Matrix, and GlossRetriever (capacity/score-weighted).
# Dictionary = clean channel; combining retrievers = multiple channels (Theory-as-channel style).

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader


def get_fused_grounding_context(
    reader: "MDFReader",
    word_list: list[str],
    top_k: int = 5,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, str]]:
    """
    Fuse Plane, Matrix, and GlossRetriever outputs. Score by rank-based sum
    (1/rank_plane * w_plane + 1/rank_matrix * w_matrix + 1/rank_gloss * w_gloss).
    Deduplicate by sense_id, sort by combined score, return top_k (sense_id, gloss).
    """
    from plane.gloss_retriever import GlossRetriever
    from plane.matrix_retriever import MatrixRetriever
    from scripts.grounding_utils import get_plane_grounding_context

    w = weights or {"plane": 1.0, "matrix": 1.0, "gloss": 1.0}
    wp, wm, wg = w.get("plane", 1.0), w.get("matrix", 1.0), w.get("gloss", 1.0)

    plane_pairs = get_plane_grounding_context(reader, word_list, top_k=top_k * 2)
    matrix_retriever = MatrixRetriever(reader)
    matrix_pairs = matrix_retriever.get_grounding_context(word_list, top_k=top_k * 2)
    gloss_retriever = GlossRetriever(reader)
    gloss_pairs = gloss_retriever.get_grounding_context(word_list, top_k=top_k * 2)

    scores: dict[int, float] = {}
    gloss_by_sid: dict[int, str] = {}
    for rank, (sid, gloss) in enumerate(plane_pairs, start=1):
        scores[sid] = scores.get(sid, 0) + (wp / rank)
        gloss_by_sid[sid] = gloss
    for rank, (sid, gloss) in enumerate(matrix_pairs, start=1):
        scores[sid] = scores.get(sid, 0) + (wm / rank)
        gloss_by_sid[sid] = gloss_by_sid.get(sid) or gloss
    for rank, (sid, gloss) in enumerate(gloss_pairs, start=1):
        scores[sid] = scores.get(sid, 0) + (wg / rank)
        gloss_by_sid[sid] = gloss_by_sid.get(sid) or gloss

    sorted_sids = sorted(scores.keys(), key=lambda s: -scores[s])
    return [(sid, gloss_by_sid[sid]) for sid in sorted_sids[:top_k]]

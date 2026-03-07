# Matrix-based retriever: sense x sense affinity from MDF relations; score by connection to query-word senses.

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader


def format_context_for_llm(pairs: list[tuple[int, str]]) -> str:
    """Format (sense_id, gloss) pairs as a single string for LLM prompt."""
    if not pairs:
        return "(No definitions retrieved.)"
    lines = []
    for i, (sid, gloss) in enumerate(pairs, 1):
        lines.append(f"Definition {i}: {gloss or '(no gloss)'}")
    return "\n".join(lines)


class MatrixRetriever:
    """Build sense x sense affinity from MDF relations; retrieve top-k senses by connection strength to query words."""

    def __init__(self, reader: MDFReader) -> None:
        self._reader = reader
        self._matrix: dict[tuple[int, int], float] = {}
        self._build_matrix()

    def _build_matrix(self) -> None:
        """Build sparse sense x sense affinity from all relations. Symmetric; weight 1 per relation."""
        reader = self._reader
        for sense_id in range(reader.num_senses):
            sense = reader.get_sense(sense_id)
            if not sense:
                continue
            start = sense["relation_start_index"]
            count = sense["relation_count"]
            for i in range(count):
                rel = reader.get_relation(start + i)
                if not rel:
                    continue
                a, b = rel["sense_id_a"], rel["sense_id_b"]
                if a < 0 or b < 0:
                    continue
                key_ab = (a, b)
                key_ba = (b, a)
                self._matrix[key_ab] = self._matrix.get(key_ab, 0) + 1
                self._matrix[key_ba] = self._matrix.get(key_ba, 0) + 1

    def _get_weight(self, i: int, j: int) -> float:
        return self._matrix.get((i, j), 0.0)

    def get_grounding_context(
        self,
        word_list: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, str]]:
        """
        Return top_k (sense_id, gloss) pairs for the query words.
        Score each candidate sense by connection strength to senses of the other query words.
        Fallback: if no relations, return senses matching query words by word_form (by sense id order).
        """
        if not word_list:
            return []
        reader = self._reader
        # Per-word sense IDs
        sense_ids_per_word: list[list[int]] = []
        all_candidates: set[int] = set()
        for w in word_list:
            ids = reader.word_form_to_sense_ids(w.strip())
            sense_ids_per_word.append(ids)
            all_candidates.update(ids)
        if not all_candidates:
            return []

        # Score: for each candidate s, sum over other query words w of max{ matrix[s, t] for t in sense_ids(w) }
        scored: list[tuple[int, float]] = []
        for s in all_candidates:
            score = 0.0
            for word_idx, ids_for_word in enumerate(sense_ids_per_word):
                # "other" words: we want s's connection to senses of *other* query words
                for other_idx, other_ids in enumerate(sense_ids_per_word):
                    if other_idx == word_idx:
                        continue
                    max_w = 0.0
                    for t in other_ids:
                        max_w = max(max_w, self._get_weight(s, t))
                    score += max_w
            scored.append((s, score))
        scored.sort(key=lambda x: -x[1])

        # Fallback: if all scores 0, still return candidates (by sense id for stability)
        if scored and scored[0][1] == 0:
            scored = [(s, 0) for s in sorted(all_candidates)]

        out: list[tuple[int, str]] = []
        seen: set[int] = set()
        for s, _ in scored:
            if len(out) >= top_k:
                break
            if s in seen:
                continue
            seen.add(s)
            sense = reader.get_sense(s)
            gloss = ""
            if sense:
                gloss = reader.get_string(sense.get("gloss_string_id", 0)) or ""
            out.append((s, gloss))
        return out

# Gloss (signature-style) retriever: sense x sense similarity from gloss token overlap (Jaccard).

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader

_STOP = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "for", "on", "with", "at", "by", "from", "or", "and",
})


def _tokenize(text: str) -> set[str]:
    """Lowercase, split on non-alphanumeric, drop stop words and short tokens."""
    if not text:
        return set()
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if len(t) > 1 and t not in _STOP}


class GlossRetriever:
    """Build sense -> gloss token set; score by Jaccard overlap with other query-word senses."""

    def __init__(self, reader: "MDFReader") -> None:
        self._reader = reader
        self._signatures: dict[int, set[str]] = {}
        self._build_signatures()

    def _build_signatures(self) -> None:
        """One pass: each sense_id -> set of tokens from its gloss."""
        for sense_id in range(self._reader.num_senses):
            sense = self._reader.get_sense(sense_id)
            if not sense:
                self._signatures[sense_id] = set()
                continue
            gloss = self._reader.get_string(sense.get("gloss_string_id", 0)) or ""
            self._signatures[sense_id] = _tokenize(gloss)

    def _jaccard(self, a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0

    def get_grounding_context(
        self,
        word_list: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, str]]:
        """
        Return top_k (sense_id, gloss) pairs for the query words.
        Score each candidate sense by sum over other query words of max Jaccard(gloss(s), gloss(t))
        for t in senses(other_word). Fallback: word_form match only, by sense id order.
        """
        if not word_list:
            return []
        reader = self._reader
        sense_ids_per_word: list[list[int]] = []
        all_candidates: set[int] = set()
        for w in word_list:
            ids = reader.word_form_to_sense_ids(w.strip().lower())
            sense_ids_per_word.append(ids)
            all_candidates.update(ids)
        if not all_candidates:
            return []

        scored: list[tuple[int, float]] = []
        for s in all_candidates:
            sig_s = self._signatures.get(s, set())
            score = 0.0
            for word_idx, ids_for_word in enumerate(sense_ids_per_word):
                for other_idx, other_ids in enumerate(sense_ids_per_word):
                    if other_idx == word_idx:
                        continue
                    max_j = 0.0
                    for t in other_ids:
                        max_j = max(max_j, self._jaccard(sig_s, self._signatures.get(t, set())))
                    score += max_j
            scored.append((s, score))
        scored.sort(key=lambda x: -x[1])

        if scored and scored[0][1] == 0:
            scored = [(s, 0.0) for s in sorted(all_candidates)]

        out: list[tuple[int, str]] = []
        seen: set[int] = set()
        for s, _ in scored:
            if len(out) >= top_k:
                break
            if s in seen:
                continue
            seen.add(s)
            sense = reader.get_sense(s)
            gloss = reader.get_string(sense.get("gloss_string_id", 0)) if sense else ""
            out.append((s, gloss or ""))
        return out

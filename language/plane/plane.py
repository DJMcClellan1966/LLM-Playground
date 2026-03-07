# Plane: load MDF, word_form -> sense ids, narrow by context (relation-based), get_gloss, relations_from, path.

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader


class Plane:
    """Context-based sense narrowing over an MDF dictionary. Holds a reference to the opened MDF reader."""

    def __init__(self, reader: MDFReader) -> None:
        self._reader = reader
        self._neighbors: dict[int, list[tuple[str, int]]] = {}
        self._build_neighbors()

    def word_form_to_sense_ids(self, word: str) -> list[int]:
        """Return all sense ids that have this word form (normalized to lowercase)."""
        return self._reader.word_form_to_sense_ids(word)

    def get_gloss(self, sense_id: int) -> str:
        """Return the definition text (gloss) for the given sense id."""
        sense = self._reader.get_sense(sense_id)
        if not sense:
            return ""
        return self._reader.get_string(sense["gloss_string_id"])

    def relations_from(self, sense_id: int) -> list[tuple[int, int]]:
        """Return list of (relation_type_id, target_sense_id) for all relations from this sense."""
        sense = self._reader.get_sense(sense_id)
        if not sense:
            return []
        start = sense["relation_start_index"]
        count = sense["relation_count"]
        out: list[tuple[int, int]] = []
        for i in range(count):
            rel = self._reader.get_relation(start + i)
            out.append((rel["relation_type_id"], rel["sense_id_b"]))
        return out

    def relations_from_named(self, sense_id: int) -> list[tuple[str, int]]:
        """Return list of (relation_type_name, target_sense_id) for all relations from this sense."""
        from mdf.constants import RELATION_TYPE_IDS_INV
        out: list[tuple[str, int]] = []
        for rel_type_id, target_sid in self.relations_from(sense_id):
            name = RELATION_TYPE_IDS_INV.get(rel_type_id, "?")
            out.append((name, target_sid))
        return out

    def _build_neighbors(self) -> None:
        """Build undirected adjacency: each sense -> [(relation_type_name, neighbor_sense_id), ...]."""
        from mdf.constants import RELATION_TYPE_IDS_INV
        self._neighbors = {}
        for i in range(self._reader.num_relations):
            rel = self._reader.get_relation(i)
            if not rel:
                continue
            a, b = rel["sense_id_a"], rel["sense_id_b"]
            name = RELATION_TYPE_IDS_INV.get(rel["relation_type_id"], "see_also")
            self._neighbors.setdefault(a, []).append((name, b))
            self._neighbors.setdefault(b, []).append((name, a))

    def path(self, sense_a: int, sense_b: int, max_depth: int = 6) -> list[tuple[int, str, int]]:
        """
        BFS shortest path between two sense IDs (undirected over relation graph).
        Returns list of steps: [(from_sid, relation_type_name, to_sid), ...], or empty if no path.
        """
        if sense_a == sense_b:
            return []
        if sense_a < 0 or sense_a >= self._reader.num_senses or sense_b < 0 or sense_b >= self._reader.num_senses:
            return []
        # BFS: (current_sid, path_so_far)
        visited: set[int] = {sense_a}
        queue: deque[tuple[int, list[tuple[int, str, int]]]] = deque([(sense_a, [])])
        while queue:
            cur, steps = queue.popleft()
            if len(steps) >= max_depth:
                continue
            for rel_name, neighbor in self._neighbors.get(cur, []):
                if neighbor == sense_b:
                    return steps + [(cur, rel_name, neighbor)]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, steps + [(cur, rel_name, neighbor)]))
        return []

    def relation_path(self, word_a: str, word_b: str, max_depth: int = 6) -> dict:
        """
        Resolve word_a and word_b to sense IDs, find path between any pair.
        Returns dict: found, path_steps (list of (from_sid, rel_type, to_sid)), path_words (list of word forms), message.
        If multiple senses per word, uses first sense of each; tries all pairs if needed to find a path.
        """
        ids_a = self.word_form_to_sense_ids(word_a.strip().lower())
        ids_b = self.word_form_to_sense_ids(word_b.strip().lower())
        if not ids_a:
            return {"found": False, "path_steps": [], "path_words": [], "message": f"Unknown word: {word_a!r}"}
        if not ids_b:
            return {"found": False, "path_steps": [], "path_words": [], "message": f"Unknown word: {word_b!r}"}
        for sa in ids_a:
            for sb in ids_b:
                steps = self.path(sa, sb, max_depth=max_depth)
                if steps:
                    path_words = [self._reader.get_string(self._reader.get_sense(sa).get("word_form_string_id", 0)) or "?"]
                    for _f, _r, to_sid in steps:
                        s = self._reader.get_sense(to_sid)
                        path_words.append(self._reader.get_string(s.get("word_form_string_id", 0)) if s else "?")
                    return {"found": True, "path_steps": steps, "path_words": path_words, "message": ""}
        path_words = []
        return {"found": False, "path_steps": [], "path_words": path_words, "message": f"No relation path between {word_a!r} and {word_b!r} within {max_depth} steps."}

    def narrow_by_context(self, word_list: list[str], require_all: bool = True) -> set[int]:
        """
        Narrow the set of plausible sense ids given a list of words (context).
        If require_all is True (default): keep senses related to at least one sense
        of every other query word. If require_all is False: keep senses related to
        at least one sense of any other query word (relaxed).
        """
        if not word_list:
            return set()

        # Per-word candidate sense ids
        candidates_per_word: list[set[int]] = []
        for w in word_list:
            ids = self.word_form_to_sense_ids(w)
            if not ids:
                return set()
            candidates_per_word.append(set(ids))

        # Single word: return all its senses
        if len(candidates_per_word) == 1:
            return candidates_per_word[0]

        # Multiple words: keep a sense if (require_all) for every other word there
        # is some related sense, or (not require_all) for at least one other word.
        def related_pair(s: int, t: int) -> bool:
            targets = {x for _, x in self.relations_from(s)}
            if t in targets:
                return True
            return s in {x for _, x in self.relations_from(t)}

        result: set[int] = set()
        for i, cands in enumerate(candidates_per_word):
            for s in cands:
                if require_all:
                    ok = True
                    for j, other_cands in enumerate(candidates_per_word):
                        if i == j:
                            continue
                        if not any(related_pair(s, t) for t in other_cands):
                            ok = False
                            break
                else:
                    ok = any(
                        related_pair(s, t)
                        for j, other_cands in enumerate(candidates_per_word)
                        if i != j
                        for t in other_cands
                    )
                if ok:
                    result.add(s)
        if result:
            return result
        # Fallback: union of all candidates (no cross-word links found)
        for c in candidates_per_word:
            result |= c
        return result

    # Weights for relation types when ranking (higher = stronger signal)
    _RELATION_WEIGHT: dict[str, float] = {
        "hypernym": 2.0,
        "hyponym": 2.0,
        "used_with": 2.0,
        "synonym": 1.5,
        "antonym": 1.5,
        "see_also": 1.0,
    }

    def narrow_by_context_ranked(
        self, word_list: list[str], require_all: bool = True
    ) -> list[int]:
        """
        Like narrow_by_context but returns sense IDs ordered by connection strength:
        weighted sum of relations to other query words (hypernym/hyponym/used_with=2,
        synonym/antonym=1.5, see_also=1). Best match first.
        """
        raw = self.narrow_by_context(word_list, require_all=require_all)
        if not raw or len(word_list) <= 1:
            return sorted(raw) if raw else []

        from mdf.constants import RELATION_TYPE_IDS_INV

        def weighted_score(s: int) -> float:
            score = 0.0
            sense = self._reader.get_sense(s)
            wf = self._reader.get_string(sense["word_form_string_id"]) if sense else ""
            other_words = [w for w in word_list if w.strip().lower() != (wf or "").strip().lower()]
            for w in other_words:
                for t in self.word_form_to_sense_ids(w):
                    for rel_type_id, target_sid in self.relations_from(s):
                        if target_sid == t:
                            name = RELATION_TYPE_IDS_INV.get(rel_type_id, "see_also")
                            score += self._RELATION_WEIGHT.get(name, 1.0)
                            break
            return score

        scored: list[tuple[int, float]] = [(s, weighted_score(s)) for s in raw]
        scored.sort(key=lambda x: -x[1])
        return [s for s, _ in scored]

    def _connection_score(self, sense_id: int, word_list: list[str]) -> float:
        """Weighted score for this sense w.r.t. other query words (same as in narrow_by_context_ranked)."""
        if len(word_list) <= 1:
            return 1.0
        from mdf.constants import RELATION_TYPE_IDS_INV
        score = 0.0
        sense = self._reader.get_sense(sense_id)
        wf = self._reader.get_string(sense.get("word_form_string_id", 0)) if sense else ""
        other_words = [w for w in word_list if w.strip().lower() != (wf or "").strip().lower()]
        for w in other_words:
            for t in self.word_form_to_sense_ids(w):
                for rel_type_id, target_sid in self.relations_from(sense_id):
                    if target_sid == t:
                        name = RELATION_TYPE_IDS_INV.get(rel_type_id, "see_also")
                        score += self._RELATION_WEIGHT.get(name, 1.0)
                        break
        return score

    def _confidence_band(self, score: float, word_count: int) -> str:
        """Map connection score and context size to high/medium/low."""
        if word_count <= 1:
            return "high"
        if score >= 2.0:
            return "high"
        if score >= 0.5:
            return "medium"
        return "low"

    def query(
        self,
        word_list: list[str],
        top_k: int = 50,
        include_relations: bool = True,
        include_explain: bool = True,
        require_all: bool = True,
    ) -> list[dict]:
        """
        Run Plane for a list of words and return a list of result dicts.
        Each dict has: sid, word_form, gloss, source, confidence; optionally relations, explain.
        """
        if not word_list:
            return []
        words_set = {w.strip().lower() for w in word_list if w.strip()}
        sense_ids = self.narrow_by_context_ranked(word_list, require_all=require_all)[:top_k]
        results: list[dict] = []
        for sid in sense_ids:
            sense = self._reader.get_sense(sid)
            word_form = self._reader.get_string(sense.get("word_form_string_id", 0)) if sense else ""
            gloss = self.get_gloss(sid)
            score = self._connection_score(sid, word_list)
            confidence = self._confidence_band(score, len(word_list))
            row: dict = {
                "sid": sid,
                "word_form": word_form,
                "gloss": gloss,
                "source": "dictionary",
                "confidence": confidence,
                "connection_score": score,
            }
            if include_relations or include_explain:
                relations = self.relations_from_named(sid)
                if include_relations:
                    row["relations"] = [
                        (type_name, self._reader.get_string(self._reader.get_sense(tid).get("word_form_string_id", 0)) if self._reader.get_sense(tid) else "?")
                        for type_name, tid in relations
                    ]
                if include_explain:
                    explain = []
                    for type_name, target_sid in relations:
                        target_sense = self._reader.get_sense(target_sid)
                        target_word = self._reader.get_string(target_sense.get("word_form_string_id", 0)) if target_sense else "?"
                        if target_word and target_word.lower() in words_set and target_word.lower() != (word_form or "").lower():
                            explain.append(f"Related to '{target_word}' via {type_name} (sense {target_sid})")
                    row["explain"] = explain
            results.append(row)
        return results

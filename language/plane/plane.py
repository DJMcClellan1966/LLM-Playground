# Plane: load MDF, word_form -> sense ids, narrow by context (relation-based), get_gloss, relations_from.

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader


class Plane:
    """Context-based sense narrowing over an MDF dictionary. Holds a reference to the opened MDF reader."""

    def __init__(self, reader: MDFReader) -> None:
        self._reader = reader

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

    def narrow_by_context(self, word_list: list[str]) -> set[int]:
        """
        Narrow the set of plausible sense ids given a list of words (context).
        For each word we get candidate sense ids; we keep senses that are connected
        across the input words (each kept sense is related to at least one sense of
        every other word, directly or via same relation graph).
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

        # Multiple words: keep a sense if for every other word there is some sense
        # of that word related to this one (or this one related to it).
        def related_pair(s: int, t: int) -> bool:
            targets = {x for _, x in self.relations_from(s)}
            if t in targets:
                return True
            return s in {x for _, x in self.relations_from(t)}

        result: set[int] = set()
        for i, cands in enumerate(candidates_per_word):
            for s in cands:
                ok = True
                for j, other_cands in enumerate(candidates_per_word):
                    if i == j:
                        continue
                    if not any(related_pair(s, t) for t in other_cands):
                        ok = False
                        break
                if ok:
                    result.add(s)
        if result:
            return result
        # Fallback: union of all candidates (no cross-word links found)
        for c in candidates_per_word:
            result |= c
        return result

# Intent-aware query: explain / compare / relate. Parses query text and returns structured blocks.

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .plane import Plane

_EXPLAIN_RE = re.compile(
    r"^(what\s+is|explain|define|describe|tell\s+me\s+about|meaning\s+of)\s+(.+)$",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"^(compare|difference\s+between|contrast|versus|vs\.?)\s+(.+)$",
    re.IGNORECASE,
)
_RELATE_RE = re.compile(
    r"^(how\s+are|relate|relationship|connection|link)\s+(.+)$",
    re.IGNORECASE,
)
_WHY_RE = re.compile(
    r"^why\s+(?:are|is)\s+(.+?)\s+(?:related|connected|linked)\s*[?]?$",
    re.IGNORECASE,
)
_WHY_RELATE_RE = re.compile(
    r"^why\s+does\s+(.+?)\s+relate\s+to\s+(.+?)\s*[?]?$",
    re.IGNORECASE,
)


def _tokenize_query(t: str) -> list[str]:
    """Split on spaces and common conjunctions to get concept words."""
    t = (t or "").strip()
    for sep in (" and ", " vs ", " versus ", " to "):
        t = t.replace(sep, " ")
    return [w.strip().lower() for w in t.split() if len(w.strip()) > 1]


def detect_intent(query_text: str) -> tuple[str, list[str]]:
    """
    Detect intent and extract concept words.
    Returns (intent, words) where intent is "explain" | "compare" | "relate" | "why" | "query",
    and words is a list of tokens (e.g. ["apple"] or ["apple", "pie"]).
    """
    text = (query_text or "").strip()
    if not text:
        return "query", []

    m = _EXPLAIN_RE.match(text)
    if m:
        rest = m.group(2).strip()
        words = _tokenize_query(rest)
        return ("explain", words[:3]) if words else ("query", _tokenize_query(text))

    m = _COMPARE_RE.match(text)
    if m:
        rest = m.group(2).strip()
        words = _tokenize_query(rest)
        if len(words) >= 2:
            return "compare", words[:2]
        return "query", words or _tokenize_query(text)

    m = _RELATE_RE.match(text)
    if m:
        rest = m.group(2).strip()
        # "how are X and Y related" -> extract X, Y
        words = _tokenize_query(rest)
        if len(words) >= 2:
            return "relate", words[:2]
        return "query", words or _tokenize_query(text)

    m = _WHY_RELATE_RE.match(text)
    if m:
        words = [m.group(1).strip().lower(), m.group(2).strip().lower()]
        if all(len(w) > 0 for w in words):
            return "why", words[:2]

    m = _WHY_RE.match(text)
    if m:
        rest = m.group(1).strip()
        words = _tokenize_query(rest)
        if len(words) >= 2:
            return "why", words[:2]
        if words:
            return "explain", words[:1]

    # Default: treat as space-separated query words
    words = _tokenize_query(text)
    return "query", words[:5]


def query_with_intent(
    plane: "Plane",
    query_text: str,
    top_k: int = 50,
    include_relations: bool = True,
    include_explain: bool = True,
    grammar_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Run Plane with intent detection. Returns a dict:
      intent, words, results (list from plane.query), relation_path (from relation_path if 2 words),
      definition_block, relations_block, path_block, why_block, grammar_block (if grammar_map provided).
    """
    intent, words = detect_intent(query_text)
    if not words:
        return {
            "intent": intent,
            "words": [],
            "results": [],
            "relation_path": None,
            "definition_block": "",
            "relations_block": "",
            "path_block": "",
            "why_block": "",
            "grammar_block": "",
        }

    results = plane.query(words, top_k=top_k, include_relations=include_relations, include_explain=include_explain)
    grammar_block = ""
    if grammar_map and results:
        from mdf.constants import POS_IDS_INV
        for r in results:
            sense = plane._reader.get_sense(r["sid"])
            pos_id = sense.get("pos_id", 4) if sense else 4
            pos_name = POS_IDS_INV.get(pos_id, "other")
            r["grammar_symbol"] = grammar_map.get(pos_name, "?")
        grammar_block = ", ".join(f"{r.get('word_form', '?')}: {r.get('grammar_symbol', '?')}" for r in results[:10])
    relation_path = None
    path_block = ""
    why_block = ""
    if len(words) >= 2:
        rp = plane.relation_path(words[0], words[1])
        relation_path = rp
        if rp.get("found") and rp.get("path_words"):
            steps = rp.get("path_steps", [])
            pw = rp["path_words"]
            parts = [pw[0]]
            for i, (_, rel_name, _) in enumerate(steps):
                parts.append(f" --{rel_name}--> {pw[i + 1]}")
            path_block = "".join(parts)
            if intent == "why":
                # Build one short paragraph: path words + relation names + first gloss of each sense on path
                sense_ids_on_path = []
                if steps:
                    sense_ids_on_path.append(steps[0][0])
                    for _, _, to_sid in steps:
                        sense_ids_on_path.append(to_sid)
                gloss_parts = []
                for sid in sense_ids_on_path:
                    g = plane.get_gloss(sid)
                    if g:
                        gloss_parts.append(g)
                why_block = path_block
                if gloss_parts:
                    why_block += ". " + " ".join(gloss_parts[:3])

    if intent == "why" and len(words) == 1:
        why_block = "\n".join(f"• {r.get('word_form', '?')}: {r.get('gloss', '')}" for r in results[:5])

    definition_block = "\n".join(f"• {r.get('word_form', '?')}: {r.get('gloss', '')}" for r in results[:10])
    relations_block = ""
    if results and results[0].get("relations"):
        rels = results[0].get("relations", [])
        relations_block = "; ".join(f"{t} → {w}" for t, w in rels[:8])

    return {
        "intent": intent,
        "words": words,
        "results": results,
        "relation_path": relation_path,
        "definition_block": definition_block,
        "relations_block": relations_block,
        "path_block": path_block,
        "why_block": why_block,
        "grammar_block": grammar_block,
    }

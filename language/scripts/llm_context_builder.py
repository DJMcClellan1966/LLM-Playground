# LLM context builder: Local-compatible structured context from MDF (key_words, concepts, definitions, path).
# Use from agents (e.g. Local) via import or CLI.

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mdf.reader import MDFReader

_STOP = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "for", "on", "with", "at", "by", "from", "or", "and",
        "create", "build", "make", "add", "get", "use",
    }
)


def _tokenize_request(text: str) -> list[str]:
    """Tokenize request into words, lowercase, drop stop words and short tokens."""
    if not text:
        return []
    words = [w.strip().lower() for w in text.split() if len(w.strip()) > 1]
    return [w for w in words if w not in _STOP]


def build_llm_context(
    reader: "MDFReader",
    request_text: str,
    top_k: int = 10,
) -> dict[str, Any]:
    """
    Build Local-compatible context from MDF. Returns dict with:
      key_words: list of tokens from request (stop words removed)
      concepts: list of word forms from Plane results
      definitions: list of strings "{word_form}: {gloss}"
      relations: optional list of (type, target) per result
      path: optional result of relation_path if two concepts
      path_block: optional formatted path string
    """
    from plane.plane import Plane
    from scripts.grounding_utils import get_plane_grounding_context

    key_words = _tokenize_request(request_text)
    if not key_words:
        return {
            "key_words": [],
            "concepts": [],
            "definitions": [],
            "relations": [],
            "path": None,
            "path_block": "",
        }

    plane = Plane(reader)
    pairs = get_plane_grounding_context(reader, key_words, top_k=top_k)
    concepts: list[str] = []
    definitions: list[str] = []
    relations: list[list[tuple[str, str]]] = []
    for sid, gloss in pairs:
        sense = reader.get_sense(sid)
        word_form = reader.get_string(sense.get("word_form_string_id", 0)) if sense else "?"
        concepts.append(word_form)
        definitions.append(f"{word_form}: {gloss or ''}")
        rel_list: list[tuple[str, str]] = []
        for rname, tid in plane.relations_from_named(sid)[:5]:
            t_sense = reader.get_sense(tid)
            tw = reader.get_string(t_sense.get("word_form_string_id", 0)) if t_sense else "?"
            rel_list.append((rname, tw))
        relations.append(rel_list)

    path = None
    path_block = ""
    if len(key_words) >= 2:
        rp = plane.relation_path(key_words[0], key_words[1])
        path = rp
        if rp.get("found") and rp.get("path_words"):
            steps = rp.get("path_steps", [])
            pw = rp["path_words"]
            parts = [pw[0]]
            for i, (_, rel_name, _) in enumerate(steps):
                parts.append(f" --{rel_name}--> {pw[i + 1]}")
            path_block = "".join(parts)

    return {
        "key_words": key_words[:20],
        "concepts": concepts,
        "definitions": definitions,
        "relations": relations if relations else [],
        "path": path,
        "path_block": path_block,
    }


def get_explanation_context(reader: "MDFReader", query_text: str, top_k: int = 10) -> dict[str, Any]:
    """Thin wrapper for ML_Compass / conceptual explanation: same as build_llm_context."""
    return build_llm_context(reader, query_text, top_k=top_k)


def main() -> int:
    parser = __import__("argparse").ArgumentParser(description="Build LLM context from MDF (Local-compatible)")
    parser.add_argument("--mdf", required=True, help="Path to .mdf file")
    parser.add_argument("--text", required=True, help="Request text")
    parser.add_argument("--top-k", type=int, default=10, help="Max concepts/definitions")
    parser.add_argument("--out", default=None, help="Write JSON to file")
    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))

    from mdf.reader import MDFReader

    mdf_path = Path(args.mdf)
    if not mdf_path.is_file():
        print(f"Not a file: {mdf_path}", file=sys.stderr)
        return 1
    with MDFReader(mdf_path) as reader:
        ctx = build_llm_context(reader, args.text, top_k=args.top_k)
    out = json.dumps(ctx, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

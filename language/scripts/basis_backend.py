# Basis-Engine backend: MDF + query -> JSON (senses, relations, path) for dictionary engine.

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mdf.reader import MDFReader


def query_basis(reader: "MDFReader", query_string: str, top_k: int = 20) -> dict[str, Any]:
    """
    Given MDF reader and query string, return JSON-serializable dict:
      senses: list of {sense_id, word_form, gloss, pos}
      relations: list of {from_sense_id, relation_type, to_sense_id, to_word_form} for those senses
      path: result of relation_path if query has two concepts, else null
    """
    from mdf.constants import POS_IDS_INV
    from plane.plane import Plane

    words = [w.strip().lower() for w in query_string.split() if w.strip()]
    plane = Plane(reader)
    results = plane.query(words, top_k=top_k, include_relations=True, include_explain=False)
    sense_ids = [r["sid"] for r in results]
    senses_out: list[dict[str, Any]] = []
    for r in results:
        sense = reader.get_sense(r["sid"])
        pos = "?"
        if sense and "pos_id" in sense:
            pos = POS_IDS_INV.get(sense["pos_id"], "?")
        senses_out.append({
            "sense_id": r["sid"],
            "word_form": r.get("word_form", "?"),
            "gloss": r.get("gloss", ""),
            "pos": pos,
        })
    relations_out: list[dict[str, Any]] = []
    for sid in sense_ids:
        for rname, target_sid in plane.relations_from_named(sid):
            target_sense = reader.get_sense(target_sid)
            to_word = reader.get_string(target_sense.get("word_form_string_id", 0)) if target_sense else "?"
            relations_out.append({
                "from_sense_id": sid,
                "relation_type": rname,
                "to_sense_id": target_sid,
                "to_word_form": to_word,
            })
    path_result = None
    if len(words) >= 2:
        rp = plane.relation_path(words[0], words[1])
        path_result = {
            "found": rp.get("found", False),
            "path_steps": [
                {"from_sid": a, "relation": r, "to_sid": b}
                for a, r, b in rp.get("path_steps", [])
            ],
            "path_words": rp.get("path_words", []),
            "message": rp.get("message", ""),
        }
    return {"senses": senses_out, "relations": relations_out, "path": path_result}


def main() -> int:
    parser = __import__("argparse").ArgumentParser(description="Basis-Engine backend: MDF + query -> JSON")
    parser.add_argument("--mdf", required=True, help="Path to .mdf file")
    parser.add_argument("--query", required=True, help="Query string (e.g. 'apple pie')")
    parser.add_argument("--top-k", type=int, default=20, help="Max senses")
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
        out = query_basis(reader, args.query, top_k=args.top_k)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

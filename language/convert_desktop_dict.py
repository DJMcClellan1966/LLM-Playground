#!/usr/bin/env python3
# Convert desktop dictionary (global_vocabulary + rag_definitions + unified_graph) to MDF input JSON.
# Optionally build .mdf via MDFWriter.

import argparse
import json
import sys
from pathlib import Path

# Run from language/ so that mdf is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# MDF relation type names we emit
MDF_RELATION_TYPES = frozenset({"hypernym", "synonym", "used_with", "see_also", "antonym", "hyponym"})

# Map desktop graph relation strings -> MDF type name
RELATION_TYPE_MAP = {
    "is_a": "hyponym",
    "similar_to": "see_also",
    "related": "see_also",
    "see_also": "see_also",
    "used_for": "used_with",
    "used_with": "used_with",
    "antonym": "antonym",
}

# Map verbose POS to MDF single-char
POS_MAP = {
    "noun": "n",
    "verb": "v",
    "adjective": "a",
    "adverb": "r",
}


def _normalize_pos(pos_value: str | list | None) -> str:
    if isinstance(pos_value, list) and pos_value:
        first = pos_value[0]
        if isinstance(first, str):
            return POS_MAP.get(first.lower(), "other")
    if isinstance(pos_value, str) and pos_value:
        return POS_MAP.get(pos_value.lower(), "other")
    return "other"


def _map_relation_type(rel_type: str) -> str:
    key = (rel_type or "").strip().lower()
    return RELATION_TYPE_MAP.get(key, "see_also")


def load_vocabulary(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("master_list", [])


def load_rag_definitions(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_unified_graph(path: Path) -> dict[int, list[tuple[str, int]]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("relation_edges", {})
    return {
        int(k): [(str(x[0]), int(x[1])) for x in v]
        for k, v in raw.items()
    }


def convert(
    vocab_path: Path,
    definitions_path: Path,
    graph_path: Path,
) -> tuple[list[dict], list[dict]]:
    master_list = load_vocabulary(vocab_path)
    id_to_word = {i: w for i, w in enumerate(master_list)}
    word_to_id = {w: i for i, w in enumerate(master_list)}

    rag = load_rag_definitions(definitions_path)
    # Headwords that have a definition and are in vocabulary
    headwords = sorted(
        w for w in rag
        if isinstance(w, str) and w.strip()
        and isinstance(rag.get(w), dict)
        and (rag[w].get("definition") or (rag[w].get("all_defs") or [""])[0])
        and word_to_id.get(w.strip().lower()) is not None
    )
    # sense_id = index in headwords
    word_to_sense_id = {w.strip().lower(): i for i, w in enumerate(headwords)}

    senses = []
    for i, hw in enumerate(headwords):
        hw_lower = hw.strip().lower()
        info = rag.get(hw) or {}
        if isinstance(info, dict):
            gloss = info.get("definition") or ""
            if not gloss and info.get("all_defs"):
                gloss = (info["all_defs"] or [""])[0]
            pos = _normalize_pos(info.get("pos"))
        else:
            gloss = ""
            pos = "other"
        senses.append({
            "id": i,
            "word_form": hw_lower,
            "pos": pos,
            "gloss": gloss or hw_lower,
        })

    relation_edges = load_unified_graph(graph_path)
    relations = []
    for word_id_a, pairs in relation_edges.items():
        word_str_a = id_to_word.get(word_id_a)
        if word_str_a is None:
            continue
        sense_id_a = word_to_sense_id.get(word_str_a.lower())
        if sense_id_a is None:
            continue
        for rel_type_str, word_id_b in pairs:
            word_str_b = id_to_word.get(word_id_b)
            if word_str_b is None:
                continue
            sense_id_b = word_to_sense_id.get(word_str_b.lower())
            if sense_id_b is None:
                continue
            mdf_type = _map_relation_type(rel_type_str)
            relations.append({"a": sense_id_a, "type": mdf_type, "b": sense_id_b})

    return senses, relations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert desktop dictionary (vocab + rag_definitions + unified_graph) to MDF input JSON and optionally build .mdf"
    )
    parser.add_argument("--vocab", required=True, help="Path to global_vocabulary.json")
    parser.add_argument("--definitions", required=True, help="Path to rag_definitions.json")
    parser.add_argument("--graph", required=True, help="Path to unified_graph.json")
    parser.add_argument("--output-json", help="Output path for senses+relations JSON")
    parser.add_argument("--output-mdf", help="Optional: also build and write .mdf to this path")
    args = parser.parse_args()

    vocab_path = Path(args.vocab)
    definitions_path = Path(args.definitions)
    graph_path = Path(args.graph)
    for p, name in [(vocab_path, "vocab"), (definitions_path, "definitions"), (graph_path, "graph")]:
        if not p.is_file():
            print(f"Not a file: {p} ({name})", file=sys.stderr)
            return 1

    senses, relations = convert(vocab_path, definitions_path, graph_path)
    if not senses:
        print("No senses produced (no headwords in both definitions and vocabulary?)", file=sys.stderr)
        return 1

    payload = {"senses": senses, "relations": relations}

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Wrote {out_json} ({len(senses)} senses, {len(relations)} relations)")

    if args.output_mdf:
        from mdf.writer import MDFWriter
        out_mdf = Path(args.output_mdf)
        out_mdf.parent.mkdir(parents=True, exist_ok=True)
        writer = MDFWriter(senses, relations)
        writer.write(out_mdf)
        print(f"Wrote {out_mdf}")

    if not args.output_json and not args.output_mdf:
        print("Specify at least one of --output-json or --output-mdf", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# CLI: build from JSON -> .mdf, demo plane queries (e.g. "apple", "apple pie").

import argparse
import json
import sys
from pathlib import Path

# Run from language/ so that mdf and plane are on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane


def cmd_build(args: argparse.Namespace) -> int:
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    senses = data.get("senses", [])
    relations = data.get("relations", [])
    if not senses:
        print("No senses in input", file=sys.stderr)
        return 1
    writer = MDFWriter(senses, relations)
    writer.write(args.output)
    print(f"Wrote {args.output} ({len(senses)} senses, {len(relations)} relations)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    mdf_path = Path(args.mdf)
    if not mdf_path.is_file():
        print(f"Not a file: {mdf_path}", file=sys.stderr)
        return 1
    reader = MDFReader(mdf_path)
    plane = Plane(reader)
    try:
        # Demo: single word "apple"
        print("--- Query: apple ---")
        sense_ids = plane.word_form_to_sense_ids("apple")
        print(f"Sense ids: {sense_ids}")
        for sid in sense_ids:
            print(f"  {sid}: {plane.get_gloss(sid)}")
        # Demo: "apple pie" -> narrowed
        print("\n--- Query: apple pie (narrowed by context) ---")
        narrowed = plane.narrow_by_context(["apple", "pie"])
        print(f"Narrowed sense ids: {narrowed}")
        for sid in narrowed:
            print(f"  {sid}: {plane.get_gloss(sid)}")
        # Demo: relations from sense 0
        print("\n--- Relations from sense 0 ---")
        for rel_type_id, target in plane.relations_from(0):
            print(f"  -> {target} (relation type id {rel_type_id})")
    finally:
        reader.close()
    return 0


def cmd_build_corpus(args: argparse.Namespace) -> int:
    """Build robust corpus from WordNet -> JSON and optionally .mdf."""
    from corpus.wordnet_to_mdf import build_senses_and_relations, _ensure_wordnet
    _ensure_wordnet()
    senses, relations = build_senses_and_relations()
    payload = {"senses": senses, "relations": relations}
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Wrote {out} ({len(senses)} senses, {len(relations)} relations)")
    if args.output_mdf:
        out = Path(args.output_mdf)
        out.parent.mkdir(parents=True, exist_ok=True)
        MDFWriter(senses, relations).write(out)
        print(f"Wrote {out}")
    if not args.output_json and not args.output_mdf:
        print("Specify at least one of --output-json or --output-mdf", file=sys.stderr)
        return 1
    return 0


def cmd_tokenize(args: argparse.Namespace) -> int:
    """Tokenize senses+relations JSON for tiny LLM training."""
    from corpus.tokenize_corpus import run as tokenize_run
    tokenize_run(Path(args.input), Path(args.out_dir))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train tiny LLM on tokenized corpus."""
    from scripts.train_tiny_llm import run as train_run
    ok, msg = train_run(
        Path(args.corpus_dir),
        save_path=args.save or "",
        epochs=args.epochs,
        max_steps=args.max_steps,
    )
    if ok:
        print(msg)
        return 0
    print(msg, file=sys.stderr)
    return 1


def cmd_generate(args: argparse.Namespace) -> int:
    """Generate text with trained tiny LLM."""
    from scripts.generate_tiny_llm import run as generate_run
    ok, text = generate_run(
        args.checkpoint,
        Path(args.corpus_dir),
        prompt=args.prompt,
        length=args.length,
    )
    if ok:
        print(text)
        return 0
    print(text, file=sys.stderr)
    return 1


def cmd_hybrid(args: argparse.Namespace) -> int:
    """Query Plane; optionally rephrase with tiny LLM."""
    from scripts.hybrid_query import run as hybrid_run
    success, glosses, rephrase, err = hybrid_run(
        Path(args.mdf),
        args.query or ["apple"],
        checkpoint_path=args.checkpoint or None,
        corpus_dir=Path(args.corpus_dir),
    )
    if not success:
        print(err or "Failed", file=sys.stderr)
        return 1
    print("Grounded (Plane):")
    for g in glosses[:5]:
        print(f"  {g}")
    if rephrase is not None:
        print("\nRephrased (tiny LLM):", rephrase)
    elif err:
        print("\nTiny LLM rephrase skipped:", err)
    else:
        print("\n(Use --checkpoint model.pt to rephrase with tiny LLM)")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare Plane vs LLM on same queries."""
    from scripts.compare_plane_llm import run as compare_run
    mdf_path = Path(args.mdf) if args.mdf else None
    if mdf_path is None or not mdf_path.is_file():
        data_path = Path(__file__).resolve().parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            print("No --mdf and data/sample_dict.json not found.", file=sys.stderr)
            return 1
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        mdf_path = Path(__file__).resolve().parent / "out.dict.mdf"
        MDFWriter(data["senses"], data["relations"]).write(mdf_path)
    out_path = Path(args.out) if args.out else None
    ok, output_text, error = compare_run(mdf_path, out_path=out_path, no_llm=args.no_llm)
    if not ok:
        print(error or "Failed", file=sys.stderr)
        return 1
    print(output_text)
    if out_path:
        print(f"Results written to {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MDF build and plane demo")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build", help="Build .mdf from JSON dictionary")
    build_parser.add_argument("--input", "-i", required=True, help="Input JSON path (senses + relations)")
    build_parser.add_argument("--output", "-o", required=True, help="Output .mdf path")
    build_parser.set_defaults(func=cmd_build)
    corpus_parser = sub.add_parser("build-corpus", help="Build corpus from WordNet -> JSON and/or .mdf")
    corpus_parser.add_argument("--output-json", help="Output path for senses+relations JSON")
    corpus_parser.add_argument("--output-mdf", help="Output path for .mdf file")
    corpus_parser.set_defaults(func=cmd_build_corpus)
    demo_parser = sub.add_parser("demo", help="Run plane demo on an .mdf file")
    demo_parser.add_argument("--mdf", "-m", required=True, help="Path to .mdf file")
    demo_parser.set_defaults(func=cmd_demo)
    tokenize_parser = sub.add_parser("tokenize", help="Tokenize senses JSON for tiny LLM")
    tokenize_parser.add_argument("--input", "-i", required=True, help="Input senses+relations JSON path")
    tokenize_parser.add_argument("--out-dir", "-o", default="corpus", help="Output directory (default: corpus)")
    tokenize_parser.set_defaults(func=cmd_tokenize)
    train_parser = sub.add_parser("train", help="Train tiny LLM on tokenized corpus")
    train_parser.add_argument("--corpus-dir", default="corpus", help="Directory with vocab.json and token_ids.jsonl")
    train_parser.add_argument("--save", default="", help="Save checkpoint path")
    train_parser.add_argument("--epochs", type=int, default=2)
    train_parser.add_argument("--max-steps", type=int, default=0, help="Max training steps (0 = no limit)")
    train_parser.set_defaults(func=cmd_train)
    gen_parser = sub.add_parser("generate", help="Generate text with tiny LLM")
    gen_parser.add_argument("--checkpoint", required=True, help="Model checkpoint .pt path")
    gen_parser.add_argument("--corpus-dir", default="corpus", help="Directory with vocab.json")
    gen_parser.add_argument("--prompt", default="", help="Text prompt")
    gen_parser.add_argument("--length", type=int, default=40, help="Number of tokens to generate")
    gen_parser.set_defaults(func=cmd_generate)
    hybrid_parser = sub.add_parser("hybrid", help="Query Plane; optionally rephrase with tiny LLM")
    hybrid_parser.add_argument("--mdf", required=True, help="Path to .mdf file")
    hybrid_parser.add_argument("--checkpoint", default="", help="Tiny LLM checkpoint (optional)")
    hybrid_parser.add_argument("--corpus-dir", default="corpus", help="Corpus dir for vocab")
    hybrid_parser.add_argument("query", nargs="*", help="Query words (e.g. apple pie)")
    hybrid_parser.set_defaults(func=cmd_hybrid)
    compare_parser = sub.add_parser("compare", help="Compare Plane vs LLM on same queries")
    compare_parser.add_argument("--mdf", default=None, help="Path to .mdf (default: build from sample_dict.json)")
    compare_parser.add_argument("--out", default=None, help="Write results to file")
    compare_parser.add_argument("--no-llm", action="store_true", help="Skip LLM comparison")
    compare_parser.set_defaults(func=cmd_compare)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

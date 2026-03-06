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


def main() -> int:
    parser = argparse.ArgumentParser(description="MDF build and plane demo")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build", help="Build .mdf from JSON dictionary")
    build_parser.add_argument("--input", "-i", required=True, help="Input JSON path (senses + relations)")
    build_parser.add_argument("--output", "-o", required=True, help="Output .mdf path")
    build_parser.set_defaults(func=cmd_build)
    demo_parser = sub.add_parser("demo", help="Run plane demo on an .mdf file")
    demo_parser.add_argument("--mdf", "-m", required=True, help="Path to .mdf file")
    demo_parser.set_defaults(func=cmd_demo)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# Compare Plane (dictionary-grounded) vs LLM (generative) on the same queries. Show results.
# Run from language/: python scripts/compare_plane_llm.py [--mdf path] [--out results.txt]

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane


QUERIES = [
    ["apple"],
    ["apple", "pie"],
    ["fruit"],
    ["recipe"],
]


def _run_plane(mdf_path: Path) -> list[dict]:
    reader = MDFReader(mdf_path)
    try:
        plane = Plane(reader)
        results = []
        for q in QUERIES:
            sense_ids = plane.narrow_by_context(q)
            glosses = [plane.get_gloss(sid) for sid in sorted(sense_ids)]
            results.append({
                "query": " ".join(q),
                "source": "plane",
                "sense_ids": list(sense_ids),
                "glosses": glosses,
            })
        return results
    finally:
        reader.close()


def _run_llm_if_available(prompts: list[str]) -> list[dict] | None:
    try:
        import transformers
        from transformers import pipeline
    except ImportError:
        return None
    try:
        pipe = pipeline("text-generation", model="gpt2", max_length=50, device=-1)
        results = []
        for prompt in prompts:
            out = pipe(f"Definition of {prompt}:", max_new_tokens=30, do_sample=False)
            text = out[0]["generated_text"] if out else ""
            results.append({"query": prompt, "source": "llm", "response": text.strip()})
        return results
    except Exception:
        return None


def run(
    mdf_path: Path,
    out_path: Path | None = None,
    no_llm: bool = False,
) -> tuple[bool, str, str | None]:
    """Run comparison. Returns (success, full_output_text, error)."""
    if not mdf_path.is_file():
        return False, "", f"Not a file: {mdf_path}"
    lines = []
    lines.append("=" * 60)
    lines.append("Plane (dictionary-grounded) vs LLM (generative) comparison")
    lines.append("=" * 60)

    plane_results = _run_plane(mdf_path)
    lines.append("\n--- Plane results (grounded, no hallucination) ---")
    for r in plane_results:
        lines.append(f"  Query: {r['query']!r}")
        lines.append(f"  Sense IDs: {r['sense_ids']}")
        for g in r["glosses"]:
            lines.append(f"    Gloss: {g}")
        lines.append("")

    llm_results = None
    if not no_llm:
        prompts = [r["query"] for r in plane_results]
        llm_results = _run_llm_if_available(prompts)
    if llm_results:
        lines.append("--- LLM results (generative; may vary) ---")
        for r in llm_results:
            lines.append(f"  Query: {r['query']!r}")
            lines.append(f"  Response: {r.get('response', '')[:200]}...")
            lines.append("")
    else:
        lines.append("--- LLM: skipped (install transformers + run with --no-llm to skip, or no GPU) ---")
        lines.append("")

    lines.append("Summary: Plane returns only definitions from the dictionary.")
    lines.append("LLM generates free-form text and can hallucinate.")
    lines.append("=" * 60)
    text = "\n".join(lines)
    if out_path is not None:
        out_path.write_text(text, encoding="utf-8")
    return True, text, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Plane vs LLM on same queries")
    parser.add_argument("--mdf", default=None, help="Path to .mdf (default: build from data/sample_dict.json)")
    parser.add_argument("--out", default=None, help="Write results to file")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM comparison even if transformers available")
    args = parser.parse_args()

    if args.mdf:
        mdf_path = Path(args.mdf)
        if not mdf_path.is_file():
            print(f"Not a file: {mdf_path}", file=sys.stderr)
            return 1
    else:
        data_path = ROOT / "data" / "sample_dict.json"
        if not data_path.is_file():
            print("No --mdf and data/sample_dict.json not found.", file=sys.stderr)
            return 1
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        mdf_path = ROOT / "out.dict.mdf"
        MDFWriter(data["senses"], data["relations"]).write(mdf_path)

    out_path = Path(args.out) if args.out else None
    ok, output_text, err = run(mdf_path, out_path=out_path, no_llm=args.no_llm)
    if not ok:
        print(err or "Failed", file=sys.stderr)
        return 1
    print(output_text)
    if out_path:
        print(f"Results written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

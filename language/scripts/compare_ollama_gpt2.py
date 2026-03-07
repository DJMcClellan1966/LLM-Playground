#!/usr/bin/env python3
# Compare gpt2 vs Ollama on the same Plane-grounded prompts. Run from language/.

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane
from plane.matrix_retriever import format_context_for_llm
from scripts.grounding_utils import get_plane_grounding_context
from scripts.compare_grounding_methods import _run_llm_grounded, QUERIES
from scripts.llm_backends import run_grounded_ollama


def run(
    mdf_path: Path,
    out_path: Path | None = None,
    ollama_model: str = "llama3.2",
    no_gpt2: bool = False,
    no_ollama: bool = False,
) -> tuple[bool, str, str | None]:
    """Run gpt2 vs Ollama comparison on Plane-grounded prompts. Returns (success, full_output_text, error)."""
    if not mdf_path.is_file():
        return False, "", f"Not a file: {mdf_path}"

    lines = []
    lines.append("=" * 60)
    lines.append("Compare: gpt2 (grounded) vs Ollama (grounded) — same Plane context")
    lines.append("=" * 60)

    with MDFReader(mdf_path) as reader:
        plane = Plane(reader)
        top_k = 5
        plane_contexts: list[tuple[str, str]] = []
        plane_only_results: list[dict] = []

        for q in QUERIES:
            query_str = " ".join(q)
            sense_ids = plane.narrow_by_context(q)
            glosses = [plane.get_gloss(sid) for sid in sorted(sense_ids)]
            plane_only_results.append({
                "query": query_str,
                "sense_ids": list(sense_ids),
                "glosses": glosses,
            })
            plane_pairs = get_plane_grounding_context(reader, q, top_k=top_k)
            plane_contexts.append((query_str, format_context_for_llm(plane_pairs)))

    gpt2_results = None if no_gpt2 else _run_llm_grounded(plane_contexts, "gpt2_grounded")
    ollama_results = None if no_ollama else run_grounded_ollama(
        plane_contexts, "ollama_grounded", model=ollama_model
    )

    for i, q in enumerate(QUERIES):
        query_str = " ".join(q)
        lines.append("")
        lines.append("-" * 40)
        lines.append(f"Query: {query_str!r}")
        lines.append("-" * 40)
        r = plane_only_results[i]
        lines.append("  Plane:")
        for g in r["glosses"]:
            lines.append(f"    {g}")
        lines.append("")
        if gpt2_results and i < len(gpt2_results):
            lines.append(f"  gpt2 (grounded): {gpt2_results[i]['response']}")
        else:
            lines.append("  gpt2: skipped")
        if ollama_results and i < len(ollama_results):
            lines.append(f"  Ollama (grounded): {ollama_results[i]['response']}")
        else:
            lines.append("  Ollama: skipped")
        lines.append("")

    lines.append("=" * 60)
    text = "\n".join(lines)
    if out_path is not None:
        out_path.write_text(text, encoding="utf-8")
    return True, text, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare gpt2 vs Ollama on Plane-grounded prompts"
    )
    parser.add_argument("--mdf", default=None, help="Path to .mdf (default: build from data/sample_dict.json)")
    parser.add_argument("--out", default=None, help="Write results to file")
    parser.add_argument("--ollama-model", default="llama3.2", help="Ollama model name")
    parser.add_argument("--no-gpt2", action="store_true", help="Skip gpt2")
    parser.add_argument("--no-ollama", action="store_true", help="Skip Ollama")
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
    ok, output_text, err = run(
        mdf_path,
        out_path=out_path,
        ollama_model=args.ollama_model,
        no_gpt2=args.no_gpt2,
        no_ollama=args.no_ollama,
    )
    if not ok:
        print(err or "Failed", file=sys.stderr)
        return 1
    print(output_text)
    if out_path:
        print(f"Results written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

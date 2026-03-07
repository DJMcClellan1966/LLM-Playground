#!/usr/bin/env python3
# Compare Plane-only, LLM+Plane grounding, and LLM+Matrix grounding on the same queries.
# Run from language/: python scripts/compare_grounding_methods.py [--mdf path] [--out file] [--no-llm]

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane
from plane.matrix_retriever import MatrixRetriever, format_context_for_llm
from scripts.grounding_utils import get_plane_grounding_context
from scripts.retriever_fusion import get_fused_grounding_context

QUERIES = [
    ["apple"],
    ["apple", "pie"],
    ["fruit"],
    ["recipe"],
]

GROUNDED_PROMPT_TEMPLATE = (
    "Based only on the following definitions, define or explain: {query}. "
    "Do not add information not in the definitions.\n\nDefinitions:\n{context}\n\n"
    "Answer in one or two sentences:"
)


def _run_llm_grounded(
    items: list[tuple[str, str]],
    source_label: str,
) -> list[dict] | None:
    """Run LLM with (query_str, context_str) for each item. Returns list of {query, source, response} or None if LLM unavailable."""
    try:
        import transformers
        from transformers import pipeline
    except ImportError:
        return None
    try:
        pipe = pipeline("text-generation", model="gpt2", max_length=400, device=-1)
        results = []
        for query_str, context_str in items:
            prompt = GROUNDED_PROMPT_TEMPLATE.format(query=query_str, context=context_str)
            # Truncate prompt to avoid exceeding model length (e.g. 1024 for gpt2)
            if len(prompt) > 900:
                prompt = prompt[:897] + "..."
            out = pipe(prompt, max_new_tokens=50, do_sample=False)
            text = out[0]["generated_text"] if out else ""
            # Strip the prompt from the response if present
            if text.startswith(prompt):
                text = text[len(prompt) :].strip()
            results.append({"query": query_str, "source": source_label, "response": text[:300]})
        return results
    except Exception:
        return None


def run(
    mdf_path: Path,
    out_path: Path | None = None,
    no_llm: bool = False,
    fused: bool = False,
) -> tuple[bool, str, str | None]:
    """Run three-way (or four-way with --fused) comparison. Returns (success, full_output_text, error)."""
    if not mdf_path.is_file():
        return False, "", f"Not a file: {mdf_path}"

    header = "Compare: Plane only | LLM + Plane grounded | LLM + Matrix grounded"
    if fused:
        header += " | LLM + Fused"
    lines = []
    lines.append("=" * 60)
    lines.append(header)
    lines.append("=" * 60)

    with MDFReader(mdf_path) as reader:
        plane = Plane(reader)
        matrix_retriever = MatrixRetriever(reader)
        top_k = 5

        # Build contexts for each query (for LLM)
        plane_contexts: list[tuple[str, str]] = []
        matrix_contexts: list[tuple[str, str]] = []
        fused_contexts: list[tuple[str, str]] = []
        plane_only_results: list[dict] = []

        for q in QUERIES:
            query_str = " ".join(q)
            # Plane only
            sense_ids = plane.narrow_by_context(q)
            glosses = [plane.get_gloss(sid) for sid in sorted(sense_ids)]
            plane_only_results.append({
                "query": query_str,
                "sense_ids": list(sense_ids),
                "glosses": glosses,
            })
            # Plane grounding context (for LLM)
            plane_pairs = get_plane_grounding_context(reader, q, top_k=top_k)
            plane_contexts.append((query_str, format_context_for_llm(plane_pairs)))
            # Matrix grounding context (for LLM)
            matrix_pairs = matrix_retriever.get_grounding_context(q, top_k=top_k)
            matrix_contexts.append((query_str, format_context_for_llm(matrix_pairs)))
            # Fused (optional)
            if fused:
                fused_pairs = get_fused_grounding_context(reader, q, top_k=top_k)
                fused_contexts.append((query_str, format_context_for_llm(fused_pairs)))

    # LLM runs
    llm_plane_results = None
    llm_matrix_results = None
    llm_fused_results = None
    if not no_llm:
        llm_plane_results = _run_llm_grounded(plane_contexts, "llm_plane_grounded")
        llm_matrix_results = _run_llm_grounded(matrix_contexts, "llm_matrix_grounded")
        if fused and fused_contexts:
            llm_fused_results = _run_llm_grounded(fused_contexts, "llm_fused")

    # Output: for each query, sections side-by-side
    for i, q in enumerate(QUERIES):
        query_str = " ".join(q)
        lines.append("")
        lines.append("-" * 40)
        lines.append(f"Query: {query_str!r}")
        lines.append("-" * 40)
        # (1) Plane only
        lines.append("  [Plane only]")
        r = plane_only_results[i]
        lines.append(f"  Sense IDs: {r['sense_ids']}")
        for g in r["glosses"]:
            lines.append(f"    Gloss: {g}")
        lines.append("")
        # (2) LLM + Plane grounded
        if llm_plane_results and i < len(llm_plane_results):
            lines.append("  [LLM + Plane grounded]")
            lines.append(f"  Response: {llm_plane_results[i]['response']}")
            lines.append("")
        # (3) LLM + Matrix grounded
        if llm_matrix_results and i < len(llm_matrix_results):
            lines.append("  [LLM + Matrix grounded]")
            lines.append(f"  Response: {llm_matrix_results[i]['response']}")
            lines.append("")
        # (4) LLM + Fused
        if fused and llm_fused_results and i < len(llm_fused_results):
            lines.append("  [LLM + Fused]")
            lines.append(f"  Response: {llm_fused_results[i]['response']}")
            lines.append("")
    if no_llm or (llm_plane_results is None and llm_matrix_results is None and (not fused or llm_fused_results is None)):
        lines.append("  LLM skipped (use without --no-llm and install transformers to compare grounded LLM output).")
        lines.append("")
    lines.append("=" * 60)

    text = "\n".join(lines)
    if out_path is not None:
        out_path.write_text(text, encoding="utf-8")
    return True, text, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Plane-only, LLM+Plane grounding, and LLM+Matrix grounding"
    )
    parser.add_argument("--mdf", default=None, help="Path to .mdf (default: build from data/sample_dict.json)")
    parser.add_argument("--out", default=None, help="Write results to file")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM comparison")
    parser.add_argument("--fused", action="store_true", help="Include LLM + Fused retriever column")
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
    ok, output_text, err = run(mdf_path, out_path=out_path, no_llm=args.no_llm, fused=getattr(args, "fused", False))
    if not ok:
        print(err or "Failed", file=sys.stderr)
        return 1
    print(output_text)
    if out_path:
        print(f"Results written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Template/slot demo: fill one template from build_llm_context (no-LLM app-builder flow).

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdf.reader import MDFReader

TEMPLATE = "Concepts: {concepts}\nDefinitions:\n{definitions}"


def run(mdf_path: Path, text: str, top_k: int = 10) -> str:
    """
    Build context from MDF + request text, fill template, return the string.
    Template slots: concepts, definitions (from build_llm_context).
    """
    from scripts.llm_context_builder import build_llm_context

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from mdf.reader import MDFReader

    with MDFReader(mdf_path) as reader:
        ctx = build_llm_context(reader, text, top_k=top_k)
    concepts_str = ", ".join(ctx.get("concepts", []) or [])
    definitions_str = "\n".join(f"  • {d}" for d in ctx.get("definitions", []) or [])
    return TEMPLATE.format(concepts=concepts_str, definitions=definitions_str)


def main() -> int:
    parser = __import__("argparse").ArgumentParser(description="Template slot demo: MDF + text -> filled template")
    parser.add_argument("--mdf", required=True, help="Path to .mdf file")
    parser.add_argument("--text", required=True, help="Request text")
    parser.add_argument("--top-k", type=int, default=10, help="Max concepts")
    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))

    mdf_path = Path(args.mdf)
    if not mdf_path.is_file():
        print(f"Not a file: {mdf_path}", file=sys.stderr)
        return 1
    result = run(mdf_path, args.text, top_k=args.top_k)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

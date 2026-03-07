#!/usr/bin/env python3
# Optional hybrid: query Plane (MDF) for grounded glosses, then rephrase with tiny LLM.
# Run from language/: python scripts/hybrid_query.py --mdf out.wordnet.mdf [--checkpoint model.pt --corpus-dir corpus] "apple pie"

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def rephrase_gloss(
    gloss: str,
    checkpoint_path: str,
    corpus_dir: Path,
    num_tokens: int = 30,
    temperature: float = 0.8,
) -> tuple[str | None, str | None]:
    """Rephrase a gloss using tiny LLM. Returns (rephrase_text, error_message). One of them is None."""
    try:
        import torch
    except ImportError:
        return None, "PyTorch required: pip install torch"
    try:
        from llm.tiny_llm import TinyLLM, load_vocab
    except ImportError as e:
        return None, str(e)
    vocab_path = corpus_dir / "vocab.json"
    if not vocab_path.is_file():
        return None, f"Missing {vocab_path}"
    tokens, token_to_id = load_vocab(str(vocab_path))
    id_to_token = {i: t for t, i in token_to_id.items()}
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as e:
        return None, f"Failed to load checkpoint: {e}"
    state = ckpt.get("model", ckpt)
    model = TinyLLM(
        vocab_size=len(tokens),
        embed_dim=ckpt.get("embed_dim", 128),
        hidden_dim=ckpt.get("hidden_dim", 256),
    )
    model.load_state_dict(state, strict=False)
    model.eval()
    prompt = "Definition: " + (gloss[:80] or "none") + " Rephrase:"
    prompt_tokens = [token_to_id[t] for t in re.findall(r"[a-z0-9']+|[^\s]", prompt.lower()) if t in token_to_id]
    if not prompt_tokens:
        prompt_tokens = [0]
    seq_len = 32
    gen = list(prompt_tokens[-seq_len:])
    for _ in range(num_tokens):
        x = torch.tensor([gen[-seq_len:]], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)[0]
        probs = torch.softmax(logits / temperature, dim=-1)
        next_id = torch.multinomial(probs, 1).item()
        gen.append(next_id)
    out = " ".join(id_to_token.get(i, "?") for i in gen)
    return out, None


def run(
    mdf_path: Path,
    query_words: list[str],
    checkpoint_path: str | None = None,
    corpus_dir: Path | None = None,
) -> tuple[bool, list[str], str | None, str | None]:
    """Run hybrid query. Returns (success, glosses, rephrase_or_none, error)."""
    if not mdf_path.is_file():
        return False, [], None, f"Not a file: {mdf_path}"
    from mdf.reader import MDFReader
    from plane.plane import Plane

    reader = MDFReader(mdf_path)
    try:
        plane = Plane(reader)
        words = query_words or ["apple"]
        narrowed = plane.narrow_by_context(words)
        if not narrowed:
            return True, [], None, None
        glosses = [plane.get_gloss(sid) for sid in sorted(narrowed)]
        rephrase_text = None
        rephrase_err = None
        if checkpoint_path and Path(checkpoint_path).is_file() and corpus_dir and corpus_dir.is_dir():
            rephrase_text, rephrase_err = rephrase_gloss(
                glosses[0] if glosses else "",
                checkpoint_path,
                corpus_dir,
            )
        return True, glosses, rephrase_text, rephrase_err
    finally:
        reader.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Query Plane; optionally rephrase with tiny LLM")
    parser.add_argument("--mdf", required=True, help="Path to .mdf file")
    parser.add_argument("--checkpoint", default="", help="Tiny LLM checkpoint (optional)")
    parser.add_argument("--corpus-dir", default="corpus", help="Corpus dir for vocab")
    parser.add_argument("query", nargs="*", help="Query words (e.g. apple pie)")
    args = parser.parse_args()
    success, glosses, rephrase, err = run(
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


if __name__ == "__main__":
    sys.exit(main())

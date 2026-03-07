#!/usr/bin/env python3
# Generate text with trained TinyLLM. Run from language/: python scripts/generate_tiny_llm.py --checkpoint model.pt --corpus-dir corpus --prompt "apple (n):" [--length 50]

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    return re.findall(r"[a-z0-9']+|[^\s]", text)


def run(
    checkpoint_path: str,
    corpus_dir: Path,
    prompt: str = "",
    length: int = 40,
    temperature: float = 0.8,
    seed: int = 42,
) -> tuple[bool, str]:
    """Run generation. Returns (success, generated_text_or_error_message)."""
    try:
        import torch
    except ImportError:
        return False, "PyTorch required: pip install torch"
    from llm.tiny_llm import TinyLLM, load_vocab

    vocab_path = corpus_dir / "vocab.json"
    if not vocab_path.is_file():
        return False, f"Missing {vocab_path}"
    tokens, token_to_id = load_vocab(str(vocab_path))
    id_to_token = {i: t for t, i in token_to_id.items()}
    vocab_size = len(tokens)
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as e:
        return False, f"Failed to load checkpoint: {e}"
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        embed_dim = ckpt.get("embed_dim", 128)
        hidden_dim = ckpt.get("hidden_dim", 256)
    else:
        state = ckpt
        embed_dim = 128
        hidden_dim = 256
    model = TinyLLM(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim)
    model.load_state_dict(state, strict=False)
    model.eval()
    seq_len = 32
    prompt_tokens = [token_to_id[t] for t in _tokenize(prompt) if t in token_to_id]
    if not prompt_tokens:
        prompt_tokens = [0]
    torch.manual_seed(seed)
    gen = list(prompt_tokens[-seq_len:])
    for _ in range(length):
        x = torch.tensor([gen[-seq_len:]], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)[0]
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
        else:
            next_id = logits.argmax().item()
        gen.append(next_id)
    out = " ".join(id_to_token.get(i, "?") for i in gen)
    return True, out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate with tiny LLM")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint .pt")
    parser.add_argument("--corpus-dir", default="corpus", help="Directory with vocab.json")
    parser.add_argument("--prompt", default="", help="Text prompt (tokenized with vocab)")
    parser.add_argument("--length", type=int, default=40, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    ok, text = run(
        args.checkpoint,
        Path(args.corpus_dir),
        prompt=args.prompt,
        length=args.length,
        temperature=args.temperature,
        seed=args.seed,
    )
    if ok:
        print(text)
        return 0
    print(text, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

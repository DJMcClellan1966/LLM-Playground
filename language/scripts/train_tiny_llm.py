#!/usr/bin/env python3
# Train TinyLLM on tokenized corpus. CPU. Run from language/: python scripts/train_tiny_llm.py --corpus-dir corpus [--epochs 2] [--save model.pt]

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run(
    corpus_dir: Path,
    save_path: str = "",
    epochs: int = 2,
    max_steps: int = 0,
    seq_len: int = 32,
    batch_size: int = 64,
    embed_dim: int = 128,
    hidden_dim: int = 256,
    lr: float = 1e-3,
) -> tuple[bool, str]:
    """Run training. Returns (success, message)."""
    try:
        import torch
    except ImportError:
        return False, "PyTorch required: pip install torch"
    from llm.tiny_llm import TinyLLM, load_vocab

    vocab_path = corpus_dir / "vocab.json"
    ids_path = corpus_dir / "token_ids.jsonl"
    if not vocab_path.is_file() or not ids_path.is_file():
        return False, f"Missing {vocab_path} or {ids_path}. Run tokenize first."
    tokens, token_to_id = load_vocab(str(vocab_path))
    vocab_size = len(tokens)
    all_ids = []
    with open(ids_path, encoding="utf-8") as f:
        for line in f:
            all_ids.extend(json.loads(line))
    if not all_ids:
        return False, "Empty token_ids.jsonl"
    device = torch.device("cpu")
    model = TinyLLM(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(all_ids) - seq_len - 1
    if n < batch_size:
        return False, "Corpus too small for batch size"
    last_msg = ""
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for start in range(0, n, batch_size):
            if max_steps and steps >= max_steps:
                break
            end = min(start + batch_size, n)
            if end - start < batch_size:
                break
            batch_starts = list(range(start, end))
            x = torch.tensor([[all_ids[s + i] for i in range(seq_len)] for s in batch_starts], dtype=torch.long, device=device)
            y = torch.tensor([all_ids[s + seq_len] for s in batch_starts], dtype=torch.long, device=device)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            steps += 1
        avg = total_loss / steps if steps else 0
        last_msg = f"Epoch {epoch+1}/{epochs} loss={avg:.4f}"
    if save_path:
        torch.save(
            {"model": model.state_dict(), "vocab_size": vocab_size, "embed_dim": embed_dim, "hidden_dim": hidden_dim},
            save_path,
        )
        last_msg = f"Saved {save_path}. {last_msg}"
    return True, last_msg


def main() -> int:
    parser = argparse.ArgumentParser(description="Train tiny LLM on tokenized corpus")
    parser.add_argument("--corpus-dir", default="corpus", help="Directory with vocab.json and token_ids.jsonl")
    parser.add_argument("--seq-len", type=int, default=32, help="Sequence length")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--save", default="", help="Save checkpoint path")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=0, help="Max training steps (0 = no limit)")
    args = parser.parse_args()
    ok, msg = run(
        Path(args.corpus_dir),
        save_path=args.save,
        epochs=args.epochs,
        max_steps=args.max_steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )
    if ok:
        print(msg)
        return 0
    print(msg, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

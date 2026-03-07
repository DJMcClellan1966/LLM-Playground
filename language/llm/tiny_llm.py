# Minimal LLM: embed -> context (LSTM) -> logits. CPU-friendly.
# Optional dependency: pip install torch

import math
from typing import Optional

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = None  # type: ignore


class TinyLLM(nn.Module if TORCH_AVAILABLE else object):
    """Embed -> LSTM context -> project to vocab. Next-token prediction."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required: pip install torch")
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.proj = nn.Linear(hidden_dim, vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in [self.embed, self.proj]:
            if hasattr(m, "weight") and m.weight is not None:
                nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (batch, seq_len)
        h = self.embed(x)  # (batch, seq_len, embed_dim)
        out, (hidden, _) = self.lstm(h)  # out (batch, seq_len, hidden_dim)
        last = out[:, -1, :]  # (batch, hidden_dim)
        logits = self.proj(last)  # (batch, vocab_size)
        return logits


def load_vocab(vocab_path: str) -> tuple[list[str], dict[str, int]]:
    import json
    with open(vocab_path, encoding="utf-8") as f:
        data = json.load(f)
    tokens = data.get("tokens", data.get("token_to_id", {}).keys())
    if isinstance(tokens, dict):
        token_to_id = tokens
        tokens = list(tokens.keys())
    else:
        token_to_id = data.get("token_to_id", {t: i for i, t in enumerate(tokens)})
    return list(tokens), dict(token_to_id)

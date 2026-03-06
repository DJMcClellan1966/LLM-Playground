# Loader: load model or vocab from HuggingFace or from serialized vocab.jsonl directory.

import os
from pathlib import Path
from typing import Any

try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


def _load_vocab_from_dir(source: str | Path) -> dict[int, str]:
    from utils.llm_reassemble import load_vocab
    path = Path(source)
    if not path.is_dir():
        raise FileNotFoundError(f"Not a directory: {source}")
    vocab_path = path / "vocab.jsonl"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"No vocab.jsonl in {source}")
    raw = load_vocab(source)
    # Ensure int keys (JSON may have loaded as int already)
    return {int(k): str(v) for k, v in raw.items()}


def _load_vocab_from_hf(source: str) -> dict[int, str]:
    if not HAS_TRANSFORMERS:
        raise ImportError("transformers required for HuggingFace model load; install with pip install transformers")
    tokenizer = AutoTokenizer.from_pretrained(source)
    # get_vocab() returns token -> id; we need id -> token
    vocab = tokenizer.get_vocab()
    return {int(idx): token for token, idx in vocab.items()}


class Loader:
    """
    Load model or vocabulary for dictionary export.
    load_model(source) returns dict with "vocab" (id -> token) and optionally "embeddings" (matrix).
    """

    def load_model(self, source: str | Path) -> dict[str, Any]:
        source = Path(source) if isinstance(source, str) and os.path.isdir(source) else source
        source_str = str(source)
        # Option B: directory with vocab.jsonl (from prior llm_serialize)
        if isinstance(source, Path) and source.is_dir() and (source / "vocab.jsonl").exists():
            vocab = _load_vocab_from_dir(source)
            return {"vocab": vocab, "embeddings": None}
        # Option A: HuggingFace model id or path
        if HAS_TRANSFORMERS:
            try:
                vocab = _load_vocab_from_hf(source_str)
                # Embeddings from HF would require loading full model; skip for tokenizer-only (faster)
                return {"vocab": vocab, "embeddings": None}
            except Exception:
                pass
        # Fallback: try as directory again (e.g. string path)
        path = Path(source_str)
        if path.is_dir() and (path / "vocab.jsonl").exists():
            vocab = _load_vocab_from_dir(path)
            return {"vocab": vocab, "embeddings": None}
        raise FileNotFoundError(
            f"Cannot load from {source}: not a directory with vocab.jsonl and not a valid HuggingFace model."
        )

    def validate_model(self, model: dict[str, Any]) -> bool:
        if not isinstance(model, dict) or "vocab" not in model:
            return False
        vocab = model["vocab"]
        return isinstance(vocab, dict) and len(vocab) > 0

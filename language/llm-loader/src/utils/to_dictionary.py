# Convert LLM vocab (and optional embeddings) to dictionary JSON for language/MDF pipeline.
# Output format: {"senses": [...], "relations": [...]} matching language/data/sample_dict.json.

import json
from pathlib import Path
from typing import Any

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def vocab_to_senses(vocab: dict[int, str]) -> list[dict[str, Any]]:
    """Build senses list: one sense per token, sequential ids 0..n-1."""
    items = sorted(vocab.items(), key=lambda x: x[0])
    senses = []
    for i, (token_id, token) in enumerate(items):
        # Ensure token is string; use repr or placeholder if not decodeable
        word = token if isinstance(token, str) else str(token)
        senses.append({
            "id": i,
            "word_form": word,
            "pos": "other",
            "gloss": word,
        })
    return senses


def embeddings_to_see_also(
    num_senses: int,
    embeddings: Any,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Infer see_also relations from embedding cosine similarity. embeddings: (num_senses, dim)."""
    if not HAS_NUMPY or embeddings is None or top_k <= 0:
        return []
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != num_senses:
        return []
    # Normalize rows
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    arr = arr / norms
    # Similarity = dot product (cosine)
    sim = arr @ arr.T
    relations = []
    for i in range(num_senses):
        # Exclude self; get top_k others
        sim_i = sim[i].copy()
        sim_i[i] = -2
        if top_k >= num_senses - 1:
            idx = np.argsort(sim_i)[::-1][: num_senses - 1]
        else:
            idx = np.argsort(sim_i)[::-1][:top_k]
        for j in idx:
            if j != i and sim_i[j] > 0:
                relations.append({"a": i, "type": "see_also", "b": int(j)})
    return relations


def to_dictionary(
    vocab: dict[int, str],
    output_path: str | Path,
    embeddings: Any = None,
    top_k: int = 0,
) -> None:
    """
    Write dictionary JSON for language/MDF. vocab: token_id -> token.
    If embeddings provided (matrix shape (len(vocab), dim)) and top_k > 0, add see_also relations.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    senses = vocab_to_senses(vocab)
    relations = []
    if embeddings is not None and top_k > 0 and HAS_NUMPY:
        relations = embeddings_to_see_also(len(senses), embeddings, top_k=top_k)
    data = {"senses": senses, "relations": relations}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

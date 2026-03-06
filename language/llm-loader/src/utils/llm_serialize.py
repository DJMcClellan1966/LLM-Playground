import json
import numpy as np
import os

def serialize_vocab(vocab, out_path):
    with open(os.path.join(out_path, "vocab.jsonl"), "w", encoding="utf-8") as f:
        for token_id, token in vocab.items():
            f.write(json.dumps({"type": "vocab", "token_id": token_id, "token": token}) + "\n")

def serialize_embeddings(embeddings, out_path):
    np.save(os.path.join(out_path, "embeddings.npy"), embeddings)
    meta = {"type": "embedding", "file": "embeddings.npy", "shape": embeddings.shape}
    with open(os.path.join(out_path, "embeddings.jsonl"), "w") as f:
        f.write(json.dumps(meta) + "\n")

def serialize_weights(weights_dict, out_path):
    meta_list = []
    for name, arr in weights_dict.items():
        fname = f"{name}.npy"
        np.save(os.path.join(out_path, fname), arr)
        meta_list.append({"type": "weight", "name": name, "file": fname, "shape": arr.shape})
    with open(os.path.join(out_path, "weights.jsonl"), "w") as f:
        for meta in meta_list:
            f.write(json.dumps(meta) + "\n")

def serialize_metadata(meta, out_path):
    with open(os.path.join(out_path, "meta.jsonl"), "w") as f:
        f.write(json.dumps({"type": "meta", **meta}) + "\n")

import json
import numpy as np
import os

def load_vocab(in_path):
    vocab = {}
    with open(os.path.join(in_path, "vocab.jsonl"), encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            vocab[entry["token_id"]] = entry["token"]
    return vocab

def load_embeddings(in_path):
    with open(os.path.join(in_path, "embeddings.jsonl")) as f:
        meta = json.loads(f.readline())
    arr = np.load(os.path.join(in_path, meta["file"]))
    return arr

def load_weights(in_path):
    weights = {}
    with open(os.path.join(in_path, "weights.jsonl")) as f:
        for line in f:
            meta = json.loads(line)
            weights[meta["name"]] = np.load(os.path.join(in_path, meta["file"]))
    return weights

def load_metadata(in_path):
    with open(os.path.join(in_path, "meta.jsonl")) as f:
        meta = json.loads(f.readline())
    return meta

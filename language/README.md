# Machine Dictionary Format (MDF) and Plane

A machine-friendly binary dictionary format and "plane" logic for context-based sense narrowing. No GPU; runs locally on CPU.

## Overview

- **MDF**: Binary format with fixed-stride records (header, string table, sense table, relation table). Fast to load via mmap; all IDs are integers; connections are explicit relation rows.
- **Plane**: Words/senses live on a "flat plane" of sense IDs. Given input words, **narrow** the set of plausible senses using context (more words → smaller set) and relation traversal. No hallucination—only lookup and graph logic over the dictionary.

## Quick start

```bash
cd language
pip install -r requirements.txt   # optional; stdlib-only for core
python main.py build --input data/sample_dict.json --output out.dict.mdf
python main.py demo --mdf out.dict.mdf
```

## Layout

- `mdf/` — format writer and reader (binary .mdf)
- `plane/` — Plane API: word → sense ids, narrow by context, get gloss, traverse relations
- `data/` — sample input dictionary (JSON)
- `llm-loader/` — load LLM vocab (HuggingFace or vocab.jsonl) and export dictionary JSON for MDF
- `convert_desktop_dict.py` — convert desktop dictionary (global_vocabulary + rag_definitions + unified_graph) to MDF input JSON and optionally build .mdf
- `corpus/` — WordNet ingestion (senses + relations) and tokenized corpus export for tiny LLM
- `llm/` — minimal local LLM (embed → context → logits) for optional rephrasing
- `gui/` — Flask web UI: Build (desktop dict or WordNet), Query (plane + relations + optional rephrase), Corpus & LLM (tokenize, train, generate, compare)
- `main.py` — CLI: build, build-corpus, demo, tokenize, train, generate, hybrid, compare
- `.gitignore` — ignore patterns for the language project

See `format_spec.md` for byte-level MDF specification.

## Desktop dictionary → MDF

To build an .mdf from the desktop dictionary app’s exported files (e.g. `global_vocabulary.json`, `rag_definitions.json`, `unified_graph.json`):

```bash
cd language
python convert_desktop_dict.py --vocab /path/to/global_vocabulary.json --definitions /path/to/rag_definitions.json --graph /path/to/unified_graph.json --output-json out.json --output-mdf out.dict.mdf
```

Use `--output-json` and/or `--output-mdf` as needed.

## GUI

From the `language/` directory:

```bash
pip install flask
python gui/app.py
```

Then open http://127.0.0.1:5000 . Use **Build** to convert desktop dictionary files into an .mdf (enter paths to vocab, definitions, graph, and output .mdf). Use **Query** to open an .mdf and run context narrowing (e.g. “apple pie”) and see sense IDs and glosses.

## Testing

From the `language/` directory:

```bash
python tests/test_mdf_plane.py
```

Or run all tests with pytest (use `python -m pytest` if `pytest` is not on your PATH):

```bash
python -m pytest tests/ -v
```

- **test_mdf_plane.py** — MDF write/read, Plane get_gloss, relations_from, narrow_by_context.
- **test_robustness.py** — Error handling and break tests: invalid files, out-of-range ids, empty inputs, malformed converter input, GUI validation (24 tests).
- **test_completeness.py** — All POS and relation types roundtrip, unicode in word_form/gloss, full pipeline from sample_dict.
- **test_llm_comparison.py** — Plane determinism and grounded output (no hallucination).

### CLI: tokenize, train, generate, hybrid, compare

All features are available from `main.py`:

```bash
python main.py tokenize -i data/wordnet_dict.json -o corpus
python main.py train --corpus-dir corpus --save model.pt [--epochs 2] [--max-steps 0]
python main.py generate --checkpoint model.pt --corpus-dir corpus --prompt "apple (n):" [--length 40]
python main.py hybrid --mdf out.wordnet.mdf [--checkpoint model.pt --corpus-dir corpus] apple pie
python main.py compare [--mdf path] [--out results.txt] [--no-llm]
```

### Plane vs LLM comparison (show results)

To run the dictionary-grounded Plane on fixed queries and optionally compare with an LLM:

```bash
python main.py compare [--mdf path] [--out results.txt] [--no-llm]
# or: python scripts/compare_plane_llm.py [--mdf path] [--out results.txt]
```

Use `--no-llm` to skip the optional LLM path (no `transformers` required). Results are printed and, with `--out`, written to a file. Plane returns only definitions from the dictionary; an LLM (if run) generates free-form text for comparison.

## Robust corpus (WordNet) and reading method

Build a large, robust dictionary from WordNet and produce MDF:

```bash
cd language
pip install nltk && python -c "import nltk; nltk.download('wordnet')"
python main.py build-corpus --output-json data/wordnet_dict.json --output-mdf out.wordnet.mdf
python main.py demo --mdf out.wordnet.mdf
```

Or use the corpus module directly: `python -m corpus.wordnet_to_mdf --output-json data/wordnet_dict.json [--output-mdf out.wordnet.mdf]`.

## Tokenized corpus and tiny LLM (optional)

From the same senses+relations JSON, build a tokenized corpus for training a minimal local LLM (embed → context → logits → sample):

```bash
python -m corpus.tokenize_corpus --input data/wordnet_dict.json --out-dir corpus
```

This writes `corpus/vocab.json`, `corpus/tokenized.txt`, and `corpus/token_ids.jsonl`. Then train a tiny LLM (requires PyTorch):

```bash
pip install torch
python scripts/train_tiny_llm.py --corpus-dir corpus [--epochs 2] [--save model.pt]
python scripts/generate_tiny_llm.py --checkpoint model.pt --corpus-dir corpus --prompt "apple (n):" [--length 50]
```

Optional hybrid (Plane for grounded glosses + tiny LLM to rephrase):

```bash
python scripts/hybrid_query.py --mdf out.wordnet.mdf [--checkpoint model.pt --corpus-dir corpus] apple pie
```

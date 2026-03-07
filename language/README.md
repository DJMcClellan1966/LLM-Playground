# Machine Dictionary Format (MDF) and Plane

A machine-friendly binary dictionary format and "plane" logic for context-based sense narrowing. No GPU; runs locally on CPU.

## Core: Plane only

The app’s core is **MDF + Plane**: build a binary dictionary from a small JSON, then run the demo. You only need two commands to try it. Everything else (desktop converter, WordNet, GUI, tokenize, train, generate, hybrid, compare) is optional.

## Overview

- **MDF**: Binary format with fixed-stride records (header, string table, sense table, relation table). Fast to load via mmap; all IDs are integers; connections are explicit relation rows.
- **Plane**: Words/senses live on a "flat plane" of sense IDs. Given input words, **narrow** the set of plausible senses using context (more words → smaller set) and relation traversal. No hallucination—only lookup and graph logic over the dictionary.

### How the Plane works

You give it a list of words (e.g. "apple pie"). For each word the Plane finds candidate sense IDs from the dictionary. It **keeps only senses that are related across all query words**: a sense is kept if, for every other word, there is at least one sense of that word connected to it by a relation (e.g. apple [fruit] and pie [food] are linked by used_with). If no such connections exist, it falls back to the union of all candidates. Results are **ranked** by connection strength (with relation-type weights: hypernym/hyponym/used_with count more than see_also). Output: sense IDs and glosses (and optionally relation names and "why matched" explanations). Flow: `words → candidates → connected filter → rank → glosses`.

**Query features:** The Plane supports **path finding** between two senses (`plane.path(sense_a, sense_b)` or `plane.relation_path(word_a, word_b)` for "how are X and Y related?"). **Intent-aware queries** (explain / compare / relate / **why**) parse phrases like "compare apple and pie" or "why are apple and pie related?" and return structured blocks; the GUI shows a **relation path** and a **Why** block when two concepts are linked. Each result includes **confidence** (high/medium/low) and **source: dictionary**. A **GlossRetriever** (signature-style) scores senses by Jaccard overlap of gloss tokens for an alternative retrieval signal.

### When to use Plane vs Matrix

**Plane** uses strict relation-path semantics: every query word must connect (each kept sense is related to at least one sense of every other word). Best for strict disambiguation and when you want only senses that truly link the phrase. **Matrix** scores senses by affinity over the same graph (sense×sense weights) and returns top-k by score—so you can get more candidates even when not all words connect. Use `python main.py compare-grounding` to run the same queries through both and an optional LLM; Plane is best for strict, auditable narrowing, Matrix for soft ranking when you still want top-k context for an LLM.

## Quick start

```bash
cd language
pip install -r requirements.txt   # optional; stdlib-only for core
python main.py build --input data/sample_dict.json --output out.dict.mdf
python main.py demo --mdf out.dict.mdf
```

One line: `python main.py build -i data/sample_dict.json -o out.dict.mdf && python main.py demo -m out.dict.mdf`

Or use the **simple** command to do both with defaults: `python main.py simple`

## Quick reference

- **build + demo** — Build .mdf from JSON, then run plane demo. Use `build` + `demo`, or `simple` for both in one go.
- **build-corpus** — WordNet → large dictionary JSON and/or .mdf. Use when you want a robust, large corpus.
- **GUI** — Web UI: query with path + words (default `out.dict.mdf`); optional "Use sample dictionary"; build from desktop/WordNet; corpus & LLM (tokenize, train, generate, compare). Run `python gui/app.py`.
- **hybrid** — Plane glosses + tiny LLM rephrase. Use when you want grounded definitions with natural-language rephrasing.
- **compare** — Plane vs LLM on fixed queries. Use to see grounded vs generative output; `--no-llm` skips the LLM.
- **compare-grounding** — Plane-only, LLM+Plane grounded, and LLM+Matrix grounded side-by-side. Use `--fused` to include LLM + Fused retriever (Plane + Matrix + Gloss combined). Run `python main.py compare-grounding` to compare how each grounding method keeps the LLM honest; `--no-llm` skips LLM columns.
- **compare-ollama** — Compare gpt2 vs Ollama on grounded prompts: run `python main.py compare-ollama` (requires Ollama running locally and optionally transformers for gpt2).
- **context** — Build LLM context from MDF (Local-compatible): `python main.py context --mdf path --text "Create a login form"` prints or writes JSON with key_words, concepts, definitions, optional relations and path.
- **template-demo** — Fill a template from context: `python main.py template-demo --mdf path --text "apple pie recipe"` (no-LLM app-builder flow).
- **basis-query** — Basis-Engine / dictionary backend: `python main.py basis-query --mdf path --query "apple pie"` returns JSON (senses, relations, path) for external dictionary UIs.

## Layout

For the simple path you only need: `mdf/`, `plane/`, `data/sample_dict.json`, and `main.py` (build + demo).

- `mdf/` — format writer and reader (binary .mdf)
- `plane/` — Plane API: word → sense ids, narrow by context, get gloss, traverse relations
- `data/` — sample input dictionary (JSON)
- `llm-loader/` — load LLM vocab (HuggingFace or vocab.jsonl) and export dictionary JSON for MDF
- `convert_desktop_dict.py` — convert desktop dictionary (global_vocabulary + rag_definitions + unified_graph) to MDF input JSON and optionally build .mdf
- `corpus/` — WordNet ingestion (senses + relations) and tokenized corpus export for tiny LLM
- `llm/` — minimal local LLM (embed → context → logits) for optional rephrasing
- `gui/` — Flask web UI: Build (desktop dict or WordNet), Query (plane + relations + optional rephrase), Corpus & LLM (tokenize, train, generate, compare)
- `main.py` — CLI: build, simple, build-corpus, demo, context, template-demo, basis-query, tokenize, train, generate, hybrid, compare, compare-grounding, compare-ollama
- `.gitignore` — ignore patterns for the language project

See `format_spec.md` for byte-level MDF specification.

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
- **test_ollama_comparison.py** — Ollama client (skip if unreachable); compare_ollama_gpt2 output contains Plane and gpt2/Ollama.

---

## Optional / advanced

### Local / LLM context builder

Build a structured context dict that any agent (e.g. [Local](https://github.com/DJMcClellan1966/Local)) can use:

```bash
python main.py context --mdf out.dict.mdf --text "Create a login form" [--top-k 10] [--out context.json]
```

Output: `key_words`, `concepts`, `definitions` (list of `"word_form: gloss"`), optional `relations` and `path` / `path_block` when two concepts are present. Use `get_explanation_context(reader, query_text)` (same shape as `build_llm_context`) for ML_Compass or other explanation flows. See `scripts/llm_context_builder.py`.

### Template slot demo (no-LLM app-builder)

One template filled from context (concepts + definitions):

```bash
python main.py template-demo --mdf out.dict.mdf --text "apple pie recipe" [--top-k 10]
```

Uses `build_llm_context`; demonstrates MDF as single source for app-builder flows. See `scripts/template_slot_demo.py`.

### Basis-Engine / dictionary backend

Let [Basis-Engine](https://github.com/DJMcClellan1966/Basis-Engine) or a desktop dictionary app call this app as the dictionary engine:

```bash
python main.py basis-query --mdf path --query "apple pie" [--top-k 20] [--out result.json]
```

JSON shape: `senses` (list of `{sense_id, word_form, gloss, pos}`), `relations` (from_sense_id, relation_type, to_sense_id, to_word_form), `path` (found, path_steps, path_words, message when two concepts). Invoke via subprocess and parse JSON. See `scripts/basis_backend.py`.

### Retriever fusion (Plane + Matrix + Gloss)

Combine Plane, Matrix, and GlossRetriever (e.g. rank-weighted or capacity-weighted) instead of picking one. Use `--fused` with compare-grounding:

```bash
python main.py compare-grounding [--mdf path] [--fused] [--no-llm]
```

API: `get_fused_grounding_context(reader, word_list, top_k=5, weights=None)` in `scripts/retriever_fusion.py`. Optional `weights` dict: `{"plane": 1, "matrix": 1, "gloss": 1}`. Dictionary = clean channel; combining retrievers = multiple channels.

### Optional grammar display

If `data/grammar_symbols.json` exists (POS → symbol, e.g. `"n": "N"`), the query API and GUI add per-result `grammar_symbol` and a `grammar_block` string. The GUI shows a Grammar row when present. You can point to Local’s `grammar_dictionary.json` or ship a minimal `data/grammar_symbols.json`.

The following features extend the core (build + demo). Use them when you need a larger dictionary, a web UI, or the tiny LLM pipeline.

### Desktop dictionary → MDF

To build an .mdf from the desktop dictionary app’s exported files (e.g. `global_vocabulary.json`, `rag_definitions.json`, `unified_graph.json`):

```bash
cd language
python convert_desktop_dict.py --vocab /path/to/global_vocabulary.json --definitions /path/to/rag_definitions.json --graph /path/to/unified_graph.json --output-json out.json --output-mdf out.dict.mdf
```

Use `--output-json` and/or `--output-mdf` as needed.

### GUI

From the `language/` directory:

```bash
pip install flask
python gui/app.py
```

Then open http://127.0.0.1:5000 . **Build from desktop dictionary**: enter paths to vocab, definitions, graph, and output .mdf. **Build from WordNet**: set output JSON and/or MDF paths; optionally check “Also tokenize corpus.” **Query**: enter an .mdf path and query words; results show sense ID, word form, gloss, and relations; optionally add a tiny LLM checkpoint path to get a rephrase. **Corpus & LLM**: run Tokenize (senses JSON → vocab + token IDs), Train (save a checkpoint), Generate (from prompt), or Compare (Plane vs LLM on fixed queries).

### WordNet (build-corpus)

Build a large, robust dictionary from WordNet and produce MDF:

```bash
cd language
pip install nltk && python -c "import nltk; nltk.download('wordnet')"
python main.py build-corpus --output-json data/wordnet_dict.json --output-mdf out.wordnet.mdf
python main.py demo --mdf out.wordnet.mdf
```

Or use the corpus module directly: `python -m corpus.wordnet_to_mdf --output-json data/wordnet_dict.json [--output-mdf out.wordnet.mdf]`.

### CLI: tokenize, train, generate, hybrid, compare

All features are available from `main.py`:

```bash
python main.py tokenize -i data/wordnet_dict.json -o corpus
python main.py train --corpus-dir corpus --save model.pt [--epochs 2] [--max-steps 0]
python main.py generate --checkpoint model.pt --corpus-dir corpus --prompt "apple (n):" [--length 40]
python main.py hybrid --mdf out.wordnet.mdf [--checkpoint model.pt --corpus-dir corpus] apple pie
python main.py compare [--mdf path] [--out results.txt] [--no-llm]
python main.py compare-grounding [--mdf path] [--out file] [--no-llm]
python main.py compare-ollama [--mdf path] [--out file] [--ollama-model llama3.2] [--no-gpt2] [--no-ollama]
```

### Plane vs LLM comparison

To run the dictionary-grounded Plane on fixed queries and optionally compare with an LLM:

```bash
python main.py compare [--mdf path] [--out results.txt] [--no-llm]
```

Use `--no-llm` to skip the optional LLM path (no `transformers` required). Results are printed and, with `--out`, written to a file. Plane returns only definitions from the dictionary; an LLM (if run) generates free-form text and can hallucinate.

**Compare grounding methods:** Run `python main.py compare-grounding` to see Plane-only, LLM+Plane grounded, and LLM+Matrix grounded side-by-side for the same queries. Use this to compare how well each grounding method keeps the LLM honest. Use `--no-llm` to skip LLM columns; use `--out file` to write results to a file.

**Compare gpt2 vs Ollama:** Run `python main.py compare-ollama` to run the same Plane-grounded prompts through gpt2 (transformers) and Ollama and show results side-by-side. Requires Ollama running locally; use `--no-gpt2` or `--no-ollama` to run only one backend, and `--ollama-model name` to pick an Ollama model.

### Tokenized corpus and tiny LLM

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

---

## Related projects

- **scratchLLM** — The minimal LLM and corpus pipeline (tokenize, train, generate) aligns with learning LLMs from scratch; see [scratchLLM](https://github.com/DJMcClellan1966/scratchLLM) for a from-scratch implementation.
- **LLM-Twin** — Retrieve-then-generate (Plane/Matrix context → LLM) follows the same pattern as RAG/LLM-Twin (retrieve, then generate).
- **ML_Compass** — This app can act as an explanation-context provider: key_words + definitions (and optionally path) for conceptual explanation or Socratic flows. Use `get_explanation_context(reader, query_text)` from `scripts/llm_context_builder.py`.
- **mindforge** — MDF + Plane can serve as a structured knowledge slice to reduce information overload (e.g. for tools like [mindforge](https://github.com/DJMcClellan1966/mindforge)).
- **AI-Bible-app / bible-commentary** — For hyperlinked or verse-level corpora (e.g. Bible), you can model verses as senses and cross-references as relations; see [AI-Bible-app](https://github.com/DJMcClellan1966/AI-Bible-app) / [bible-commentary](https://github.com/DJMcClellan1966/bible-commentary) for data and UI ideas.

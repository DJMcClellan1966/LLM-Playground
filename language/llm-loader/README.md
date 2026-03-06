# LLM Loader

## Overview
The LLM Loader is a Python project designed to facilitate the loading of large language models (LLMs) and convert them into JSONL format. This project provides a structured approach to handle model loading, validation, and conversion, making it easier for developers to work with LLMs.

## Project Structure
```
llm-loader
├── src
│   ├── main.py          # Entry point of the application
│   ├── loader           # Module for loading models
│   │   └── __init__.py
│   ├── converter        # Module for converting models to JSONL
│   │   └── __init__.py
│   ├── utils            # Module for utility functions
│   │   └── __init__.py
│   └── schemas          # Module for type definitions
│       └── __init__.py
├── requirements.txt     # Project dependencies
└── README.md            # Project documentation
```

## Installation
To install the required dependencies, run the following command:

```
pip install -r requirements.txt
```

## Usage

Run `main.py` from the `llm-loader` directory (or set `PYTHONPATH=src` when running from `src`).

**Export dictionary for language/MDF pipeline (recommended):**

```
python src/main.py --model-path <path_or_model_id> --dictionary-out <path/to/dict.json>
```

- `--model-path`: A HuggingFace model id (e.g. `gpt2`) or a directory path containing `vocab.jsonl` (from a prior serialization).
- `--dictionary-out`: Write dictionary JSON in the format expected by the `language/` MDF builder (senses + relations).
- Optional: `--dictionary-top-k N` — if embeddings are available, add `see_also` relations from top-N similar tokens (default 0).

**Legacy JSONL conversion:**

```
python src/main.py --model-path <path> --output-path <output.jsonl>
```

### Creating a dictionary from an LLM and building .mdf

1. **Produce dictionary JSON** from an LLM's vocabulary:
   ```bash
   cd llm-loader
   python src/main.py --model-path gpt2 --dictionary-out ../data/llm_vocab_dict.json
   ```
   Or from an existing serialized vocab (directory with `vocab.jsonl`):
   ```bash
   python src/main.py --model-path ./serialized_output --dictionary-out ../data/llm_vocab_dict.json
   ```

2. **Build the .mdf file** using the language pipeline (from the `language` folder):
   ```bash
   cd ..
   python main.py build --input data/llm_vocab_dict.json --output out.dict.mdf
   python main.py demo --mdf out.dict.mdf
   ```

The resulting dictionary is grounded in the LLM's vocabulary and can be used with the plane for context narrowing and lookup.

## Features
- **Model Loading**: Load large language models from various sources.
- **Model Validation**: Ensure the integrity and compatibility of the loaded models.
- **JSONL Conversion**: Convert loaded models into JSONL format for easier processing and storage.
- **Error Handling**: Robust error handling and logging throughout the loading and conversion process.

## Contributing
Contributions are welcome! Please feel free to submit a pull request or open an issue for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for more details.

# Test Ollama client and gpt2 vs Ollama comparison. Skips if Ollama/transformers unavailable.
# Run from language/: python -m pytest tests/test_ollama_comparison.py -v -s

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdf.writer import MDFWriter


def _build_sample_mdf_path():
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    fd, path = tempfile.mkstemp(suffix=".mdf")
    import os
    os.close(fd)
    MDFWriter(data["senses"], data["relations"]).write(path)
    return path


class TestOllamaCall(unittest.TestCase):
    """Test Ollama API call; skip if Ollama not running."""

    def test_ollama_returns_non_empty_when_available(self):
        from scripts.llm_backends import call_ollama
        result = call_ollama("Say hello in one word.", max_tokens=10)
        if result is None:
            self.skipTest("Ollama not running or unreachable")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0, "Ollama response should be non-empty")


class TestCompareOllamaGpt2Output(unittest.TestCase):
    """Test that compare_ollama_gpt2.run() produces output containing Plane and at least one LLM backend."""

    def test_comparison_output_contains_plane_and_backend(self):
        from scripts.compare_ollama_gpt2 import run
        mdf_path = _build_sample_mdf_path()
        try:
            success, output_text, error = run(
                Path(mdf_path),
                out_path=None,
                ollama_model="llama3.2",
                no_gpt2=False,
                no_ollama=False,
            )
            self.assertTrue(success, error or "run() failed")
            self.assertIn("Plane", output_text, "Output should mention Plane")
            self.assertTrue(
                "gpt2" in output_text or "Ollama" in output_text,
                "Output should contain at least one of gpt2 or Ollama",
            )
        finally:
            Path(mdf_path).unlink(missing_ok=True)

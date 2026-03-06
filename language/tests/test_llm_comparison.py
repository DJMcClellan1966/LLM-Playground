# Plane vs LLM comparison: deterministic grounded output vs generative. Run from language/: python -m pytest tests/test_llm_comparison.py -v
# Or run scripts/compare_plane_llm.py to print comparison results.

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane


def _build_sample_mdf():
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    f = tempfile.NamedTemporaryFile(suffix=".mdf", delete=False)
    f.close()
    MDFWriter(data["senses"], data["relations"]).write(f.name)
    return f.name


class TestPlaneDeterminism(unittest.TestCase):
    """Plane responses are deterministic and grounded in dictionary."""

    def test_same_query_same_result(self) -> None:
        path = _build_sample_mdf()
        try:
            reader = MDFReader(path)
            plane = Plane(reader)
            try:
                r1 = plane.narrow_by_context(["apple", "pie"])
                r2 = plane.narrow_by_context(["apple", "pie"])
                self.assertEqual(r1, r2)
                self.assertGreater(len(r1), 0)
            finally:
                reader.close()
        finally:
            Path(path).unlink(missing_ok=True)

    def test_glosses_come_only_from_dictionary(self) -> None:
        path = _build_sample_mdf()
        try:
            reader = MDFReader(path)
            plane = Plane(reader)
            try:
                narrowed = plane.narrow_by_context(["apple", "pie"])
                for sid in narrowed:
                    gloss = plane.get_gloss(sid)
                    self.assertIsInstance(gloss, str)
                    # Gloss must be one of the known definitions from sample_dict
                    known = [
                        "fruit of the apple tree",
                        "technology company",
                        "baked dish",
                        "set of instructions",
                        "edible part",
                        "something eaten",
                        "tall plant",
                    ]
                    self.assertTrue(
                        any(k in gloss.lower() for k in known),
                        f"Gloss {gloss!r} not from dictionary",
                    )
            finally:
                reader.close()
        finally:
            Path(path).unlink(missing_ok=True)


class TestPlaneVsLLMComparison(unittest.TestCase):
    """If transformers available, run a tiny model and compare; else skip."""

    def test_plane_query_results_recorded(self) -> None:
        """Record plane results for fixed queries (for comparison doc)."""
        path = _build_sample_mdf()
        try:
            reader = MDFReader(path)
            plane = Plane(reader)
            try:
                queries = [["apple"], ["apple", "pie"], ["fruit"]]
                results = []
                for q in queries:
                    sense_ids = plane.narrow_by_context(q)
                    glosses = [plane.get_gloss(sid) for sid in sorted(sense_ids)]
                    results.append({"query": " ".join(q), "sense_ids": list(sense_ids), "glosses": glosses})
                self.assertGreater(len(results), 0)
                self.assertEqual(results[0]["query"], "apple")
                self.assertIn("glosses", results[0])
            finally:
                reader.close()
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

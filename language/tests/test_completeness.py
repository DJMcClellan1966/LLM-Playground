# Completeness: all POS, all relation types, unicode. Run from language/: python -m pytest tests/test_completeness.py -v

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from mdf.constants import POS_IDS_INV, RELATION_TYPE_IDS_INV
from plane.plane import Plane


class TestCompleteness(unittest.TestCase):
    """All relation types, all POS, unicode round-trip."""

    def test_all_pos_codes_roundtrip(self) -> None:
        senses = [
            {"id": i, "word_form": f"w{i}", "pos": pos, "gloss": f"g{i}"}
            for i, pos in enumerate(["n", "v", "a", "r", "other"])
        ]
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(senses, []).write(f.name)
            reader = MDFReader(f.name)
            try:
                for i in range(5):
                    s = reader.get_sense(i)
                    self.assertIn(s["pos_id"], POS_IDS_INV)
                self.assertEqual(reader.num_senses, 5)
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_all_relation_types_roundtrip(self) -> None:
        # 2 senses per relation type to have a valid (a,b) pair
        sense_count = 12
        senses = [
            {"id": i, "word_form": f"w{i}", "pos": "n", "gloss": f"g{i}"}
            for i in range(sense_count)
        ]
        types = ["hypernym", "synonym", "used_with", "see_also", "antonym", "hyponym"]
        relations = []
        for i, rt in enumerate(types):
            a, b = i * 2, i * 2 + 1
            if b < sense_count:
                relations.append({"a": a, "type": rt, "b": b})
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(senses, relations).write(f.name)
            reader = MDFReader(f.name)
            try:
                for idx, rel in enumerate(relations):
                    r = reader.get_relation(idx)
                    self.assertIn(r["relation_type_id"], RELATION_TYPE_IDS_INV)
                self.assertEqual(reader.num_relations, len(relations))
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_unicode_in_word_form_and_gloss(self) -> None:
        senses = [
            {"id": 0, "word_form": "café", "pos": "n", "gloss": "coffee shop"},
            {"id": 1, "word_form": "naïve", "pos": "a", "gloss": "ingénue"},
        ]
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(senses, []).write(f.name)
            reader = MDFReader(f.name)
            try:
                self.assertEqual(reader.word_form_to_sense_ids("café"), [0])
                self.assertEqual(reader.word_form_to_sense_ids("naïve"), [1])
                s0 = reader.get_sense(0)
                self.assertEqual(reader.get_string(s0["gloss_string_id"]), "coffee shop")
                self.assertEqual(reader.get_string(s0["word_form_string_id"]), "café")
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_sample_dict_build_and_query_returns_expected_glosses(self) -> None:
        """Full pipeline: load sample_dict.json, build .mdf, query, assert known outputs."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            reader = MDFReader(f.name)
            try:
                plane = Plane(reader)
                single = plane.narrow_by_context(["apple"])
                self.assertGreater(len(single), 0)
                narrowed = plane.narrow_by_context(["apple", "pie"])
                self.assertGreater(len(narrowed), 0)
                glosses = [plane.get_gloss(sid) for sid in sorted(narrowed)]
                self.assertTrue(any("fruit" in g.lower() or "pastry" in g.lower() or "baked" in g.lower() for g in glosses))
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_golden_query_apple_pie_returns_expected_sense_ids(self) -> None:
        """Regression: query ['apple','pie'] on sample_dict must return sense IDs {0, 2}."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            reader = MDFReader(f.name)
            try:
                plane = Plane(reader)
                narrowed = plane.narrow_by_context(["apple", "pie"])
                self.assertEqual(narrowed, {0, 2}, "apple pie should narrow to apple (fruit) and pie (food)")
                ranked = plane.narrow_by_context_ranked(["apple", "pie"])
                self.assertIn(ranked[0], (0, 2), "first ranked sense should be 0 or 2")
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_golden_query_fruit_returns_sense_4(self) -> None:
        """Regression: query ['fruit'] on sample_dict must return sense ID 4."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            with MDFReader(f.name) as reader:
                plane = Plane(reader)
                narrowed = plane.narrow_by_context(["fruit"])
                self.assertEqual(len(narrowed), 1)
                self.assertIn(4, narrowed)
            Path(f.name).unlink(missing_ok=True)

    def test_path_apple_to_pie_returns_one_step(self) -> None:
        """Sample dict: sense 0 (apple) has used_with to sense 2 (pie); path(0, 2) returns one step."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            with MDFReader(f.name) as reader:
                plane = Plane(reader)
                steps = plane.path(0, 2)
                self.assertEqual(len(steps), 1, "path(0, 2) should be one step")
                self.assertEqual(steps[0][0], 0)
                self.assertEqual(steps[0][2], 2)
                self.assertEqual(steps[0][1], "used_with")
            Path(f.name).unlink(missing_ok=True)

    def test_relation_path_apple_pie_found(self) -> None:
        """relation_path('apple', 'pie') on sample dict should find a path."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            with MDFReader(f.name) as reader:
                plane = Plane(reader)
                rp = plane.relation_path("apple", "pie")
                self.assertTrue(rp.get("found"), "relation_path(apple, pie) should be found")
                self.assertIn("path_words", rp)
                self.assertGreaterEqual(len(rp["path_steps"]), 1)
            Path(f.name).unlink(missing_ok=True)

    def test_query_returns_confidence_and_source(self) -> None:
        """plane.query() result rows must include source and confidence."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            with MDFReader(f.name) as reader:
                plane = Plane(reader)
                results = plane.query(["apple", "pie"], top_k=5)
                self.assertGreater(len(results), 0)
                for r in results:
                    self.assertEqual(r.get("source"), "dictionary")
                    self.assertIn(r.get("confidence"), ("high", "medium", "low"))
            Path(f.name).unlink(missing_ok=True)

    def test_gloss_retriever_returns_results(self) -> None:
        """GlossRetriever.get_grounding_context() returns list of (sense_id, gloss) for query words."""
        data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
        if not data_path.is_file():
            self.skipTest("data/sample_dict.json not found")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            with MDFReader(f.name) as reader:
                from plane.gloss_retriever import GlossRetriever
                retriever = GlossRetriever(reader)
                pairs = retriever.get_grounding_context(["apple", "pie"], top_k=5)
                self.assertGreater(len(pairs), 0)
                for sid, gloss in pairs:
                    self.assertIsInstance(sid, int)
                    self.assertIsInstance(gloss, str)
            Path(f.name).unlink(missing_ok=True)

    def test_detect_intent_compare(self) -> None:
        """Intent: 'compare apple and pie' -> compare, [apple, pie]."""
        from plane.query_intent import detect_intent
        intent, words = detect_intent("compare apple and pie")
        self.assertEqual(intent, "compare")
        self.assertIn("apple", words)
        self.assertIn("pie", words)


if __name__ == "__main__":
    unittest.main(verbosity=2)

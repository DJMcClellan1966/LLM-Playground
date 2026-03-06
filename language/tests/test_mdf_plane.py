# Tests for MDF writer/reader and Plane. Run from language/: python -m pytest tests/ -v
# Or: python tests/test_mdf_plane.py

import json
import sys
import tempfile
import unittest
from pathlib import Path

# Run from language/ so mdf and plane are on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane


def _minimal_data():
    return {
        "senses": [
            {"id": 0, "word_form": "apple", "pos": "n", "gloss": "fruit"},
            {"id": 1, "word_form": "pie", "pos": "n", "gloss": "baked dish"},
            {"id": 2, "word_form": "fruit", "pos": "n", "gloss": "edible plant part"},
        ],
        "relations": [
            {"a": 0, "type": "used_with", "b": 1},
            {"a": 0, "type": "hyponym", "b": 2},
        ],
    }


class TestMDFWriterReader(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.NamedTemporaryFile(suffix=".mdf", delete=False)
        self.tmp.close()
        self.mdf_path = self.tmp.name

    def tearDown(self) -> None:
        Path(self.mdf_path).unlink(missing_ok=True)

    def test_write_and_read(self) -> None:
        data = _minimal_data()
        writer = MDFWriter(data["senses"], data["relations"])
        writer.write(self.mdf_path)
        reader = MDFReader(self.mdf_path)
        try:
            self.assertEqual(reader.num_senses, 3)
            self.assertEqual(reader.num_relations, 2)
            sense0 = reader.get_sense(0)
            self.assertEqual(sense0["sense_id"], 0)
            self.assertIn("gloss_string_id", sense0)
            word = reader.get_string(sense0["word_form_string_id"])
            self.assertEqual(word, "apple")
            gloss = reader.get_string(sense0["gloss_string_id"])
            self.assertEqual(gloss, "fruit")
            ids = reader.word_form_to_sense_ids("apple")
            self.assertEqual(ids, [0])
        finally:
            reader.close()

    def test_relations(self) -> None:
        data = _minimal_data()
        MDFWriter(data["senses"], data["relations"]).write(self.mdf_path)
        reader = MDFReader(self.mdf_path)
        try:
            rel0 = reader.get_relation(0)
            self.assertEqual(rel0["sense_id_a"], 0)
            self.assertEqual(rel0["sense_id_b"], 1)
        finally:
            reader.close()


class TestPlane(unittest.TestCase):
    def setUp(self) -> None:
        data = _minimal_data()
        self.tmp = tempfile.NamedTemporaryFile(suffix=".mdf", delete=False)
        self.tmp.close()
        MDFWriter(data["senses"], data["relations"]).write(self.tmp.name)
        self.reader = MDFReader(self.tmp.name)

    def tearDown(self) -> None:
        self.reader.close()
        Path(self.tmp.name).unlink(missing_ok=True)

    def test_word_form_to_sense_ids(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.word_form_to_sense_ids("apple"), [0])
        self.assertEqual(plane.word_form_to_sense_ids("pie"), [1])
        self.assertEqual(plane.word_form_to_sense_ids("fruit"), [2])
        self.assertEqual(plane.word_form_to_sense_ids("unknown"), [])

    def test_get_gloss(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.get_gloss(0), "fruit")
        self.assertEqual(plane.get_gloss(1), "baked dish")
        self.assertEqual(plane.get_gloss(99), "")

    def test_relations_from(self) -> None:
        plane = Plane(self.reader)
        rels = plane.relations_from(0)
        self.assertGreaterEqual(len(rels), 2)
        targets = {r[1] for r in rels}
        self.assertIn(1, targets)
        self.assertIn(2, targets)

    def test_narrow_by_context_single_word(self) -> None:
        plane = Plane(self.reader)
        out = plane.narrow_by_context(["apple"])
        self.assertEqual(out, {0})

    def test_narrow_by_context_two_related_words(self) -> None:
        plane = Plane(self.reader)
        out = plane.narrow_by_context(["apple", "pie"])
        self.assertIn(0, out)
        self.assertIn(1, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)

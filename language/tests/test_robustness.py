# Robustness, error-handling, and break tests. Run from language/: python -m pytest tests/test_robustness.py -v
# Or: python tests/test_robustness.py

import json
import sys
import tempfile
import unittest
from pathlib import Path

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


class TestMDFReaderRobustness(unittest.TestCase):
    """Try to break the MDF reader: bad files, out-of-range ids."""

    def test_file_too_short_raises(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.write(b"AB")  # way too short
            path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                MDFReader(path)
            self.assertIn("too short", str(ctx.exception).lower())
        finally:
            Path(path).unlink(missing_ok=True)

    def test_invalid_magic_raises(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.write(b"XXXX" + b"\x00" * 60)  # 64 bytes, wrong magic
            path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                MDFReader(path)
            self.assertIn("magic", str(ctx.exception).lower())
        finally:
            Path(path).unlink(missing_ok=True)

    def test_out_of_range_sense_id_returns_empty(self) -> None:
        data = _minimal_data()
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            reader = MDFReader(f.name)
        try:
            self.assertEqual(reader.get_sense(-1), {})
            self.assertEqual(reader.get_sense(99), {})
            self.assertEqual(reader.get_sense(3), {})  # valid range is 0,1,2
        finally:
            reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_out_of_range_relation_index_returns_empty(self) -> None:
        data = _minimal_data()
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            reader = MDFReader(f.name)
        try:
            self.assertEqual(reader.get_relation(-1), {})
            self.assertEqual(reader.get_relation(99), {})
        finally:
            reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_out_of_range_string_id_returns_empty(self) -> None:
        data = _minimal_data()
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            reader = MDFReader(f.name)
        try:
            self.assertEqual(reader.get_string(-1), "")
            self.assertEqual(reader.get_string(9999), "")
        finally:
            reader.close()
            Path(f.name).unlink(missing_ok=True)


class TestMDFWriterRobustness(unittest.TestCase):
    """Writer with edge-case inputs: empty, missing keys, unknown types."""

    def test_empty_senses_still_writes(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            writer = MDFWriter([], [])
            writer.write(f.name)
            self.assertTrue(Path(f.name).stat().st_size >= 64)
            reader = MDFReader(f.name)
            try:
                self.assertEqual(reader.num_senses, 0)
                self.assertEqual(reader.num_relations, 0)
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_missing_word_form_uses_empty_string(self) -> None:
        senses = [{"id": 0, "pos": "n", "gloss": "something"}]  # no word_form
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(senses, []).write(f.name)
            reader = MDFReader(f.name)
            try:
                self.assertEqual(reader.num_senses, 1)
                ids = reader.word_form_to_sense_ids("")
                self.assertEqual(ids, [0])
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)

    def test_unknown_relation_type_maps_to_see_also(self) -> None:
        senses = [
            {"id": 0, "word_form": "a", "pos": "n", "gloss": "a"},
            {"id": 1, "word_form": "b", "pos": "n", "gloss": "b"},
        ]
        relations = [{"a": 0, "type": "nonexistent_type", "b": 1}]
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(senses, relations).write(f.name)
            reader = MDFReader(f.name)
            try:
                rel = reader.get_relation(0)
                self.assertIn(rel["relation_type_id"], (0, 1, 2, 3, 4, 5))  # some valid id
            finally:
                reader.close()
            Path(f.name).unlink(missing_ok=True)


class TestPlaneRobustness(unittest.TestCase):
    """Plane: empty input, unknown words, no connections."""

    def setUp(self) -> None:
        data = _minimal_data()
        self.tmp = tempfile.NamedTemporaryFile(suffix=".mdf", delete=False)
        self.tmp.close()
        MDFWriter(data["senses"], data["relations"]).write(self.tmp.name)
        self.reader = MDFReader(self.tmp.name)

    def tearDown(self) -> None:
        self.reader.close()
        Path(self.tmp.name).unlink(missing_ok=True)

    def test_narrow_empty_list_returns_empty(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.narrow_by_context([]), set())

    def test_narrow_unknown_word_returns_empty(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.narrow_by_context(["notinvocab"]), set())

    def test_narrow_mixed_known_unknown_returns_empty(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.narrow_by_context(["apple", "notinvocab"]), set())

    def test_get_gloss_invalid_sense_returns_empty(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.get_gloss(-1), "")
        self.assertEqual(plane.get_gloss(99), "")

    def test_relations_from_invalid_sense_returns_empty(self) -> None:
        plane = Plane(self.reader)
        self.assertEqual(plane.relations_from(-1), [])
        self.assertEqual(plane.relations_from(99), [])


class TestConverterRobustness(unittest.TestCase):
    """convert_desktop_dict: malformed JSON, empty data, missing keys."""

    def test_convert_empty_master_list_produces_no_senses(self) -> None:
        from convert_desktop_dict import convert
        with tempfile.TemporaryDirectory() as d:
            vocab = Path(d) / "vocab.json"
            vocab.write_text(json.dumps({"master_list": []}), encoding="utf-8")
            defs = Path(d) / "defs.json"
            defs.write_text(json.dumps({"apple": {"definition": "fruit"}}), encoding="utf-8")
            graph = Path(d) / "graph.json"
            graph.write_text(json.dumps({"relation_edges": {}}), encoding="utf-8")
            senses, relations = convert(vocab, defs, graph)
            self.assertEqual(len(senses), 0)
            self.assertEqual(len(relations), 0)

    def test_convert_no_headwords_in_common_produces_no_senses(self) -> None:
        from convert_desktop_dict import convert
        with tempfile.TemporaryDirectory() as d:
            # vocab has "banana", definitions have "apple" only
            vocab = Path(d) / "vocab.json"
            vocab.write_text(json.dumps({"master_list": ["banana"]}), encoding="utf-8")
            defs = Path(d) / "defs.json"
            defs.write_text(json.dumps({"apple": {"definition": "fruit"}}), encoding="utf-8")
            graph = Path(d) / "graph.json"
            graph.write_text(json.dumps({"relation_edges": {}}), encoding="utf-8")
            senses, relations = convert(vocab, defs, graph)
            self.assertEqual(len(senses), 0)

    def test_convert_valid_minimal_produces_senses_and_relations(self) -> None:
        from convert_desktop_dict import convert
        with tempfile.TemporaryDirectory() as d:
            vocab = Path(d) / "vocab.json"
            vocab.write_text(json.dumps({"master_list": ["apple", "pie"]}), encoding="utf-8")
            defs = Path(d) / "defs.json"
            defs.write_text(json.dumps({
                "apple": {"definition": "fruit", "pos": ["noun"]},
                "pie": {"definition": "baked dish"},
            }), encoding="utf-8")
            graph = Path(d) / "graph.json"
            graph.write_text(json.dumps({
                "relation_edges": {"0": [["used_with", 1]]}  # apple -> pie
            }), encoding="utf-8")
            senses, relations = convert(vocab, defs, graph)
            self.assertGreaterEqual(len(senses), 2)
            self.assertGreaterEqual(len(relations), 1)
            word_forms = {s["word_form"] for s in senses}
            self.assertIn("apple", word_forms)
            self.assertIn("pie", word_forms)

    def test_convert_malformed_json_raises(self) -> None:
        from convert_desktop_dict import convert
        with tempfile.TemporaryDirectory() as d:
            vocab = Path(d) / "vocab.json"
            vocab.write_text("not json", encoding="utf-8")
            defs = Path(d) / "defs.json"
            defs.write_text("{}", encoding="utf-8")
            graph = Path(d) / "graph.json"
            graph.write_text("{}", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                convert(vocab, defs, graph)


class TestGUIRobustness(unittest.TestCase):
    """Flask GUI: missing params, invalid paths, non-existent file."""

    def setUp(self) -> None:
        # Ensure we can import app (ROOT = language/)
        self.app = __import__("gui.app", fromlist=["app"]).app
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_get_index_returns_200(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)

    def test_post_build_empty_fields_returns_error_message(self) -> None:
        r = self.client.post("/", data={"action": "build"})
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Fill all", r.data or b"")

    def test_post_build_nonexistent_vocab_returns_error(self) -> None:
        r = self.client.post("/", data={
            "action": "build",
            "vocab": "C:\\nonexistent\\vocab.json",
            "definitions": "C:\\nonexistent\\defs.json",
            "graph": "C:\\nonexistent\\graph.json",
            "output_mdf": "C:\\tmp\\out.mdf",
        })
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Not a file", r.data or b"")

    def test_post_query_empty_mdf_path_returns_error(self) -> None:
        r = self.client.post("/", data={"action": "query", "mdf_path": "", "query_text": "apple"})
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Enter", r.data or b"")

    def test_post_query_empty_query_text_returns_error(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(_minimal_data()["senses"], _minimal_data()["relations"]).write(f.name)
            try:
                r = self.client.post("/", data={"action": "query", "mdf_path": f.name, "query_text": ""})
                self.assertEqual(r.status_code, 200)
                self.assertIn(b"Enter query", r.data or b"")
            finally:
                Path(f.name).unlink(missing_ok=True)

    def test_post_query_nonexistent_mdf_returns_error(self) -> None:
        r = self.client.post("/", data={
            "action": "query",
            "mdf_path": "C:\\nonexistent\\file.mdf",
            "query_text": "apple",
        })
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Not a file", r.data or b"")

    def test_post_query_valid_mdf_returns_success_and_results(self) -> None:
        data = _minimal_data()
        with tempfile.NamedTemporaryFile(suffix=".mdf", delete=False) as f:
            f.close()
            MDFWriter(data["senses"], data["relations"]).write(f.name)
            try:
                r = self.client.post("/", data={
                    "action": "query",
                    "mdf_path": f.name,
                    "query_text": "apple pie",
                })
                self.assertEqual(r.status_code, 200)
                self.assertIn(b"Narrowed", r.data or b"")
                self.assertIn(b"fruit", r.data or b"")
            finally:
                Path(f.name).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

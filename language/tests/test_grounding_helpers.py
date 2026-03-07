# Test all 3 grounding helpers (Plane, Matrix, Baseline) and report best to worst.
# Run from language/: python -m pytest tests/test_grounding_helpers.py -v -s

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mdf.reader import MDFReader
from mdf.writer import MDFWriter
from plane.plane import Plane
from plane.matrix_retriever import MatrixRetriever
from scripts.grounding_utils import get_plane_grounding_context


QUERIES = [
    ["apple"],
    ["apple", "pie"],
    ["fruit"],
    ["recipe"],
]
TOP_K = 5


def _build_sample_mdf():
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dict.json"
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    f = tempfile.NamedTemporaryFile(suffix=".mdf", delete=False)
    f.close()
    MDFWriter(data["senses"], data["relations"]).write(f.name)
    return f.name


def _baseline_grounding_context(reader, word_list: list, top_k: int = 5) -> list[tuple[int, str]]:
    """Baseline: union of all senses for each query word, first top_k by sense_id. No relation filtering."""
    seen: set[int] = set()
    out: list[tuple[int, str]] = []
    for w in word_list:
        for sid in sorted(reader.word_form_to_sense_ids(w)):
            if sid in seen:
                continue
            seen.add(sid)
            sense = reader.get_sense(sid)
            gloss = reader.get_string(sense["gloss_string_id"]) if sense else ""
            out.append((sid, gloss))
            if len(out) >= top_k:
                return out
    return out


def _score_relevance(reader, word_list: list, pairs: list[tuple[int, str]]) -> float:
    """Score 0..1: for multi-word queries, fraction of returned senses that are relation-connected to another query word."""
    if len(word_list) <= 1 or not pairs:
        return 1.0
    plane = Plane(reader)
    connected = plane.narrow_by_context(word_list)
    if not connected:
        return 0.0
    returned_sids = {sid for sid, _ in pairs}
    hits = sum(1 for sid in returned_sids if sid in connected)
    return hits / len(returned_sids) if returned_sids else 0.0


class TestGroundingHelpers(unittest.TestCase):
    """Run Plane, Matrix, and Baseline grounding on same queries; assert all return valid results."""

    def test_all_three_grounding_helpers_return_results(self) -> None:
        path = _build_sample_mdf()
        try:
            with MDFReader(path) as reader:
                plane = Plane(reader)
                matrix_retriever = MatrixRetriever(reader)
                for q in QUERIES:
                    plane_pairs = get_plane_grounding_context(reader, q, top_k=TOP_K)
                    matrix_pairs = matrix_retriever.get_grounding_context(q, top_k=TOP_K)
                    baseline_pairs = _baseline_grounding_context(reader, q, top_k=TOP_K)
                    self.assertGreater(len(plane_pairs), 0, f"Plane empty for {q}")
                    self.assertGreater(len(matrix_pairs), 0, f"Matrix empty for {q}")
                    self.assertGreater(len(baseline_pairs), 0, f"Baseline empty for {q}")
                    for sid, gloss in plane_pairs + matrix_pairs + baseline_pairs:
                        self.assertIsInstance(sid, int)
                        self.assertIsInstance(gloss, str)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_grounding_ranking_best_to_worst(self) -> None:
        """Run all 3 grounding types, score by relevance and speed, report best to worst."""
        path = _build_sample_mdf()
        try:
            with MDFReader(path) as reader:
                matrix_retriever = MatrixRetriever(reader)
                results = []
                for name, get_context in [
                    ("Plane", lambda q: get_plane_grounding_context(reader, q, top_k=TOP_K)),
                    ("Matrix", lambda q: matrix_retriever.get_grounding_context(q, top_k=TOP_K)),
                    ("Baseline", lambda q: _baseline_grounding_context(reader, q, top_k=TOP_K)),
                ]:
                    total_relevance = 0.0
                    total_time = 0.0
                    for q in QUERIES:
                        t0 = time.perf_counter()
                        pairs = get_context(q)
                        total_time += time.perf_counter() - t0
                        total_relevance += _score_relevance(reader, q, pairs)
                    avg_relevance = total_relevance / len(QUERIES) if QUERIES else 0
                    results.append((name, avg_relevance, total_time))
                # Rank: best = high relevance, then fast (lower time)
                results.sort(key=lambda x: (-x[1], x[2]))
                self.assertGreaterEqual(results[0][1], 0, "Best should have non-negative relevance")
                # Print report (visible with pytest -s)
                print("\n=== Grounding helpers: best to worst ===")
                for i, (name, rel, t) in enumerate(results, 1):
                    print(f"  {i}. {name}: relevance={rel:.2f}, time={t*1000:.2f}ms")
                print()
        finally:
            Path(path).unlink(missing_ok=True)

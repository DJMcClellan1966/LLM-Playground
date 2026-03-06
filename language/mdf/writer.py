# MDF writer: build in-memory structures and write binary .mdf file.

import struct
from pathlib import Path
from typing import Any

from .constants import (
    HEADER_SIZE,
    MDF_MAGIC,
    MDF_VERSION,
    POS_IDS,
    RELATION_STRIDE,
    RELATION_TYPE_IDS,
    SENSE_STRIDE,
)


def _normalize_pos(pos: str) -> int:
    p = pos.lower() if isinstance(pos, str) else "other"
    return POS_IDS.get(p, POS_IDS["other"])


def _normalize_relation_type(rt: str) -> int:
    r = rt.lower() if isinstance(rt, str) else "see_also"
    return RELATION_TYPE_IDS.get(r, RELATION_TYPE_IDS["see_also"])


class MDFWriter:
    """Build and write a single .mdf file from senses and relations."""

    def __init__(self, senses: list[dict[str, Any]], relations: list[dict[str, Any]]) -> None:
        self.senses = list(senses)
        self.relations = list(relations)
        self._string_list: list[str] = []
        self._string_to_id: dict[str, int] = {}

    def _string_id(self, s: str) -> int:
        if s not in self._string_to_id:
            idx = len(self._string_list)
            self._string_list.append(s)
            self._string_to_id[s] = idx
        return self._string_to_id[s]

    def _build_string_table(self) -> bytes:
        out = bytearray()
        for s in self._string_list:
            data = s.encode("utf-8")
            out += struct.pack("<I", len(data))
            out += data
        return bytes(out)

    def _build_sense_and_relation_tables(self) -> tuple[bytes, bytes]:
        # Sort relations by sense_id_a so relation_start_index / relation_count are correct
        rels_by_a: dict[int, list[tuple[int, int, int]]] = {}
        for r in self.relations:
            a = int(r["a"])
            b = int(r["b"])
            rt = _normalize_relation_type(r.get("type", "see_also"))
            rels_by_a.setdefault(a, []).append((rt, b))

        # Global relation list: all from sense 0, then 1, ...
        global_relations: list[tuple[int, int, int]] = []
        for sense_id in range(len(self.senses)):
            rels = rels_by_a.get(sense_id, [])
            for rt, b in rels:
                global_relations.append((sense_id, rt, b))

        relation_start_index: dict[int, int] = {}
        relation_count: dict[int, int] = {}
        idx = 0
        for sense_id in range(len(self.senses)):
            relation_start_index[sense_id] = idx
            count = len(rels_by_a.get(sense_id, []))
            relation_count[sense_id] = count
            idx += count

        sense_blob = bytearray()
        for i, sense in enumerate(self.senses):
            word_form = sense.get("word_form", "")
            gloss = sense.get("gloss", "")
            pos = _normalize_pos(sense.get("pos", "other"))
            wid = self._string_id(word_form)
            gid = self._string_id(gloss)
            start = relation_start_index.get(i, 0)
            count = relation_count.get(i, 0)
            sense_blob += struct.pack(
                "<IIBxxxIII",
                i,
                wid,
                pos,
                gid,
                start,
                count,
            )
        assert len(sense_blob) == len(self.senses) * SENSE_STRIDE

        relation_blob = bytearray()
        for a, rt, b in global_relations:
            relation_blob += struct.pack("<IHxxI", a, rt, b)
        assert len(relation_blob) == len(global_relations) * RELATION_STRIDE

        return bytes(sense_blob), bytes(relation_blob)

    def write(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Assign string ids by iterating senses (and relations if they had string types)
        for s in self.senses:
            self._string_id(s.get("word_form", ""))
            self._string_id(s.get("gloss", ""))

        string_table = self._build_string_table()
        sense_table, relation_table = self._build_sense_and_relation_tables()

        num_senses = len(self.senses)
        num_relations = len(relation_table) // RELATION_STRIDE
        num_strings = len(self._string_list)

        offset_string = HEADER_SIZE
        offset_sense = offset_string + len(string_table)
        offset_relation = offset_sense + len(sense_table)

        header = bytearray(HEADER_SIZE)
        struct.pack_into("<4sHH", header, 0, MDF_MAGIC, MDF_VERSION, 0)
        struct.pack_into("<III", header, 8, num_senses, num_relations, num_strings)
        struct.pack_into("<III", header, 20, offset_string, offset_sense, offset_relation)
        # 32-64: padding (already zero)

        with open(path, "wb") as f:
            f.write(header)
            f.write(string_table)
            f.write(sense_table)
            f.write(relation_table)

# MDF reader: open .mdf file, mmap, expose get_sense, get_relation, get_string; build word_form -> sense_ids index.

import mmap
import struct
from pathlib import Path
from typing import Any

from .constants import (
    HEADER_SIZE,
    MDF_MAGIC,
    MDF_VERSION,
    RELATION_STRIDE,
    SENSE_STRIDE,
)


class MDFReader:
    """Read an .mdf file; support mmap and in-memory access to senses, relations, strings."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._mm: mmap.mmap | None = None
        self._data: bytes = b""
        self._use_mmap = True
        try:
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except OSError:
            self._use_mmap = False
            self._data = self._file.read()

        raw = self._mm if self._mm is not None else self._data
        if len(raw) < HEADER_SIZE:
            raise ValueError(f"MDF file too short: {self.path}")

        magic = raw[:4]
        if magic != MDF_MAGIC:
            raise ValueError(f"Invalid MDF magic: expected {MDF_MAGIC!r}, got {magic!r}")
        version = struct.unpack_from("<H", raw, 4)[0]
        if version != MDF_VERSION:
            raise ValueError(f"Unsupported MDF version: {version}")

        self.num_senses = struct.unpack_from("<I", raw, 8)[0]
        self.num_relations = struct.unpack_from("<I", raw, 12)[0]
        self.num_strings = struct.unpack_from("<I", raw, 16)[0]
        self.offset_string_table = struct.unpack_from("<I", raw, 20)[0]
        self.offset_sense_table = struct.unpack_from("<I", raw, 24)[0]
        self.offset_relation_table = struct.unpack_from("<I", raw, 28)[0]

        self._raw = raw
        self._string_offsets: list[int] = []  # string_id -> byte offset in string table
        self._word_form_to_sense_ids: dict[str, list[int]] = {}
        self._build_string_index()
        self._build_word_form_index()

    def _build_string_index(self) -> None:
        """Scan string table to get start offset for each string (by id)."""
        raw = self._raw
        pos = self.offset_string_table
        end = self.offset_sense_table
        self._string_offsets = []
        while pos < end and len(self._string_offsets) < self.num_strings:
            self._string_offsets.append(pos)
            if pos + 4 > len(raw):
                break
            length = struct.unpack_from("<I", raw, pos)[0]
            pos += 4 + length
        while len(self._string_offsets) < self.num_strings:
            self._string_offsets.append(pos)

    def _build_word_form_index(self) -> None:
        """Scan sense table to build word_form -> list(sense_id)."""
        raw = self._raw
        base = self.offset_sense_table
        for i in range(self.num_senses):
            offset = base + i * SENSE_STRIDE
            sense_id = struct.unpack_from("<I", raw, offset)[0]
            word_form_string_id = struct.unpack_from("<I", raw, offset + 4)[0]
            word = self.get_string(word_form_string_id)
            self._word_form_to_sense_ids.setdefault(word, []).append(sense_id)

    def _slice(self, start: int, length: int) -> bytes:
        if self._mm is not None:
            return self._mm[start : start + length]
        return self._data[start : start + length]

    def get_string(self, string_id: int) -> str:
        if string_id < 0 or string_id >= len(self._string_offsets):
            return ""
        pos = self._string_offsets[string_id]
        raw = self._raw
        length = struct.unpack_from("<I", raw, pos)[0]
        data = self._slice(pos + 4, length)
        return data.decode("utf-8", errors="replace")

    def get_sense(self, sense_id: int) -> dict[str, Any]:
        if sense_id < 0 or sense_id >= self.num_senses:
            return {}
        base = self.offset_sense_table + sense_id * SENSE_STRIDE
        raw = self._raw
        sense_id_val, word_form_string_id, pos_id, gloss_string_id, relation_start_index, relation_count = (
            struct.unpack_from("<IIBxxxIII", raw, base)
        )
        return {
            "sense_id": sense_id_val,
            "word_form_string_id": word_form_string_id,
            "pos_id": pos_id,
            "gloss_string_id": gloss_string_id,
            "relation_start_index": relation_start_index,
            "relation_count": relation_count,
        }

    def get_relation(self, relation_index: int) -> dict[str, Any]:
        if relation_index < 0 or relation_index >= self.num_relations:
            return {}
        base = self.offset_relation_table + relation_index * RELATION_STRIDE
        raw = self._raw
        if base + RELATION_STRIDE > len(raw):
            return {}
        sense_id_a, relation_type_id, sense_id_b = struct.unpack_from("<IHxxI", raw, base)
        return {
            "sense_id_a": sense_id_a,
            "relation_type_id": relation_type_id,
            "sense_id_b": sense_id_b,
        }

    def word_form_to_sense_ids(self, word_form: str) -> list[int]:
        """Return list of sense ids that have this word form."""
        return list(self._word_form_to_sense_ids.get(word_form.strip().lower(), []))

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        self._file.close()

    def __enter__(self) -> "MDFReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

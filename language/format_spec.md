# MDF binary format specification

All multi-byte integers are **little-endian**.

## Header (64 bytes)

| Offset | Size | Field |
|--------|------|--------|
| 0 | 4 | Magic `b'MDF\0'` |
| 4 | 2 | Version (e.g. 1) |
| 6 | 2 | Reserved |
| 8 | 4 | num_senses (uint32) |
| 12 | 4 | num_relations (uint32) |
| 16 | 4 | num_strings (uint32) |
| 20 | 4 | offset_string_table (uint32) |
| 24 | 4 | offset_sense_table (uint32) |
| 28 | 4 | offset_relation_table (uint32) |
| 32 | 32 | Padding to 64 bytes |

## String table (at offset_string_table)

Concatenated entries. For each string:
- 4 bytes: length in bytes (uint32)
- N bytes: UTF-8 encoded string

String id = 0-based index in order of appearance (first string = id 0).

## Sense table (at offset_sense_table)

Fixed stride **24 bytes** per sense. Stored in sense_id order (0, 1, 2, ...).

| Offset in record | Size | Field |
|-------------------|------|--------|
| 0 | 4 | sense_id (uint32) |
| 4 | 4 | word_form_string_id (uint32) |
| 8 | 1 | pos_id (uint8) |
| 9 | 3 | padding |
| 12 | 4 | gloss_string_id (uint32) |
| 16 | 4 | relation_start_index (uint32) — index into relation table |
| 20 | 4 | relation_count (uint32) |

## Relation table (at offset_relation_table)

Fixed stride **12 bytes** per relation. Stored so that all relations from sense 0 come first, then sense 1, etc. (sorted by sense_id_a).

| Offset in record | Size | Field |
|-------------------|------|--------|
| 0 | 4 | sense_id_a (uint32) |
| 4 | 2 | relation_type_id (uint16) |
| 6 | 2 | padding |
| 8 | 4 | sense_id_b (uint32) |

### Relation type ids

- 0 = hypernym
- 1 = synonym
- 2 = used_with
- 3 = see_also
- 4 = antonym
- 5 = hyponym

### POS ids

- 0 = noun (n)
- 1 = verb (v)
- 2 = adjective (a)
- 3 = adverb (r)
- 4 = other

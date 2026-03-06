# MDF format constants: magic, version, stride sizes, POS and relation type enums.

MDF_MAGIC = b"MDF\0"
MDF_VERSION = 1
HEADER_SIZE = 64

# Stride sizes in bytes
SENSE_STRIDE = 24
RELATION_STRIDE = 12

# POS (part-of-speech) id mapping: name -> id
POS_IDS = {
    "n": 0,   # noun
    "v": 1,   # verb
    "a": 2,   # adjective
    "r": 3,   # adverb
    "other": 4,
}
POS_IDS_INV = {v: k for k, v in POS_IDS.items()}

# Relation type id mapping: name -> id
RELATION_TYPE_IDS = {
    "hypernym": 0,
    "synonym": 1,
    "used_with": 2,
    "see_also": 3,
    "antonym": 4,
    "hyponym": 5,
}
RELATION_TYPE_IDS_INV = {v: k for k, v in RELATION_TYPE_IDS.items()}

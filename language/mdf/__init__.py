# Machine Dictionary Format: binary writer and reader for sense/relation dictionaries.

from .constants import MDF_MAGIC, MDF_VERSION, POS_IDS, RELATION_TYPE_IDS
from .reader import MDFReader
from .writer import MDFWriter

__all__ = [
    "MDF_MAGIC",
    "MDF_VERSION",
    "POS_IDS",
    "RELATION_TYPE_IDS",
    "MDFReader",
    "MDFWriter",
]

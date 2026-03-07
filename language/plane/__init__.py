# Plane: context-based sense narrowing over an MDF dictionary.

from .gloss_retriever import GlossRetriever
from .matrix_retriever import MatrixRetriever, format_context_for_llm
from .plane import Plane
from .query_intent import query_with_intent, detect_intent

__all__ = [
    "Plane",
    "MatrixRetriever",
    "GlossRetriever",
    "format_context_for_llm",
    "query_with_intent",
    "detect_intent",
]

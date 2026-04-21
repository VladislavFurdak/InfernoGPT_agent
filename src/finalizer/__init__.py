"""Finalizer package — assemble evidence-gated final answers.

Public API:
    finalize() — main entry point (routes based on intent + complexity)
    is_technical_query() — detect if query needs technical depth
    needs_code_execution() — detect if query needs code execution
    direct_finalize() — concise answers for FACT/DECISION/CLARIFY intents
"""

from src.finalizer.core import finalize
from src.finalizer.detection import is_technical_query, needs_code_execution
from src.finalizer.direct import direct_finalize

__all__ = ["finalize", "is_technical_query", "needs_code_execution", "direct_finalize"]

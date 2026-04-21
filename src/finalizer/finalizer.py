"""Backward-compatibility shim — imports re-exported from submodules.

This file exists so that old imports like
``from src.finalizer.finalizer import finalize`` keep working.
New code should import from the package directly:
``from src.finalizer import finalize``
"""

from src.finalizer.core import finalize  # noqa: F401
from src.finalizer.detection import (  # noqa: F401
    is_technical_query as _is_technical_query,
    needs_code_execution as _needs_code_execution,
)
from src.finalizer.common import enforce_evidence_gating as _enforce_evidence_gating  # noqa: F401
from src.finalizer.sectional import sectional_finalize as _sectional_finalize  # noqa: F401

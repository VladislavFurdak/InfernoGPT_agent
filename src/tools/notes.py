"""Notes read/write tools — scratchpad via filesystem artifacts."""

from __future__ import annotations

from typing import Any

from src.scratchpad.filesystem import ArtifactStore
from src.tools.registry import ToolResult

_store = ArtifactStore()


async def notes_write(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Write a note to the scratchpad.

    Requires 'run_id' in kwargs.
    """
    run_id = kwargs.get("run_id")
    if not run_id:
        return ToolResult(success=False, error="Missing run_id context")

    key = arguments.get("key", "")
    content = arguments.get("content", "")
    if not key or not content:
        return ToolResult(success=False, error="key and content are required")

    try:
        path = _store.write(run_id, key, content)
        return ToolResult(
            success=True,
            data={"key": key, "path": str(path), "size": len(content)},
        )
    except Exception as e:
        return ToolResult(success=False, error=f"Notes write failed: {e}")


async def notes_read(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Read a note from the scratchpad.

    Requires 'run_id' in kwargs.
    """
    run_id = kwargs.get("run_id")
    if not run_id:
        return ToolResult(success=False, error="Missing run_id context")

    key = arguments.get("key", "")
    if not key:
        return ToolResult(success=False, error="key is required")

    try:
        if key == "*":
            keys = _store.list_keys(run_id)
            return ToolResult(success=True, data={"keys": keys})

        content = _store.read(run_id, key)
        if content is None:
            return ToolResult(success=False, error=f"Note '{key}' not found")

        return ToolResult(success=True, data={"key": key, "content": content})
    except Exception as e:
        return ToolResult(success=False, error=f"Notes read failed: {e}")

"""Tool registry: maps tool names to handlers and schemas."""

from __future__ import annotations

import time
from typing import Any, Callable, Coroutine

from pydantic import BaseModel

from config.settings import settings
from config.tool_schemas import ALL_TOOL_SCHEMAS
from src.llm.response_parser import Phase
from src.logging_.logger import get_logger

logger = get_logger(__name__)


class ToolResult(BaseModel):
    """Standard result from any tool execution."""

    success: bool
    data: Any = None
    error: str | None = None
    elapsed_seconds: float = 0.0


# Type alias for tool handlers
ToolHandler = Callable[..., Coroutine[Any, Any, ToolResult]]


def _build_phase_tools() -> dict[Phase, set[str]]:
    """Build the phase-tool matrix from settings."""
    result: dict[Phase, set[str]] = {}
    for phase_name, tools in settings.phase_tools.items():
        try:
            phase = Phase(phase_name)
        except ValueError:
            logger.warning("unknown_phase_in_settings", phase=phase_name)
            continue
        result[phase] = set(tools)
    # Ensure all phases have an entry
    for phase in Phase:
        if phase not in result:
            result[phase] = set()
    return result


PHASE_TOOLS: dict[Phase, set[str]] = _build_phase_tools()


class ToolRegistry:
    """Registry of available tools with handlers and schemas."""

    def __init__(self, auto_register: bool = True) -> None:
        self._handlers: dict[str, ToolHandler] = {}
        self._schemas: dict[str, dict] = {}
        if auto_register:
            self._auto_register()

    def _auto_register(self) -> None:
        """Auto-register all built-in tools."""
        from src.tools.web_search import web_search
        from src.tools.web_fetch import web_fetch
        from src.tools.pdf_read import pdf_read
        from src.tools.python_exec import python_exec
        from src.tools.diagram_gen import diagram_gen
        from src.tools.evidence import evidence_write
        from src.tools.notes import notes_read, notes_write

        self.register("web_search", web_search)
        self.register("web_fetch", web_fetch)
        self.register("pdf_read", pdf_read)
        self.register("python_exec", python_exec)
        self.register("diagram_gen", diagram_gen)
        self.register("evidence_write", evidence_write)
        self.register("notes_write", notes_write)
        self.register("notes_read", notes_read)

    def register(self, name: str, handler: ToolHandler, schema: dict | None = None) -> None:
        """Register a tool handler and its schema."""
        self._handlers[name] = handler
        self._schemas[name] = schema or ALL_TOOL_SCHEMAS.get(name, {})

    def get_schemas_for_phase(self, phase: Phase) -> list[dict]:
        """Get tool schemas available for the given phase."""
        allowed = PHASE_TOOLS.get(phase, set())
        return [self._schemas[name] for name in allowed if name in self._schemas]

    def get_tool_names_for_phase(self, phase: Phase) -> set[str]:
        """Get tool names available for the given phase."""
        return PHASE_TOOLS.get(phase, set())

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        phase: Phase,
        **kwargs,
    ) -> ToolResult:
        """Execute a tool by name. Validates phase access."""
        allowed = PHASE_TOOLS.get(phase, set())
        if tool_name not in allowed:
            return ToolResult(
                success=False,
                error=f"Tool '{tool_name}' is not available in phase {phase.value}",
            )

        handler = self._handlers.get(tool_name)
        if not handler:
            return ToolResult(
                success=False,
                error=f"Tool '{tool_name}' is not registered",
            )

        start = time.monotonic()
        try:
            result = await handler(arguments, **kwargs)
            result.elapsed_seconds = round(time.monotonic() - start, 2)
            if result.success:
                logger.info(
                    "tool_executed",
                    tool=tool_name,
                    success=True,
                    elapsed_s=result.elapsed_seconds,
                )
            else:
                # Surface the reason — otherwise the operator sees "success=False"
                # with no clue whether it's auth, rate-limit, network, etc.
                logger.warning(
                    "tool_failed",
                    tool=tool_name,
                    error=(result.error or "")[:300],
                    elapsed_s=result.elapsed_seconds,
                )
            return result
        except Exception as e:
            elapsed = round(time.monotonic() - start, 2)
            logger.error("tool_error", tool=tool_name, error=str(e), elapsed_s=elapsed)
            return ToolResult(success=False, error=str(e), elapsed_seconds=elapsed)

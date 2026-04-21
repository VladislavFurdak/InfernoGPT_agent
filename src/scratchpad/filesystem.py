"""Artifact offloading to filesystem for scratchpad."""

from __future__ import annotations

import json
from pathlib import Path

from config.settings import settings
from src.logging_.logger import get_logger

logger = get_logger(__name__)


class ArtifactStore:
    """Write and read artifacts to disk, keyed by run_id."""

    def __init__(self, base_dir: str | None = None) -> None:
        self.base = Path(base_dir or settings.artifacts_dir)

    def _run_dir(self, run_id: str) -> Path:
        d = self.base / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write(self, run_id: str, key: str, content: str) -> Path:
        """Write a text artifact. Returns the file path."""
        path = self._run_dir(run_id) / f"{key}.txt"
        path.write_text(content, encoding="utf-8")
        logger.debug("artifact_written", run_id=run_id, key=key, size=len(content))
        return path

    def write_json(self, run_id: str, key: str, data: dict | list) -> Path:
        """Write a JSON artifact."""
        path = self._run_dir(run_id) / f"{key}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def read(self, run_id: str, key: str) -> str | None:
        """Read a text artifact. Returns None if not found."""
        path = self._run_dir(run_id) / f"{key}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        # Try .json extension
        json_path = self._run_dir(run_id) / f"{key}.json"
        if json_path.exists():
            return json_path.read_text(encoding="utf-8")
        return None

    def list_keys(self, run_id: str) -> list[str]:
        """List all artifact keys for a run."""
        d = self._run_dir(run_id)
        return [p.stem for p in d.iterdir() if p.is_file()]

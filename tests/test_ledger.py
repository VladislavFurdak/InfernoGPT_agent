"""Unit tests for src/scratchpad/ — Scratchpad layer."""

from __future__ import annotations

import pytest

from src.scratchpad.ledger import Ledger


class TestLedger:
    def test_append_and_get_recent(self):
        led = Ledger(run_id="r1")
        led.append_step_summary("s1")
        led.append_step_summary("s2")
        led.append_step_summary("s3")
        led.append_step_summary("s4")
        assert led.get_recent_summaries(2) == ["s3", "s4"]

    def test_set_hypotheses_capped(self):
        led = Ledger(run_id="r1")
        led.set_hypotheses([f"h{i}" for i in range(10)])
        assert len(led.hypotheses) == 5

    def test_compress_replaces_old(self):
        led = Ledger(run_id="r1")
        for i in range(6):
            led.append_step_summary(f"s{i}")
        led.compress("COMPRESSED")
        assert led.step_summaries[0] == "COMPRESSED"
        assert led.step_summaries[-1] == "s5"
        assert len(led.step_summaries) == 3  # compressed + last 2

    def test_compress_too_few_noop(self):
        led = Ledger(run_id="r1")
        led.append_step_summary("s1")
        led.compress("COMPRESSED")
        assert led.step_summaries == ["s1"]

    def test_should_compress_respects_interval(self):
        led = Ledger(run_id="r1")
        # Default summarize_every_n_steps = 4
        for _ in range(3):
            led.append_step_summary("x")
        assert not led.should_compress()
        led.append_step_summary("x")
        assert led.should_compress()

    def test_compress_resets_counter(self):
        led = Ledger(run_id="r1")
        for _ in range(6):
            led.append_step_summary("x")
        assert led.should_compress()
        led.compress("COMPRESSED")
        assert not led.should_compress()

    def test_get_evidence_context(self):
        led = Ledger(run_id="r1")
        led.set_hypotheses(["H1", "H2"])
        led.append_step_summary("step info")
        ctx = led.get_evidence_context("Evidence: 5 items")
        assert "H1" in ctx
        assert "step info" in ctx
        assert "Evidence: 5 items" in ctx

    @pytest.mark.asyncio
    async def test_compress_if_needed_no_callback(self):
        led = Ledger(run_id="r1")
        for _ in range(6):
            led.append_step_summary("x")
        result = await led.compress_if_needed()
        assert result is False  # No callback set

    @pytest.mark.asyncio
    async def test_compress_if_needed_with_callback(self):
        led = Ledger(run_id="r1")
        led.set_compress_callback(lambda text: _async_return("COMPRESSED"))
        for _ in range(6):
            led.append_step_summary("x")
        result = await led.compress_if_needed()
        assert result is True
        assert led.step_summaries[0] == "COMPRESSED"

    @pytest.mark.asyncio
    async def test_compress_if_needed_callback_error(self):
        async def _fail(text: str):
            raise RuntimeError("boom")

        led = Ledger(run_id="r1")
        led.set_compress_callback(_fail)
        for _ in range(6):
            led.append_step_summary("x")
        result = await led.compress_if_needed()
        assert result is False
        assert len(led.step_summaries) == 6  # Not compressed


async def _async_return(val):
    return val


class TestArtifactStore:
    def test_write_and_read(self, tmp_path):
        from src.scratchpad.filesystem import ArtifactStore
        store = ArtifactStore(base_dir=str(tmp_path))
        store.write("run1", "notes", "hello world")
        assert store.read("run1", "notes") == "hello world"

    def test_write_json_and_read(self, tmp_path):
        from src.scratchpad.filesystem import ArtifactStore
        store = ArtifactStore(base_dir=str(tmp_path))
        store.write_json("run1", "data", {"key": "value"})
        content = store.read("run1", "data")
        assert '"key": "value"' in content

    def test_read_missing_returns_none(self, tmp_path):
        from src.scratchpad.filesystem import ArtifactStore
        store = ArtifactStore(base_dir=str(tmp_path))
        assert store.read("run1", "nonexistent") is None

    def test_list_keys(self, tmp_path):
        from src.scratchpad.filesystem import ArtifactStore
        store = ArtifactStore(base_dir=str(tmp_path))
        store.write("run1", "a", "x")
        store.write("run1", "b", "y")
        keys = store.list_keys("run1")
        assert set(keys) == {"a", "b"}

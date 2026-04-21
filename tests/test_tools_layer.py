"""Unit tests for src/tools/ — Tools layer (no network, no Docker)."""

from __future__ import annotations

import json

import pytest

from src.llm.response_parser import Phase
from src.tools.registry import PHASE_TOOLS, ToolRegistry, ToolResult


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------

class TestPhaseTools:
    """Verify phase-tool matrix built from settings."""

    def test_all_phases_present(self):
        for phase in Phase:
            assert phase in PHASE_TOOLS

    def test_intake_has_no_tools(self):
        assert PHASE_TOOLS[Phase.INTAKE] == set()

    def test_evidence_gathering_has_search(self):
        tools = PHASE_TOOLS[Phase.EVIDENCE_GATHERING]
        assert "web_search" in tools
        assert "web_fetch" in tools
        assert "python_exec" in tools

    def test_critic_only_notes(self):
        assert PHASE_TOOLS[Phase.CRITIC] == {"notes_read"}


class TestToolRegistry:
    def test_auto_register_populates_handlers(self):
        reg = ToolRegistry(auto_register=True)
        names = reg.get_tool_names_for_phase(Phase.EVIDENCE_GATHERING)
        assert "web_search" in names

    def test_get_schemas_for_phase(self):
        reg = ToolRegistry(auto_register=True)
        schemas = reg.get_schemas_for_phase(Phase.EVIDENCE_GATHERING)
        assert len(schemas) > 0

    @pytest.mark.asyncio
    async def test_execute_wrong_phase_returns_error(self):
        reg = ToolRegistry(auto_register=True)
        result = await reg.execute("web_search", {"query": "test"}, phase=Phase.INTAKE)
        assert not result.success
        assert "not available" in result.error

    @pytest.mark.asyncio
    async def test_execute_unregistered_tool(self):
        reg = ToolRegistry(auto_register=False)
        result = await reg.execute("ghost_tool", {}, phase=Phase.INTAKE)
        assert not result.success
        assert "not available" in result.error or "not registered" in result.error

    def test_manual_register(self):
        reg = ToolRegistry(auto_register=False)

        async def dummy(args, **kw):
            return ToolResult(success=True, data="ok")

        reg.register("dummy", dummy)
        assert "dummy" in reg._handlers


# ---------------------------------------------------------------------------
# Query Decomposer
# ---------------------------------------------------------------------------

class TestDeterministicDecompose:
    def test_comparison_query(self):
        from src.tools.query_decomposer import deterministic_decompose
        stages = deterministic_decompose("Python vs JavaScript")
        names = [s[0] for s in stages]
        assert "Comparison" in names

    def test_how_to_query(self):
        from src.tools.query_decomposer import deterministic_decompose
        stages = deterministic_decompose("How to build a REST API")
        names = [s[0] for s in stages]
        assert "Fundamentals" in names
        assert "Process" in names

    def test_what_is_query(self):
        from src.tools.query_decomposer import deterministic_decompose
        stages = deterministic_decompose("What is machine learning")
        names = [s[0] for s in stages]
        assert "Definition" in names

    def test_why_query(self):
        from src.tools.query_decomposer import deterministic_decompose
        stages = deterministic_decompose("Why is the sky blue")
        names = [s[0] for s in stages]
        assert "Causes" in names

    def test_generic_query(self):
        from src.tools.query_decomposer import deterministic_decompose
        stages = deterministic_decompose("quantum computing")
        assert len(stages) >= 3
        # Each stage has (name, description, queries)
        for name, desc, queries in stages:
            assert isinstance(name, str) and name
            assert isinstance(queries, list) and len(queries) >= 1

    def test_multi_part_query(self):
        from src.tools.query_decomposer import deterministic_decompose
        stages = deterministic_decompose("cats and dogs")
        assert len(stages) >= 2


class TestParseStagesResponse:
    def test_valid_json(self):
        from src.tools.query_decomposer import parse_stages_response
        raw = json.dumps({
            "research_goal": "test",
            "stages": [
                {"name": "A", "description": "d1", "why_needed": "w1"},
                {"name": "B", "description": "d2", "why_needed": "w2"},
            ]
        })
        result = parse_stages_response(raw)
        assert len(result) == 2
        assert result[0]["name"] == "A"

    def test_invalid_json_returns_empty(self):
        from src.tools.query_decomposer import parse_stages_response
        assert parse_stages_response("not json") == []

    def test_too_few_stages_returns_empty(self):
        from src.tools.query_decomposer import parse_stages_response
        raw = json.dumps({"stages": [{"name": "A", "description": "d"}]})
        assert parse_stages_response(raw) == []


class TestParseQueriesResponse:
    def test_valid_json(self):
        from src.tools.query_decomposer import parse_queries_response
        raw = json.dumps({"search_queries": [
            "nuclear fusion plasma confinement",
            "tokamak engineering challenges",
            "ITER neutron damage materials",
        ]})
        result = parse_queries_response(raw)
        assert len(result) == 3

    def test_alternative_key(self):
        from src.tools.query_decomposer import parse_queries_response
        raw = json.dumps({"queries": [
            "first long query here",
            "second long query here",
        ]})
        result = parse_queries_response(raw)
        assert len(result) == 2

    def test_line_fallback(self):
        from src.tools.query_decomposer import parse_queries_response
        raw = "1. first query here\n2. second query here\n3. third query"
        result = parse_queries_response(raw)
        assert len(result) >= 2


# ---------------------------------------------------------------------------
# Query Expander
# ---------------------------------------------------------------------------

class TestQueryExpander:
    def test_returns_requested_count(self):
        from src.tools.query_expander import expand_query
        variations = expand_query("machine learning", count=3)
        assert len(variations) <= 3

    def test_no_duplicates(self):
        from src.tools.query_expander import expand_query
        variations = expand_query("how to create a website", count=5)
        lowered = [v.strip().lower() for v in variations]
        assert len(lowered) == len(set(lowered))

    def test_excludes_already_searched(self):
        from src.tools.query_expander import expand_query
        already = ["machine learning", "machine learning explained in detail"]
        variations = expand_query("machine learning", count=3, already_searched=already)
        for v in variations:
            assert v.strip().lower() not in {a.lower() for a in already}

    def test_synonym_substitution(self):
        from src.tools.query_expander import _substitute_synonyms
        result = _substitute_synonyms("create a large structure", 1)
        # At least one word should differ
        assert result != "create a large structure"

    def test_deterministic_pick(self):
        from src.tools.query_expander import _deterministic_pick
        items = ["a", "b", "c", "d"]
        r1 = _deterministic_pick(items, "seed", 0)
        r2 = _deterministic_pick(items, "seed", 0)
        assert r1 == r2  # Same seed/index = same pick

"""Tests for LLM response parsing."""

import json
import pytest

from src.llm.response_parser import (
    ClaimType,
    Phase,
    extract_json,
    parse_critic_result,
    parse_final_answer,
    parse_step_response,
)


class TestExtractJson:
    def test_plain_json(self):
        data = extract_json('{"key": "value"}')
        assert data == {"key": "value"}

    def test_markdown_fenced(self):
        raw = '```json\n{"key": "value"}\n```'
        data = extract_json(raw)
        assert data == {"key": "value"}

    def test_json_with_surrounding_text(self):
        raw = 'Here is my response: {"key": "value"} and some more text'
        data = extract_json(raw)
        assert data == {"key": "value"}

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError):
            extract_json("not json at all")


class TestParseStepResponse:
    def test_valid_response(self, sample_step_response):
        result = parse_step_response(sample_step_response, Phase.EVIDENCE_GATHERING)
        assert result.phase == Phase.EVIDENCE_GATHERING
        assert result.tool_request is not None
        assert result.tool_request.tool_name == "web_search"
        assert len(result.hypotheses) == 2

    def test_fallback_on_invalid(self):
        result = parse_step_response("not json", Phase.PLAN)
        assert result.phase == Phase.PLAN
        assert result.confidence == 0.0
        assert result.tool_request is None

    def test_hypotheses_capped_at_5(self):
        data = json.dumps({
            "phase": "PLAN",
            "hypotheses": ["h1", "h2", "h3", "h4", "h5", "h6", "h7"],
        })
        result = parse_step_response(data, Phase.PLAN)
        assert len(result.hypotheses) == 5


class TestParseCriticResult:
    def test_pass(self, sample_critic_response_pass):
        result = parse_critic_result(sample_critic_response_pass)
        assert result.passed is True
        assert result.verdict == "pass"
        assert result.overall_score_100 == 82
        assert len(result.major_issues) == 0

    def test_fail(self, sample_critic_response_fail):
        result = parse_critic_result(sample_critic_response_fail)
        assert result.passed is False
        assert result.verdict == "fail"
        assert result.overall_score_100 == 28
        assert len(result.major_issues) == 2
        assert result.scores.coverage == 2

    def test_fallback_on_invalid(self):
        result = parse_critic_result("garbage")
        assert result.passed is False
        assert result.verdict == "fail"
        assert len(result.major_issues) >= 1


class TestParseFinalAnswer:
    def test_valid(self, sample_final_answer):
        result = parse_final_answer(sample_final_answer)
        assert result.answer_text == "The answer is 42."
        assert len(result.claims) == 1
        assert result.claims[0].claim_type == ClaimType.OBSERVED

    def test_fallback_on_invalid(self):
        result = parse_final_answer("just raw text answer")
        assert result.answer_text.startswith("just raw text")
        assert result.overall_confidence == 0.0

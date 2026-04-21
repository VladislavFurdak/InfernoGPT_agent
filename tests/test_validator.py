"""Tests for the VALIDATE phase — completeness validator."""

import json

import pytest

from src.llm.response_parser import (
    EnhancementAction,
    Phase,
    ValidatorResult,
    parse_validator_result,
)
from src.orchestrator.state_machine import is_valid_transition, TRANSITIONS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def validator_response_complete():
    """Validator says research is complete."""
    return json.dumps({
        "research_complete": True,
        "completeness_score": 0.92,
        "missing_aspects": [],
        "enhancement_actions": [],
        "summary": "Research thoroughly addresses the query.",
    })


@pytest.fixture
def validator_response_incomplete():
    """Validator says research needs enhancement."""
    return json.dumps({
        "research_complete": False,
        "completeness_score": 0.45,
        "missing_aspects": [
            "Orbital velocity not computed",
            "No diagram of orbital mechanics",
        ],
        "enhancement_actions": [
            {
                "tool_name": "python_exec",
                "arguments": {"task": "Calculate orbital velocity: v = sqrt(GM/r)"},
                "reason": "Formula mentioned but not computed",
            },
            {
                "tool_name": "diagram_gen",
                "arguments": {"goal": "Orbital mechanics diagram", "elements": ["Earth", "ISS"]},
                "reason": "Visual aid for orbital mechanics",
            },
        ],
        "summary": "Key calculations missing.",
    })


@pytest.fixture
def validator_response_with_search():
    """Validator prescribes web search."""
    return json.dumps({
        "research_complete": False,
        "completeness_score": 0.6,
        "missing_aspects": ["No recent data on the topic"],
        "enhancement_actions": [
            {
                "tool_name": "web_search",
                "arguments": {"query": "latest ISS orbit parameters 2026"},
                "reason": "Need current orbital data",
            },
        ],
        "summary": "Missing current data.",
    })


# ---------------------------------------------------------------------------
# ValidatorResult model tests
# ---------------------------------------------------------------------------

class TestValidatorResult:
    def test_default_values(self):
        result = ValidatorResult()
        assert result.research_complete is False
        assert result.completeness_score == 0.0
        assert result.missing_aspects == []
        assert result.enhancement_actions == []
        assert result.summary == ""

    def test_complete_result(self):
        result = ValidatorResult(
            research_complete=True,
            completeness_score=0.95,
            missing_aspects=[],
            enhancement_actions=[],
        )
        assert result.research_complete is True
        assert result.completeness_score == 0.95

    def test_score_normalization_from_percentage(self):
        """Scores > 1.0 should be normalized (e.g. 85 → 0.85)."""
        result = ValidatorResult(completeness_score=85)
        assert result.completeness_score == 0.85

    def test_score_normalization_caps_at_1(self):
        result = ValidatorResult(completeness_score=150)
        assert result.completeness_score == 1.0

    def test_score_normalization_negative(self):
        result = ValidatorResult(completeness_score=-5)
        assert result.completeness_score == 0.0

    def test_enhancement_actions_parsed(self):
        result = ValidatorResult(
            enhancement_actions=[
                EnhancementAction(
                    tool_name="python_exec",
                    arguments={"task": "compute pi"},
                    reason="verify constant",
                ),
            ],
        )
        assert len(result.enhancement_actions) == 1
        assert result.enhancement_actions[0].tool_name == "python_exec"
        assert result.enhancement_actions[0].reason == "verify constant"


class TestEnhancementAction:
    def test_basic(self):
        action = EnhancementAction(
            tool_name="python_exec",
            arguments={"task": "1+1"},
            reason="test",
        )
        assert action.tool_name == "python_exec"

    def test_defaults(self):
        action = EnhancementAction(tool_name="web_search")
        assert action.arguments == {}
        assert action.reason == ""


# ---------------------------------------------------------------------------
# parse_validator_result tests
# ---------------------------------------------------------------------------

class TestParseValidatorResult:
    def test_parse_complete(self, validator_response_complete):
        result = parse_validator_result(validator_response_complete)
        assert result.research_complete is True
        assert result.completeness_score == 0.92
        assert result.enhancement_actions == []

    def test_parse_incomplete_with_actions(self, validator_response_incomplete):
        result = parse_validator_result(validator_response_incomplete)
        assert result.research_complete is False
        assert result.completeness_score == 0.45
        assert len(result.missing_aspects) == 2
        assert len(result.enhancement_actions) == 2
        assert result.enhancement_actions[0].tool_name == "python_exec"
        assert result.enhancement_actions[1].tool_name == "diagram_gen"

    def test_parse_with_search(self, validator_response_with_search):
        result = parse_validator_result(validator_response_with_search)
        assert len(result.enhancement_actions) == 1
        assert result.enhancement_actions[0].tool_name == "web_search"
        assert "ISS" in result.enhancement_actions[0].arguments["query"]

    def test_parse_invalid_json_returns_pass_through(self):
        """Invalid JSON should return conservative pass-through."""
        result = parse_validator_result("this is not json")
        assert result.research_complete is True  # conservative: let finalize proceed
        assert result.completeness_score == 0.5

    def test_parse_markdown_fenced_json(self):
        raw = '```json\n{"research_complete": true, "completeness_score": 0.9, "missing_aspects": [], "enhancement_actions": []}\n```'
        result = parse_validator_result(raw)
        assert result.research_complete is True

    def test_parse_with_extra_fields(self):
        """Extra fields should be ignored."""
        raw = json.dumps({
            "research_complete": True,
            "completeness_score": 0.8,
            "missing_aspects": [],
            "enhancement_actions": [],
            "extra_field": "should be ignored",
        })
        result = parse_validator_result(raw)
        assert result.research_complete is True

    def test_parse_score_as_percentage(self):
        """Score given as 85 instead of 0.85."""
        raw = json.dumps({
            "research_complete": True,
            "completeness_score": 85,
            "missing_aspects": [],
            "enhancement_actions": [],
        })
        result = parse_validator_result(raw)
        assert result.completeness_score == 0.85


# ---------------------------------------------------------------------------
# State machine transition tests
# ---------------------------------------------------------------------------

class TestValidateTransitions:
    def test_critic_to_validate(self):
        assert is_valid_transition(Phase.CRITIC, Phase.VALIDATE)

    def test_validate_to_finalize(self):
        assert is_valid_transition(Phase.VALIDATE, Phase.FINALIZE)

    def test_validate_to_evidence_gathering(self):
        assert is_valid_transition(Phase.VALIDATE, Phase.EVIDENCE_GATHERING)

    def test_validate_not_to_critic(self):
        """VALIDATE should not go back to CRITIC."""
        assert not is_valid_transition(Phase.VALIDATE, Phase.CRITIC)

    def test_validate_not_to_synthesize(self):
        assert not is_valid_transition(Phase.VALIDATE, Phase.SYNTHESIZE)

    def test_validate_in_transitions_dict(self):
        assert Phase.VALIDATE in TRANSITIONS

    def test_timeout_finalize_always_allowed(self):
        """TIMEOUT_FINALIZE is always allowed from any phase."""
        assert is_valid_transition(Phase.VALIDATE, Phase.TIMEOUT_FINALIZE)

    def test_validate_is_not_terminal(self):
        from src.orchestrator.state_machine import is_terminal
        assert not is_terminal(Phase.VALIDATE)


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

class TestValidatorSchema:
    def test_schema_registered(self):
        from src.llm.schemas import PHASE_SCHEMAS, VALIDATOR_SCHEMA
        assert Phase.VALIDATE in PHASE_SCHEMAS
        assert PHASE_SCHEMAS[Phase.VALIDATE] is VALIDATOR_SCHEMA

    def test_schema_has_required_fields(self):
        from src.llm.schemas import VALIDATOR_SCHEMA
        required = VALIDATOR_SCHEMA["required"]
        assert "research_complete" in required
        assert "completeness_score" in required
        assert "missing_aspects" in required
        assert "enhancement_actions" in required

    def test_schema_tool_enum(self):
        from src.llm.schemas import VALIDATOR_SCHEMA
        tool_enum = (
            VALIDATOR_SCHEMA["properties"]["enhancement_actions"]["items"]
            ["properties"]["tool_name"]["enum"]
        )
        assert "python_exec" in tool_enum
        assert "diagram_gen" in tool_enum
        assert "web_search" in tool_enum
        assert "web_fetch" in tool_enum

    def test_validate_in_step_schema_transitions(self):
        from src.llm.schemas import STEP_SCHEMA
        transition_enum = STEP_SCHEMA["properties"]["transition_to"]["anyOf"][1]["enum"]
        assert "VALIDATE" in transition_enum


# ---------------------------------------------------------------------------
# Prompt tests
# ---------------------------------------------------------------------------

class TestValidatorPrompt:
    def test_prompt_registered(self):
        from src.llm.prompts import PHASE_PROMPTS
        assert Phase.VALIDATE in PHASE_PROMPTS

    def test_prompt_mentions_tools(self):
        from src.llm.prompts import VALIDATOR_PROMPT
        assert "python_exec" in VALIDATOR_PROMPT
        assert "diagram_gen" in VALIDATOR_PROMPT
        assert "web_search" in VALIDATOR_PROMPT

    def test_prompt_mentions_assessment_dimensions(self):
        from src.llm.prompts import VALIDATOR_PROMPT
        assert "GOAL ACHIEVEMENT" in VALIDATOR_PROMPT
        assert "COMPUTATIONAL GAPS" in VALIDATOR_PROMPT
        assert "VISUAL GAPS" in VALIDATOR_PROMPT
        assert "EVIDENCE GAPS" in VALIDATOR_PROMPT
        assert "LOGICAL COHERENCE" in VALIDATOR_PROMPT

    def test_get_system_prompt(self):
        from src.llm.prompts import get_system_prompt
        prompt = get_system_prompt(Phase.VALIDATE)
        assert "research completeness validator" in prompt.lower()


# ---------------------------------------------------------------------------
# Settings tests
# ---------------------------------------------------------------------------

class TestValidatorSettings:
    def test_max_iterations_default(self):
        from config.settings import settings
        assert settings.max_validation_iterations == 3

    def test_min_completeness_default(self):
        from config.settings import settings
        assert settings.validation_min_completeness == 0.7

    def test_validate_in_phase_tools(self):
        from config.settings import settings
        assert "VALIDATE" in settings.phase_tools
        tools = settings.phase_tools["VALIDATE"]
        assert "python_exec" in tools
        assert "diagram_gen" in tools
        assert "web_search" in tools
        assert "web_fetch" in tools
        assert "evidence_write" in tools

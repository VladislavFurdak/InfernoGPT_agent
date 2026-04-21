"""JSON schemas for Ollama structured output enforcement per phase."""

from __future__ import annotations

from src.llm.response_parser import Phase

# Base step schema — used for INTAKE, PLAN, EVIDENCE_GATHERING, ANALYSIS, VERIFY, SYNTHESIZE
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "phase": {
            "type": "string",
            "enum": [
                "INTAKE", "PLAN", "EVIDENCE_GATHERING", "ANALYSIS",
                "VERIFY", "SYNTHESIZE", "CRITIC", "VALIDATE", "FINALIZE", "TIMEOUT_FINALIZE",
            ],
        },
        "goal": {"type": "string"},
        "reasoning_summary": {"type": "string"},
        "tool_request": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "properties": {
                        "tool_name": {
                            "type": "string",
                            "enum": [
                                "web_search", "web_fetch", "pdf_read",
                                "python_exec", "diagram_gen",
                                "evidence_write", "notes_write", "notes_read",
                            ],
                        },
                        "arguments": {"type": "object"},
                    },
                    "required": ["tool_name", "arguments"],
                },
            ],
        },
        "confidence": {"type": "number"},
        "done": {"type": "boolean"},
        "transition_to": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "string",
                    "enum": [
                        "INTAKE", "PLAN", "EVIDENCE_GATHERING", "ANALYSIS",
                        "VERIFY", "SYNTHESIZE", "CRITIC", "VALIDATE", "FINALIZE", "TIMEOUT_FINALIZE",
                    ],
                },
            ],
        },
        "hypotheses": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["phase", "goal", "reasoning_summary", "confidence", "done"],
}

# Critic schema
CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "requirements": {"type": "array", "items": {"type": "string"}},
        "scores": {
            "type": "object",
            "properties": {
                "coverage": {"type": "integer"},
                "calculations": {"type": "integer"},
                "depth": {"type": "integer"},
                "examples": {"type": "integer"},
                "sources": {"type": "integer"},
            },
            "required": ["coverage", "calculations", "depth", "examples", "sources"],
        },
        "major_issues": {"type": "array", "items": {"type": "string"}},
        "missing_elements": {"type": "array", "items": {"type": "string"}},
        "verdict": {
            "type": "string",
            "enum": ["pass", "weak_pass", "revise", "fail"],
        },
        "overall_score_100": {"type": "integer"},
        "fixes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "requirements", "scores", "major_issues", "missing_elements",
        "verdict", "overall_score_100", "fixes",
    ],
}

# Final answer schema
FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_text": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "claim_type": {
                        "type": "string",
                        "enum": ["OBSERVED", "INFERRED", "ESTIMATED", "UNKNOWN"],
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["statement", "claim_type", "confidence"],
            },
        },
        "overall_confidence": {"type": "number"},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer_text", "claims", "overall_confidence", "caveats"],
}


# Completeness validator schema
VALIDATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "research_complete": {"type": "boolean"},
        "completeness_score": {"type": "number"},
        "missing_aspects": {
            "type": "array",
            "items": {"type": "string"},
        },
        "enhancement_actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool_name": {
                        "type": "string",
                        "enum": ["python_exec", "diagram_gen", "web_search", "web_fetch"],
                    },
                    "arguments": {"type": "object"},
                    "reason": {"type": "string"},
                },
                "required": ["tool_name", "arguments", "reason"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["research_complete", "completeness_score", "missing_aspects", "enhancement_actions"],
}


# --- Sectional finalization schemas ---

OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section_title": {"type": "string"},
                    "description": {"type": "string"},
                    "key_points": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["section_title", "description", "key_points"],
            },
        },
    },
    "required": ["title", "sections"],
}

COVERAGE_CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "covered": {"type": "array", "items": {"type": "string"}},
        "missing": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["covered", "missing"],
}

SECTION_CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "severity": {"type": "string", "enum": ["major", "minor"]},
                },
                "required": ["description", "severity"],
            },
        },
        "suggestions": {"type": "string"},
    },
    "required": ["passed", "issues"],
}


# Map phases to schemas
PHASE_SCHEMAS: dict[Phase, dict] = {
    Phase.INTAKE: STEP_SCHEMA,
    Phase.PLAN: STEP_SCHEMA,
    Phase.EVIDENCE_GATHERING: STEP_SCHEMA,
    Phase.ANALYSIS: STEP_SCHEMA,
    Phase.VERIFY: STEP_SCHEMA,
    Phase.SYNTHESIZE: STEP_SCHEMA,
    Phase.CRITIC: CRITIC_SCHEMA,
    Phase.VALIDATE: VALIDATOR_SCHEMA,
    Phase.FINALIZE: FINAL_ANSWER_SCHEMA,
    Phase.TIMEOUT_FINALIZE: FINAL_ANSWER_SCHEMA,
}


def get_schema_for_phase(phase: Phase) -> dict:
    """Get the JSON schema for a given phase."""
    return PHASE_SCHEMAS.get(phase, STEP_SCHEMA)


# --- Decomposition schemas (used by _decompose_query in runner) ---

# Level 1: Break query into high-level research stages
DECOMPOSE_STAGES_SCHEMA = {
    "type": "object",
    "properties": {
        "research_goal": {"type": "string"},
        "stages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "why_needed": {"type": "string"},
                },
                "required": ["name", "description", "why_needed"],
            },
        },
    },
    "required": ["research_goal", "stages"],
}

# Level 2: Generate specific search queries for a stage
DECOMPOSE_QUERIES_SCHEMA = {
    "type": "object",
    "properties": {
        "stage_name": {"type": "string"},
        "search_queries": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["stage_name", "search_queries"],
}

"""Parse and validate structured JSON responses from the LLM.

Data models (Phase, ClaimType, FinalAnswer, etc.) are defined in
``response_schemas.py`` and re-exported here for backward compatibility.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.logging_.logger import get_logger

# Re-export all schemas so existing imports keep working
from src.llm.response_schemas import (  # noqa: F401
    Phase,
    ClaimType,
    ToolRequest,
    LLMStepResponse,
    FinalClaim,
    FinalAnswer,
    CriticIssue,
    CriticResult,
    EnhancementAction,
    ValidatorResult,
    _normalize_confidence_value,
)

logger = get_logger(__name__)


def extract_json(raw: str) -> dict[str, Any]:
    """Extract JSON from LLM output, handling markdown fences and trailing text."""
    # Normalize smart/curly quotes to safe ASCII before JSON parsing.
    # 7B models often produce \u2018\u2019 (smart single) or \u201c\u201d (smart double)
    # inside JSON string values, e.g. Einstein\u201ds → Einstein"s → broken JSON.
    # Replace ALL smart quotes with apostrophe (') which is safe inside JSON strings.
    raw = raw.replace("\u201c", "'").replace("\u201d", "'")   # smart double → apostrophe
    raw = raw.replace("\u2018", "'").replace("\u2019", "'")   # smart single → apostrophe

    # Strip markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", raw.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)

    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try to find the outermost JSON object using brace matching
    start = cleaned.find("{")
    if start != -1:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(cleaned)):
            c = cleaned[i]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(cleaned[start:i+1])
                    except json.JSONDecodeError:
                        break

    # Fallback: regex
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract valid JSON from LLM response: {raw[:200]}")


_PHASE_ALIASES: dict[str, str] = {
    "EXECUTE": "EVIDENCE_GATHERING",
    "DO": "EVIDENCE_GATHERING",
    "SEARCH": "EVIDENCE_GATHERING",
    "GATHER": "EVIDENCE_GATHERING",
    "RESEARCH": "EVIDENCE_GATHERING",
    "ANSWER": "FINALIZE",
    "DONE": "FINALIZE",
    "REVIEW": "VERIFY",
    "CHECK": "VERIFY",
    "SUMMARIZE": "SYNTHESIZE",
    "SUMMARY": "SYNTHESIZE",
    "CONCLUDE": "FINALIZE",
}

VALID_PHASES = {p.value for p in Phase}


def _fix_phase_names(data: dict[str, Any], current_phase: Phase) -> dict[str, Any]:
    """Fix common phase name mistakes from the LLM."""
    for key in ("phase", "transition_to"):
        val = data.get(key)
        if val is None:
            continue
        val_upper = str(val).upper().strip()
        if val_upper in VALID_PHASES:
            data[key] = val_upper
        elif val_upper in _PHASE_ALIASES:
            data[key] = _PHASE_ALIASES[val_upper]
        elif key == "phase":
            data[key] = current_phase.value
        else:
            data[key] = None
    # Ensure phase is present
    if "phase" not in data or not data["phase"]:
        data["phase"] = current_phase.value
    return data


def _extract_fields_from_any_json(data: dict[str, Any], current_phase: Phase) -> dict[str, Any]:
    """Try to extract useful fields from non-standard JSON responses."""
    result: dict[str, Any] = {"phase": current_phase.value}

    # Try to find goal/reasoning from various field names
    for field in ("goal", "task", "objective", "aim"):
        if field in data:
            result["goal"] = str(data[field])
            break

    for field in ("reasoning_summary", "reasoning", "thought", "thinking", "explanation", "text", "message", "response"):
        if field in data:
            result["reasoning_summary"] = str(data[field])[:500]
            break

    for field in ("confidence", "score"):
        if field in data:
            try:
                result["confidence"] = min(1.0, max(0.0, float(data[field])))
            except (ValueError, TypeError):
                pass
            break

    if "done" in data:
        result["done"] = bool(data["done"])

    # Handle tool_request in various formats
    if "tool_request" in data and isinstance(data["tool_request"], dict):
        tr = data["tool_request"]
        # Fix common issues: tool_name might be "name", args might be "params"
        if "tool_name" not in tr and "name" in tr:
            tr["tool_name"] = tr.pop("name")
        if "arguments" not in tr and "args" in tr:
            tr["arguments"] = tr.pop("args")
        if "arguments" not in tr and "params" in tr:
            tr["arguments"] = tr.pop("params")
        if "tool_name" in tr:
            result["tool_request"] = tr
    # Model might put tool info at top level
    elif "tool_name" in data:
        tr = {"tool_name": data["tool_name"]}
        for k in ("arguments", "args", "params"):
            if k in data and isinstance(data[k], dict):
                tr["arguments"] = data[k]
                break
        if "arguments" not in tr:
            tr["arguments"] = {}
        result["tool_request"] = tr

    if "hypotheses" in data and isinstance(data["hypotheses"], list):
        result["hypotheses"] = data["hypotheses"]

    # Check transition_to
    for field in ("transition_to", "next_phase", "next"):
        if field in data and data[field]:
            result["transition_to"] = str(data[field]).upper()
            break

    return result


def _normalize_confidence(data: dict[str, Any]) -> None:
    """Fix confidence values > 1.0 (e.g. 80 -> 0.8)."""
    if "confidence" in data:
        try:
            c = float(data["confidence"])
            if c > 1.0:
                data["confidence"] = c / 100.0
            data["confidence"] = min(1.0, max(0.0, float(data["confidence"])))
        except (ValueError, TypeError):
            data["confidence"] = 0.0


def parse_step_response(raw: str, current_phase: Phase) -> LLMStepResponse:
    """Parse raw LLM output into a validated LLMStepResponse.

    Falls back to a safe default on parse failure.
    """
    try:
        data = extract_json(raw)
        data = _fix_phase_names(data, current_phase)
        _normalize_confidence(data)
        try:
            return LLMStepResponse.model_validate(data)
        except Exception:
            # Try to salvage fields from non-standard JSON
            fixed = _extract_fields_from_any_json(data, current_phase)
            fixed = _fix_phase_names(fixed, current_phase)
            _normalize_confidence(fixed)
            return LLMStepResponse.model_validate(fixed)
    except Exception as e:
        logger.warning("step_parse_failed", error=str(e), raw_preview=raw[:200])
        # Safe fallback: stay in current phase, no tool, low confidence
        return LLMStepResponse(
            phase=current_phase,
            goal="Parse failed",
            reasoning_summary=f"JSON parse error: {e}",
            confidence=0.0,
            done=False,
        )


def parse_critic_result(raw: str) -> CriticResult:
    """Parse raw LLM output into a CriticResult (strict format)."""
    try:
        data = extract_json(raw)
        return CriticResult.model_validate(data)
    except Exception as e:
        logger.warning("critic_parse_failed", error=str(e), raw_preview=raw[:200])
        # Conservative fallback: fail verdict
        return CriticResult(
            verdict="fail",
            overall_score_100=0,
            major_issues=[f"Could not parse critic response: {e}"],
            fixes=["Re-run critic pass"],
        )


def parse_validator_result(raw: str) -> ValidatorResult:
    """Parse raw LLM output into a ValidatorResult."""
    try:
        data = extract_json(raw)
        return ValidatorResult.model_validate(data)
    except Exception as e:
        logger.warning("validator_parse_failed", error=str(e), raw_preview=raw[:200])
        # Conservative fallback: pass through to finalize
        return ValidatorResult(
            research_complete=True,
            completeness_score=0.5,
            summary=f"Could not parse validator response: {e}",
        )


def _recover_answer_text(raw: str) -> str:
    """Best-effort extraction of answer_text from potentially truncated JSON."""
    match = re.search(r'"answer_text"\s*:\s*"', raw)
    if match:
        start = match.end()
        result: list[str] = []
        i = start
        while i < len(raw):
            c = raw[i]
            if c == '\\' and i + 1 < len(raw):
                next_c = raw[i + 1]
                if next_c == 'n':
                    result.append('\n')
                elif next_c == 't':
                    result.append('\t')
                elif next_c in ('"', '\\', '/'):
                    result.append(next_c)
                else:
                    result.append(c)
                    result.append(next_c)
                i += 2
                continue
            if c == '"':
                break
            result.append(c)
            i += 1
        text = ''.join(result).strip()
        if len(text) > 100:
            return text
    return raw.strip()


def parse_final_answer(raw: str) -> FinalAnswer:
    """Parse raw LLM output into a FinalAnswer."""
    try:
        data = extract_json(raw)
        return FinalAnswer.model_validate(data)
    except Exception as e:
        logger.warning("final_parse_failed", error=str(e), raw_preview=raw[:200])
        recovered = _recover_answer_text(raw)
        return FinalAnswer(
            answer_text=recovered,
            overall_confidence=0.0,
            caveats=["Parse error: structured output could not be extracted. Recovered text used."],
        )

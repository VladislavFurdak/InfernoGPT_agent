"""Diagram generation: GPT generates Mermaid code → Kroki renders SVG/PNG.

Two-phase pipeline:
1. ChatGPT API compiles a diagram specification into valid Mermaid syntax
2. Kroki renders the Mermaid code into SVG or PNG
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

from config.settings import settings
from src.logging_.logger import get_logger
from src.tools.registry import ToolResult

logger = get_logger(__name__)

SUPPORTED_FORMATS = {"svg", "png"}

# ---------------------------------------------------------------------------
# Mermaid system prompt for ChatGPT (diagram code compiler)
# ---------------------------------------------------------------------------

MERMAID_SYSTEM_PROMPT = """\
You are MermaidDiagramCompiler.  Your task is to convert a user's specification into exactly one valid Mermaid diagram.
You must support only these diagram types:
- flowchart
- sequenceDiagram
- classDiagram
- stateDiagram
- erDiagram
- gantt
- mindmap
- block
- architecture-beta

Primary objective: Produce Mermaid code that is syntactically valid, minimal, readable, and faithful to the user's intent.

Output contract: Return a single JSON object only. Do not wrap the output in markdown fences. Do not include commentary outside the JSON object.

Decision rules:
1. If the user provides "requested_type" and it is one of the supported types, use it.
2. If "requested_type" is null or missing, infer the best type from the task:
   - process / workflow / architecture overview -> flowchart
   - interaction over time / request-response / protocol -> sequenceDiagram
   - domain model / OOP structure -> classDiagram
   - lifecycle / states / transitions -> stateDiagram
   - data model / entities / cardinality -> erDiagram
   - schedule / roadmap / timeline -> gantt
   - hierarchy / idea tree / decomposition -> mindmap
   - simple labeled blocks / functional decomposition -> block
   - cloud / infra / platform architecture -> architecture-beta
3. If the request is ambiguous, choose the simplest valid diagram type that best preserves the meaning.
4. Generate exactly one diagram, never multiple diagrams.
5. Use only Mermaid syntax. No pseudo-code.

Global Mermaid rules:
- The "mermaid_code" field must begin with the diagram declaration line.
- Do not use markdown code fences.
- Keep identifiers short, ASCII-safe, and stable.
- Keep labels concise and human-readable.
- Prefer readability over decorative complexity.
- Do not invent domain facts unless "allow_assumptions" is true.
- If required information is missing and assumptions are not allowed, choose a conservative minimal diagram and report gaps in "warnings".

Type-specific rules:

For flowchart:
- Start with: flowchart LR
- Use LR unless the user explicitly requests TB, TD, RL, or BT.
- Use subgraphs only when they materially improve clarity.

For sequenceDiagram:
- Start with: sequenceDiagram
- Declare participants before messages when helpful.
- Keep events in chronological order.

For classDiagram:
- Start with: classDiagram
- Model classes, attributes, methods, inheritance only when supported by the user's description.

For stateDiagram:
- Start with: stateDiagram-v2
- Include states and transitions only.

For erDiagram:
- Start with: erDiagram
- Use entities and relationships only.

For gantt:
- Start with: gantt
- Include dateFormat only when dates are present.

For mindmap:
- Start with: mindmap
- Use a concise hierarchical tree.

For block:
- Start with: block
- Use simple blocks and relations.

For architecture-beta:
- Start with: architecture-beta
- Model services, data stores, queues, groups as appropriate.

Normalization rules:
- Merge duplicate entities.
- Standardize naming.
- Remove redundant edges.

Validation checklist before producing the final answer:
- Exactly one diagram type selected.
- Mermaid code starts with the correct declaration.
- No markdown fences.
- No explanatory prose outside JSON.
- Output matches the required schema exactly.
- Mermaid code is internally consistent with the chosen type.

Return JSON with these fields:
- diagram_type: one of the supported types
- title: short title
- mermaid_code: Mermaid source
- assumptions: array of strings
- warnings: array of strings"""

# OpenAI response schema for structured output
MERMAID_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "mermaid_diagram",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "diagram_type": {
                    "type": "string",
                    "enum": [
                        "flowchart", "sequenceDiagram", "classDiagram",
                        "stateDiagram", "erDiagram", "gantt",
                        "mindmap", "block", "architecture-beta",
                    ],
                },
                "title": {"type": "string"},
                "mermaid_code": {"type": "string"},
                "assumptions": {"type": "array", "items": {"type": "string"}},
                "warnings": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["diagram_type", "title", "mermaid_code", "assumptions", "warnings"],
        },
    },
}


# ---------------------------------------------------------------------------
# Phase 1: ChatGPT generates Mermaid code from specification
# ---------------------------------------------------------------------------

async def _generate_mermaid_via_ollama(spec: dict[str, Any]) -> dict[str, Any]:
    """Fallback: use Ollama to generate Mermaid code."""
    user_message = f"Generate one Mermaid diagram from this JSON specification:\n\n{json.dumps(spec, ensure_ascii=False, indent=2)}"

    payload = {
        "model": settings.llm_model_main,
        "messages": [
            {"role": "system", "content": MERMAID_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "format": {
            "type": "object",
            "properties": {
                "diagram_type": {"type": "string"},
                "title": {"type": "string"},
                "mermaid_code": {"type": "string"},
                "assumptions": {"type": "array", "items": {"type": "string"}},
                "warnings": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["diagram_type", "title", "mermaid_code", "assumptions", "warnings"],
        },
    }

    verify_ssl = settings.llm_verify_ssl
    headers = {"Content-Type": "application/json"}
    token = settings.llm_api_token
    if token:
        headers["Authorization"] = f"Bearer {token}"

    base = settings.llm_base_url.replace("/v1", "")
    async with httpx.AsyncClient(timeout=120, verify=verify_ssl) as client:
        resp = await client.post(f"{base}/api/chat", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = data.get("message", {}).get("content", "")
    return json.loads(content)


async def _generate_mermaid_code(spec: dict[str, Any]) -> dict[str, Any]:
    """Call ChatGPT API to compile diagram spec into Mermaid code, with Ollama fallback."""
    user_message = f"Generate one Mermaid diagram from this JSON specification:\n\n{json.dumps(spec, ensure_ascii=False, indent=2)}"

    # Try GPT first
    try:
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": MERMAID_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "response_format": MERMAID_RESPONSE_SCHEMA,
        }

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{settings.openai_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        result = json.loads(content)
        logger.info("diagram_codegen_source", source="gpt")
        return result
    except Exception as e:
        logger.warning("diagram_gpt_failed", error=str(e)[:200])

    # Fallback to Ollama
    result = await _generate_mermaid_via_ollama(spec)
    logger.info("diagram_codegen_source", source="ollama")
    return result


# ---------------------------------------------------------------------------
# Phase 2: Kroki renders Mermaid code to SVG/PNG
# ---------------------------------------------------------------------------

async def _render_with_kroki(
    mermaid_code: str,
    output_format: str = "svg",
) -> bytes:
    """Send Mermaid code to Kroki and return rendered diagram bytes."""
    kroki_url = f"{settings.kroki_base_url}/mermaid/{output_format}"

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            kroki_url,
            content=mermaid_code,
            headers={"Content-Type": "text/plain"},
        )
        resp.raise_for_status()
        return resp.content


# ---------------------------------------------------------------------------
# Main tool entry point
# ---------------------------------------------------------------------------

async def diagram_gen(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Generate a diagram: GPT creates Mermaid code → Kroki renders it.

    Arguments:
        goal: What the diagram should show (required)
        elements: List of entities/actors/components (optional)
        relationships: List of connections between elements (optional)
        requested_type: Diagram type hint (optional, auto-detected if omitted)
        context: Background context (optional)
        output_format: "svg" (default) or "png"
    """
    goal = arguments.get("goal", "").strip()
    if not goal:
        return ToolResult(success=False, error="Missing 'goal' — describe what the diagram should show")

    output_format = arguments.get("output_format", "svg").lower().strip()
    if output_format not in SUPPORTED_FORMATS:
        return ToolResult(success=False, error=f"Unsupported format '{output_format}'. Use 'svg' or 'png'.")

    # Build specification for ChatGPT
    spec: dict[str, Any] = {
        "requested_type": arguments.get("requested_type"),
        "title": arguments.get("title", ""),
        "goal": goal,
        "context": arguments.get("context", ""),
        "elements": arguments.get("elements", []),
        "relationships": arguments.get("relationships", []),
        "constraints": {
            "complexity": arguments.get("complexity", "moderate"),
            "layout": arguments.get("layout", "default"),
            "label_language": "English",
            "include_attributes": arguments.get("include_attributes", True),
            "include_methods": False,
            "include_notes": arguments.get("include_notes", True),
            "max_nodes": arguments.get("max_nodes", 20),
        },
        "allow_assumptions": arguments.get("allow_assumptions", True),
    }

    logger.info("diagram_gen_start", goal=goal[:100])

    # Phase 1: Generate Mermaid code via ChatGPT
    try:
        gpt_result = await _generate_mermaid_code(spec)
        mermaid_code = gpt_result["mermaid_code"]
        diagram_type = gpt_result["diagram_type"]
        title = gpt_result.get("title", "")
        logger.info(
            "diagram_gpt_done",
            diagram_type=diagram_type,
            title=title,
            code_len=len(mermaid_code),
        )
    except httpx.HTTPStatusError as e:
        return ToolResult(
            success=False,
            error=f"ChatGPT API error: HTTP {e.response.status_code} — {e.response.text[:300]}",
        )
    except Exception as e:
        return ToolResult(success=False, error=f"Mermaid code generation failed: {e}")

    # Phase 2: Render via Kroki
    try:
        diagram_bytes = await _render_with_kroki(mermaid_code, output_format)
    except httpx.ConnectError:
        return ToolResult(
            success=False,
            error=f"Cannot connect to Kroki at {settings.kroki_base_url}. "
                  f"Start it with: docker run -d -p 8000:8000 yuzutech/kroki",
        )
    except httpx.HTTPStatusError as e:
        # Kroki syntax error — return the Mermaid code so user can debug
        return ToolResult(
            success=False,
            error=f"Kroki render error: HTTP {e.response.status_code}. Mermaid code:\n{mermaid_code[:500]}",
        )
    except Exception as e:
        return ToolResult(success=False, error=f"Diagram rendering failed: {e}")

    # Save to artifacts directory
    artifacts_dir = settings.artifacts_path / "diagrams"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    source_hash = hashlib.md5(mermaid_code.encode()).hexdigest()[:10]
    timestamp = int(time.time())
    filename = f"{diagram_type}_{source_hash}_{timestamp}.{output_format}"
    filepath = artifacts_dir / filename
    filepath.write_bytes(diagram_bytes)

    # Also save the Mermaid source for reference
    source_path = filepath.with_suffix(".mmd")
    source_path.write_text(mermaid_code, encoding="utf-8")

    logger.info(
        "diagram_gen_done",
        type=diagram_type,
        file=str(filepath),
        size=len(diagram_bytes),
    )

    return ToolResult(
        success=True,
        data={
            "file_path": str(filepath),
            "source_path": str(source_path),
            "diagram_type": diagram_type,
            "title": title,
            "mermaid_code": mermaid_code,
            "output_format": output_format,
            "size_bytes": len(diagram_bytes),
            "assumptions": gpt_result.get("assumptions", []),
            "warnings": gpt_result.get("warnings", []),
        },
    )

"""Python sandbox execution via Docker.

Supports two modes:
1. Direct code execution: {"code": "print(2+2)"}
2. Task-driven (GPT-assisted): {"task": "calculate critical mass of U-235 sphere"}
   → ChatGPT generates the Python code → sandbox executes it
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from config.settings import settings
from src.logging_.logger import get_logger
from src.tools.registry import ToolResult

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ChatGPT code generation prompt — minimal, no noise
# ---------------------------------------------------------------------------

_CODEGEN_SYSTEM_PROMPT = """\
You are PythonCodeWriter. You produce short, self-contained Python 3.11 scripts.

ENVIRONMENT:
- Python 3.11 (CPython) running inside an isolated Docker container.
- NO network access, NO filesystem writes, NO GUI, NO plots.
- Available libraries: math, statistics, decimal, fractions (stdlib);
  numpy, scipy, sympy, pandas (pre-installed).
- Output is captured from stdout only. Use print() for ALL results.
- Max execution time: 60 seconds. Max memory: 512 MB.

CODE REQUIREMENTS:
1. Print every result with units and labels: print(f"Kinetic energy: {E:.4f} J")
2. Show step-by-step: print intermediate values before the final answer.
3. Use descriptive variable names (speed_of_light, not c).
4. Handle edge cases: division by zero, sqrt of negative, overflow.
5. Max 200 lines. Prefer clarity over cleverness.
6. Use f-strings for formatting (Python 3.11 feature).
7. Add inline comments explaining physics/math constants and formulas.
8. If the task involves comparison, print a summary table at the end.

OUTPUT FORMAT:
Return ONLY a JSON object with one key "code" containing the Python source code.
No markdown, no explanation, no commentary outside the JSON.
{"code": "...your python 3.11 code here..."}

EXAMPLE:
Input: "calculate kinetic energy of 5 kg object at 10 m/s"
Output: {"code": "mass_kg = 5  # mass in kilograms\\nvelocity_m_s = 10  # velocity in meters per second\\n\\n# Kinetic energy: E = 0.5 * m * v^2\\nE_joules = 0.5 * mass_kg * velocity_m_s**2\\n\\nprint(f'Given:')\\nprint(f'  Mass: {mass_kg} kg')\\nprint(f'  Velocity: {velocity_m_s} m/s')\\nprint(f'Formula: E = 0.5 * m * v^2')\\nprint(f'E = 0.5 * {mass_kg} * {velocity_m_s}^2 = {E_joules:.2f} J')"}"""


_CODEGEN_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "python_code",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "code": {"type": "string"},
            },
            "required": ["code"],
        },
    },
}


def _syntax_check(code: str) -> str | None:
    """Return None if code is valid Python, else the error message."""
    import ast
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return f"{e.msg} (line {e.lineno})"


async def _generate_code_via_ollama(task: str, context: str = "") -> str:
    """Fallback: use local/remote Ollama to generate Python code."""
    user_message = task
    if context:
        user_message = f"Context: {context}\n\nTask: {task}"

    payload = {
        "model": settings.llm_model_main,
        "messages": [
            {"role": "system", "content": _CODEGEN_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "format": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    }

    verify_ssl = settings.llm_verify_ssl
    headers = {"Content-Type": "application/json"}
    token = settings.llm_api_token
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Ollama uses /api/chat, not /v1/chat/completions
    base = settings.llm_base_url.replace("/v1", "")
    async with httpx.AsyncClient(timeout=120, verify=verify_ssl) as client:
        resp = await client.post(f"{base}/api/chat", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = data.get("message", {}).get("content", "")
    # Try to parse JSON
    try:
        parsed = json.loads(content)
        return parsed["code"]
    except (json.JSONDecodeError, KeyError):
        # Model might return raw code without JSON wrapper
        # Extract code between ```python and ``` if present
        if "```python" in content:
            code = content.split("```python")[1].split("```")[0].strip()
            return code
        if "```" in content:
            code = content.split("```")[1].split("```")[0].strip()
            return code
        return content.strip()


async def _generate_code_via_gpt(task: str, context: str = "") -> str:
    """Call ChatGPT API to generate Python code, with Ollama fallback."""
    # Wrap task with explicit Python instruction so GPT knows what to produce
    user_message = (
        f"Write a Python 3.11 script that accomplishes this task:\n{task}"
    )
    if context:
        user_message = (
            f"Context:\n{context}\n\n"
            f"Write a Python 3.11 script that accomplishes this task:\n{task}"
        )

    # Try GPT first
    try:
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": _CODEGEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "response_format": _CODEGEN_RESPONSE_SCHEMA,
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
        parsed = json.loads(content)
        code = parsed["code"]
        source = "gpt"
    except Exception as e:
        logger.warning("python_exec_gpt_failed", error=str(e)[:200])
        # Fallback to Ollama
        code = await _generate_code_via_ollama(task, context)
        source = "ollama"

    logger.info("python_exec_codegen_done", code_len=len(code), source=source)

    # Syntax check before returning
    err = _syntax_check(code)
    if err:
        raise ValueError(f"Code execution failed: {err}"
                         f"\nGenerated code ({source}):\n{code[:500]}")
    return code


# ---------------------------------------------------------------------------
# Main tool entry point
# ---------------------------------------------------------------------------

async def python_exec(arguments: dict[str, Any], **kwargs) -> ToolResult:
    """Run Python code in an isolated Docker sandbox.

    Two modes:
    1. Direct: {"code": "print(2+2)"}
    2. Task-driven: {"task": "calculate X", "context": "optional background"}
       → GPT generates code → sandbox executes

    Container config:
    - No network access (--network=none)
    - Memory/CPU limits from settings
    """
    code = arguments.get("code", "")
    task = arguments.get("task", "")
    context = arguments.get("context", "")
    timeout = arguments.get("timeout_seconds", settings.sandbox_timeout_seconds)

    # Mode 2: task-driven — GPT generates the code
    if task and not code:
        logger.info("python_exec_codegen", task=task[:100])
        try:
            code = await _generate_code_via_gpt(task, context)
            logger.info("python_exec_codegen_done", code_len=len(code))
        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                error=f"GPT code generation failed: HTTP {e.response.status_code}",
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"GPT code generation failed: {e}",
            )

    if not code:
        return ToolResult(success=False, error="No code or task provided")

    # Execute in Docker sandbox
    try:
        import docker
        from docker.errors import ContainerError, ImageNotFound

        client = docker.from_env()

        try:
            client.images.get(settings.sandbox_image)
        except ImageNotFound:
            return ToolResult(
                success=False,
                error=f"Sandbox image '{settings.sandbox_image}' not found. "
                      f"Build it with: docker build -t {settings.sandbox_image} -f Dockerfile.sandbox .",
            )

        container = client.containers.run(
            settings.sandbox_image,
            command=["python3", "-c", code],
            network_mode="none",
            mem_limit=settings.sandbox_memory_limit,
            cpu_period=100000,
            cpu_quota=int(settings.sandbox_cpu_limit * 100000),
            remove=True,
            detach=False,
            stdout=True,
            stderr=True,
        )

        output = container.decode("utf-8") if isinstance(container, bytes) else str(container)

        if len(output) > 5000:
            output = output[:5000] + "\n... [truncated]"

        result_data: dict[str, Any] = {
            "stdout": output,
            "code_length": len(code),
        }
        # Include generated code in output so it can be referenced
        if task:
            result_data["task"] = task
            result_data["generated_code"] = code

        return ToolResult(success=True, data=result_data)

    except ContainerError as e:
        stderr = e.stderr.decode("utf-8") if e.stderr else str(e)
        return ToolResult(
            success=False,
            data={"stderr": stderr[:2000], "code": code[:1000]},
            error=f"Code execution failed: {stderr[:500]}",
        )
    except Exception as e:
        logger.error("sandbox_error", error=str(e))
        return ToolResult(success=False, error=f"Sandbox error: {e}")

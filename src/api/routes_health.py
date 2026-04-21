"""Health check endpoints."""

from __future__ import annotations

import httpx
from fastapi import APIRouter

from config.settings import settings
from src.api import app as app_module

router = APIRouter()


@router.get("/health")
async def health():
    """Basic application health check."""
    return {"status": "ok", "service": "researchcore", "version": "0.1.0"}


@router.get("/health/capacity")
async def health_capacity():
    """Check if server has capacity for new sessions.

    Designed for frontend polling (1/sec) to show availability before user submits.
    Returns availability per mode + LLM queue status.
    """
    from src.api.routes_research import get_session_stats
    from src.llm.client import get_llm_queue_stats

    sessions = get_session_stats()
    llm_queue = get_llm_queue_stats()

    deep_available = sessions["active_deep"] < sessions["max_deep"]
    fast_available = sessions["active_fast"] < sessions["max_fast"]

    return {
        "deep": {
            "available": deep_available,
            "active": sessions["active_deep"],
            "max": sessions["max_deep"],
            "queue_position": llm_queue["gpu_queued"],
        },
        "fast": {
            "available": fast_available,
            "active": sessions["active_fast"],
            "max": sessions["max_fast"],
        },
        "llm": llm_queue,
    }


@router.get("/health/services")
async def health_services():
    """Check connectivity to all external services."""
    results = {}

    # Check Ollama
    llm = app_module.llm_client
    if llm:
        results["ollama"] = await llm.health_check()
    else:
        results["ollama"] = False

    # Check Serper API
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.post(
                settings.serper_base_url,
                headers={
                    "X-API-KEY": settings.serper_api_key,
                    "Content-Type": "application/json",
                },
                json={"q": "test", "num": 1},
            )
            results["serper"] = resp.status_code == 200
    except Exception:
        results["serper"] = False

    # Check Zyte API
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.post(
                settings.zyte_base_url,
                auth=(settings.zyte_api_key, ""),
                json={"url": "https://example.com", "httpResponseBody": True},
            )
            results["zyte"] = resp.status_code == 200
    except Exception:
        results["zyte"] = False

    # Check Docker (for sandbox)
    try:
        import docker
        docker_client = docker.from_env()
        docker_client.ping()
        results["docker"] = True
    except Exception:
        results["docker"] = False

    # LLM queue stats
    from src.llm.client import get_llm_queue_stats
    llm_queue = get_llm_queue_stats()

    # Session stats
    from src.api.routes_research import get_session_stats
    sessions = get_session_stats()

    all_ok = all(results.values())
    return {
        "status": "ok" if all_ok else "degraded",
        "services": results,
        "llm_queue": llm_queue,
        "sessions": sessions,
    }

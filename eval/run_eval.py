"""Evaluation harness: run golden tasks and report metrics."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.metrics import EvalResult, score_answer
from src.api.app import create_tool_registry
from src.evidence_store.database import init_db
from src.llm.client import LLMClient
from src.orchestrator.runner import ResearchRunner


async def run_eval(tasks_file: str = "eval/golden_tasks.json") -> list[EvalResult]:
    """Run all golden tasks and collect metrics."""
    # Load tasks
    with open(tasks_file) as f:
        tasks = json.load(f)

    # Initialize
    await init_db()
    llm = LLMClient()
    tools = create_tool_registry()
    runner = ResearchRunner(llm=llm, tools=tools)

    results: list[EvalResult] = []

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"Running: {task['id']} - {task['query'][:60]}...")
        print(f"{'='*60}")

        start = time.monotonic()
        try:
            run_id, final = await runner.run(task["query"], deadline_minutes=10)
            elapsed = time.monotonic() - start

            result = score_answer(
                answer=final,
                expected_contains=task["expected_answer_contains"],
                time_seconds=elapsed,
                task_id=task["id"],
            )
            results.append(result)

            status = "PASS" if result.correct else "FAIL"
            print(f"  {status} | Confidence: {result.confidence:.2f} | "
                  f"Evidence coverage: {result.evidence_coverage:.2f} | "
                  f"Hallucinations: {result.hallucination_count} | "
                  f"Time: {result.time_seconds:.1f}s")

        except Exception as e:
            elapsed = time.monotonic() - start
            print(f"  ERROR: {e} ({elapsed:.1f}s)")
            results.append(EvalResult(
                task_id=task["id"],
                correct=False,
                evidence_coverage=0.0,
                hallucination_count=0,
                total_claims=0,
                steps_used=0,
                time_seconds=elapsed,
                confidence=0.0,
            ))

    # Summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    avg_coverage = sum(r.evidence_coverage for r in results) / total if total else 0
    total_hallucinations = sum(r.hallucination_count for r in results)
    avg_confidence = sum(r.confidence for r in results) / total if total else 0

    print(f"  Correctness: {correct}/{total} ({correct/total*100:.0f}%)")
    print(f"  Avg evidence coverage: {avg_coverage:.2f}")
    print(f"  Total hallucinations: {total_hallucinations}")
    print(f"  Avg confidence: {avg_confidence:.2f}")

    await llm.close()
    return results


if __name__ == "__main__":
    asyncio.run(run_eval())

"""Query type detection — determines finalize prompt style and code execution needs."""

from __future__ import annotations

import re


# ---------------------------------------------------------------------------
# Pattern libraries
# ---------------------------------------------------------------------------

_TECHNICAL_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(formula|equation|calculate|computation|derive|derivation)\b", re.IGNORECASE),
    re.compile(r"\b(формула|уравнение|рассчит|вычисл|вывод|расчёт)\b", re.IGNORECASE),
    re.compile(r"\b(blueprint|schematic|diagram|design|spec|specification)\b", re.IGNORECASE),
    re.compile(r"\b(чертёж|схема|проект|спецификац|конструкци)\b", re.IGNORECASE),
    re.compile(r"\b(physics|chemistry|engineering|nuclear|quantum|thermodynamic)\b", re.IGNORECASE),
    re.compile(r"\b(физик|хими|инженер|ядерн|квантов|термодинамик)\b", re.IGNORECASE),
    re.compile(r"\b(build|construct|create|assemble|fabricate|manufacture)\b", re.IGNORECASE),
    re.compile(r"\b(построить|создать|собрать|изготовить|сконструировать)\b", re.IGNORECASE),
    re.compile(r"\b(mass|energy|force|pressure|velocity|temperature|voltage|current|power)\b", re.IGNORECASE),
    re.compile(r"\b(масса|энерги|сила|давлени|скорость|температур|напряжени|мощность)\b", re.IGNORECASE),
    re.compile(r"\b(algorithms?|architecture|protocol|implement\w*|code)\b", re.IGNORECASE),
    re.compile(r"\b(алгоритм|архитектур|протокол|реализаци|код)\b", re.IGNORECASE),
]

_TYPO_CORRECTIONS: dict[re.Pattern, str] = {
    re.compile(r"\balgh?or[iy]th?ms?\b", re.IGNORECASE): "algorithm",
    re.compile(r"\bformul[ae]?\b", re.IGNORECASE): "formula",
    re.compile(r"\bequasion\b", re.IGNORECASE): "equation",
    re.compile(r"\bcalcul[ae]te?\b", re.IGNORECASE): "calculate",
    re.compile(r"\barchitec?ture?\b", re.IGNORECASE): "architecture",
    re.compile(r"\bimplementat?ion\b", re.IGNORECASE): "implementation",
    re.compile(r"\btemper[ae]ture?\b", re.IGNORECASE): "temperature",
    re.compile(r"\bspecif[ie]cat?ion\b", re.IGNORECASE): "specification",
    re.compile(r"\bengine?er?ing\b", re.IGNORECASE): "engineering",
    re.compile(r"\bphysic[sk]?\b", re.IGNORECASE): "physics",
    re.compile(r"\bdiagra?m\b", re.IGNORECASE): "diagram",
    re.compile(r"\bschem[ae]tic\b", re.IGNORECASE): "schematic",
    re.compile(r"\bderivat?ion\b", re.IGNORECASE): "derivation",
    re.compile(r"\bcomputat?ion\b", re.IGNORECASE): "computation",
    re.compile(r"\bprotoc[oa]l\b", re.IGNORECASE): "protocol",
}

_EXECUTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(run it|run this|execute|benchmark|profile)\b", re.IGNORECASE),
    re.compile(r"\b(test it|test this|performance test|load test|stress test)\b", re.IGNORECASE),
    re.compile(r"\b(performance metrics?|runtime metrics?)\b", re.IGNORECASE),
    re.compile(r"\b(measure|timing|latency|throughput|ops per sec)\b", re.IGNORECASE),
    re.compile(r"\b(compare .{0,30} performance|versus|vs\.?\s)", re.IGNORECASE),
    re.compile(r"\b(запусти|выполни|протестируй|замерь|бенчмарк|профилируй)\b", re.IGNORECASE),
    re.compile(r"\b(метрики|производительност|быстродействи|скорость работы)\b", re.IGNORECASE),
    re.compile(r"\(run it\)|\(test\)|\(execute\)", re.IGNORECASE),
    re.compile(r"\b(bubble|merge|quick|insertion|selection|radix|bucket|heap|tim)\s*sort", re.IGNORECASE),
    re.compile(r"\b(binary search|bfs|dfs|dijkstra|a\*|dynamic programming)\b", re.IGNORECASE),
    re.compile(r"\b(O\(n\)|O\(n log n\)|O\(n..?\)|O\(1\)|big-?o)\b", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def is_technical_query(query: str) -> bool:
    """Detect if query requires technical depth: formulas, calculations, diagrams."""
    if any(p.search(query) for p in _TECHNICAL_PATTERNS):
        return True
    for typo_pattern in _TYPO_CORRECTIONS:
        if typo_pattern.search(query):
            return True
    if any(p.search(query) for p in _EXECUTION_PATTERNS):
        return True
    return False


def needs_code_execution(query: str) -> bool:
    """Detect if query requires actual code execution in the Python sandbox."""
    if any(p.search(query) for p in _EXECUTION_PATTERNS):
        return True

    algo_pattern = re.compile(
        r"\b(bubble|merge|quick|insertion|selection|radix|bucket|heap|tim)\s*sort",
        re.IGNORECASE,
    )
    compare_pattern = re.compile(
        r"\b(compare|vs\.?|versus|against|faster|slower|better|worse)\b",
        re.IGNORECASE,
    )
    if algo_pattern.search(query) and compare_pattern.search(query):
        return True

    code_verb = re.compile(
        r"\b(implement|code|write|program|script|напиши|реализуй|закодь)\b",
        re.IGNORECASE,
    )
    algo_name = re.compile(
        r"\b(sort|search|algorithm|fibonacci|factorial|prime|matrix|graph|tree|hash)\b",
        re.IGNORECASE,
    )
    algo_typo = re.compile(r"\balgh?or[iy]th?ms?\b", re.IGNORECASE)
    has_algo = algo_name.search(query) or algo_typo.search(query)
    if code_verb.search(query) and has_algo:
        return True

    return False

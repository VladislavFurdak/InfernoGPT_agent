"""Semantic relevance scoring for evidence filtering.

No hardcoded blacklists. Uses keyword overlap + TF-IDF-like weighting
to score how relevant a piece of text is to the original research query.
Works purely on token statistics — no LLM calls, no external APIs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

# ---------------------------------------------------------------------------
# Tokenisation — lightweight, no external deps
# ---------------------------------------------------------------------------

_SPLIT = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")
_STOPWORDS_EN = frozenset(
    "a an the and or but in on at to for of is it by from with as this that "
    "be are was were been have has had do does did will would shall should can "
    "could may might not no nor so if then than too very just about also more "
    "other some such only over after before between through during each every "
    "all both few many much any most own same there here when where how what "
    "which who whom whose why because since while although though even still "
    "already yet again once never always often sometimes usually really quite "
    "i me my we our you your he she they them their its his her up out into "
    "new know get make like go see look find take want give use first last".split()
)
_STOPWORDS_RU = frozenset(
    "и в на с по не что как это для из за от до при все так уже или но "
    "его если то он она они мы вы их нет да ещё было бы был была были "
    "быть может будет когда где чем кто этот эта эти тот то тоже также "
    "очень только ещё уже потому между через после перед между которая "
    "который которые которых которому".split()
)
_STOPWORDS = _STOPWORDS_EN | _STOPWORDS_RU


def _tokenize(text: str) -> list[str]:
    """Extract lowercase word tokens, filtering stopwords."""
    return [
        w.lower()
        for w in _SPLIT.findall(text)
        if len(w) > 2 and w.lower() not in _STOPWORDS
    ]


# ---------------------------------------------------------------------------
# IDF approximation — built from a small corpus (the query + all evidence)
# ---------------------------------------------------------------------------

def _build_idf(documents: list[list[str]]) -> dict[str, float]:
    """Compute IDF for each token across the document set."""
    n_docs = len(documents)
    if n_docs == 0:
        return {}
    df: Counter = Counter()
    for doc_tokens in documents:
        unique_tokens = set(doc_tokens)
        for token in unique_tokens:
            df[token] += 1
    return {
        token: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for token, freq in df.items()
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_relevance(query: str, text: str, idf: dict[str, float] | None = None) -> float:
    """Score how relevant `text` is to `query`. Returns 0.0–1.0.

    Uses TF-IDF weighted keyword overlap:
    - Extracts tokens from both query and text
    - Weights each overlapping token by IDF (rare words count more)
    - Normalises by the sum of query token IDF weights

    If `idf` is None, falls back to simple Jaccard-like overlap.
    """
    query_tokens = _tokenize(query)
    text_tokens = _tokenize(text)

    if not query_tokens or not text_tokens:
        return 0.0

    query_set = set(query_tokens)
    text_set = set(text_tokens)
    text_counter = Counter(text_tokens)

    if idf:
        # Weighted overlap: sum of IDF for each query token found in text
        numerator = 0.0
        denominator = 0.0
        for qt in query_set:
            weight = idf.get(qt, 1.0)
            denominator += weight
            if qt in text_set:
                # Boost by log(tf+1) for tokens that appear multiple times in text
                tf_boost = min(math.log(text_counter[qt] + 1), 3.0)
                numerator += weight * tf_boost
        if denominator == 0:
            return 0.0
        score = numerator / denominator
    else:
        # Simple Jaccard-like overlap
        overlap = query_set & text_set
        if not overlap:
            return 0.0
        score = len(overlap) / len(query_set)

    return min(score, 1.0)


class RelevanceScorer:
    """Stateful scorer that builds IDF from the evidence corpus.

    Usage:
        scorer = RelevanceScorer(query)
        scorer.add_document(text1)
        scorer.add_document(text2)
        scorer.build()            # computes IDF
        score = scorer.score(text) # 0.0 - 1.0
    """

    def __init__(self, query: str, threshold: float = 0.15) -> None:
        self.query = query
        self.query_tokens = _tokenize(query)
        self.threshold = threshold
        self._documents: list[list[str]] = [self.query_tokens]  # query is doc #0
        self._idf: dict[str, float] | None = None

    def add_document(self, text: str) -> None:
        """Add a document to the corpus for IDF calculation."""
        tokens = _tokenize(text)
        if tokens:
            self._documents.append(tokens)

    def build(self) -> None:
        """Compute IDF from accumulated documents."""
        self._idf = _build_idf(self._documents)

    def score(self, text: str) -> float:
        """Score text relevance to query. Call build() first for best results."""
        return compute_relevance(self.query, text, self._idf)

    def is_relevant(self, text: str) -> bool:
        """Quick check: is this text above the relevance threshold?"""
        return self.score(text) >= self.threshold

    def score_with_url(self, text: str, url: str) -> float:
        """Score text relevance, with URL penalty for low-content domains."""
        base_score = self.score(text)

        # Penalty: very short text is likely junk (boilerplate, login pages)
        if len(text.strip()) < 40:
            base_score *= 0.3

        # Penalty: if url has no overlap with query at all (e.g. gaming site)
        url_tokens = set(_tokenize(url.replace("/", " ").replace("-", " ").replace(".", " ")))
        query_set = set(self.query_tokens)
        if url_tokens and not (url_tokens & query_set):
            # URL has zero keyword overlap — mild penalty
            base_score *= 0.7

        return min(base_score, 1.0)

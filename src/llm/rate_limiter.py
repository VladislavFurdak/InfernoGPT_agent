"""Sliding-window rate limiter for cloud LLM providers.

OpenAI (and compatible endpoints) publish per-project limits in three
dimensions:
- RPM  (requests per minute)
- TPM  (tokens per minute — input + output combined)
- TPD  (tokens per day)

Hitting any of them returns ``429`` (or occasionally a confusing
``403 model_not_found`` during burst). This limiter paces calls
client-side so the agent doesn't blow through the budget in the first
ten seconds of a deep-research run.

Design notes:
- Sliding windows kept in ``deque`` of ``(timestamp, tokens)`` tuples.
  Minute window pruned at 60 s, day window at 86400 s.
- ``acquire()`` is ``async`` and awaits as long as needed to come back
  under the caps, with a safety cap so we don't wait forever on bad
  config.
- Token cost is a best-effort estimate at call time (``estimated_tokens``)
  and is patched up afterwards via ``record()`` when we know the real usage
  from the provider response. Keeping both keeps the window accurate even
  if estimates were off.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field

from src.logging_.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SlidingWindowLimiter:
    """Pace an async stream of LLM calls against RPM / TPM / TPD caps.

    ``name`` — adapter identifier used for logs ("openai", "llama_cpp").
    A cap of ``0`` disables that dimension entirely — useful for local
    backends (Ollama) where we don't need client-side throttling.
    """

    name: str
    rpm: int = 0
    tpm: int = 0
    tpd: int = 0
    # Maximum time we'll wait inside a single acquire() before giving up.
    max_wait_s: float = 60.0

    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _minute_req: deque = field(default_factory=deque)      # (ts, _)
    _minute_tok: deque = field(default_factory=deque)      # (ts, tokens)
    _day_tok: deque = field(default_factory=deque)         # (ts, tokens)

    # ---- internal helpers ------------------------------------------------

    def _prune(self, now: float) -> None:
        minute_ago = now - 60.0
        day_ago = now - 86400.0
        while self._minute_req and self._minute_req[0][0] < minute_ago:
            self._minute_req.popleft()
        while self._minute_tok and self._minute_tok[0][0] < minute_ago:
            self._minute_tok.popleft()
        while self._day_tok and self._day_tok[0][0] < day_ago:
            self._day_tok.popleft()

    def _minute_tokens(self) -> int:
        return sum(t for _, t in self._minute_tok)

    def _day_tokens(self) -> int:
        return sum(t for _, t in self._day_tok)

    def _wait_for_rpm(self, now: float) -> float:
        """Seconds to wait until the request count drops below the RPM cap."""
        if self.rpm <= 0 or len(self._minute_req) < self.rpm:
            return 0.0
        # The oldest entry expires at now + (60 - age). Wait that long.
        oldest_ts = self._minute_req[0][0]
        return max(0.0, 60.0 - (now - oldest_ts) + 0.05)

    def _wait_for_tpm(self, now: float, want: int) -> float:
        """Seconds to wait until minute-window has room for ``want`` tokens."""
        if self.tpm <= 0 or self._minute_tokens() + want <= self.tpm:
            return 0.0
        # Pop entries in order and return the timestamp when enough tokens age out.
        needed = self._minute_tokens() + want - self.tpm
        freed = 0
        for ts, tok in self._minute_tok:
            freed += tok
            if freed >= needed:
                return max(0.0, 60.0 - (now - ts) + 0.05)
        return 0.0

    # ---- public API ------------------------------------------------------

    async def acquire(self, estimated_tokens: int) -> None:
        """Block until sending one more call with ~``estimated_tokens`` stays
        inside RPM / TPM / TPD caps.
        """
        if self.rpm <= 0 and self.tpm <= 0 and self.tpd <= 0:
            return  # limiter is effectively off

        deadline = time.monotonic() + self.max_wait_s
        while True:
            now = time.monotonic()
            async with self._lock:
                self._prune(now)

                if self.tpd > 0 and self._day_tokens() + estimated_tokens > self.tpd:
                    # Day cap is a hard stop; waiting would be hours.
                    logger.error(
                        "rate_limit_tpd_exceeded",
                        provider=self.name,
                        used=self._day_tokens(),
                        cap=self.tpd,
                    )
                    raise RuntimeError(
                        f"{self.name}: TPD cap reached "
                        f"({self._day_tokens()}/{self.tpd} tokens today)"
                    )

                wait_rpm = self._wait_for_rpm(now)
                wait_tpm = self._wait_for_tpm(now, estimated_tokens)
                wait = max(wait_rpm, wait_tpm)

                if wait <= 0:
                    # Reserve the slot (record request now; tokens get patched later).
                    self._minute_req.append((now, 1))
                    self._minute_tok.append((now, estimated_tokens))
                    self._day_tok.append((now, estimated_tokens))
                    return

            # Release lock before sleeping so other waiters can re-check.
            if time.monotonic() + wait > deadline:
                logger.warning(
                    "rate_limit_wait_too_long",
                    provider=self.name,
                    wait_s=round(wait, 2),
                    max_wait_s=self.max_wait_s,
                    minute_req=len(self._minute_req),
                    minute_tok=self._minute_tokens(),
                )
                # Proceed anyway — better to get a 429 than to hang forever.
                async with self._lock:
                    now = time.monotonic()
                    self._minute_req.append((now, 1))
                    self._minute_tok.append((now, estimated_tokens))
                    self._day_tok.append((now, estimated_tokens))
                return

            logger.info(
                "rate_limit_wait",
                provider=self.name,
                wait_s=round(wait, 2),
                reason="rpm" if wait_rpm >= wait_tpm else "tpm",
            )
            await asyncio.sleep(wait)

    async def record(self, actual_tokens: int) -> None:
        """Patch the last reservation with the real token count reported by
        the backend. Called after ``generate()`` returns.
        """
        if actual_tokens <= 0:
            return
        async with self._lock:
            # Replace the most recent reservation's token count.
            if self._minute_tok:
                ts, _est = self._minute_tok.pop()
                self._minute_tok.append((ts, actual_tokens))
            if self._day_tok:
                ts, _est = self._day_tok.pop()
                self._day_tok.append((ts, actual_tokens))

    def snapshot(self) -> dict:
        """Current usage for /health endpoints and diagnostics."""
        now = time.monotonic()
        self._prune(now)
        return {
            "provider": self.name,
            "rpm_used": len(self._minute_req),
            "rpm_cap": self.rpm,
            "tpm_used": self._minute_tokens(),
            "tpm_cap": self.tpm,
            "tpd_used": self._day_tokens(),
            "tpd_cap": self.tpd,
        }

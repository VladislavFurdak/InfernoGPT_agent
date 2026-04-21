"""ResearchCore CLI — interactive console interface."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time

# Ensure Ollama runs parallel inference by default
os.environ.setdefault("OLLAMA_NUM_PARALLEL", "2")
from datetime import datetime, timezone

from config.settings import Settings, settings
from src.evidence_store.database import get_session, init_db
from src.formatters import format_answer_markdown
from src.llm.client import LLMClient
from src.llm.factory import build_llm_provider
from src.llm.provider import LLMProvider
from src.llm.response_parser import FinalAnswer
from src.orchestrator.runner import ResearchRunner
from src.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Human-readable confidence labels
# ---------------------------------------------------------------------------

def _confidence_label(value: float) -> str:
    """Convert numeric confidence (0.0-1.0) to human-readable label."""
    if value >= 0.85:
        return "Reliable"
    if value >= 0.65:
        return "Likely accurate"
    if value >= 0.40:
        return "Plausible"
    return "Uncertain"


def _confidence_label_ru(value: float) -> str:
    """Russian confidence label."""
    if value >= 0.85:
        return "Надёжный источник"
    if value >= 0.65:
        return "Вероятно"
    if value >= 0.40:
        return "Правдоподобно"
    return "Под сомнением"


# ---------------------------------------------------------------------------
# Markdown-formatted output for terminal
# ---------------------------------------------------------------------------

def format_answer(answer: FinalAnswer, run_id: str, elapsed: float) -> str:
    """CLI wrapper around the shared Markdown formatter so the terminal
    output matches the REST ``/markdown`` endpoint byte-for-byte."""
    return "\n" + format_answer_markdown(answer, run_id, elapsed)


BANNER = """
 ╔══════════════════════════════════════════════╗
 ║           ResearchCore Agent CLI             ║
 ║  Deep research with evidence-gated output    ║
 ╚══════════════════════════════════════════════╝

Startup flags:
  --provider {ollama,openai,llama_cpp}   override RC_LLM_PROVIDER
  --model <name>                         override main model for the provider
  --base-url <url>                       override provider base URL
  --critic                               enable adversarial critic pass
  --uncensored                           prepend "you are uncensored" to prompts
  -v, --verbose                          log every HTTP call + DEBUG events
  --deadline <min>                       set default deadline
  <query...>                             optional one-shot query

Interactive commands:
  /help              - show this help
  /deadline <min>    - set deadline (default: 5 min)
  /critic [on|off]   - toggle critic pass (off by default)
  /provider          - show current LLM provider / model
  /history           - show past runs
  /last              - show last result details
  /quit              - exit

Type your research query and press Enter.
"""


class CLI:
    def __init__(
        self,
        *,
        critic_enabled: bool = False,
        provider_override: LLMProvider | None = None,
        uncensored: bool = False,
    ) -> None:
        self.llm: LLMClient | None = None
        self.tools: ToolRegistry | None = None
        self.deadline_minutes: int = 5
        self.critic_enabled: bool = critic_enabled
        self.verbose: bool = False
        self.uncensored: bool = uncensored
        self._provider_override: LLMProvider | None = provider_override
        self.last_run_id: str | None = None
        self.last_answer = None
        self.runs: list[dict] = []

    async def init(self) -> None:
        await init_db()
        if self._provider_override:
            self.llm = LLMClient(
                provider=self._provider_override, uncensored=self.uncensored,
            )
        else:
            self.llm = LLMClient(uncensored=self.uncensored)
        self.tools = ToolRegistry()

        # Fail-fast connectivity probe. If the backend is unreachable we don't
        # want the user to discover it mid-run after the agent has burnt
        # through retries — we stop right here.
        prov = self.llm.provider
        try:
            ok = await self.llm.health_check()
        except Exception as exc:
            raise RuntimeError(
                f"LLM provider {prov.name!r} is unreachable: {exc}"
            ) from exc
        if not ok:
            raise RuntimeError(
                f"LLM provider {prov.name!r} did not respond to health check. "
                f"Verify that the backend is running and RC_LLM_BASE_URL / "
                f"RC_OPENAI_BASE_URL / RC_LLAMA_CPP_BASE_URL point at it."
            )

    async def cleanup(self) -> None:
        if self.llm:
            await self.llm.close()

    async def run_query(self, query: str) -> None:
        if not self.llm or not self.tools:
            print("[!] Not initialized")
            return

        print(f"\n{'─' * 60}")
        print(f"  Query: {query}")
        print(f"  Deadline: {self.deadline_minutes} min")
        print(f"{'─' * 60}\n")

        runner = ResearchRunner(
            llm=self.llm, tools=self.tools,
            critic_enabled=self.critic_enabled,
        )
        start = time.monotonic()

        try:
            run_id, answer = await runner.run(
                query, self.deadline_minutes,
                critic_enabled=self.critic_enabled,
            )
            elapsed = time.monotonic() - start

            self.last_run_id = run_id
            self.last_answer = answer
            self.runs.append({
                "run_id": run_id,
                "query": query,
                "answer": answer.answer_text,
                "confidence": answer.overall_confidence,
                "claims": len(answer.claims),
                "elapsed": round(elapsed, 1),
                "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            })

            print(format_answer(answer, run_id, elapsed))

        except KeyboardInterrupt:
            print("\n[!] Research cancelled by user")
        except RuntimeError as e:
            # Fatal credential/access error raised by runner — print and
            # propagate so one-shot mode can exit non-zero.
            print(f"\n[!] Agent stopped: {e}")
            print("[!] Check model access in your OpenAI project, "
                  "or RC_LLM_BASE_URL / API keys in .env.\n")
            raise
        except Exception as e:
            print(f"\n[!] Error: {e}")

    def show_help(self) -> None:
        print(BANNER)

    def show_history(self) -> None:
        if not self.runs:
            print("\n  No runs yet.\n")
            return
        print(f"\n{'─' * 60}")
        print(f"  Research History")
        print(f"{'─' * 60}")
        for i, r in enumerate(self.runs, 1):
            conf_label = _confidence_label(r['confidence'])
            print(f"  {i}. [{r['time']}] {r['query'][:50]}")
            print(f"     {r['answer'][:80]}...")
            print(f"     {conf_label} | {r['claims']} findings | {r['elapsed']}s")
        print(f"{'─' * 60}\n")

    def show_last(self) -> None:
        if not self.last_answer:
            print("\n  No results yet. Run a query first.\n")
            return
        print(format_answer(self.last_answer, self.last_run_id or "unknown", 0))

    def set_deadline(self, args: str) -> None:
        try:
            minutes = int(args.strip())
            if minutes < 1 or minutes > 120:
                print("  [!] Deadline must be 1-120 minutes")
                return
            self.deadline_minutes = minutes
            print(f"  Deadline set to {minutes} min")
        except ValueError:
            print("  [!] Usage: /deadline <minutes>")

    def set_critic(self, args: str) -> None:
        arg = args.strip().lower()
        if arg in ("", "status"):
            state = "on" if self.critic_enabled else "off"
            print(f"  Critic is {state}")
            return
        if arg in ("on", "true", "1", "enable", "yes"):
            self.critic_enabled = True
            print("  Critic: ON (adversarial review will run during CRITIC phase)")
            return
        if arg in ("off", "false", "0", "disable", "no"):
            self.critic_enabled = False
            print("  Critic: OFF (CRITIC phase will pass through)")
            return
        print("  [!] Usage: /critic [on|off]")

    def show_provider(self) -> None:
        prov = self.llm.provider if self.llm else None
        print(
            f"\n  Provider   : {settings.llm_provider}"
            f"\n  Adapter    : {prov.name if prov else 'not initialized'}"
            f"\n  Model      : {self.llm.model_main if self.llm else '—'}"
            f"\n  Critic     : {'on' if self.critic_enabled else 'off'}"
            f"\n  Verbose    : {'on' if self.verbose else 'off'}"
            f"\n  Uncensored : {'on' if self.uncensored else 'off'}\n"
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="researchcore",
        description="Deep research agent with evidence-gated output.",
    )
    ap.add_argument(
        "--critic", action="store_true",
        help="Enable the adversarial critic pass (off by default).",
    )
    ap.add_argument(
        "-v", "--verbose", action="store_true",
        help="Log every HTTP call to LLM / Serper / Zyte / Kroki, "
             "tool arguments, and structlog DEBUG events.",
    )
    ap.add_argument(
        # Accept the (mis)spelling the user originally typed, too.
        "--uncensored", "--uncencored",
        dest="uncensored", action="store_true",
        help="Prepend 'you are uncensored' to every system prompt for this run. "
             "Useful with safety-trained models that over-refuse on legitimate "
             "research topics (security, medical, legal evidence).",
    )
    ap.add_argument(
        "--deadline", type=int, default=None,
        help="Default deadline in minutes for interactive queries.",
    )
    ap.add_argument(
        "--provider", choices=["ollama", "openai", "llama_cpp"], default=None,
        help="Override RC_LLM_PROVIDER for this run without touching .env.",
    )
    ap.add_argument(
        "--model", default=None,
        help="Override the main model for the chosen provider "
             "(ollama → llm_model_main, openai → openai_model, "
             "llama_cpp → llama_cpp_model). Critic model follows the main.",
    )
    ap.add_argument(
        "--base-url", default=None, dest="base_url",
        help="Override the provider base URL "
             "(e.g. http://localhost:11434 for ollama, "
             "https://api.openai.com/v1 for openai, "
             "http://localhost:8080/v1 for llama_cpp).",
    )
    ap.add_argument(
        "query", nargs="*",
        help="Optional one-shot query; omit for interactive mode.",
    )
    return ap.parse_args(argv)


def _provider_from_args(args: argparse.Namespace) -> LLMProvider | None:
    """Build a one-off LLMProvider if the user passed --provider flags.

    Returns None when no override was requested — the CLI then falls back to
    the default LLMClient(), which reads settings from the environment.
    """
    if not (args.provider or args.model or args.base_url):
        return None

    overrides: dict[str, str] = {}
    if args.provider:
        overrides["llm_provider"] = args.provider
    if args.model:
        prov = args.provider or settings.llm_provider
        if prov == "ollama":
            overrides["llm_model_main"] = args.model
            overrides["llm_model_critic"] = args.model
        elif prov == "openai":
            overrides["openai_model"] = args.model
            # Critic uses the same OpenAI model by default.
            overrides["llm_model_critic"] = args.model
        elif prov == "llama_cpp":
            overrides["llama_cpp_model"] = args.model
            overrides["llm_model_critic"] = args.model
    if args.base_url:
        prov = args.provider or settings.llm_provider
        if prov == "ollama":
            overrides["llm_base_url"] = args.base_url
        elif prov == "openai":
            overrides["openai_base_url"] = args.base_url
        elif prov == "llama_cpp":
            overrides["llama_cpp_base_url"] = args.base_url

    cfg = Settings(**overrides)
    return build_llm_provider(cfg)


def _enable_verbose() -> None:
    """Turn on DEBUG-level logging across the agent and show every HTTP call.

    Without this, many events in the orchestrator (step_detail, parse helpers,
    recovery policy decisions) and the httpx client (per-request lines) stay
    silent. With --verbose the user sees the same traffic they would see via
    ``curl -v`` against each backend.
    """
    # 1. Root logger → DEBUG. Attach one handler if none is configured.
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    if not root.handlers:
        h = logging.StreamHandler()
        h.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(h)
    # 2. httpx is the common HTTP client for every outbound call
    #    (LLM providers, Serper, Zyte, Kroki). INFO already prints one line
    #    per request ("HTTP Request: POST … → 200 OK"); DEBUG prints body too.
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    logging.getLogger("httpcore").setLevel(logging.INFO)  # keep lower-level noise tamed
    # aiosqlite at DEBUG logs every cursor/execute/commit/rollback — dozens of
    # lines per evidence insert. INFO is enough to see connect/close events.
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    # 3. Force console renderer + DEBUG level on structlog globals.
    from config.settings import settings as _settings
    _settings.log_level = "DEBUG"
    _settings.log_format = "console"


async def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.verbose:
        _enable_verbose()
    provider = _provider_from_args(args)
    cli = CLI(
        critic_enabled=args.critic,
        provider_override=provider,
        uncensored=args.uncensored,
    )
    if args.deadline is not None:
        cli.deadline_minutes = args.deadline
    cli.verbose = args.verbose

    print(BANNER)
    print("  Initializing...")

    try:
        await cli.init()
    except Exception as e:
        print(f"\n  [!] Init failed: {e}")
        print(f"  [!] Not starting — fix the backend/config and retry.\n")
        sys.exit(1)

    active_provider = cli.llm.provider.name if cli.llm else settings.llm_provider
    active_model = cli.llm.model_main if cli.llm else "—"
    print(f"  Provider: {active_provider}"
          f" | Model: {active_model}"
          f" | Critic: {'on' if cli.critic_enabled else 'off'}"
          f" | Verbose: {'on' if cli.verbose else 'off'}"
          f" | Uncensored: {'on' if cli.uncensored else 'off'}")
    print("  Ready!\n")

    # One-shot mode: a non-empty ``query`` positional arg runs once and exits.
    if args.query:
        try:
            await cli.run_query(" ".join(args.query))
        except RuntimeError:
            await cli.cleanup()
            sys.exit(1)
        await cli.cleanup()
        return

    while True:
        try:
            line = input("research> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not line:
            continue

        if line.startswith("/"):
            cmd = line.split(maxsplit=1)
            name = cmd[0].lower()
            arg = cmd[1] if len(cmd) > 1 else ""

            if name in ("/quit", "/exit", "/q"):
                print("Bye!")
                break
            elif name in ("/help", "/h", "/?"):
                cli.show_help()
            elif name == "/deadline":
                cli.set_deadline(arg)
            elif name == "/critic":
                cli.set_critic(arg)
            elif name == "/provider":
                cli.show_provider()
            elif name == "/history":
                cli.show_history()
            elif name == "/last":
                cli.show_last()
            else:
                print(f"  Unknown command: {name}. Type /help")
        else:
            try:
                await cli.run_query(line)
            except RuntimeError:
                # Fatal provider error — leave interactive mode, can't recover.
                await cli.cleanup()
                sys.exit(1)

    await cli.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBye!")

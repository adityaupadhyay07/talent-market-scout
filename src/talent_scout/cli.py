"""Command-line interface: run the agent, answer its pauses, save the brief."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .config import ConfigError, Settings
from .guards import RedactSecretsFilter

PAUSE_TYPES = ("clarification", "plan_review")
# A responder turns a pause payload into (reply, source); source is recorded in transcript.json.
Responder = Callable[[dict[str, Any]], tuple[Any, str]]


def _open_store(path: Path):
    from langgraph.store.sqlite import SqliteStore

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store, conn


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def _interactive_answer(payload: dict[str, Any]) -> tuple[Any, str]:
    if payload.get("type") == "clarification":
        print(f"\nThe agent needs clarification (round {payload['round']}):")
        answers: dict[str, str] = {}
        for i, question in enumerate(payload["questions"], start=1):
            answers[question] = _ask(f"  {i}. {question}\n     > ").strip()
        return answers, "interactive"
    if payload.get("type") == "plan_review":
        print("\nProposed search plan:")
        print(json.dumps(payload["plan"], indent=2))
        print(payload.get("how_to_reply", ""))
        return (_ask("  approve / JSON edits > ").strip() or "approve"), "interactive"
    raise RuntimeError(f"Unknown pause type: {payload.get('type')!r}")


def _no_terminal(payload: dict[str, Any]) -> tuple[Any, str]:
    raise ConfigError(
        f"The agent paused for {payload.get('type')}, but stdin is not interactive. "
        "Pass --answers-file to answer pauses in non-interactive runs."
    )


def load_answers(path: Path) -> dict[str, list[Any]]:
    """Read an answers file shaped like {"clarification": [reply, ...], "plan_review": [reply, ...]}."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Answers file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Answers file {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(
            'Answers file must be a JSON object such as {"clarification": ["Software engineer, Austin"], '
            '"plan_review": ["approve"]}'
        )
    unknown = sorted(set(data) - set(PAUSE_TYPES))
    if unknown:
        raise ConfigError(f"Answers file has unknown keys {unknown}; allowed keys: {', '.join(PAUSE_TYPES)}")
    return {kind: list(value) if isinstance(value, list) else [value] for kind, value in data.items()}


def _scripted(answers: dict[str, list[Any]]) -> Responder:
    """Reply to each pause from the queue for its own type, so a reply never lands on the wrong pause."""
    queues = {kind: list(answers.get(kind, [])) for kind in PAUSE_TYPES}

    def respond(payload: dict[str, Any]) -> tuple[Any, str]:
        kind = payload.get("type")
        if kind not in queues:
            raise RuntimeError(f"Unknown pause type: {kind!r}")
        if queues[kind]:
            value = queues[kind].pop(0)
            print(f"\n[answers file -> {kind}] {json.dumps(value, ensure_ascii=False)}")
            return value, "answers_file"
        if kind == "plan_review":
            print("\n[default -> plan_review] approve (no reply left in the answers file)")
            return "approve", "default"
        print(
            f"\n[default -> clarification round {payload.get('round')}] no reply left in the answers file; "
            "sending an empty answer, so the agent proceeds on its stated assumptions.",
            file=sys.stderr,
        )
        return "", "default"

    return respond


def run(args: argparse.Namespace) -> int:
    from .adzuna import AdzunaClient
    from .graph import QUOTA_HINT, build_graph
    from .llm import LangChainModels

    settings = Settings.from_env()
    responder: Responder
    if args.answers_file:
        responder = _scripted(load_answers(Path(args.answers_file)))
    elif sys.stdin.isatty():
        responder = _interactive_answer
    else:
        responder = _no_terminal  # only fails if the run actually pauses

    models = LangChainModels(
        settings.model,
        settings.fallback_model,
        requests_per_minute=settings.llm_requests_per_minute,
        max_output_tokens=settings.max_output_tokens,
        thinking_level=settings.thinking_level,
    )
    client = AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key)
    store, conn = _open_store(settings.store_path)
    try:
        app = build_graph(
            models=models, client=client, settings=settings, checkpointer=InMemorySaver(), store=store
        )
        thread_id = args.thread_id or str(uuid.uuid4())
        config = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": args.user_id,
                "review_plan": not args.auto_approve_plan,
            },
            "recursion_limit": 100,
        }
        request: dict[str, Any] = {"raw_text": args.request}
        if args.currency:
            request["currency"] = args.currency.upper()
        if args.seniority:
            request["seniority"] = args.seniority
        if args.work_mode:
            request["work_mode"] = args.work_mode

        transcript: list[dict[str, Any]] = []
        print(f"Running Talent Market Scout on: {args.request!r} (thread {thread_id})")
        app.invoke({"request": request}, config)
        while True:
            snapshot = app.get_state(config)
            if not snapshot.interrupts:
                break
            payload = snapshot.interrupts[0].value
            reply, source = responder(payload)
            transcript.append({"pause": payload, "reply": reply, "source": source})
            app.invoke(Command(resume=reply), config)

        values = app.get_state(config).values
        markdown = values.get("brief_markdown") or "# No brief produced\n"
        brief = values.get("brief")
        out = Path(args.out) if args.out else None
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / "brief.md").write_text(markdown, encoding="utf-8")
            (out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
            (out / "transcript.json").write_text(
                json.dumps({"request": request, "pauses": transcript}, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            print(f"\nSaved brief.md, brief.json and transcript.json to {out}/")
        print("\n" + markdown)
        if any(QUOTA_HINT in w for w in values.get("warnings") or []):
            print(
                "Warning: the LLM hit a rate limit or its daily quota during this run, so some steps used "
                "fallbacks and the brief is weaker than usual. See 'Free-tier limits' in the README.",
                file=sys.stderr,
            )
        return 0 if brief else 2
    finally:
        client.close()
        conn.close()


def show_graph(_: argparse.Namespace) -> int:
    from .graph import build_graph

    class _NoModels:
        name = "none"

        def structured(self, schema):  # pragma: no cover - never invoked when drawing
            raise RuntimeError("not available")

        def with_tools(self, tools):
            from langchain_core.runnables import RunnableLambda

            return RunnableLambda(lambda _: None)

    class _NoClient:
        def search(self, **_: Any):  # pragma: no cover
            raise RuntimeError("not available")

    settings = Settings.from_env(require_keys=False)
    app = build_graph(models=_NoModels(), client=_NoClient(), settings=settings)
    print(app.get_graph().draw_mermaid())
    return 0


def _configure_logging(verbose: bool) -> None:
    """Debug logging for our code without ever printing credentials.

    The HTTP client logs every request URL at INFO level, and Adzuna takes its key as a URL parameter, so
    those loggers stay at WARNING even in verbose mode, and every record passes through a redaction filter.
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    redactor = RedactSecretsFilter()
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, RedactSecretsFilter) for f in handler.filters):
            handler.addFilter(redactor)
    for name in ("httpx", "httpcore"):
        library = logging.getLogger(name)
        library.setLevel(logging.WARNING)
        if not any(isinstance(f, RedactSecretsFilter) for f in library.filters):
            library.addFilter(redactor)


def main(argv: list[str] | None = None) -> int:
    # Briefs contain non-ASCII (badges, currency names); never crash on a console that can't encode them.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(prog="scout", description="Talent Market Scout agent")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="produce a market brief for a hiring request")
    p_run.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    p_run.add_argument("--currency", help="ISO currency for pay (needs SCOUT_FX_RATES if not the market's)")
    p_run.add_argument("--seniority", choices=["intern", "entry", "mid", "senior", "lead", "principal", "executive"])
    p_run.add_argument("--work-mode", choices=["remote", "hybrid", "onsite"])
    p_run.add_argument("--auto-approve-plan", action="store_true", help="skip the search-plan review pause")
    p_run.add_argument(
        "--answers-file",
        help='JSON object of replies keyed by pause type, e.g. {"clarification": [...], "plan_review": [...]}',
    )
    p_run.add_argument("--out", help="directory to write brief.md, brief.json and transcript.json")
    p_run.add_argument("--user-id", default="default", help="key for remembered preferences")
    p_run.add_argument("--thread-id", help="checkpoint thread id (default: random)")
    p_run.set_defaults(func=run)

    p_graph = sub.add_parser("graph", help="print the graph as Mermaid")
    p_graph.set_defaults(func=show_graph)

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

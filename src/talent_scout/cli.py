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


def _interactive_answer(payload: dict[str, Any]) -> Any:
    if payload.get("type") == "clarification":
        print(f"\nThe agent needs clarification (round {payload['round']}):")
        answers: dict[str, str] = {}
        for i, question in enumerate(payload["questions"], start=1):
            answers[question] = _ask(f"  {i}. {question}\n     > ").strip()
        return answers
    if payload.get("type") == "plan_review":
        print("\nProposed search plan:")
        print(json.dumps(payload["plan"], indent=2))
        print(payload.get("how_to_reply", ""))
        return _ask("  approve / JSON edits > ").strip() or "approve"
    raise RuntimeError(f"Unknown pause type: {payload.get('type')!r}")


def _scripted(answers: list[Any]) -> Callable[[dict[str, Any]], Any]:
    queue = list(answers)

    def answer(payload: dict[str, Any]) -> Any:
        if payload.get("type") == "plan_review" and (not queue or not isinstance(queue[0], (str, dict, bool))):
            return "approve"
        if not queue:
            raise RuntimeError(
                f"Answers file ran out at a {payload.get('type')} pause: {json.dumps(payload, default=str)[:300]}"
            )
        value = queue.pop(0)
        print(f"\n[scripted answer to {payload.get('type')}] {json.dumps(value)}")
        return value

    return answer


def run(args: argparse.Namespace) -> int:
    from .adzuna import AdzunaClient
    from .graph import build_graph
    from .llm import LangChainModels

    settings = Settings.from_env()
    models = LangChainModels(settings.model, settings.fallback_model)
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

        if args.answers_file:
            answers = json.loads(Path(args.answers_file).read_text(encoding="utf-8"))
            if not isinstance(answers, list):
                raise ConfigError("--answers-file must contain a JSON list (one entry per pause)")
            responder = _scripted(answers)
        elif sys.stdin.isatty():
            responder = _interactive_answer
        else:
            raise ConfigError("stdin is not interactive; pass --answers-file to answer the agent's pauses")

        transcript: list[dict[str, Any]] = []
        print(f"Running Talent Market Scout on: {args.request!r} (thread {thread_id})")
        app.invoke({"request": request}, config)
        while True:
            snapshot = app.get_state(config)
            if not snapshot.interrupts:
                break
            payload = snapshot.interrupts[0].value
            reply = responder(payload)
            transcript.append({"pause": payload, "reply": reply})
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Talent Market Scout agent")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="produce a market brief for a hiring request")
    p_run.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    p_run.add_argument("--currency", help="ISO currency for pay (needs SCOUT_FX_RATES if not the market's)")
    p_run.add_argument("--seniority", choices=["intern", "entry", "mid", "senior", "lead", "principal", "executive"])
    p_run.add_argument("--work-mode", choices=["remote", "hybrid", "onsite"])
    p_run.add_argument("--auto-approve-plan", action="store_true", help="skip the search-plan review pause")
    p_run.add_argument("--answers-file", help="JSON list of replies for pauses (non-interactive runs)")
    p_run.add_argument("--out", help="directory to write brief.md, brief.json and transcript.json")
    p_run.add_argument("--user-id", default="default", help="key for remembered preferences")
    p_run.add_argument("--thread-id", help="checkpoint thread id (default: random)")
    p_run.set_defaults(func=run)

    p_graph = sub.add_parser("graph", help="print the graph as Mermaid")
    p_graph.set_defaults(func=show_graph)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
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

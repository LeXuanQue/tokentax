"""``tokentax strategies``: compare prompt strategies on Belebele for tokens and accuracy."""

from __future__ import annotations

import argparse
import sys
from functools import partial

from tokentax.evaluate import (
    append_record,
    load_records,
    planned_calls,
    record_key,
    run_eval,
    summarize,
    summary_markdown,
)
from tokentax.llm import EFFORT_LEVELS, PROVIDER_PRESETS, ChatClient, DryRunClient, create_client
from tokentax.prompts import ALL_STRATEGIES, NATIVE_STRATEGIES, NATIVE_TEMPLATES, STRATEGIES
from tokentax.tasks import load_belebele
from tokentax.tokenizers import load_counter

DEFAULT_LIMIT = 50


def add_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("strategies", help="Compare prompt strategies: tokens vs accuracy")
    p.add_argument("--data", required=True, help="Directory with Belebele <lang>.jsonl files")
    p.add_argument("--langs", nargs="+", required=True)
    p.add_argument(
        "--strategies",
        nargs="+",
        default=list(STRATEGIES),
        help=f"Any of {', '.join(ALL_STRATEGIES)}",
    )
    p.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Questions per language")
    p.add_argument("--dry-run", action="store_true", help="Count prompt tokens only, no API calls")
    p.add_argument("-t", "--tokenizer", default="tiktoken:o200k_base", help="Used with --dry-run")
    p.add_argument("--model", help="Model name for the selected provider API")
    p.add_argument(
        "--provider",
        choices=sorted(PROVIDER_PRESETS),
        help="Optional provider preset (auto-sets base URL and API key env var)",
    )
    p.add_argument("--base-url", help="Override API base URL")
    p.add_argument("--api-key-env", help="Override API key environment variable name")
    p.add_argument("--effort", choices=EFFORT_LEVELS, help="Thinking/reasoning effort level")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", help="JSONL file of every call; reruns skip calls already in it")


def _client(args: argparse.Namespace) -> ChatClient:
    if args.dry_run:
        return DryRunClient(load_counter(args.tokenizer))
    if not args.model:
        raise ValueError("Pass --model (with an API key) or --dry-run")
    return create_client(
        args.model,
        provider=getattr(args, "provider", None),
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        effort=getattr(args, "effort", None),
    )


def run(args: argparse.Namespace) -> int:
    unknown = sorted(set(args.strategies) - set(ALL_STRATEGIES))
    if unknown:
        raise ValueError(f"Unknown strategies {unknown}; choose from {list(ALL_STRATEGIES)}")
    client = _client(args)
    items = [item for lang in args.langs for item in load_belebele(args.data, lang, args.limit)]

    has_native = bool(set(args.strategies) & NATIVE_STRATEGIES)
    for lang in args.langs:
        if has_native and lang not in NATIVE_TEMPLATES:
            print(
                f"note: no native template for {lang}; skipping native strategies there",
                file=sys.stderr,
            )

    wanted = {
        record_key(client.model, s, item.lang, item.item_id)
        for item, s in planned_calls(items, args.strategies)
    }
    previous = [r for r in load_records(args.out) if r.key in wanted] if args.out else []
    if previous:
        print(f"{len(previous)} already done, resuming", file=sys.stderr)

    new, failures = run_eval(
        items,
        args.strategies,
        client,
        max_tokens=args.max_tokens,
        workers=args.workers,
        done_keys={r.key for r in previous},
        on_record=partial(append_record, args.out) if args.out else None,
    )
    for failure in failures:
        print(f"failed: {failure}", file=sys.stderr)

    sys.stdout.write(summary_markdown(summarize([*previous, *new]), show_accuracy=not args.dry_run))
    return 1 if failures else 0

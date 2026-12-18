"""Command line interface for ``tokentax``."""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from tokentax import strategy_cli
from tokentax.corpus import ParallelCorpus, load_parallel_dir, load_sample
from tokentax.llm import (
    EFFORT_LEVELS,
    PROVIDER_PRESETS,
    ChatClient,
    ChatMessage,
    Completion,
    DryRunClient,
    create_client,
)
from tokentax.measure import DEFAULT_PIVOT, measure
from tokentax.middleware import OptimizingClient, audit_cache_prefix
from tokentax.normalize import inspect_text, normalize_text
from tokentax.optimize import OutputStyle, optimize_with_report
from tokentax.pricing import (
    compute_cost,
    estimate_prices,
    find_price,
    load_parity_table,
    load_prices,
    prices_csv,
    prices_markdown,
    route_cheapest,
)
from tokentax.rag import pack_rag_context
from tokentax.report import to_csv, to_markdown
from tokentax.tokenizers import load_counter

EXIT_OK = 0
EXIT_ISSUES = 1
EXIT_USAGE = 2
OFF_PEAK_MULTIPLIER = 0.5  # DeepSeek bills off-peak hours at half the peak rate

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_ASK_STYLES = ("concise", "bullets", "json", "direct", "none")


class _DryRunRecorder:
    def __init__(self, inner: DryRunClient) -> None:
        self._inner = inner
        self.messages: tuple[ChatMessage, ...] = ()

    @property
    def model(self) -> str:
        return self._inner.model

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        self.messages = tuple(messages)
        return self._inner.complete(messages, max_tokens)


def _add_pricing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lang", default="vie_Latn", help="Target language code (default: vie_Latn)"
    )
    parser.add_argument("--measurements", type=Path, help="Optional CSV from `tokentax measure`")
    parser.add_argument("--prices", type=Path, help="Optional JSON file of model prices")
    parser.add_argument("--providers", nargs="+", help="Filter by provider names")
    parser.add_argument("--cache-hit", type=float, default=0.0, help="Prompt cache hit rate 0..1")
    parser.add_argument("--input-ratio", type=float, default=1.0, help="Input weight in blend")
    parser.add_argument("--output-ratio", type=float, default=1.0, help="Output weight in blend")
    parser.add_argument("--currency", default="USD", help="Display currency (e.g. USD, VND)")
    parser.add_argument(
        "--fx-rate", type=float, default=1.0, help="Multiplier from USD to currency"
    )
    parser.add_argument("--format", choices=("md", "csv"), default="md")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tokentax", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="Run a zero-config offline Vietnamese savings demo")
    d.add_argument("-t", "--tokenizer", default="bytes", help="Tokenizer spec (default: bytes)")

    a = sub.add_parser("ask", help="Send an optimized Vietnamese/multilingual prompt to an LLM")
    a.add_argument("prompt", help="User question or prompt")
    a.add_argument("--context", nargs="+", type=Path, help="Optional RAG context text files")
    a.add_argument("--max-context-tokens", type=int, help="Token budget for RAG context pruning")
    a.add_argument("--system", help="Optional system prompt")
    a.add_argument("--style", choices=_ASK_STYLES, default="concise")
    a.add_argument("--normalize-caps", action="store_true")
    a.add_argument("--compact-json", action="store_true")
    a.add_argument("--provider", choices=sorted(PROVIDER_PRESETS))
    a.add_argument("--model", help="Model ID (e.g. gemini-4-neon, claude-opus-5-5, gpt-4o-mini)")
    a.add_argument("--base-url", help="Override API base URL")
    a.add_argument("--api-key-env", help="Override API key environment variable name")
    a.add_argument("--effort", choices=EFFORT_LEVELS, help="Thinking/reasoning effort level")
    a.add_argument("--max-tokens", type=int, default=1024)
    a.add_argument("--dry-run", action="store_true", help="Preview optimized prompt & token stats")
    a.add_argument("-t", "--tokenizer", default="bytes", help="Tokenizer spec for stats/dry-run")
    a.add_argument("--stats", action="store_true", help="Print token savings stats to stderr")

    m = sub.add_parser("measure", help="Token cost of each language relative to the pivot")
    m.add_argument("--corpus", default="sample", help="'sample' or a directory of <lang>.* files")
    m.add_argument(
        "-t",
        "--tokenizer",
        action="append",
        dest="tokenizers",
        help="bytes | tiktoken:<enc> | hf:<id> | gemini:<id> | anthropic:<id> (repeatable)",
    )
    m.add_argument("--pivot", default=DEFAULT_PIVOT)
    m.add_argument("--langs", nargs="+", help="Only these languages (pivot is added automatically)")
    m.add_argument("--format", choices=("md", "csv"), default="md")
    m.add_argument("--no-normalize", action="store_true", help="Measure text exactly as stored")

    i = sub.add_parser("inspect", help="Report Unicode issues that waste tokens")
    i.add_argument("files", nargs="+", type=Path)
    i.add_argument("--form", default="NFC")

    n = sub.add_parser("normalize", help="Write a normalized copy of a text file")
    n.add_argument("input", type=Path)
    n.add_argument("-o", "--output", type=Path, help="Defaults to stdout")
    n.add_argument("--form", default="NFC")
    n.add_argument("--keep-invisible", action="store_true")

    o = sub.add_parser("optimize", help="Losslessly optimize Vietnamese/text input to save tokens")
    o.add_argument("input", nargs="?", help="Input file path, '-' or omit for stdin")
    o.add_argument("--text", help="Inline text to optimize instead of reading a file")
    o.add_argument("-o", "--output", type=Path, help="Defaults to stdout")
    o.add_argument("-t", "--tokenizer", default="bytes", help="Tokenizer spec for stats")
    o.add_argument(
        "--normalize-caps",
        action="store_true",
        help="Convert non-ASCII ALL-CAPS lines (e.g. Vietnamese headings) to sentence case",
    )
    o.add_argument(
        "--compact-json",
        action="store_true",
        help="Compact flat JSON object arrays into TSV when strictly shorter",
    )
    o.add_argument("--stats", action="store_true", help="Print token savings report only")

    rag = sub.add_parser("rag", help="Prune Vietnamese/multilingual RAG chunks to a token budget")
    rag.add_argument("files", nargs="+", type=Path, help="Text files containing RAG chunks")
    rag.add_argument("--query", required=True, help="User query used to score relevant sentences")
    rag.add_argument("--max-tokens", type=int, required=True, help="Maximum output token budget")
    rag.add_argument("-t", "--tokenizer", default="bytes", help="Tokenizer spec for budgeting")
    rag.add_argument("--normalize-caps", action="store_true")
    rag.add_argument("--compact-json", action="store_true")
    rag.add_argument("--neighbor-window", type=int, default=0)
    rag.add_argument("-o", "--output", type=Path, help="Defaults to stdout")
    rag.add_argument("--stats", action="store_true", help="Print pruning savings report only")

    cc = sub.add_parser("cache-check", help="Detect dynamic values that bust prompt KV caching")
    cc.add_argument("files", nargs="*", type=Path, help="File paths (or omit for stdin)")
    cc.add_argument("--text", help="Inline prompt text to audit")
    cc.add_argument("--prefix-chars", type=int, default=400)

    p = sub.add_parser("price", help="Estimate effective cost per 1M English-equivalent words")
    _add_pricing_args(p)

    r = sub.add_parser("route", help="Pick the cheapest models for a language by effective cost")
    _add_pricing_args(r)
    r.add_argument("--top", type=int, default=3, help="Number of cheapest models to return")

    c = sub.add_parser("cost", help="Count a prompt's tokens and price one request for a model")
    c.add_argument("input", nargs="?", type=Path, help="Prompt text file (or use --text)")
    c.add_argument("--text", help="Inline prompt text instead of a file")
    c.add_argument("--model", required=True, help="Model name from the price table")
    c.add_argument("--prices", type=Path, help="Optional JSON file of model prices")
    c.add_argument(
        "-t",
        "--tokenizer",
        help="Tokenizer spec (default: the tokenizer listed for the model in the price table)",
    )
    c.add_argument("--output-tokens", type=int, default=0, help="Expected completion tokens")
    c.add_argument("--cache-hit", type=float, default=0.0, help="Share of input cached, 0..1")
    c.add_argument(
        "--off-peak",
        action="store_true",
        help=f"Apply the DeepSeek off-peak rate ({OFF_PEAK_MULTIPLIER:.0%} of peak)",
    )

    strategy_cli.add_parser(sub)
    return parser


def _load_corpus(source: str, langs: Sequence[str] | None, pivot: str) -> ParallelCorpus:
    wanted = None if langs is None else list(dict.fromkeys([pivot, *langs]))
    return load_sample(wanted) if source == "sample" else load_parallel_dir(source, wanted)


def _run_demo(args: argparse.Namespace) -> int:
    counter = load_counter(args.tokenizer)
    sample_input = (
        unicodedata.normalize(
            "NFD", "## QUYẾT ĐỊNH VỀ VIỆC\u200b  BAN HÀNH\u00a0“QUY ĐỊNH MỚI”\n\n\n"
        )
        + unicodedata.normalize("NFD", "Áp   dụng  cho   các  tổ   chức   tại   Việt   Nam…\n\n")
        + '```json\n[\n  {"ma": "HN", "ten": "Hà Nội"},\n  {"ma": "SG", "ten": "TP.HCM"}\n]\n```\n'
    )
    opt = optimize_with_report(sample_input, counter, normalize_caps=True, compact_json=True)

    rag_chunks = (
        unicodedata.normalize(
            "NFD",
            "Điều 1. Chính sách vận chuyển áp dụng toàn quốc. "
            "Phí giao hàng nội thành Hà Nội là 30.000 đồng.",
        ),
        "Điều 2. Chính sách bảo hành và hoàn tiền áp dụng trong 30 ngày kể từ ngày nhận hàng. "
        "Khách hàng được hoàn tiền 100% nếu sản phẩm bị lỗi kỹ thuật.",
        "Lịch sử thành lập công ty tại TP.HCM từ năm 2010 với căng tin riêng cho nhân viên.",
    )
    rag_rep = pack_rag_context(
        "chính sách bảo hành hoàn tiền",
        rag_chunks,
        max_tokens=190,
        counter=counter,
    )

    bad_sys = "request_id=req-42 | 2026-12-16T03:00:00Z\nBạn là trợ lý CSKH tiếng Việt."
    cache_rep = audit_cache_prefix(bad_sys)
    cheapest = route_cheapest("vie_Latn", load_prices(), load_parity_table(), top=5)

    lines = [
        f"1. Input optimization ({counter.name}): "
        f"{opt.tokens_before} -> {opt.tokens_after} tokens ({opt.savings_pct:.1f}% saved)",
        f"2. Vietnamese RAG pruning ({counter.name}): "
        f"{rag_rep.tokens_before} -> {rag_rep.tokens_after} tokens "
        f"({rag_rep.savings_pct:.1f}% saved)",
        f"   Kept: {rag_rep.text.replace(chr(10), ' ')}",
        f"3. Prompt cache check: {len(cache_rep.issues)} issue(s) -> "
        + ", ".join(f"{issue.kind} ({issue.match})" for issue in cache_rep.issues),
        "4. Effective Vietnamese pricing (top 5 cheapest):",
        prices_markdown(cheapest).rstrip("\n"),
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_OK


def _run_ask(args: argparse.Namespace) -> int:
    counter = load_counter(args.tokenizer)
    style = None if args.style == "none" else cast(OutputStyle, args.style)
    chunks = (
        [
            block
            for path in args.context
            for block in _PARAGRAPH_SPLIT_RE.split(path.read_text(encoding="utf-8"))
            if block.strip()
        ]
        if args.context
        else None
    )

    recorder: _DryRunRecorder | None = None
    if args.dry_run:
        recorder = _DryRunRecorder(DryRunClient(counter))
        inner: ChatClient = recorder
    else:
        if not args.model:
            raise ValueError("Pass --model (or --dry-run)")
        inner = create_client(
            args.model,
            provider=args.provider,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            effort=args.effort,
        )

    client = OptimizingClient(
        inner,
        output_style=style,
        normalize_caps=args.normalize_caps,
        compact_json=args.compact_json,
        counter=counter,
    )
    reply = client.ask(
        args.prompt,
        system=args.system,
        context=chunks,
        max_context_tokens=args.max_context_tokens,
        max_tokens=args.max_tokens,
    )

    if recorder is not None:
        for msg in recorder.messages:
            sys.stdout.write(f"[{msg.role}]\n{msg.content}\n\n")
        st = client.stats
        print(
            f"dry-run ({counter.name}): {st.input_tokens_before} -> {st.input_tokens_after} "
            f"tokens ({st.input_savings_pct:.1f}% saved); cache_warnings={st.cache_warnings}"
        )
        return EXIT_OK

    if reply.text:
        sys.stdout.write(reply.text + ("" if reply.text.endswith("\n") else "\n"))
    if args.stats:
        st = client.stats
        print(
            f"stats ({counter.name}): input {st.input_tokens_before} -> {st.input_tokens_after} "
            f"({st.input_savings_pct:.1f}% saved); billed in={st.billed_input_tokens}, "
            f"out={st.billed_output_tokens}; cache_warnings={st.cache_warnings}",
            file=sys.stderr,
        )
    return EXIT_OK


def _run_measure(args: argparse.Namespace) -> int:
    corpus = _load_corpus(args.corpus, args.langs, args.pivot)
    counters = [load_counter(spec) for spec in (args.tokenizers or ["bytes"])]
    results = measure(corpus, counters, args.pivot, normalize=not args.no_normalize)
    sys.stdout.write(to_csv(results) if args.format == "csv" else to_markdown(results))
    return EXIT_OK


def _run_inspect(args: argparse.Namespace) -> int:
    status = EXIT_OK
    for path in args.files:
        report = inspect_text(path.read_text(encoding="utf-8"), args.form)
        if not report.has_issues:
            print(f"{path}: OK")
            continue
        status = EXIT_ISSUES
        problems = []
        if not report.is_normalized:
            problems.append(f"not {report.form}")
        if report.invisible_chars:
            problems.append(f"{report.invisible_chars} invisible chars")
        saved = report.chars_before - report.chars_after
        print(f"{path}: {', '.join(problems)} ({saved} chars removable)")
    return status


def _run_normalize(args: argparse.Namespace) -> int:
    text = args.input.read_text(encoding="utf-8")
    result = normalize_text(text, args.form, strip_invisible=not args.keep_invisible)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)
    return EXIT_OK


def _format_optimize_stats(label: str, tokenizer_name: str, report: object) -> str:
    from tokentax.optimize import OptimizeReport

    assert isinstance(report, OptimizeReport)
    return (
        f"{label} ({tokenizer_name}): {report.tokens_before} -> {report.tokens_after} tokens "
        f"({report.savings_pct:.1f}% saved); chars {report.chars_before} -> {report.chars_after}; "
        f"nfd_fixed={report.nfd_fixed}, invisibles={report.invisibles_removed}, "
        f"punctuation={report.punctuation_normalized}, whitespace={report.whitespace_collapsed}, "
        f"all_caps_lines={report.all_caps_lines}, caps_normalized={report.caps_normalized}, "
        f"json_compacted={report.json_compacted}"
    )


def _run_optimize(args: argparse.Namespace) -> int:
    if args.text is not None and args.input is not None:
        raise ValueError("Pass either an input path or --text, not both")
    if args.text is not None:
        label, text = "<text>", args.text
    elif args.input is None or args.input == "-":
        label, text = "<stdin>", sys.stdin.read()
    else:
        label = str(args.input)
        text = Path(args.input).read_text(encoding="utf-8")

    counter = load_counter(args.tokenizer)
    report = optimize_with_report(
        text,
        counter,
        normalize_caps=args.normalize_caps,
        compact_json=args.compact_json,
    )
    stats = _format_optimize_stats(label, counter.name, report)
    if args.stats:
        print(stats)
        return EXIT_OK
    if args.output:
        args.output.write_text(report.text, encoding="utf-8")
        print(stats, file=sys.stderr)
    else:
        sys.stdout.write(report.text)
    return EXIT_OK


def _run_rag(args: argparse.Namespace) -> int:
    chunks = [
        block
        for path in args.files
        for block in _PARAGRAPH_SPLIT_RE.split(path.read_text(encoding="utf-8"))
        if block.strip()
    ]
    counter = load_counter(args.tokenizer)
    report = pack_rag_context(
        args.query,
        chunks,
        max_tokens=args.max_tokens,
        counter=counter,
        normalize_caps=args.normalize_caps,
        compact_json=args.compact_json,
        neighbor_window=args.neighbor_window,
    )
    stats = (
        f"rag ({counter.name}): {report.tokens_before} -> {report.tokens_after} tokens "
        f"({report.savings_pct:.1f}% saved); chunks {report.chunks_in} -> "
        f"{report.chunks_after_dedupe}; sentences {report.sentences_kept}/{report.sentences_total}"
    )
    if args.stats:
        print(stats)
        return EXIT_OK
    rendered = report.text + ("\n" if report.text else "")
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
        print(stats, file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return EXIT_OK


def _run_cache_check(args: argparse.Namespace) -> int:
    if args.text is not None and args.files:
        raise ValueError("Pass either file paths or --text, not both")
    if args.text is not None:
        sources: list[tuple[str, str]] = [("<text>", args.text)]
    elif not args.files:
        sources = [("<stdin>", sys.stdin.read())]
    else:
        sources = [(str(path), path.read_text(encoding="utf-8")) for path in args.files]

    status = EXIT_OK
    for label, content in sources:
        audit = audit_cache_prefix(content, prefix_chars=args.prefix_chars)
        if audit.cache_friendly:
            print(f"{label}: OK")
            continue
        status = EXIT_ISSUES
        print(
            f"{label}: {len(audit.issues)} cache-busting issue(s) "
            f"in first {audit.prefix_chars_checked} chars"
        )
        for issue in audit.issues:
            print(f"  - {issue.kind} at offset {issue.offset}: {issue.match!r} ({issue.advice})")
    return status


def _run_price(args: argparse.Namespace) -> int:
    prices = load_prices(args.prices)
    parity_table = load_parity_table(args.measurements)
    rows = estimate_prices(
        args.lang,
        prices,
        parity_table,
        cache_hit_rate=args.cache_hit,
        input_ratio=args.input_ratio,
        output_ratio=args.output_ratio,
        providers=args.providers,
        currency=args.currency,
        fx_rate=args.fx_rate,
    )
    sys.stdout.write(prices_csv(rows) if args.format == "csv" else prices_markdown(rows))
    return EXIT_OK


def _run_route(args: argparse.Namespace) -> int:
    prices = load_prices(args.prices)
    parity_table = load_parity_table(args.measurements)
    rows = route_cheapest(
        args.lang,
        prices,
        parity_table,
        top=args.top,
        cache_hit_rate=args.cache_hit,
        input_ratio=args.input_ratio,
        output_ratio=args.output_ratio,
        providers=args.providers,
        currency=args.currency,
        fx_rate=args.fx_rate,
    )
    sys.stdout.write(prices_csv(rows) if args.format == "csv" else prices_markdown(rows))
    return EXIT_OK


def _read_prompt(args: argparse.Namespace) -> str:
    if args.text is not None and args.input is not None:
        raise ValueError("Pass either an input path or --text, not both")
    if args.text is not None:
        return str(args.text)
    if args.input is None:
        raise ValueError("Pass an input path or --text")
    return Path(args.input).read_text(encoding="utf-8")


def _run_cost(args: argparse.Namespace) -> int:
    if not 0.0 <= args.cache_hit <= 1.0:
        raise ValueError(f"--cache-hit must be between 0 and 1, got {args.cache_hit}")
    price = find_price(args.model, load_prices(args.prices))
    counter = load_counter(args.tokenizer or price.tokenizer)
    input_tokens = counter.count(_read_prompt(args))
    cost = compute_cost(
        price,
        input_tokens=input_tokens,
        cached_input_tokens=int(input_tokens * args.cache_hit),
        output_tokens=args.output_tokens,
        rate_multiplier=OFF_PEAK_MULTIPLIER if args.off_peak else 1.0,
    )
    lines = [
        f"model: {price.model} (tokenizer: {counter.name})",
        f"input tokens: {cost.input_tokens} (cached {cost.cached_input_tokens})",
        f"output tokens: {cost.output_tokens}",
        f"cache-miss input: ${cost.cache_miss_cost:.6f}",
        f"cache-hit input: ${cost.cache_hit_cost:.6f}",
        f"output: ${cost.output_cost:.6f}",
        f"total: ${cost.total_cost:.6f}",
    ]
    if args.tokenizer is None and price.tokenizer_is_proxy:
        lines.append("note: proxy tokenizer, so token counts are estimates")
    print("\n".join(lines))
    return EXIT_OK


_COMMANDS = {
    "cost": _run_cost,
    "demo": _run_demo,
    "ask": _run_ask,
    "measure": _run_measure,
    "inspect": _run_inspect,
    "normalize": _run_normalize,
    "optimize": _run_optimize,
    "rag": _run_rag,
    "cache-check": _run_cache_check,
    "price": _run_price,
    "route": _run_route,
    "strategies": strategy_cli.run,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"tokentax: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Run prompt strategies against a chat model and compare tokens and accuracy."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from tokentax.answers import extract_answer
from tokentax.llm import ChatClient, FatalAPIError
from tokentax.prompts import ALL_STRATEGIES, build_messages, strategies_for
from tokentax.tasks import MCQItem

BASELINE = "native"


@dataclass(frozen=True)
class CallRecord:
    model: str
    strategy: str
    lang: str
    item_id: str
    expected: str
    predicted: str | None
    input_tokens: int
    output_tokens: int
    output_text: str

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected

    @property
    def key(self) -> str:
        return record_key(self.model, self.strategy, self.lang, self.item_id)


def record_key(model: str, strategy: str, lang: str, item_id: str) -> str:
    return "\t".join((model, strategy, lang, item_id))


def planned_calls(
    items: Iterable[MCQItem], strategies: Sequence[str]
) -> tuple[tuple[MCQItem, str], ...]:
    return tuple((item, s) for item in items for s in strategies_for(item.lang, strategies))


def _call(client: ChatClient, item: MCQItem, strategy: str, max_tokens: int) -> CallRecord:
    completion = client.complete(build_messages(item, strategy), max_tokens)
    return CallRecord(
        model=client.model,
        strategy=strategy,
        lang=item.lang,
        item_id=item.item_id,
        expected=item.answer,
        predicted=extract_answer(completion.text),
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        output_text=completion.text,
    )


class _Skipped(Exception):
    """Raised for calls that never ran because an earlier call hit a fatal error."""


def _guarded_call(
    abort: threading.Event, client: ChatClient, item: MCQItem, strategy: str, max_tokens: int
) -> CallRecord:
    if abort.is_set():
        raise _Skipped
    try:
        return _call(client, item, strategy, max_tokens)
    except FatalAPIError:
        abort.set()
        raise


def run_eval(
    items: Sequence[MCQItem],
    strategies: Sequence[str],
    client: ChatClient,
    *,
    max_tokens: int = 1024,
    workers: int = 4,
    done_keys: Collection[str] = frozenset(),
    on_record: Callable[[CallRecord], None] | None = None,
) -> tuple[tuple[CallRecord, ...], tuple[str, ...]]:
    """Return (new records, failure messages).

    Failed calls are not recorded, so a rerun with the same ``done_keys`` retries them.
    """
    todo = [
        (i, item, s)
        for i, (item, s) in enumerate(planned_calls(items, strategies))
        if record_key(client.model, s, item.lang, item.item_id) not in done_keys
    ]
    results: dict[int, CallRecord] = {}
    failures: list[str] = []
    abort = threading.Event()
    skipped = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_guarded_call, abort, client, item, s, max_tokens): (i, item, s)
            for i, item, s in todo
        }
        for future in as_completed(futures):
            i, item, strategy = futures[future]
            try:
                record = future.result()
            except _Skipped:
                skipped += 1
                continue
            except Exception as exc:  # noqa: BLE001 - reported to the caller, never dropped
                failures.append(f"{strategy} {item.lang} {item.item_id}: {exc}")
                continue
            results[i] = record
            if on_record:
                on_record(record)
    if skipped:
        failures.append(f"aborted after a fatal API error; {skipped} calls not attempted")
    return tuple(results[i] for i in sorted(results)), tuple(failures)


@dataclass(frozen=True)
class StrategySummary:
    lang: str
    strategy: str
    n: int
    accuracy: float
    mean_input: float
    mean_output: float
    parse_failures: int

    @property
    def mean_total(self) -> float:
        return self.mean_input + self.mean_output


def summarize(records: Iterable[CallRecord]) -> tuple[StrategySummary, ...]:
    groups: dict[tuple[str, str], list[CallRecord]] = {}
    for r in records:
        groups.setdefault((r.lang, r.strategy), []).append(r)
    order = {s: i for i, s in enumerate(ALL_STRATEGIES)}
    return tuple(
        StrategySummary(
            lang=lang,
            strategy=strategy,
            n=len(rs),
            accuracy=mean(r.correct for r in rs),
            mean_input=mean(r.input_tokens for r in rs),
            mean_output=mean(r.output_tokens for r in rs),
            parse_failures=sum(r.predicted is None for r in rs),
        )
        for (lang, strategy), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 99))
        )
    )


def summary_markdown(summaries: Sequence[StrategySummary], *, show_accuracy: bool = True) -> str:
    """One row per (language, strategy); deltas are against ``native`` for the same language."""
    baselines = {s.lang: s for s in summaries if s.strategy == BASELINE}
    head = ["Language", "Strategy", "n"]
    head += (
        ["Accuracy", "Input", "Output", "Total", "Δ tokens", "Δ acc (pp)"]
        if show_accuracy
        else ["Input tokens", "Δ tokens"]
    )
    lines = ["| " + " | ".join(head) + " |", "|---|---|" + "---:|" * (len(head) - 2)]
    for s in summaries:
        base = baselines.get(s.lang)
        total = s.mean_total if show_accuracy else s.mean_input
        base_total = (base.mean_total if show_accuracy else base.mean_input) if base else 0
        d_tok = f"{(total / base_total - 1) * 100:+.0f}%" if base_total else "-"
        cells = [s.lang, s.strategy, str(s.n)]
        if show_accuracy:
            d_acc = f"{(s.accuracy - base.accuracy) * 100:+.1f}" if base else "-"
            cells += [
                f"{s.accuracy:.1%}",
                f"{s.mean_input:.0f}",
                f"{s.mean_output:.0f}",
                f"{s.mean_total:.0f}",
                d_tok,
                d_acc,
            ]
        else:
            cells += [f"{s.mean_input:.0f}", d_tok]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def append_record(path: str | Path, record: CallRecord) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def load_records(path: str | Path) -> tuple[CallRecord, ...]:
    source = Path(path)
    if not source.is_file():
        return ()
    with source.open(encoding="utf-8") as handle:
        return tuple(CallRecord(**json.loads(line)) for line in handle if line.strip())

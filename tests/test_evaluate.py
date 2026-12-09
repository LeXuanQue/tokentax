import pytest

from tokentax.evaluate import (
    CallRecord,
    append_record,
    load_records,
    record_key,
    run_eval,
    summarize,
    summary_markdown,
)
from tokentax.llm import Completion
from tokentax.tasks import MCQItem


def _item(n, lang="vie_Latn", answer="B"):
    return MCQItem(f"id{n}", lang, f"p{n}", f"q{n}", ("a", "b", "c", "d"), answer)


class ScriptedClient:
    """Answers B with long output for 'native', short for anything else."""

    model = "fake"

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.calls = 0

    def complete(self, messages, max_tokens):
        self.calls += 1
        text = "\n".join(m.content for m in messages)
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("boom")
        native = "Đoạn văn" in text
        return Completion(
            "ANSWER: B", input_tokens=100 if native else 80, output_tokens=200 if native else 120
        )


def test_run_eval_records_every_item_strategy_pair():
    items = [_item(1), _item(2)]

    records, failures = run_eval(items, ["native", "direct"], ScriptedClient(), workers=2)

    assert len(records) == 4
    assert failures == ()
    assert all(r.correct for r in records)


def test_run_eval_skips_done_keys():
    items = [_item(1), _item(2)]
    done = {record_key("fake", "native", "vie_Latn", "id1")}
    client = ScriptedClient()

    records, _ = run_eval(items, ["native"], client, done_keys=done)

    assert [r.item_id for r in records] == ["id2"]
    assert client.calls == 1


def test_run_eval_collects_failures_without_recording_them():
    items = [_item(1), _item(2)]

    records, failures = run_eval(items, ["direct"], ScriptedClient(fail_on="p2"))

    assert [r.item_id for r in records] == ["id1"]
    assert len(failures) == 1
    assert "id2" in failures[0] and "boom" in failures[0]


def test_run_eval_calls_on_record_for_each_result():
    seen = []

    run_eval([_item(1)], ["direct"], ScriptedClient(), on_record=seen.append)

    assert len(seen) == 1


def test_run_eval_skips_native_for_languages_without_template():
    records, _ = run_eval([_item(1, lang="zul_Latn")], ["native", "direct"], ScriptedClient())

    assert [r.strategy for r in records] == ["direct"]


def _rec(strategy, predicted, inp, out, item="i", lang="vie_Latn"):
    return CallRecord("m", strategy, lang, item, "B", predicted, inp, out, "")


def test_summarize_computes_accuracy_and_mean_tokens():
    records = [_rec("native", "B", 100, 200, "1"), _rec("native", "A", 100, 100, "2")]

    (summary,) = summarize(records)

    assert summary.n == 2
    assert summary.accuracy == pytest.approx(0.5)
    assert summary.mean_input == 100
    assert summary.mean_output == 150
    assert summary.mean_total == 250


def test_summarize_counts_unparsed_answers():
    (summary,) = summarize([_rec("direct", None, 10, 1)])

    assert summary.parse_failures == 1
    assert summary.accuracy == 0


def test_summary_markdown_shows_savings_against_native():
    records = [_rec("native", "B", 100, 300), _rec("english_reasoning", "B", 80, 120)]

    table = summary_markdown(summarize(records))

    row = next(line for line in table.splitlines() if "english_reasoning" in line)
    assert "-50%" in row
    assert "+0.0" in row


def test_summary_markdown_can_hide_accuracy_for_dry_runs():
    table = summary_markdown(summarize([_rec("native", None, 100, 0)]), show_accuracy=False)

    assert "Accuracy" not in table


def test_records_round_trip_through_jsonl(tmp_path):
    path = tmp_path / "runs" / "out.jsonl"
    record = _rec("native", "B", 1, 2)

    append_record(path, record)
    append_record(path, record)

    assert load_records(path) == (record, record)


def test_load_records_returns_empty_for_missing_file(tmp_path):
    assert load_records(tmp_path / "missing.jsonl") == ()


def test_run_eval_stops_after_fatal_api_error():
    from tokentax.llm import FatalAPIError

    class BrokeClient:
        model = "fake"
        calls = 0

        def complete(self, messages, max_tokens):
            BrokeClient.calls += 1
            raise FatalAPIError("no credits")

    items = [_item(n) for n in range(20)]

    records, failures = run_eval(items, ["direct"], BrokeClient(), workers=1)

    assert records == ()
    assert BrokeClient.calls == 1
    assert any("no credits" in f for f in failures)
    assert any("aborted" in f for f in failures)

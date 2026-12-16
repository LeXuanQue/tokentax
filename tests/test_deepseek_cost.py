import json
from types import SimpleNamespace

import pytest

from tokentax.cli import main
from tokentax.llm import ChatMessage, OpenAICompatibleClient
from tokentax.pricing import (
    ModelPrice,
    compute_cost,
    find_price,
    load_parity_table,
    load_prices,
    route_cheapest,
)

PRICE = ModelPrice(
    "m", "p", "bytes", input_per_1m=0.30, output_per_1m=1.20, cached_input_per_1m=0.06
)
MESSAGES = (ChatMessage("user", "hi"),)


# --- compute_cost -----------------------------------------------------------------------------


def test_compute_cost_splits_cache_hit_miss_and_output():
    cost = compute_cost(PRICE, input_tokens=1000, cached_input_tokens=400, output_tokens=500)

    assert cost.cache_miss_cost == pytest.approx(600 * 0.30 / 1e6)
    assert cost.cache_hit_cost == pytest.approx(400 * 0.06 / 1e6)
    assert cost.output_cost == pytest.approx(500 * 1.20 / 1e6)
    assert cost.total_cost == pytest.approx(
        cost.cache_miss_cost + cost.cache_hit_cost + cost.output_cost
    )
    assert (cost.input_tokens, cost.cached_input_tokens, cost.output_tokens) == (1000, 400, 500)


def test_compute_cost_bills_cached_tokens_at_input_rate_when_no_cache_price():
    no_cache = ModelPrice("m", "p", "bytes", 0.30, 1.20)

    cost = compute_cost(no_cache, input_tokens=1000, cached_input_tokens=400, output_tokens=0)

    assert cost.total_cost == pytest.approx(1000 * 0.30 / 1e6)


def test_compute_cost_rate_multiplier_models_off_peak_discount():
    peak = compute_cost(PRICE, input_tokens=1000, output_tokens=500)
    off_peak = compute_cost(PRICE, input_tokens=1000, output_tokens=500, rate_multiplier=0.5)

    assert off_peak.total_cost == pytest.approx(peak.total_cost * 0.5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"input_tokens": -1, "output_tokens": 0}, "input_tokens"),
        ({"input_tokens": 10, "output_tokens": -1}, "output_tokens"),
        ({"input_tokens": 10, "output_tokens": 0, "cached_input_tokens": 11}, "cached_input"),
        ({"input_tokens": 10, "output_tokens": 0, "cached_input_tokens": -1}, "cached_input"),
        ({"input_tokens": 10, "output_tokens": 0, "rate_multiplier": 0}, "rate_multiplier"),
    ],
)
def test_compute_cost_rejects_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_cost(PRICE, **kwargs)


def test_find_price_returns_match_and_rejects_unknown_model():
    prices = load_prices()

    assert find_price("deepseek-flash", prices).provider == "deepseek"
    with pytest.raises(ValueError, match="Unknown model 'nope'"):
        find_price("nope", prices)


# --- bundled DeepSeek prices ------------------------------------------------------------------


def test_bundled_prices_include_current_deepseek_models_at_peak_rates():
    by_model = {p.model: p for p in load_prices()}

    flash = by_model["deepseek-flash"]
    flash_rates = (flash.input_per_1m, flash.cached_input_per_1m, flash.output_per_1m)
    assert flash_rates == (0.30, 0.006, 1.20)
    pro = by_model["deepseek-v4-pro"]
    pro_rates = (pro.input_per_1m, pro.cached_input_per_1m, pro.output_per_1m)
    assert pro_rates == (1.32, 0.044, 3.96)
    assert flash.provider == pro.provider == "deepseek"


def test_new_deepseek_models_are_routable_for_vietnamese():
    rows = route_cheapest(
        "vie_Latn", load_prices(), load_parity_table(), top=20, providers=["deepseek"]
    )

    assert {"deepseek-flash", "deepseek-v4-pro"} <= {r.model for r in rows}


# --- usage parsing in the client --------------------------------------------------------------


def _client_with_usage(usage):
    class Completions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=usage
            )

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    return OpenAICompatibleClient("deepseek-flash", sdk_client=sdk)


def test_client_reads_deepseek_cache_hit_tokens():
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=7,
        prompt_cache_hit_tokens=64,
        prompt_cache_miss_tokens=36,
    )

    completion = _client_with_usage(usage).complete(MESSAGES, max_tokens=8)

    assert (completion.input_tokens, completion.output_tokens) == (100, 7)
    assert completion.cached_input_tokens == 64


def test_client_reads_openai_style_cached_tokens():
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=7,
        prompt_tokens_details=SimpleNamespace(cached_tokens=40),
    )

    assert _client_with_usage(usage).complete(MESSAGES, max_tokens=8).cached_input_tokens == 40


def test_client_defaults_cached_tokens_to_zero_when_not_reported():
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=7)

    assert _client_with_usage(usage).complete(MESSAGES, max_tokens=8).cached_input_tokens == 0


def test_client_treats_none_cache_fields_as_zero():
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=7,
        prompt_cache_hit_tokens=None,
        prompt_tokens_details=None,
    )

    assert _client_with_usage(usage).complete(MESSAGES, max_tokens=8).cached_input_tokens == 0


# --- CLI --------------------------------------------------------------------------------------


def test_cli_cost_counts_tokens_and_prices_request(capsys):
    code = main(
        ["cost", "--text", "Xin chào", "--model", "gpt-4o-mini", "-t", "bytes",
         "--output-tokens", "100"]
    )  # fmt: skip

    out = capsys.readouterr().out
    assert code == 0
    assert "gpt-4o-mini" in out
    assert "input tokens: 9 (cached 0)" in out  # "Xin chào" is 9 UTF-8 bytes
    assert "output tokens: 100" in out
    assert "total: $0.000061" in out  # (9 * 0.15 + 100 * 0.60) / 1e6


def test_cli_cost_off_peak_halves_the_total(capsys):
    code = main(
        ["cost", "--text", "Xin chào", "--model", "gpt-4o-mini", "-t", "bytes",
         "--output-tokens", "100", "--off-peak"]
    )  # fmt: skip

    assert code == 0
    assert "total: $0.000031" in capsys.readouterr().out


def test_cli_cost_applies_cache_hit_rate_to_input_tokens(capsys):
    code = main(
        ["cost", "--text", "a" * 1000, "--model", "deepseek-flash", "-t", "bytes",
         "--cache-hit", "0.5"]
    )  # fmt: skip

    out = capsys.readouterr().out
    assert code == 0
    assert "input tokens: 1000 (cached 500)" in out


def test_cli_cost_reads_file_and_rejects_unknown_model(tmp_path, capsys):
    prompt = tmp_path / "p.txt"
    prompt.write_text("hello", encoding="utf-8")

    assert main(["cost", str(prompt), "--model", "deepseek-flash", "-t", "bytes"]) == 0
    assert "input tokens: 5" in capsys.readouterr().out

    assert main(["cost", str(prompt), "--model", "nope", "-t", "bytes"]) == 2
    assert "Unknown model" in capsys.readouterr().err


def test_cli_cost_requires_a_prompt_source(capsys):
    assert main(["cost", "--model", "deepseek-flash", "-t", "bytes"]) == 2
    assert "Pass an input path or --text" in capsys.readouterr().err


def test_cli_cost_rejects_cache_hit_outside_unit_interval(capsys):
    code = main(
        ["cost", "--text", "x", "--model", "deepseek-flash", "-t", "bytes", "--cache-hit", "1.5"]
    )

    assert code == 2
    assert "--cache-hit" in capsys.readouterr().err


def test_cli_cost_notes_proxy_tokenizer_only_when_using_the_model_default(tmp_path, capsys):
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps(
            [
                {
                    "model": "proxy-model",
                    "provider": "local",
                    "tokenizer": "bytes",
                    "input_per_1m": 1.0,
                    "output_per_1m": 2.0,
                    "tokenizer_is_proxy": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    base = ["cost", "--text", "abc", "--model", "proxy-model", "--prices", str(prices)]

    assert main(base) == 0
    assert "proxy tokenizer" in capsys.readouterr().out

    assert main([*base, "-t", "bytes"]) == 0
    assert "proxy tokenizer" not in capsys.readouterr().out


def test_cli_cost_rejects_text_and_file_together(tmp_path, capsys):
    prompt = tmp_path / "p.txt"
    prompt.write_text("x", encoding="utf-8")

    code = main(["cost", str(prompt), "--text", "y", "--model", "deepseek-flash", "-t", "bytes"])

    assert code == 2
    assert "either" in capsys.readouterr().err

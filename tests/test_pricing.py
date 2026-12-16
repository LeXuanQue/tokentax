import json

import pytest

from tokentax.cli import main
from tokentax.pricing import (
    DEFAULT_TOKENS_PER_WORD,
    ModelPrice,
    estimate_prices,
    load_parity_table,
    load_prices,
    prices_csv,
    prices_markdown,
    route_cheapest,
)


def test_bundled_prices_and_flores_parity_load_cleanly():
    prices = load_prices()
    parity = load_parity_table()

    providers = {p.provider for p in prices}
    assert {"openai", "google", "anthropic", "deepseek", "qwen", "meta"}.issubset(providers)
    assert parity["tiktoken:o200k_base"]["vie_Latn"] == pytest.approx(1.4897)
    assert parity["hf:unsloth/gemma-3-4b-it"]["vie_Latn"] == pytest.approx(1.3716)
    assert parity["hf:deepseek-ai/DeepSeek-V3"]["vie_Latn"] == pytest.approx(2.1187)


def test_estimate_prices_computes_effective_vietnamese_cost_caching_and_vnd():
    prices = (
        ModelPrice("gpt-4o-mini", "openai", "tiktoken:o200k_base", 0.15, 0.60, 0.075, False),
        ModelPrice(
            "gemini-2.5-flash", "google", "hf:unsloth/gemma-3-4b-it", 0.30, 2.50, 0.075, True
        ),
    )
    parity = {
        "tiktoken:o200k_base": {"vie_Latn": 1.5},
        "hf:unsloth/gemma-3-4b-it": {"vie_Latn": 1.4},
    }

    rows = estimate_prices(
        "vie_Latn",
        prices,
        parity,
        cache_hit_rate=0.5,
        input_ratio=3.0,
        output_ratio=1.0,
        currency="VND",
        fx_rate=25000.0,
    )

    gpt, gem = rows
    assert gpt.model == "gpt-4o-mini"
    expected_in_tok = 0.5 * 0.15 + 0.5 * 0.075
    expected_in_vnd = expected_in_tok * DEFAULT_TOKENS_PER_WORD * 1.5 * 25000.0
    expected_out_vnd = 0.60 * DEFAULT_TOKENS_PER_WORD * 1.5 * 25000.0
    assert gpt.input_per_1m_words == pytest.approx(expected_in_vnd)
    assert gpt.output_per_1m_words == pytest.approx(expected_out_vnd)
    assert gpt.blended_cost == pytest.approx(3.0 * expected_in_vnd + expected_out_vnd)
    assert gpt.tax_overhead_pct == pytest.approx(50.0)
    assert gem.tokenizer_is_proxy is True


def test_route_cheapest_filters_providers_and_limits_top_k():
    prices = load_prices()
    parity = load_parity_table()

    top2 = route_cheapest(
        "vie_Latn",
        prices,
        parity,
        top=2,
        providers=["openai", "google", "anthropic"],
    )

    assert len(top2) == 2
    assert all(r.provider in {"openai", "google", "anthropic"} for r in top2)
    assert top2[0].blended_cost <= top2[1].blended_cost


def test_prices_markdown_and_csv_render_proxy_footnote_and_currency():
    prices = load_prices()
    parity = load_parity_table()
    rows = estimate_prices(
        "vie_Latn",
        prices,
        parity,
        providers=["openai", "anthropic"],
    )

    md = prices_markdown(rows)
    assert "| Model | Provider | Tokenizer | Parity | Tax |" in md
    assert "tiktoken:cl100k_base*" in md
    assert "2.44x*" in md
    assert "*Proxy tokenizer from FLORES-200" in md

    csv_text = prices_csv(rows)
    assert csv_text.splitlines()[0].startswith("model,provider,tokenizer,lang,parity,")
    assert "vie_Latn" in csv_text


def test_load_custom_csv_and_prices_json(tmp_path):
    csv_path = tmp_path / "m.csv"
    csv_path.write_text(
        "tokenizer,lang,tokens,chars,utf8_bytes,parity\nbytes,vie_Latn,180,130,180,1.4000\n",
        encoding="utf-8",
    )
    prices_path = tmp_path / "p.json"
    prices_path.write_text(
        json.dumps(
            [
                {
                    "model": "custom-vi",
                    "provider": "local",
                    "tokenizer": "bytes",
                    "input_per_1m": 0.10,
                    "output_per_1m": 0.20,
                }
            ]
        ),
        encoding="utf-8",
    )

    rows = estimate_prices("vie_Latn", load_prices(prices_path), load_parity_table(csv_path))
    assert len(rows) == 1
    assert rows[0].model == "custom-vi"
    assert rows[0].parity == pytest.approx(1.4)


def test_estimate_prices_rejects_invalid_args():
    prices = load_prices()
    parity = load_parity_table()
    with pytest.raises(ValueError, match="cache_hit_rate"):
        estimate_prices("vie_Latn", prices, parity, cache_hit_rate=1.5)
    with pytest.raises(ValueError, match="No models matched"):
        estimate_prices("xxx_Xxxx", prices, parity)


def test_cli_price_and_route_commands(capsys):
    code_price = main(
        ["price", "--lang", "vie_Latn", "--providers", "openai", "google", "anthropic"]
    )
    out_price = capsys.readouterr().out
    assert code_price == 0
    assert "gpt-4o-mini" in out_price
    assert "gemini-2.5-flash" in out_price
    assert "claude-haiku-4.5" in out_price

    code_route = main(["route", "--lang", "vie_Latn", "--top", "2", "--format", "csv"])
    out_route = capsys.readouterr().out
    assert code_route == 0
    assert len(out_route.splitlines()) == 3


def test_bundled_prices_include_gemini_4_neon_and_claude_5_5_models():
    by_model = {p.model: p for p in load_prices()}
    assert by_model["gemini-4-neon"].cached_input_per_1m == pytest.approx(0.15)
    assert by_model["claude-sonnet-5-5"].cached_input_per_1m == pytest.approx(0.10)
    assert by_model["claude-opus-5-5"].cached_input_per_1m == pytest.approx(0.20)

"""Convert token parity and provider rates into effective cost per 1M words and route models."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

DEFAULT_TOKENS_PER_WORD = 1.33


@dataclass(frozen=True)
class ModelPrice:
    model: str
    provider: str
    tokenizer: str
    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None
    tokenizer_is_proxy: bool = False


@dataclass(frozen=True)
class EffectivePrice:
    model: str
    provider: str
    tokenizer: str
    lang: str
    parity: float
    tokenizer_is_proxy: bool
    input_per_1m_words: float
    output_per_1m_words: float
    blended_cost: float
    currency: str

    @property
    def tax_overhead_pct(self) -> float:
        return (self.parity - 1.0) * 100


def load_prices(path: str | Path | None = None) -> tuple[ModelPrice, ...]:
    """Load model price entries from a JSON file, or the bundled reference price table."""
    if path is None:
        raw = (resources.files("tokentax") / "data" / "prices.json").read_text(encoding="utf-8")
    else:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Prices file not found: {source}")
        raw = source.read_text(encoding="utf-8")

    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Prices JSON must be a list of model price objects")

    return tuple(
        ModelPrice(
            model=str(entry["model"]),
            provider=str(entry["provider"]),
            tokenizer=str(entry["tokenizer"]),
            input_per_1m=float(entry["input_per_1m"]),
            output_per_1m=float(entry["output_per_1m"]),
            cached_input_per_1m=(
                None
                if entry.get("cached_input_per_1m") is None
                else float(entry["cached_input_per_1m"])
            ),
            tokenizer_is_proxy=bool(entry.get("tokenizer_is_proxy", False)),
        )
        for entry in data
    )


def load_parity_table(csv_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """Load tokenizer -> {lang: parity} from a ``tokentax measure --format csv`` file or bundle."""
    if csv_path is None:
        raw = (resources.files("tokentax") / "data" / "flores_parity.json").read_text(
            encoding="utf-8"
        )
        parsed = json.loads(raw)
        return {
            str(tok): {str(lang): float(val) for lang, val in langs.items()}
            for tok, langs in parsed.items()
        }

    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Measurements CSV not found: {source}")
    table: dict[str, dict[str, float]] = {}
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"tokenizer", "lang", "parity"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{source}: CSV must contain columns {sorted(required)}")
        for row in reader:
            table.setdefault(row["tokenizer"], {})[row["lang"]] = float(row["parity"])
    return table


def estimate_prices(
    lang: str,
    prices: Sequence[ModelPrice],
    parity_table: Mapping[str, Mapping[str, float]],
    *,
    tokens_per_word: float = DEFAULT_TOKENS_PER_WORD,
    cache_hit_rate: float = 0.0,
    input_ratio: float = 1.0,
    output_ratio: float = 1.0,
    providers: Collection[str] | None = None,
    currency: str = "USD",
    fx_rate: float = 1.0,
) -> tuple[EffectivePrice, ...]:
    """Compute effective per-1M-word costs for ``lang`` sorted cheapest first."""
    if not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError(f"cache_hit_rate must be between 0 and 1, got {cache_hit_rate}")
    if tokens_per_word <= 0:
        raise ValueError(f"tokens_per_word must be positive, got {tokens_per_word}")
    if input_ratio < 0 or output_ratio < 0 or (input_ratio == 0 and output_ratio == 0):
        raise ValueError("input_ratio and output_ratio must be >= 0 with a positive sum")
    if fx_rate <= 0:
        raise ValueError(f"fx_rate must be positive, got {fx_rate}")

    wanted = {p.lower() for p in providers} if providers is not None else None
    rows: list[EffectivePrice] = []
    for price in prices:
        if wanted is not None and price.provider.lower() not in wanted:
            continue
        parity = parity_table.get(price.tokenizer, {}).get(lang)
        if parity is None:
            continue
        cached = (
            price.cached_input_per_1m
            if price.cached_input_per_1m is not None
            else price.input_per_1m
        )
        effective_in_tok = (1.0 - cache_hit_rate) * price.input_per_1m + cache_hit_rate * cached
        eff_in = effective_in_tok * tokens_per_word * parity * fx_rate
        eff_out = price.output_per_1m * tokens_per_word * parity * fx_rate
        blended = input_ratio * eff_in + output_ratio * eff_out
        rows.append(
            EffectivePrice(
                model=price.model,
                provider=price.provider,
                tokenizer=price.tokenizer,
                lang=lang,
                parity=parity,
                tokenizer_is_proxy=price.tokenizer_is_proxy,
                input_per_1m_words=eff_in,
                output_per_1m_words=eff_out,
                blended_cost=blended,
                currency=currency,
            )
        )

    if not rows:
        raise ValueError(f"No models matched language {lang!r} in parity table")
    return tuple(sorted(rows, key=lambda r: (r.blended_cost, r.model)))


def route_cheapest(
    lang: str,
    prices: Sequence[ModelPrice],
    parity_table: Mapping[str, Mapping[str, float]],
    *,
    top: int = 3,
    tokens_per_word: float = DEFAULT_TOKENS_PER_WORD,
    cache_hit_rate: float = 0.0,
    input_ratio: float = 1.0,
    output_ratio: float = 1.0,
    providers: Collection[str] | None = None,
    currency: str = "USD",
    fx_rate: float = 1.0,
) -> tuple[EffectivePrice, ...]:
    """Return the ``top`` cheapest models for ``lang`` by blended effective cost."""
    if top < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    ranked = estimate_prices(
        lang,
        prices,
        parity_table,
        tokens_per_word=tokens_per_word,
        cache_hit_rate=cache_hit_rate,
        input_ratio=input_ratio,
        output_ratio=output_ratio,
        providers=providers,
        currency=currency,
        fx_rate=fx_rate,
    )
    return ranked[:top]


@dataclass(frozen=True)
class CostBreakdown:
    """Cost in USD of one request, split by how the provider bills it."""

    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cache_miss_cost: float
    cache_hit_cost: float
    output_cost: float

    @property
    def total_cost(self) -> float:
        return self.cache_miss_cost + self.cache_hit_cost + self.output_cost


def find_price(model: str, prices: Sequence[ModelPrice]) -> ModelPrice:
    """Return the price entry named ``model`` or raise ``ValueError`` listing known models."""
    for price in prices:
        if price.model == model:
            return price
    known = ", ".join(sorted(p.model for p in prices))
    raise ValueError(f"Unknown model {model!r}; known models: {known}")


def compute_cost(
    price: ModelPrice,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    rate_multiplier: float = 1.0,
) -> CostBreakdown:
    """Price one request from real token counts.

    ``input_tokens`` is the total prompt size; ``cached_input_tokens`` is the part of it served
    from the provider's prompt cache. ``rate_multiplier`` scales every rate (0.5 models
    DeepSeek's off-peak discount). Models with no cache price bill cached tokens at the input rate.
    """
    if input_tokens < 0:
        raise ValueError(f"input_tokens must be >= 0, got {input_tokens}")
    if output_tokens < 0:
        raise ValueError(f"output_tokens must be >= 0, got {output_tokens}")
    if not 0 <= cached_input_tokens <= input_tokens:
        raise ValueError(
            f"cached_input_tokens must be between 0 and input_tokens ({input_tokens}), "
            f"got {cached_input_tokens}"
        )
    if rate_multiplier <= 0:
        raise ValueError(f"rate_multiplier must be positive, got {rate_multiplier}")

    cache_rate = (
        price.cached_input_per_1m if price.cached_input_per_1m is not None else price.input_per_1m
    )
    per_token = rate_multiplier / 1_000_000
    return CostBreakdown(
        model=price.model,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        cache_miss_cost=(input_tokens - cached_input_tokens) * price.input_per_1m * per_token,
        cache_hit_cost=cached_input_tokens * cache_rate * per_token,
        output_cost=output_tokens * price.output_per_1m * per_token,
    )


def _format_money(amount: float, currency: str) -> str:
    upper = currency.upper()
    if upper == "USD":
        return f"${amount:.2f}"
    if upper == "VND":
        return f"{amount:,.0f} VND"
    return f"{amount:.2f} {currency}"


def prices_markdown(rows: Sequence[EffectivePrice]) -> str:
    """Render effective per-1M-word costs as a Markdown table."""
    head = [
        "Model",
        "Provider",
        "Tokenizer",
        "Parity",
        "Tax",
        "In / 1M words",
        "Out / 1M words",
        "Blended",
    ]
    lines = ["| " + " | ".join(head) + " |", "|---|---|---|---:|---:|---:|---:|---:|"]
    has_proxy = False
    for row in rows:
        has_proxy = has_proxy or row.tokenizer_is_proxy
        tok = f"{row.tokenizer}*" if row.tokenizer_is_proxy else row.tokenizer
        parity = f"{row.parity:.2f}x*" if row.tokenizer_is_proxy else f"{row.parity:.2f}x"
        cells = [
            row.model,
            row.provider,
            tok,
            parity,
            f"{row.tax_overhead_pct:+.0f}%",
            _format_money(row.input_per_1m_words, row.currency),
            _format_money(row.output_per_1m_words, row.currency),
            _format_money(row.blended_cost, row.currency),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if has_proxy:
        lines.append("")
        lines.append(
            "*Proxy tokenizer from FLORES-200 (proprietary API tokenizer not published locally)."
        )
    return "\n".join(lines) + "\n"


def prices_csv(rows: Sequence[EffectivePrice]) -> str:
    """Render effective per-1M-word costs as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "model",
            "provider",
            "tokenizer",
            "lang",
            "parity",
            "tokenizer_is_proxy",
            "tax_overhead_pct",
            "input_per_1m_words",
            "output_per_1m_words",
            "blended_cost",
            "currency",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.model,
                r.provider,
                r.tokenizer,
                r.lang,
                f"{r.parity:.4f}",
                str(r.tokenizer_is_proxy).lower(),
                f"{r.tax_overhead_pct:.2f}",
                f"{r.input_per_1m_words:.4f}",
                f"{r.output_per_1m_words:.4f}",
                f"{r.blended_cost:.4f}",
                r.currency,
            ]
        )
    return buf.getvalue()

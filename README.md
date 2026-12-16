# tokentax

**[Tiếng Việt](README.vi.md) | English**

**Measure and reduce the "token tax" that LLMs charge for non-English languages.**

Most LLM tokenizers are trained on English-heavy data. The same sentence in Hindi, Thai or
Burmese can cost 1.2x to 16x more tokens than in English, depending on the tokenizer. That means a higher bill, slower
responses and a shorter effective context window. `tokentax` measures that gap for any tokenizer
and language, and optimizes Vietnamese/multilingual prompts and RAG contexts for GPT, Gemini, and Claude.

## Install

```bash
# Core (zero external dependencies: demo, optimize, rag, cache-check, price, route, gemini:/anthropic: token count)
pip install "git+https://github.com/LeXuanQue/tokentax.git"

# Full (adds tiktoken, Hugging Face tokenizers, OpenAI SDK & Anthropic SDK)
pip install "tokentax[all] @ git+https://github.com/LeXuanQue/tokentax.git"
```

## Quick start (60 seconds)

```bash
# 1. Zero-config offline Vietnamese demo (no API key required)
tokentax demo

# 2. Optimize Vietnamese text inline or from a file
tokentax optimize --text "QUYẾT ĐỊNH VỀ VIỆC  BAN HÀNH…" --normalize-caps --stats
tokentax optimize prompt.txt --normalize-caps --compact-json -o prompt.clean.txt

# 3. Ask GPT / Gemini / Claude in Vietnamese with lower thinking effort & concise output
tokentax ask "Tóm tắt chính sách bảo hành?" --context policy.txt --max-context-tokens 600 --dry-run
tokentax ask "Tóm tắt chính sách bảo hành?" --provider gemini --model gemini-4-neon --effort low --stats
tokentax ask "Tóm tắt chính sách bảo hành?" --provider anthropic --model claude-opus-5-5 --effort low --stats

# 4. Effective cost per 1M English-equivalent words & cheapest model routing
tokentax price --lang vie_Latn --providers openai google anthropic deepseek
tokentax route --lang vie_Latn --cache-hit 0.5 --input-ratio 3 --output-ratio 1 --top 3
```

Or in **3 lines of Python** (runnable offline example: [`examples/vietnamese_quickstart.py`](examples/vietnamese_quickstart.py)):

```python
from tokentax import connect

client = connect("gemini-4-neon", provider="gemini", effort="low", output_style="concise")
print(client.ask("Thời hạn bảo hành là bao lâu?", context=chunks, max_context_tokens=600).text)
```

Already have an app that calls the OpenAI or Anthropic SDK? Add **one line** and every request
is cleaned automatically: see [Automatic optimization](#automatic-optimization-one-line-for-an-existing-app).

Tokenizer specs:

| Spec | Example | Backend |
|---|---|---|
| `bytes` | `bytes` | UTF-8 bytes (baseline, no dependency) |
| `tiktoken:<encoding>` | `tiktoken:o200k_base` | OpenAI encodings |
| `hf:<model id>` | `hf:Qwen/Qwen2.5-7B` | Any Hugging Face repo with a `tokenizer.json` |
| `gemini:<model id>` | `gemini:gemini-2.5-flash` | Google `countTokens` API (uses `GEMINI_API_KEY`) |
| `anthropic:<model id>` | `anthropic:claude-haiku-4.5` | Anthropic `count_tokens` API (uses `ANTHROPIC_API_KEY`) |

Gated models (Llama, Gemma) need `huggingface-cli login` first.

## Results: FLORES-200 devtest

1,012 parallel sentences per language, 21 languages, NFC-normalized. Each cell is the cost
multiplier against English for the same content. **Bold** marks the cheapest tokenizer for that
language. Full data, including GPT-2, Mistral-Nemo and a byte baseline:
[`results/flores200_devtest.csv`](results/flores200_devtest.csv).

| Language | Llama-2 | GPT-4 (cl100k) | Llama-3.1 | DeepSeek-V3 | Qwen3 | GPT-4o (o200k) | Gemma-3 | BLOOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mya_Mymr | 8.35x | 11.62x | 11.62x | 5.30x | 8.93x | 3.16x | **2.41x** | 9.99x |
| khm_Khmr | 9.90x | 8.43x | 8.43x | 6.49x | 6.20x | 3.27x | **2.45x** | 5.96x |
| amh_Ethi | 7.25x | 7.59x | 7.59x | 5.97x | 4.05x | 5.78x | **1.94x** | 5.00x |
| tam_Taml | 5.86x | 7.64x | 7.65x | 3.07x | 6.11x | 1.98x | 1.47x | **1.28x** |
| ben_Beng | 5.31x | 5.88x | 5.84x | 2.02x | 5.03x | 1.71x | 1.21x | **1.17x** |
| tha_Thai | 4.35x | 4.35x | 2.19x | 1.78x | 2.55x | 1.96x | **1.61x** | 4.58x |
| hin_Deva | 4.58x | 4.77x | 2.52x | 2.79x | 4.42x | 1.57x | 1.31x | **1.28x** |
| heb_Hebr | 3.29x | 3.64x | 3.64x | 1.77x | **1.47x** | 1.48x | 1.73x | 2.89x |
| kor_Hang | 3.16x | 2.37x | 1.49x | 1.64x | 1.63x | 1.47x | **1.37x** | 2.75x |
| arb_Arab | 3.41x | 3.03x | 1.65x | 1.62x | 1.63x | 1.38x | 1.47x | **1.15x** |
| vie_Latn | 2.91x | 2.44x | 1.39x | 2.12x | 1.44x | 1.49x | 1.37x | **1.26x** |
| rus_Cyrl | 1.62x | 2.46x | 1.62x | 1.58x | 1.75x | 1.42x | **1.37x** | 2.46x |
| swh_Latn | 1.85x | 1.95x | 1.93x | 1.94x | 1.94x | 1.49x | 1.64x | **1.24x** |
| tur_Latn | 2.09x | 1.92x | 1.40x | 2.04x | 1.62x | 1.43x | **1.37x** | 1.96x |
| jpn_Jpan | 2.23x | 2.27x | 1.51x | 1.42x | 1.40x | 1.66x | **1.21x** | 1.77x |
| deu_Latn | 1.41x | 1.59x | 1.58x | 1.51x | 1.56x | **1.31x** | 1.33x | 1.68x |
| fra_Latn | 1.47x | 1.61x | 1.60x | 1.55x | 1.58x | 1.37x | 1.41x | **1.20x** |
| spa_Latn | 1.45x | 1.54x | 1.54x | 1.50x | 1.52x | 1.32x | 1.30x | **1.21x** |
| ind_Latn | 1.76x | 1.55x | 1.54x | 1.35x | 1.54x | 1.25x | 1.15x | **0.96x** |
| zho_Hans | 1.98x | 1.87x | 1.28x | 0.94x | 1.00x | 1.25x | 1.08x | **0.91x** |
| eng_Latn | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** |

**What stands out**

1. **Low-resource scripts pay the most.** Burmese costs 11.6x on GPT-4's tokenizer, 3.2x on
   GPT-4o's and 2.4x on Gemma-3. Khmer and Amharic are similar.
2. **The tokenizer matters more than the language.** Tamil ranges from 1.28x (BLOOM) to 7.65x
   (Llama-3.1). Vietnamese ranges from 1.26x to 2.91x.
3. **Newer is not uniformly better.** Qwen3 is cheap for Chinese (1.00x) but expensive for Hindi
   (4.42x vs 1.31x on Gemma-3). DeepSeek-V3 costs 2.12x on Vietnamese vs 1.39x on Llama-3.1.
4. **Llama-3.1 matches GPT-4 almost exactly** on many languages. Its vocabulary is built on top
   of `cl100k_base`.

Reproduce: `tokentax measure --corpus <flores200_dataset/devtest> --langs ... -t ...` (the exact
language and tokenizer lists are the columns of the CSV).

## Results: the hidden cost of NFD text

Identical text, NFD instead of NFC (FLORES-200 devtest). NFD is what you often get from text
copied out of PDFs or produced on macOS. Each cell is the extra tokens you pay:

| Language | GPT-4 (cl100k) | GPT-4o (o200k) | Llama-3.1 | Qwen3 | Gemma-3 |
|---|---:|---:|---:|---:|---:|
| deu_Latn | +11% | +12% | +7% | +0% | +11% |
| fra_Latn | +15% | +20% | +14% | +0% | +21% |
| hin_Deva | +0% | +0% | +0% | +0% | +0% |
| kor_Hang | +428% | +799% | +741% | +0% | +254% |
| tha_Thai | +0% | +0% | +0% | +0% | +0% |
| tur_Latn | +26% | +29% | +31% | +0% | +32% |
| vie_Latn | +92% | +154% | +170% | +0% | +124% |

- Vietnamese text in NFD costs **1.9x to 2.7x** the tokens. Korean Hangul in NFD is split into
  individual jamo and costs **up to 9x**.
- Qwen3 is immune because its tokenizer applies NFC internally. None of the other four tested
  tokenizers do, so normalizing before you send (`tokentax normalize`) costs nothing and can
  halve the bill for affected text.
- Caveat: NFC is not guaranteed to *reduce* tokens. Devanagari letters with nukta are Unicode
  composition exclusions, so NFC decomposes them. On FLORES Hindi this moved counts by only
  ±0.3%.

Reproduce: `python scripts/nfd_penalty.py <flores200_dataset/devtest>`.

## Strategies: save tokens without losing accuracy

Changing the tokenizer is not always possible. Changing the prompt is. `tokentax strategies`
runs the same [Belebele](https://huggingface.co/datasets/facebook/belebele) questions
(4-way multiple choice over FLORES passages, CC BY-SA 4.0) with four prompt strategies and
reports billed tokens **and** accuracy for each, so you see the trade-off rather than guess it.

| Strategy | Instructions | Reasoning | Notes |
|---|---|---|---|
| `native` | item's language | item's language | baseline |
| `native_concise` | item's language | item's language (<= 1 sentence) | pure-native output savings |
| `native_direct` | item's language | none | pure-native lower bound |
| `english_instructions` | English | item's language | cheaper system prompt |
| `english_reasoning` | English | English | cheaper output too |
| `direct` | English | none | lower bound on tokens |

All strategies end with the same `ANSWER: <letter>` line, so scoring is identical. Native
templates ship for 10 languages (`vie_Latn`, `zho_Hans`, `jpn_Jpan`, `kor_Hang`, `tha_Thai`,
`hin_Deva`, `rus_Cyrl`, `arb_Arab`, `fra_Latn`, `ind_Latn`). For other languages native
strategies are skipped. Native-speaker review of the templates is very welcome.

```bash
pip install "tokentax[all]"
# Download data/<lang>.jsonl files from facebook/belebele into ./belebele first.

# Free: prompt-side tokens only, counted locally
tokentax strategies --data belebele --langs vie_Latn tha_Thai --dry-run -t tiktoken:o200k_base

# Pure-Vietnamese output comparison (no English switching)
export OPENAI_API_KEY=...
tokentax strategies --data belebele --langs vie_Latn --limit 100 \
  --strategies native native_concise native_direct --model gpt-4o-mini --out results/vi.jsonl

# Provider presets: openai, gemini, anthropic, deepseek, openrouter, ollama
# Control thinking/reasoning tokens with --effort (low | medium | high | xhigh | max)
export GEMINI_API_KEY=...
tokentax strategies --data belebele --langs vie_Latn --provider gemini --model gemini-4-neon --effort low

export ANTHROPIC_API_KEY=...
tokentax strategies --data belebele --langs vie_Latn --provider anthropic --model claude-opus-5-5 --effort low
```

`--out` stores every call (including the raw model output, for auditing). Rerunning the same
command skips calls already stored, so an interrupted run never pays twice. Token counts come
from the API's own `usage` field, i.e. exactly what you are billed.

### Dry-run results: the input side

All 900 Belebele questions × 8 languages. Each cell shows mean prompt tokens for `native` →
`english_instructions`. Full tables: `results/strategies_dryrun_*.md`.

| Language | GPT-4o (o200k) | Gemma-3 | Qwen3 |
|---|---:|---:|---:|
| arb_Arab | 240 → 235 (-2%) | 264 → 255 (-3%) | 293 → 277 (-5%) |
| hin_Deva | 279 → 261 (-6%) | 234 → 233 (-0%) | 760 → 661 (-13%) |
| jpn_Jpan | 292 → 280 (-4%) | 225 → 226 (+0%) | 268 → 257 (-4%) |
| kor_Hang | 253 → 246 (-3%) | 243 → 241 (-1%) | 289 → 276 (-4%) |
| rus_Cyrl | 254 → 246 (-3%) | 257 → 247 (-4%) | 323 → 299 (-7%) |
| tha_Thai | 318 → 311 (-2%) | 272 → 272 (+0%) | 427 → 400 (-6%) |
| vie_Latn | 262 → 252 (-4%) | 249 → 243 (-2%) | 261 → 249 (-5%) |
| zho_Hans | 221 → 223 (+1%) | 197 → 207 (+5%) | 194 → 202 (+4%) |

**Takeaway: English instructions save only 0–14% on the input side, and cost more for
Chinese.** In this task the passage and question, which stay in the original language, make up
most of the prompt, while the instructions are about 40 tokens. The saving grows with the share
of the prompt that is instructions: long agent system prompts, tool descriptions, RAG
templates. It is largest where the tokenizer is worst for the language (Hindi on Qwen3: −13%).

The bigger lever is the **output side**: how many tokens the model spends reasoning. A dry run
cannot measure that; a paid run (`--model ...`) can, together with the accuracy cost.

## Optimizing Vietnamese input & output (100% Vietnamese)

When you want to keep both input and output in Vietnamese without switching to English, savings
come from cleaning bloated Vietnamese inputs, deduplicating RAG context, and constraining verbose
Vietnamese replies:

```bash
# Lossless input cleanup (NFC + invisible chars + typographic punctuation + extra whitespace)
# Optional: --normalize-caps for Vietnamese ALL-CAPS headings, --compact-json to TSV
tokentax optimize prompt.txt --normalize-caps --compact-json -t tiktoken:o200k_base --stats
tokentax optimize prompt.txt --normalize-caps --compact-json -o prompt.clean.txt

# Vietnamese-aware BM25 + bigram RAG context pruning within a token budget
tokentax rag docs/*.txt --query "chính sách bảo hành hoàn tiền" --max-tokens 600 --stats

# Detect dynamic timestamps/UUIDs/request IDs that break prompt KV caching
tokentax cache-check system_prompt.txt
```

- **Fenced code safety:** `` ```...``` `` blocks are preserved verbatim (unless `--compact-json`
  converts a flat JSON object array into shorter TSV).
- **ALL-CAPS detection:** `--normalize-caps` only converts lines with `>= 3` words containing
  non-ASCII uppercase letters, so an all-ASCII line such as `API JSON HTTP` is left alone. A line
  that does qualify is converted as a whole, so proper nouns and acronyms inside it (for example
  `TP.HCM` in `HÀ NỘI VÀ TP.HCM THEO NGHỊ ĐỊNH`) are lowercased too. The flag is off by default.
- **RAG pruning & runtime middleware:** `rag.pack_rag_context` cleans, deduplicates, and ranks
  Vietnamese sentences under `max_tokens` (preserving `TP.HCM`, `Điều 1.`, `3.5`), while
  `middleware.OptimizingClient` wraps any OpenAI/Gemini/Claude `ChatClient` to apply lossless
  cleanup, `optimize.concise_vietnamese_prompt(style)`, and cache-prefix warnings automatically.

## Automatic optimization: one line for an existing app

**The problem.** Your app already sends Vietnamese (or other non-English) text to OpenAI or
Claude. Some of what it sends is wasted: accents stored as separate characters (NFD), invisible
characters, runs of spaces, fancy punctuation. It looks identical on screen but costs more
tokens (see [the NFD results](#results-the-hidden-cost-of-nfd-text)). Cleaning it by hand at
every call site is tedious and easy to forget.

**The fix.**

```python
import tokentax.auto

tokentax.auto.enable()  # once, at startup
```

From then on every OpenAI and Anthropic chat request is cleaned just before it leaves your
process. Your existing code, clients and prompts stay as they are, and it works for clients
created before or after the call.

Try it without an API key (it uses a fake in-memory server and prints what would be sent):

```bash
pip install "tokentax[llm]"
python examples/auto_quickstart.py
# UTF-8 bytes sent without tokentax.auto: 49
# UTF-8 bytes sent with    tokentax.auto: 38
# Same visible text: True
```

### What it changes

| Cleaned | Default | Example |
|---|---|---|
| Decomposed accents become composed (NFC) | on | `e` + `◌̂` + `◌̣` becomes `ệ` |
| Invisible junk removed (zero-width space, BOM, soft hyphen) | on | `bảo​hành` becomes `bảohành` |
| Extra spaces, trailing spaces, repeated blank lines collapsed | on | `a    b` becomes `a b` |
| Typographic punctuation becomes ASCII (`“ ” ‘ ’ – — …`, non-breaking space) | on | `…` becomes `...` |
| ALL-CAPS lines become sentence case | **off** (`normalize_caps=True`) | `ĐIỀU KHOẢN CHUNG` becomes `Điều khoản chung` |
| Flat JSON arrays become TSV when shorter | **off** (`compact_json=True`) | |
| Short "answer concisely in Vietnamese" instruction added to the system prompt | **off** (`output_style=...`) | |

It never translates or rewrites your words, keeps fenced code blocks verbatim, and keeps ZWJ/ZWNJ
(they carry meaning in Persian, Indic scripts and emoji).

It only touches `system`, `developer` and `user` text (including text parts and Anthropic
`system` blocks, with `cache_control` kept). Assistant and tool messages, images, tool
definitions and every other argument are left alone, and your own objects are never mutated.

### Options

```python
tokentax.auto.enable(
    output_style="concise",  # "concise" | "bullets" | "json" | "direct"
    normalize_punctuation=True,  # set False for legal text where "—" and "…" must stay
    normalize_caps=False,
    compact_json=False,
    counter=tokentax.load_counter("tiktoken:o200k_base"),  # makes stats() use real tokens
)
print(tokentax.auto.stats())  # calls, tokens before/after, how many calls had NFD text
tokentax.auto.disable()  # restore the original SDK methods
```

### Which one should I use?

| You have | Use |
|---|---|
| An existing app that already calls the `openai` or `anthropic` SDK | `tokentax.auto.enable()` |
| New code that asks in Vietnamese, with RAG packing and effort control | `connect()` or `tokentax ask` |
| A file to clean once | `tokentax optimize` |

### Good to know

- **Savings depend on your text.** The big wins are NFD text and bloated inputs. Text that is
  already NFC and tidy saves roughly nothing, which is fine: nothing is lost either.
- **It does not shorten the model's answer by itself.** Only `output_style` asks for that, and it
  adds an instruction to the input. So with `output_style` set, `stats()` can show *more* input
  tokens after than before; the saving is on the output side, which `stats()` does not measure.
- **Opt-in and safe to leave in place.** Nothing is patched at install or import time. If
  optimization ever raises, your original request is sent unchanged and a warning is logged to
  the `tokentax.auto` logger. Errors from the SDK itself are never swallowed.
- **Kill switch.** `TOKENTAX_DISABLE=1` turns it off without a code change, even after
  `enable()` was called.
- **What is covered.** `openai` `chat.completions.create` and `anthropic` `messages.create`,
  sync and async. OpenAI-compatible providers used through the OpenAI SDK (Gemini, DeepSeek,
  OpenRouter, Ollama) are covered too. The Responses API, streaming helpers and `beta`
  namespaces are not.
- **Multiple worker processes** (gunicorn, uvicorn workers) each need the call: put it in a
  module every worker imports.
- **Check quality on your own data.** Punctuation and ALL-CAPS changes can alter exact wording.
  Use [`tokentax strategies`](#strategies-save-tokens-without-losing-accuracy) to measure accuracy
  before and after.

## Effective pricing & routing (`price` / `route`)

Raw $/1M-token price tables assume English. `tokentax price` and `tokentax route` multiply
provider prices by measured FLORES-200 parity (`DEFAULT_TOKENS_PER_WORD = 1.33`) to estimate
cost per **1M English-equivalent words** in your target language:

```bash
tokentax price --lang vie_Latn --providers openai google anthropic deepseek
tokentax route --lang vie_Latn --cache-hit 0.5 --input-ratio 3 --output-ratio 1 --top 3
tokentax price --lang vie_Latn --currency VND --fx-rate 25000
```

Indicative `vie_Latn` output (override bundled reference rates anytime with `--prices my_prices.json`):

| Model | Provider | Tokenizer | Parity | Tax | In / 1M words | Out / 1M words | Blended |
|---|---|---|---:|---:|---:|---:|---:|
| gpt-4o-mini | openai | tiktoken:o200k_base | 1.49x | +49% | \$0.30 | \$1.19 | \$1.49 |
| deepseek-chat | deepseek | hf:deepseek-ai/DeepSeek-V3 | 2.12x | +112% | \$0.76 | \$3.10 | \$3.86 |
| gpt-4.1-mini | openai | tiktoken:o200k_base | 1.49x | +49% | \$0.79 | \$3.17 | \$3.96 |
| gemini-2.5-flash | google | hf:unsloth/gemma-3-4b-it* | 1.37x* | +37% | \$0.55 | \$4.56 | \$5.11 |
| claude-haiku-4.5 | anthropic | tiktoken:cl100k_base* | 2.44x* | +144% | \$3.25 | \$16.25 | \$19.50 |
| gemini-2.5-pro | google | hf:unsloth/gemma-3-4b-it* | 1.37x* | +37% | \$2.28 | \$18.24 | \$20.52 |
| gpt-4o | openai | tiktoken:o200k_base | 1.49x | +49% | \$4.95 | \$19.81 | \$24.77 |
| gemini-4-neon | google | hf:unsloth/gemma-3-4b-it* | 1.37x* | +37% | \$5.47 | \$27.36 | \$32.84 |
| claude-sonnet-5-5 | anthropic | tiktoken:cl100k_base* | 2.44x* | +144% | \$6.50 | \$32.50 | \$39.00 |
| claude-sonnet-4 | anthropic | tiktoken:cl100k_base* | 2.44x* | +144% | \$9.75 | \$48.76 | \$58.51 |
| claude-opus-5-5 | anthropic | tiktoken:cl100k_base* | 2.44x* | +144% | \$13.00 | \$65.01 | \$78.01 |

*\*Proxy tokenizer from FLORES-200 (proprietary API tokenizer not published locally).*

### Pricing one real request (`cost`), e.g. DeepSeek

`tokentax cost` counts a prompt's tokens locally and prices a single request, split into
cache-miss input, cache-hit input and output:

```bash
tokentax cost prompt.txt --model deepseek-flash --output-tokens 300 --cache-hit 0.5
tokentax cost --text "Xin chào" --model deepseek-flash --off-peak
```

- DeepSeek has no token-count endpoint, so the pre-call count is a local estimate (the model's
  tokenizer from the price table, shown with a `proxy` note). Pass `-t` to use another one.
- After a real call the exact numbers come from the response: `Completion.input_tokens`,
  `output_tokens` and `cached_input_tokens` (DeepSeek's `prompt_cache_hit_tokens`, or OpenAI's
  `prompt_tokens_details.cached_tokens`). Price them with `compute_cost`:

```python
from tokentax.pricing import compute_cost, find_price, load_prices

completion = client.complete(messages, max_tokens=256)
cost = compute_cost(
    find_price("deepseek-flash", load_prices()),
    input_tokens=completion.input_tokens,
    cached_input_tokens=completion.cached_input_tokens,
    output_tokens=completion.output_tokens,
)
print(f"${cost.total_cost:.6f}")  # add rate_multiplier=0.5 for DeepSeek off-peak hours
```

- Bundled DeepSeek rates are the **peak-hour** USD rates from DeepSeek's pricing page; off-peak is
  half (`--off-peak` / `rate_multiplier=0.5`). Providers change prices, so check their page and
  override with `--prices my_prices.json` when it matters.

## Measuring on FLORES-200 or your own data

`--corpus` accepts any directory of line-aligned files named `<lang>.<anything>`: line *i* of
every file is the same sentence. This matches the layout of
[FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) `dev/` and
`devtest/` folders (CC BY-SA 4.0), so you can point at them directly:

```bash
tokentax measure --corpus flores200_dataset/devtest \
  --langs vie_Latn tha_Thai hin_Deva mya_Mymr amh_Ethi \
  -t tiktoken:o200k_base -t hf:Qwen/Qwen2.5-7B --format csv > results.csv
```

## Python API

```python
from tokentax import (
    connect,
    load_parity_table,
    load_prices,
    optimize_with_report,
    pack_rag_context,
    route_cheapest,
)

opt = optimize_with_report(user_prompt, normalize_caps=True, compact_json=True)
packed = pack_rag_context("chính sách bảo hành", rag_chunks, max_tokens=400)
cheapest = route_cheapest("vie_Latn", load_prices(), load_parity_table())

client = connect("gemini-4-neon", provider="gemini", effort="low", output_style="concise")
reply = client.ask("Thời hạn bảo hành là bao lâu?", context=rag_chunks, max_context_tokens=400)
```

## What `normalize` does and doesn't do

- **NFC composition.** Text copied from PDFs or macOS is often NFD: `ệ` becomes `e` + two
  combining marks, and Korean syllables split into jamo. See the NFD results above.
- **Removes** zero-width space, stray BOMs, soft hyphens and word joiners.
- **Keeps** ZWJ/ZWNJ (U+200D/U+200C). They change meaning in Persian, Indic scripts and emoji.
- It never translates or rewrites your text.

## Roadmap

- [x] `measure`: per-language token parity across tokenizers
- [x] `inspect` / `normalize` / `optimize`: Unicode hygiene, lossless cleanup, RAG dedupe
- [x] `price`: convert parity into $ per 1M words using provider price tables
- [x] `route`: pick the cheapest model for a given language by *effective* price
- [x] `strategies`: native (`native`, `native_concise`, `native_direct`) and English prompt
      strategies across OpenAI, Gemini, Anthropic, DeepSeek, OpenRouter, and Ollama
- [ ] publish `strategies` results across models and languages

## Background

- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023.
- Ahia et al., *Do All Languages Cost the Same? Tokenization in the Era of Commercial Language
  Models*, EMNLP 2023.

## Development

```bash
uv venv && uv pip install -e ".[dev,all]"
pytest --cov=tokentax
ruff check . && ruff format --check .
mypy src --ignore-missing-imports
```

## License

MIT

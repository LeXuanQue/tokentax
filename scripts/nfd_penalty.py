"""How many extra tokens does NFD text cost compared with NFC, per language and tokenizer?

Usage: python scripts/nfd_penalty.py <flores devtest dir> [tokenizer spec ...]
"""

from __future__ import annotations

import sys
import unicodedata

from tokentax.corpus import load_parallel_dir
from tokentax.tokenizers import load_counter

LANGS = ["vie_Latn", "fra_Latn", "deu_Latn", "tur_Latn", "kor_Hang", "hin_Deva", "tha_Thai"]
DEFAULT_TOKENIZERS = [
    "tiktoken:cl100k_base",
    "tiktoken:o200k_base",
    "hf:unsloth/Llama-3.1-8B",
    "hf:Qwen/Qwen3-8B",
    "hf:unsloth/gemma-3-4b-it",
]


def _tokens(counter, lines, form):
    return sum(counter.count(unicodedata.normalize(form, line)) for line in lines)


def main(argv: list[str]) -> int:
    corpus = load_parallel_dir(argv[0], LANGS)
    counters = [load_counter(spec) for spec in (argv[1:] or DEFAULT_TOKENIZERS)]
    print("| Language | " + " | ".join(c.name for c in counters) + " |")
    print("|---|" + "---:|" * len(counters))
    for lang, lines in corpus.texts.items():
        cells = []
        for counter in counters:
            nfc, nfd = _tokens(counter, lines, "NFC"), _tokens(counter, lines, "NFD")
            cells.append(f"+{(nfd / nfc - 1) * 100:.0f}%")
        print(f"| {lang} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

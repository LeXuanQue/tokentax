"""See what ``tokentax.auto`` changes in an OpenAI request. No API key, no network.

The OpenAI client below talks to an in-memory fake server, so the script only shows the
request body that *would* have been sent.

    pip install "tokentax[llm]"
    python examples/auto_quickstart.py
"""

from __future__ import annotations

import importlib
import json
import unicodedata

import openai

import tokentax.auto

# Use whichever HTTP library the installed openai SDK is built on (httpx, or httpx2 in newer
# releases) so the fake transport below always matches.
httpx = importlib.import_module(openai.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])

sent_bodies: list[dict] = []


def fake_openai_server(request: httpx.Request) -> httpx.Response:
    sent_bodies.append(json.loads(request.content))
    return httpx.Response(
        200,
        json={
            "id": "demo",
            "object": "chat.completion",
            "created": 0,
            "model": "demo",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


client = openai.OpenAI(
    api_key="demo-key",
    http_client=httpx.Client(transport=httpx.MockTransport(fake_openai_server)),
)

# Text pasted from a PDF or a Mac is often NFD (letters split into base + accents), plus
# invisible characters and extra spaces. This looks identical on screen but costs more tokens.
question = unicodedata.normalize("NFD", "Thời hạn bảo hành là bao lâu?") + "​   "


def ask() -> str:
    client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": question}]
    )
    return sent_bodies[-1]["messages"][0]["content"]


before = ask()

tokentax.auto.enable()  # <- the only line you add to an existing app
after = ask()

print(f"UTF-8 bytes sent without tokentax.auto: {len(before.encode('utf-8'))}")
print(f"UTF-8 bytes sent with    tokentax.auto: {len(after.encode('utf-8'))}")
visible_before = unicodedata.normalize("NFC", before).replace("​", "").strip()
print(f"Same visible text: {visible_before == after}")
print(f"Stats: {tokentax.auto.stats()}")

tokentax.auto.disable()

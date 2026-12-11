"""Extractive 'LLM' with no network: quotes the best source. Used in tests and offline demos."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

from docmind.llm.base import ChatMessage


class FakeLLM:
    name = "fake:extractive"

    async def stream(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[str]:
        prompt = messages[-1]["content"]
        m = re.search(r'<source id="(\d+)"[^>]*>\s*(.*?)\s*</source>', prompt, flags=re.DOTALL)
        if not m:
            yield "I could not find the answer in the provided documents."
            return
        body = "\n".join(ln for ln in m.group(2).splitlines() if not ln.lstrip().startswith("#"))
        idx, text = m.group(1), " ".join(body.split())
        sentence = re.split(r"(?<=[.!?])\s+", text)[0]
        for word in f"{sentence} [{idx}]".split(" "):
            yield word + " "

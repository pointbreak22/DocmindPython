"""Local models through Ollama's /api/chat streaming endpoint."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from docmind.llm.base import LLMError


class OllamaLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self._url = base_url.rstrip("/") + "/api/chat"

    async def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client,
                client.stream("POST", self._url, json=payload) as resp,
            ):
                if resp.status_code != 200:
                    body = (await resp.aread()).decode(errors="replace")
                    raise LLMError(f"Ollama error {resp.status_code}: {body[:300]}")
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if delta := data.get("message", {}).get("content"):
                        yield delta
                    if data.get("done"):
                        break
        except httpx.HTTPError as e:
            raise LLMError(f"Cannot reach Ollama at {self._url}: {e}") from e

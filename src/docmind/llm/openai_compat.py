"""Any OpenAI-compatible chat API: OpenRouter by default (one key, hundreds of models)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from docmind.llm.base import ChatMessage, LLMError


class OpenAICompatLLM:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        max_tokens: int = 4096,
        provider: str = "openrouter",
    ) -> None:
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        self.model = model
        self.name = f"{provider}:{model}"
        self.max_tokens = max_tokens
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            # Optional attribution headers recognised by OpenRouter.
            "HTTP-Referer": "https://github.com/pointbreak22/DocmindPython",
            "X-Title": "DocMind",
        }

    async def stream(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "stream": True,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, *messages],
        }
        try:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client,
                client.stream("POST", self._url, json=payload, headers=self._headers) as resp,
            ):
                if resp.status_code != 200:
                    body = (await resp.aread()).decode(errors="replace")
                    raise LLMError(f"LLM API error {resp.status_code}: {body[:300]}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # SSE comments such as ": OPENROUTER PROCESSING"
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if err := chunk.get("error"):
                        raise LLMError(f"LLM API error: {err.get('message', err)}")
                    for choice in chunk.get("choices", []):
                        if delta := (choice.get("delta") or {}).get("content"):
                            yield delta
        except httpx.HTTPError as e:
            raise LLMError(f"Cannot reach {self._url}: {type(e).__name__}") from e

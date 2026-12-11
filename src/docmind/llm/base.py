from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        """Yield the answer as text deltas."""
        ...


async def complete(llm: LLM, system: str, prompt: str) -> str:
    return "".join([delta async for delta in llm.stream(system, prompt)])

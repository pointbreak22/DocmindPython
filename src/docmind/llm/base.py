from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol, TypedDict


class LLMError(RuntimeError):
    pass


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LLM(Protocol):
    name: str

    def stream(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Yield the answer to the last user message as text deltas."""
        ...


async def complete(llm: LLM, system: str, messages: list[ChatMessage]) -> str:
    return "".join([delta async for delta in llm.stream(system, messages)])

"""Claude via the official Anthropic SDK, streamed."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, cast

import anthropic
from anthropic.types.beta import BetaMessageParam

from docmind.llm.base import ChatMessage, LLMError


class AnthropicLLM:
    def __init__(
        self,
        model: str,
        effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium",
        max_tokens: int = 4096,
    ) -> None:
        # Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
        self._client = anthropic.AsyncAnthropic()
        self.model = model
        self.name = f"anthropic:{model}"
        self._effort = effort
        self._max_tokens = max_tokens

    async def stream(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[str]:
        try:
            async with self._client.beta.messages.stream(
                model=self.model,
                max_tokens=self._max_tokens,
                system=system,
                messages=cast("list[BetaMessageParam]", list(messages)),
                thinking={"type": "adaptive"},
                output_config={"effort": self._effort},
                # If a safety classifier declines, the API retries on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic credentials missing or invalid (set ANTHROPIC_API_KEY)") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Anthropic rate limit reached, try again later") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Cannot reach the Anthropic API") from e

        if final.stop_reason == "refusal":
            yield "\n\n_(The model declined to answer this request.)_"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(Answer truncated: max_tokens reached.)_"

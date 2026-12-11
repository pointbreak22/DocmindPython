from __future__ import annotations

from docmind.config import Settings
from docmind.llm.base import LLM


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "anthropic":
        from docmind.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM(settings.anthropic_model, settings.anthropic_effort, settings.max_answer_tokens)
    if settings.llm_provider == "ollama":
        from docmind.llm.ollama_llm import OllamaLLM

        return OllamaLLM(settings.ollama_model, settings.ollama_url)
    if settings.llm_provider == "openrouter":
        from docmind.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(
            settings.openrouter_model,
            settings.openrouter_api_key,
            settings.openrouter_base_url,
            settings.max_answer_tokens,
        )
    from docmind.llm.fake import FakeLLM

    return FakeLLM()

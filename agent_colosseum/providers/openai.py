"""OpenAI GPT provider."""

from __future__ import annotations

from agent_colosseum.providers.base import LLMProvider, LLMResponse


class OpenAIProvider(LLMProvider):
    """OpenAI API provider.

    Usage::

        provider = OpenAIProvider(api_key="sk-...", model="gpt-4o")
        debate = DebateExecutor(provider=provider)
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o",
        base_url: str | None = None,
    ):
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("pip install agent-colosseum[openai]")

        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._default_model = model

    async def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 800,
        temperature: float = 0.7,
        model: str | None = None,
    ) -> LLMResponse:
        all_messages = [{"role": "system", "content": system}, *messages]
        resp = await self._client.chat.completions.create(
            model=model or self._default_model,
            messages=all_messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            content=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=resp.model,
        )

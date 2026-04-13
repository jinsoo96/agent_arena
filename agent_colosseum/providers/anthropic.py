"""Anthropic Claude provider."""

from __future__ import annotations

from agent_colosseum.providers.base import LLMProvider, LLMResponse


class AnthropicProvider(LLMProvider):
    """Anthropic Claude API provider.

    Usage::

        provider = AnthropicProvider(api_key="sk-...", model="claude-sonnet-4-6")
        debate = DebateExecutor(provider=provider)
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
    ):
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError("pip install agent-colosseum[anthropic]")

        self._client = AsyncAnthropic(api_key=api_key)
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
        resp = await self._client.messages.create(
            model=model or self._default_model,
            system=system,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return LLMResponse(
            content=resp.content[0].text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            model=resp.model,
        )

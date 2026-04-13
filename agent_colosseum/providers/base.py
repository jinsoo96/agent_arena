"""LLM Provider 추상 베이스.

어떤 LLM이든 이 인터페이스만 구현하면 토론에 참가할 수 있다.
Claude, GPT, Gemini, Ollama, vLLM 등.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """LLM 응답."""
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLMProvider(ABC):
    """LLM 호출 인터페이스.

    동기/비동기 모두 지원. 비동기가 기본이고 동기는 편의용.
    """

    @abstractmethod
    async def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 800,
        temperature: float = 0.7,
        model: str | None = None,
    ) -> LLMResponse:
        """LLM 호출.

        Args:
            system: 시스템 프롬프트 (토론자 페르소나 + 규칙)
            messages: [{"role": "user"|"assistant", "content": "..."}]
            max_tokens: 최대 생성 토큰
            temperature: 생성 temperature
            model: 모델 오버라이드 (None이면 provider 기본)

        Returns:
            LLMResponse with content and token counts.
        """
        ...

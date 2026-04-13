"""크로스 모델 토론 — 다른 모델끼리 싸우게 하기.

Du et al. 핵심 발견:
- ChatGPT(14/20) + Bard(11/20) debate = 17/20 정답
- 서로 다른 모델이 토론하면 같은 모델 토론보다 나을 수 있음

이 예제: Claude Sonnet vs GPT-4o 토론

Usage:
    ANTHROPIC_API_KEY=sk-... OPENAI_API_KEY=sk-... python examples/cross_model_debate.py
"""

import asyncio

from agent_colosseum import DebateExecutor, DebateConfig, DebaterRole
from agent_colosseum.models import Debater
from agent_colosseum.providers.anthropic import AnthropicProvider
from agent_colosseum.providers.openai import OpenAIProvider
from agent_colosseum.providers.base import LLMProvider, LLMResponse


class MultiProvider(LLMProvider):
    """여러 provider를 모델 이름으로 라우팅."""

    def __init__(self, providers: dict[str, LLMProvider]):
        self._providers = providers
        self._default = next(iter(providers.values()))

    async def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 800,
        temperature: float = 0.7,
        model: str | None = None,
    ) -> LLMResponse:
        provider = self._providers.get(model, self._default) if model else self._default
        return await provider.generate(
            system, messages,
            max_tokens=max_tokens,
            temperature=temperature,
            model=model,
        )


async def main():
    claude = AnthropicProvider(model="claude-sonnet-4-6")
    gpt = OpenAIProvider(model="gpt-4o")

    multi = MultiProvider({
        "claude-sonnet-4-6": claude,
        "gpt-4o": gpt,
    })

    executor = DebateExecutor(
        multi,
        config=DebateConfig(max_rounds=2, disagreement_level=2),
    )

    debaters = [
        Debater(
            name="Claude",
            role=DebaterRole.PROPONENT,
            persona="분석적, 신중, 근거 중심",
            model="claude-sonnet-4-6",
        ),
        Debater(
            name="GPT",
            role=DebaterRole.OPPONENT,
            persona="창의적, 공격적, 반례 중심",
            model="gpt-4o",
        ),
    ]

    topic = "프로그래밍 언어는 Rust가 C++보다 더 나은 선택인가?"

    single, debate = await executor.compare(topic, debaters=debaters, protocol="mad")

    print(f"═══ 단일 에이전트 ═══")
    print(single.final_answer[:300])
    print(f"\n═══ 크로스 모델 토론 ═══")
    print(debate.final_answer[:500])
    print(f"\n승자: {debate.winner or '무승부'}")
    print(f"입장 변화: {debate.stance_changes}회")
    print(f"비용 비율: {debate.total_tokens / max(single.total_tokens, 1):.1f}x")


if __name__ == "__main__":
    asyncio.run(main())

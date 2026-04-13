"""기본 토론 예제.

Usage:
    ANTHROPIC_API_KEY=sk-... python examples/basic_debate.py
"""

import asyncio
import os

from agent_colosseum import DebateExecutor, DebateConfig, DebaterRole, Statement
from agent_colosseum.models import Debater
from agent_colosseum.providers.anthropic import AnthropicProvider


async def on_statement(stmt: Statement, round_num: int) -> None:
    """실시간 발언 콜백."""
    print(f"\n  [R{round_num}] {stmt.debater_name} ({stmt.statement_type.value}):")
    print(f"  {stmt.content[:200]}")
    print(f"  confidence: {stmt.confidence:.2f}")


async def main():
    provider = AnthropicProvider(model="claude-sonnet-4-6")
    executor = DebateExecutor(
        provider,
        config=DebateConfig(
            max_rounds=3,
            disagreement_level=2,
            adaptive_break=True,
        ),
    )

    topic = "오픈소스 AI 모델을 제한 없이 공개해야 하는가?"

    print(f"═══ 토론 주제: {topic} ═══\n")

    # ── 1. 단일 에이전트 ──
    print("▶ 단일 에이전트 답변...")
    single = await executor.single(topic)
    print(f"\n{single.final_answer[:500]}")
    print(f"\n  tokens: {single.total_tokens}, time: {single.duration_sec:.1f}s")

    # ── 2. 토론 (MAD) ──
    print("\n\n▶ MAD 토론 시작...")
    debaters = [
        Debater(
            name="OpenAdvocate",
            role=DebaterRole.PROPONENT,
            persona="오픈소스 운동가. 투명성과 혁신을 최우선 가치로 여긴다. 실용적 근거를 중시.",
        ),
        Debater(
            name="SafetyFirst",
            role=DebaterRole.OPPONENT,
            persona="AI 안전 연구자. 위험 시나리오를 구체적으로 제시하며 규제를 주장한다.",
        ),
    ]

    debate = await executor.debate(
        topic,
        debaters=debaters,
        protocol="mad",
        on_statement=on_statement,
    )

    print(f"\n\n═══ 토론 결과 ═══")
    print(f"최종 답변: {debate.final_answer[:500]}")
    print(f"승자: {debate.winner or '무승부'}")
    print(f"라운드: {debate.rounds_played}")
    print(f"입장 변화: {debate.stance_changes}회")
    print(f"핵심 논점: {debate.key_arguments}")
    print(f"tokens: {debate.total_tokens}, time: {debate.duration_sec:.1f}s")
    print(f"비용 비율: {debate.total_tokens / max(single.total_tokens, 1):.1f}x")


if __name__ == "__main__":
    asyncio.run(main())

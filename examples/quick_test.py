"""실제 API 호출 테스트 — 진짜 두 모델이 싸우는지 확인."""

import asyncio
import os

from agent_colosseum import DebateExecutor, DebateConfig, DebaterRole, Statement
from agent_colosseum.models import Debater
from agent_colosseum.providers.anthropic import AnthropicProvider


async def on_statement(stmt: Statement, round_num: int) -> None:
    label = "합의" if round_num == 0 else f"R{round_num}"
    print(f"\n[{label}] {stmt.debater_name} ({stmt.statement_type.value}, confidence={stmt.confidence:.1f}):")
    print(f"  {stmt.content[:300]}")
    print()


async def main():
    provider = AnthropicProvider(model="claude-sonnet-4-6")
    executor = DebateExecutor(
        provider,
        config=DebateConfig(
            max_rounds=2,
            disagreement_level=2,
            adaptive_break=False,
        ),
    )

    topic = "탭 vs 스페이스: 들여쓰기에 탭이 더 나은가?"

    debaters = [
        Debater(
            name="TabLover",
            role=DebaterRole.PROPONENT,
            persona="실용주의 개발자. 효율성과 접근성을 최우선으로 여긴다.",
        ),
        Debater(
            name="SpaceDefender",
            role=DebaterRole.OPPONENT,
            persona="코드 미학 중시. 일관성과 팀 협업에서의 가독성을 최우선으로 여긴다.",
        ),
    ]

    print(f"═══ 토론 주제: {topic} ═══")
    print(f"참가자: {[d.name for d in debaters]}")
    print(f"라운드: {executor.config.max_rounds}")
    print()

    result = await executor.debate(
        topic,
        debaters=debaters,
        protocol="mad",
        on_statement=on_statement,
    )

    print(f"\n{'='*60}")
    print(f"═══ 최종 결과 ═══")
    print(f"{'='*60}")
    print(f"\n최종 답변:\n{result.final_answer}")
    print(f"\n승자: {result.winner or '무승부'}")
    print(f"합의된 논점: {result.key_arguments}")
    print(f"미해결 쟁점: {result.dissenting_points}")
    print(f"입장 변화: {result.stance_changes}회")
    print(f"라운드: {result.rounds_played}")
    print(f"총 토큰: {result.total_tokens:,}")
    print(f"소요 시간: {result.duration_sec:.1f}s")
    if result.metadata.get("insight"):
        print(f"토론 통찰: {result.metadata['insight']}")


if __name__ == "__main__":
    asyncio.run(main())

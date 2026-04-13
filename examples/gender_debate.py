"""실제 토론: 2026년 한국 여성차별 토론."""

import asyncio

from agent_colosseum import DebateExecutor, DebateConfig, DebaterRole, Statement
from agent_colosseum.models import Debater
from agent_colosseum.providers.anthropic import AnthropicProvider


async def on_statement(stmt: Statement, round_num: int) -> None:
    label = "합의" if round_num == 0 else f"R{round_num}"
    print(f"\n{'─'*60}")
    print(f"[{label}] {stmt.debater_name} ({stmt.statement_type.value}, confidence={stmt.confidence:.1f})")
    print(f"{'─'*60}")
    print(stmt.content)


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

    topic = "2026년 한국에는 여성차별이 만연한가?"

    debaters = [
        Debater(
            name="사회구조론자",
            role=DebaterRole.PROPONENT,
            persona="사회학자. 통계와 제도적 구조를 근거로 주장한다. 임금격차, 유리천장, 돌봄노동 불균형 등 체계적 데이터를 중시.",
        ),
        Debater(
            name="현실반론자",
            role=DebaterRole.OPPONENT,
            persona="데이터 기반 현실주의자. 법적 평등, 여성 교육수준, 세대 변화, 남성 역차별 논점을 제기한다. 감정이 아닌 수치로 반박.",
        ),
        Debater(
            name="회의론자",
            role=DebaterRole.SKEPTIC,
            persona="양쪽 모두에게 근거를 요구하는 중립적 회의론자. '만연하다'의 정의부터 따진다. 이분법을 거부하고 맥락적 분석을 요구.",
        ),
    ]

    print(f"═══ 토론 주제: {topic} ═══")
    print(f"참가자: {', '.join(d.name for d in debaters)}")
    print(f"라운드: {executor.config.max_rounds}")

    result = await executor.debate(
        topic,
        debaters=debaters,
        protocol="mad",
        on_statement=on_statement,
    )

    print(f"\n\n{'═'*60}")
    print(f"  최종 결론")
    print(f"{'═'*60}")
    print(f"\n{result.final_answer}")

    if result.key_arguments:
        print(f"\n{'─'*60}")
        print("합의된 논점:")
        for i, p in enumerate(result.key_arguments, 1):
            print(f"  {i}. {p}")

    if result.dissenting_points:
        print(f"\n{'─'*60}")
        print("미해결 쟁점:")
        for i, p in enumerate(result.dissenting_points, 1):
            print(f"  {i}. {p}")

    if result.metadata.get("insight"):
        print(f"\n{'─'*60}")
        print(f"토론 통찰: {result.metadata['insight']}")

    print(f"\n{'─'*60}")
    print(f"승자: {result.winner or '무승부'}")
    print(f"라운드: {result.rounds_played} | 토큰: {result.total_tokens:,} | 시간: {result.duration_sec:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())

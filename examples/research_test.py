"""Research 모드 테스트 — 3명이 각자 조사 → 교차검증 → 종합."""

import asyncio

from agent_colosseum import DebateExecutor, DebateConfig, DebaterRole, Statement
from agent_colosseum.models import Debater
from agent_colosseum.providers.anthropic import AnthropicProvider


async def on_statement(stmt: Statement, round_num: int) -> None:
    label = "종합" if round_num == 0 else f"Phase {round_num}"
    print(f"\n{'─'*60}")
    print(f"[{label}] {stmt.debater_name} (confidence={stmt.confidence:.1f})")
    print(f"{'─'*60}")
    print(stmt.content[:500])
    if len(stmt.content) > 500:
        print(f"  ... ({len(stmt.content)}자)")


async def main():
    provider = AnthropicProvider(model="claude-sonnet-4-6")
    executor = DebateExecutor(
        provider,
        config=DebateConfig(max_rounds=3),
    )

    topic = "2026년 현재, LLM 에이전트가 실제 프로덕션 환경에서 신뢰할 수 있는 수준인가?"

    print(f"═══ Research 모드: {topic} ═══\n")

    # 단일 에이전트
    print("▶ 단일 에이전트...")
    single = await executor.single(topic)
    print(f"\n{single.final_answer[:300]}...")
    print(f"  tokens: {single.total_tokens:,}")

    # 연구 모드
    print(f"\n\n▶ Research 모드 (3명)...")
    result = await executor.research(topic, on_statement=on_statement)

    print(f"\n\n{'═'*60}")
    print(f"  연구 결론")
    print(f"{'═'*60}")
    print(f"\n{result.final_answer}")

    if result.key_arguments:
        print(f"\n확정된 발견:")
        for i, f in enumerate(result.key_arguments, 1):
            print(f"  {i}. {f}")

    if result.metadata.get("probable_hypotheses"):
        print(f"\n유력한 가설:")
        for i, h in enumerate(result.metadata["probable_hypotheses"], 1):
            print(f"  {i}. {h}")

    if result.dissenting_points:
        print(f"\n미해결 쟁점:")
        for i, p in enumerate(result.dissenting_points, 1):
            print(f"  {i}. {p}")

    if result.metadata.get("further_research"):
        print(f"\n추가 연구 제안:")
        for i, r in enumerate(result.metadata["further_research"], 1):
            print(f"  {i}. {r}")

    if result.metadata.get("insight"):
        print(f"\n통찰: {result.metadata['insight']}")

    print(f"\n{'─'*60}")
    print(f"라운드: {result.rounds_played} | 토큰: {result.total_tokens:,} | 시간: {result.duration_sec:.0f}s")
    print(f"비용 비율: {result.total_tokens / max(single.total_tokens, 1):.1f}x (단일 대비)")


if __name__ == "__main__":
    asyncio.run(main())

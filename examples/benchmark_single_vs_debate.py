"""벤치마크: Single Agent vs Debate 비교.

핵심 증명 목표: 토론이 단일 에이전트보다 낫다.

Usage:
    ANTHROPIC_API_KEY=sk-... python examples/benchmark_single_vs_debate.py
"""

import asyncio
import logging

from agent_colosseum import DebateExecutor, DebateConfig, DebaterRole
from agent_colosseum.models import Debater
from agent_colosseum.providers.anthropic import AnthropicProvider
from agent_colosseum.benchmark import BenchmarkRunner

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


async def main():
    provider = AnthropicProvider(model="claude-sonnet-4-6")
    executor = DebateExecutor(
        provider,
        config=DebateConfig(
            max_rounds=2,           # Du: 2~3 최적
            disagreement_level=2,   # Liang: Level 2 최적
            adaptive_break=True,
        ),
    )

    debaters = [
        Debater(
            name="Analyst",
            role=DebaterRole.PROPONENT,
            persona="분석적이고 체계적. 데이터와 논리를 중시한다.",
        ),
        Debater(
            name="Skeptic",
            role=DebaterRole.SKEPTIC,
            persona="회의적이고 비판적. 모든 주장에 근거를 요구한다. 쉽게 설득당하지 않는다.",
        ),
    ]

    runner = BenchmarkRunner(executor, debaters=debaters)

    # ── 데이터셋별 벤치마크 ──
    datasets = ["reasoning", "factual"]  # 비용 절약: arithmetic은 빼도 됨

    for ds_name in datasets:
        print(f"\n{'='*60}")
        print(f"  벤치마크: {ds_name}")
        print(f"{'='*60}\n")

        result = await runner.run(
            ds_name,
            protocol="mad",
            max_items=5,  # 비용 절약: 5개만
        )
        print(result.summary())

    # ── 프로토콜별 비교 (선택) ──
    print(f"\n\n{'='*60}")
    print(f"  프로토콜 비교: MAD vs Du Consensus")
    print(f"{'='*60}\n")

    mad_result = await runner.run("reasoning", protocol="mad", max_items=3)
    du_result = await runner.run("reasoning", protocol="du", max_items=3)

    print("MAD:")
    print(mad_result.summary())
    print("\nDu Consensus:")
    print(du_result.summary())


if __name__ == "__main__":
    asyncio.run(main())

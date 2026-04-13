"""벤치마크 러너 — Single Agent vs Debate 자동 비교.

핵심 목표: "토론이 단일 에이전트보다 낫다"를 정량적으로 증명.

Du et al. 재현 목표:
- Arithmetic: 67% → 81.8% (+14.8pp)
- GSM8K: 77% → 85% (+8pp)
- MMLU: 63.9% → 71.1% (+7.2pp)

Liang (MAD) 재현 목표:
- CIAR: 26% → 37% (+11pp)
- GPT-3.5+MAD > GPT-4 단독
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from agent_colosseum.benchmark.datasets import Dataset, DataItem, load_dataset
from agent_colosseum.benchmark.metrics import (
    AccuracyResult,
    QualityResult,
    evaluate_accuracy,
    evaluate_quality,
)
from agent_colosseum.executor import DebateExecutor
from agent_colosseum.models import Debater, DebateConfig

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """벤치마크 결과."""
    dataset_name: str
    protocol: str
    single_accuracy: AccuracyResult | None = None
    debate_accuracy: AccuracyResult | None = None
    single_quality: list[QualityResult] = field(default_factory=list)
    debate_quality: list[QualityResult] = field(default_factory=list)
    single_tokens: int = 0
    debate_tokens: int = 0
    single_duration: float = 0.0
    debate_duration: float = 0.0

    def summary(self) -> str:
        """결과 요약 — 한눈에 비교."""
        lines = [
            f"═══ Benchmark: {self.dataset_name} (protocol: {self.protocol}) ═══",
            "",
        ]

        if self.single_accuracy and self.debate_accuracy:
            diff = self.debate_accuracy.accuracy - self.single_accuracy.accuracy
            sign = "+" if diff >= 0 else ""
            lines.extend([
                "## Accuracy",
                f"  Single Agent:  {self.single_accuracy}",
                f"  Debate:        {self.debate_accuracy}",
                f"  차이:          {sign}{diff:.1%}",
                "",
            ])

        if self.single_quality and self.debate_quality:
            s_avg = sum(q.overall for q in self.single_quality) / len(self.single_quality)
            d_avg = sum(q.overall for q in self.debate_quality) / len(self.debate_quality)
            diff = d_avg - s_avg
            sign = "+" if diff >= 0 else ""
            lines.extend([
                "## Quality (0~10)",
                f"  Single Agent:  {s_avg:.1f}",
                f"  Debate:        {d_avg:.1f}",
                f"  차이:          {sign}{diff:.1f}",
                "",
            ])

            # 차원별 비교
            dims = list(self.single_quality[0].scores.keys())
            for dim in dims:
                s_dim = sum(q.scores[dim] for q in self.single_quality) / len(self.single_quality)
                d_dim = sum(q.scores[dim] for q in self.debate_quality) / len(self.debate_quality)
                diff = d_dim - s_dim
                sign = "+" if diff >= 0 else ""
                indicator = "✓" if diff > 0 else "✗" if diff < 0 else "="
                lines.append(f"  {indicator} {dim:12s}  single={s_dim:.1f}  debate={d_dim:.1f}  ({sign}{diff:.1f})")
            lines.append("")

        lines.extend([
            "## Cost",
            f"  Single tokens: {self.single_tokens:,}",
            f"  Debate tokens: {self.debate_tokens:,}",
            f"  비율:          {self.debate_tokens / max(self.single_tokens, 1):.1f}x",
            f"  Single time:   {self.single_duration:.1f}s",
            f"  Debate time:   {self.debate_duration:.1f}s",
        ])

        return "\n".join(lines)

    def to_dict(self) -> dict:
        """JSON 직렬화용."""
        return {
            "dataset": self.dataset_name,
            "protocol": self.protocol,
            "single_accuracy": str(self.single_accuracy) if self.single_accuracy else None,
            "debate_accuracy": str(self.debate_accuracy) if self.debate_accuracy else None,
            "single_quality_avg": (
                sum(q.overall for q in self.single_quality) / len(self.single_quality)
                if self.single_quality else None
            ),
            "debate_quality_avg": (
                sum(q.overall for q in self.debate_quality) / len(self.debate_quality)
                if self.debate_quality else None
            ),
            "single_tokens": self.single_tokens,
            "debate_tokens": self.debate_tokens,
        }


class BenchmarkRunner:
    """Single vs Debate 벤치마크 실행기.

    Usage::

        from agent_colosseum import DebateExecutor
        from agent_colosseum.providers.anthropic import AnthropicProvider
        from agent_colosseum.benchmark import BenchmarkRunner

        provider = AnthropicProvider()
        executor = DebateExecutor(provider)
        runner = BenchmarkRunner(executor)

        # 특정 데이터셋 벤치마크
        result = await runner.run("reasoning", protocol="mad")
        print(result.summary())

        # 전체 벤치마크
        results = await runner.run_all()
        for r in results:
            print(r.summary())
    """

    def __init__(
        self,
        executor: DebateExecutor,
        *,
        debaters: list[Debater] | None = None,
        config: DebateConfig | None = None,
    ):
        self.executor = executor
        self.debaters = debaters
        self.config = config

    async def run(
        self,
        dataset_name: str,
        *,
        protocol: str = "mad",
        max_items: int | None = None,
    ) -> BenchmarkResult:
        """데이터셋 벤치마크 실행.

        Args:
            dataset_name: "arithmetic" | "reasoning" | "factual" | "opinion"
            protocol: "mad" | "du" | "freestyle"
            max_items: 최대 테스트 항목 수 (비용 절약용)
        """
        dataset = load_dataset(dataset_name)
        items = dataset.items[:max_items] if max_items else dataset.items

        result = BenchmarkResult(dataset_name=dataset_name, protocol=protocol)
        has_answers = any(item.answer for item in items)

        single_correct = 0
        debate_correct = 0
        single_details: list[dict] = []
        debate_details: list[dict] = []

        for i, item in enumerate(items):
            logger.info("[%d/%d] %s", i + 1, len(items), item.question[:50])

            # 1. 단일 에이전트
            single_result = await self.executor.single(item.question)
            result.single_tokens += single_result.total_tokens
            result.single_duration += single_result.duration_sec

            # 2. 토론
            debate_result = await self.executor.debate(
                item.question,
                debaters=self.debaters,
                protocol=protocol,
                config=self.config,
            )
            result.debate_tokens += debate_result.total_tokens
            result.debate_duration += debate_result.duration_sec

            # 3. 평가
            if has_answers and item.answer:
                s_correct = await evaluate_accuracy(
                    self.executor.provider, item.question, item.answer, single_result.final_answer,
                )
                d_correct = await evaluate_accuracy(
                    self.executor.provider, item.question, item.answer, debate_result.final_answer,
                )
                if s_correct:
                    single_correct += 1
                if d_correct:
                    debate_correct += 1
                single_details.append({"q": item.question, "correct": s_correct})
                debate_details.append({"q": item.question, "correct": d_correct})

            # 품질 평가 (항상)
            s_quality = await evaluate_quality(
                self.executor.provider, item.question, single_result.final_answer,
            )
            d_quality = await evaluate_quality(
                self.executor.provider, item.question, debate_result.final_answer,
            )
            result.single_quality.append(s_quality)
            result.debate_quality.append(d_quality)

        if has_answers:
            total = len([i for i in items if i.answer])
            result.single_accuracy = AccuracyResult(
                correct=single_correct, total=total,
                accuracy=single_correct / max(total, 1),
                details=single_details,
            )
            result.debate_accuracy = AccuracyResult(
                correct=debate_correct, total=total,
                accuracy=debate_correct / max(total, 1),
                details=debate_details,
            )

        return result

    async def run_all(
        self,
        *,
        protocol: str = "mad",
        max_items: int | None = None,
    ) -> list[BenchmarkResult]:
        """모든 데이터셋 벤치마크."""
        from agent_colosseum.benchmark.datasets import list_datasets
        results = []
        for name in list_datasets():
            result = await self.run(name, protocol=protocol, max_items=max_items)
            results.append(result)
        return results

    async def run_and_save(
        self,
        dataset_name: str,
        output_path: str | Path,
        *,
        protocol: str = "mad",
        max_items: int | None = None,
    ) -> BenchmarkResult:
        """벤치마크 실행 + 결과 저장."""
        result = await self.run(dataset_name, protocol=protocol, max_items=max_items)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("결과 저장: %s", output)
        return result

"""DebateExecutor — 아레나 메인 엔진.

4가지 모드:
- debate (mad/du/freestyle): 싸움 → 합의
- research: 각자 조사 → 교차검증 → 종합
- redteam: 1명 주장 + 나머지 공격 → 강화
- peer_review: 1명 발표 → 나머지 리뷰 → 개선

Usage::

    executor = DebateExecutor(provider)

    # 토론
    result = await executor.debate("AI가 일자리를 대체할까?")

    # 연구
    result = await executor.research("양자 컴퓨팅의 현실적 한계")

    # 레드팀
    result = await executor.redteam("Rust가 C++보다 낫다")

    # 피어리뷰
    result = await executor.peer_review("마이크로서비스 vs 모놀리스")

    # 단일 vs 모드 비교
    single, multi = await executor.compare("1+1=?", mode="research")
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Awaitable

from agent_colosseum.models import (
    Debater,
    DebateConfig,
    DebateResult,
    DebaterRole,
    Statement,
)
from agent_colosseum.prompts import SINGLE_AGENT
from agent_colosseum.protocols import du_consensus, mad_debate, freestyle
from agent_colosseum.modes.research import research_mode
from agent_colosseum.modes.redteam import redteam_mode
from agent_colosseum.modes.peer_review import peer_review_mode
from agent_colosseum.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class DebateExecutor:
    """아레나 실행 엔진."""

    def __init__(
        self,
        provider: LLMProvider,
        config: DebateConfig | None = None,
    ):
        self.provider = provider
        self.config = config or DebateConfig()

    # ── 모드별 실행 ────────────────────────────────────────────────

    async def debate(
        self,
        topic: str,
        *,
        debaters: list[Debater] | None = None,
        protocol: str = "mad",
        config: DebateConfig | None = None,
        on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
    ) -> DebateResult:
        """토론 모드 — 싸움 → 합의."""
        cfg = config or self.config
        agents = debaters or self._default_debaters()

        if protocol == "du":
            return await du_consensus(self.provider, topic, agents, cfg, on_statement=on_statement)
        elif protocol == "freestyle":
            return await freestyle(self.provider, topic, agents, cfg, on_statement=on_statement)
        else:
            return await mad_debate(self.provider, topic, agents, cfg, on_statement=on_statement)

    async def research(
        self,
        topic: str,
        *,
        debaters: list[Debater] | None = None,
        config: DebateConfig | None = None,
        on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
    ) -> DebateResult:
        """연구 모드 — 각자 조사 → 교차검증 → 종합."""
        cfg = config or self.config
        agents = debaters or self._default_researchers()
        return await research_mode(self.provider, topic, agents, cfg, on_statement=on_statement)

    async def redteam(
        self,
        topic: str,
        *,
        debaters: list[Debater] | None = None,
        config: DebateConfig | None = None,
        on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
    ) -> DebateResult:
        """레드팀 모드 — 1명 주장 + 나머지 공격 → 강화."""
        cfg = config or self.config
        agents = debaters or self._default_redteam()
        return await redteam_mode(self.provider, topic, agents, cfg, on_statement=on_statement)

    async def peer_review(
        self,
        topic: str,
        *,
        debaters: list[Debater] | None = None,
        config: DebateConfig | None = None,
        on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
    ) -> DebateResult:
        """피어리뷰 모드 — 1명 발표 → 나머지 리뷰 → 개선."""
        cfg = config or self.config
        agents = debaters or self._default_peer_review()
        return await peer_review_mode(self.provider, topic, agents, cfg, on_statement=on_statement)

    # ── 비교 ───────────────────────────────────────────────────────

    async def single(
        self,
        topic: str,
        *,
        model: str | None = None,
    ) -> DebateResult:
        """단일 에이전트 — 베이스라인."""
        start = time.time()
        prompt = SINGLE_AGENT.format(topic=topic)
        resp = await self.provider.generate(
            system="You are an expert. Provide an accurate, well-reasoned answer.",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.config.max_tokens_final,
            temperature=self.config.temperature,
            model=model,
        )
        return DebateResult(
            topic=topic,
            final_answer=resp.content,
            confidence=0.5,
            total_tokens=resp.input_tokens + resp.output_tokens,
            duration_sec=time.time() - start,
            metadata={"protocol": "single"},
        )

    async def compare(
        self,
        topic: str,
        *,
        mode: str = "debate",
        debaters: list[Debater] | None = None,
        protocol: str = "mad",
    ) -> tuple[DebateResult, DebateResult]:
        """단일 vs 멀티 비교."""
        single_result = await self.single(topic)

        if mode == "research":
            multi_result = await self.research(topic, debaters=debaters)
        elif mode == "redteam":
            multi_result = await self.redteam(topic, debaters=debaters)
        elif mode == "peer_review":
            multi_result = await self.peer_review(topic, debaters=debaters)
        else:
            multi_result = await self.debate(topic, debaters=debaters, protocol=protocol)

        return single_result, multi_result

    # ── 기본 구성 ──────────────────────────────────────────────────

    def _default_debaters(self) -> list[Debater]:
        return [
            Debater(name="Proponent", role=DebaterRole.PROPONENT,
                    persona="Logical and systematic. Backs claims with data and examples."),
            Debater(name="Opponent", role=DebaterRole.OPPONENT,
                    persona="Critical and sharp. Questions every premise and finds counter-examples."),
        ]

    def _default_researchers(self) -> list[Debater]:
        return [
            Debater(name="Empiricist", role=DebaterRole.PROPONENT,
                    persona="Data-driven researcher. Only trusts statistics and empirical evidence."),
            Debater(name="Theorist", role=DebaterRole.OPPONENT,
                    persona="Theory-focused researcher. Prioritizes mechanisms and causal reasoning over correlation."),
            Debater(name="Methodologist", role=DebaterRole.SKEPTIC,
                    persona="Methodology expert. Scrutinizes research design, sample validity, and measurement methods."),
        ]

    def _default_redteam(self) -> list[Debater]:
        return [
            Debater(name="Defender", role=DebaterRole.PROPONENT,
                    persona="Systematic thinker who builds robust arguments and improves them under pressure."),
            Debater(name="LogicAttacker", role=DebaterRole.OPPONENT,
                    persona="Attacks logical consistency — hidden assumptions, inferential leaps, circular reasoning."),
            Debater(name="EdgeCaseAttacker", role=DebaterRole.DEVILS_ADVOCATE,
                    persona="Finds extreme scenarios, edge cases, and counter-examples that break the argument."),
        ]

    def _default_peer_review(self) -> list[Debater]:
        return [
            Debater(name="Author", role=DebaterRole.PROPONENT,
                    persona="Thorough researcher who presents well-structured analysis and responds constructively to feedback."),
            Debater(name="Reviewer1", role=DebaterRole.SKEPTIC,
                    persona="Rigorous reviewer focused on methodology and evidence quality."),
            Debater(name="Reviewer2", role=DebaterRole.DEVILS_ADVOCATE,
                    persona="Reviewer focused on practical applicability and missing perspectives."),
        ]

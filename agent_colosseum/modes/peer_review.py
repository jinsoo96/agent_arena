"""Peer Review 모드 — 1명이 발표 → 나머지 리뷰 → 개선.

학술 피어리뷰 프로세스:
1. 저자가 논문(주장) 발표
2. 리뷰어들이 각자 관점에서 리뷰 (Strengths/Weaknesses/Questions/Suggestions)
3. 저자가 리뷰 반영하여 개선 (Revision)
4. 반복 → 리뷰를 통과한 최종 버전

증명 목표: 피어리뷰를 거치면 더 완성도 높은 답이 나온다.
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
    Round,
    Statement,
    StatementType,
)
from agent_colosseum.prompts import (
    PEER_REVIEW_FINAL,
    PEER_REVIEW_PRESENT,
    PEER_REVIEW_REVIEW,
    PEER_REVIEW_REVISE,
)
from agent_colosseum.protocols import _clean_tags, _extract_confidence, _parse_json_response
from agent_colosseum.providers.base import LLMProvider

logger = logging.getLogger(__name__)

_REVIEW_ANGLES = [
    "방법론과 근거의 엄밀성 (데이터, 표본, 측정 방법)",
    "논리적 일관성과 추론의 타당성",
    "실용성과 현실 적용 가능성",
    "누락된 관점과 대안적 해석",
]


async def peer_review_mode(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> DebateResult:
    """Peer Review 모드 실행.

    첫 번째 debater = 저자, 나머지 = 리뷰어.
    """
    start = time.time()
    total_tokens = 0
    stance_changes = 0
    rounds: list[Round] = []

    author = debaters[0]
    reviewers = debaters[1:] if len(debaters) > 1 else [
        Debater(name="Reviewer", role=DebaterRole.SKEPTIC, persona="엄격한 리뷰어"),
    ]

    # ── Phase 1: 초기 발표 ─────────────────────────────────────────
    resp = await provider.generate(
        system=f"당신은 {author.name}입니다. {author.persona or '엄밀한 연구자.'}",
        messages=[{"role": "user", "content": PEER_REVIEW_PRESENT.format(topic=topic)}],
        max_tokens=config.max_tokens_per_statement,
        temperature=config.temperature,
        model=author.model,
    )
    total_tokens += resp.input_tokens + resp.output_tokens

    current_paper = _clean_tags(resp.content)
    original_paper = current_paper

    present_round = Round(round_num=1, topic="[초기 발표]")
    stmt = Statement(
        debater_name=author.name,
        content=current_paper,
        statement_type=StatementType.ARGUMENT,
        confidence=_extract_confidence(resp.content),
    )
    present_round.statements.append(stmt)
    if on_statement:
        await on_statement(stmt, 1)
    rounds.append(present_round)

    # ── Phase 2: 리뷰 → 개선 반복 ─────────────────────────────────
    all_reviews: list[str] = []

    for round_num in range(2, config.max_rounds + 1):
        review_round = Round(round_num=round_num, topic=f"[리뷰/개선 R{round_num - 1}]")

        # 리뷰어들 리뷰
        round_reviews: list[str] = []
        for i, reviewer in enumerate(reviewers):
            angle = _REVIEW_ANGLES[i % len(_REVIEW_ANGLES)]
            prompt = PEER_REVIEW_REVIEW.format(
                presentation=current_paper,
                review_angle=angle,
            )
            resp = await provider.generate(
                system=f"당신은 리뷰어 {reviewer.name}입니다. {reviewer.persona or '엄격하고 공정한 리뷰어.'}",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=config.max_tokens_per_statement,
                temperature=config.temperature,
                model=reviewer.model,
            )
            total_tokens += resp.input_tokens + resp.output_tokens

            content = _clean_tags(resp.content)
            round_reviews.append(f"[{reviewer.name}]\n{content}")

            stmt = Statement(
                debater_name=reviewer.name,
                content=content,
                statement_type=StatementType.CHALLENGE,
                target=author.name,
                confidence=_extract_confidence(resp.content),
            )
            review_round.statements.append(stmt)
            if on_statement:
                await on_statement(stmt, round_num)

        all_reviews.extend(round_reviews)

        # 저자 개선
        prompt = PEER_REVIEW_REVISE.format(
            original=current_paper,
            reviews="\n\n".join(round_reviews),
        )
        resp = await provider.generate(
            system=f"당신은 {author.name}입니다. 리뷰를 반영하여 발표를 개선하세요.",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.max_tokens_per_statement,
            temperature=config.temperature,
            model=author.model,
        )
        total_tokens += resp.input_tokens + resp.output_tokens

        new_paper = _clean_tags(resp.content)
        if new_paper != current_paper:
            stance_changes += 1
        current_paper = new_paper

        stmt = Statement(
            debater_name=author.name,
            content=new_paper,
            statement_type=StatementType.ARGUMENT,
            confidence=_extract_confidence(resp.content),
        )
        review_round.statements.append(stmt)
        if on_statement:
            await on_statement(stmt, round_num)

        rounds.append(review_round)

    # ── Phase 3: 최종 판정 ─────────────────────────────────────────
    prompt = PEER_REVIEW_FINAL.format(
        topic=topic,
        revised=current_paper,
        all_reviews="\n\n".join(all_reviews),
    )
    resp = await provider.generate(
        system="당신은 피어리뷰 종합 편집자입니다. 반드시 JSON으로만 응답하세요.",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=config.max_tokens_final,
        temperature=config.judge_temperature,
    )
    total_tokens += resp.input_tokens + resp.output_tokens
    final_data = _parse_json_response(resp.content)

    return DebateResult(
        topic=topic,
        final_answer=final_data.get("final_answer", ""),
        confidence=final_data.get("confidence", 0.5),
        rounds=rounds,
        rounds_played=len(rounds),
        stance_changes=stance_changes,
        key_arguments=final_data.get("improvements_made", []),
        dissenting_points=final_data.get("rejected_feedback", []),
        total_tokens=total_tokens,
        duration_sec=time.time() - start,
        metadata={
            "protocol": "peer_review",
            "insight": final_data.get("insight", ""),
            "accepted_feedback": final_data.get("accepted_feedback", []),
        },
    )

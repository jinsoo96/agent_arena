"""Research 모드 — 3명이 각자 조사 → 교차검증 → 종합.

Debate와의 핵심 차이:
- 싸우는 게 아니라 각자 다른 각도로 조사
- Phase 1: 독립 조사 (각자 전문 분야에서 분석)
- Phase 2: 교차검증 (서로의 분석을 읽고 문제점 지적)
- Phase 3: 종합 (확정 발견 + 유력 가설 + 미해결 쟁점)

증명 목표: 3명이 연구하면 1명보다 더 깊고 정확한 결론을 낸다.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Awaitable, Any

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
    RESEARCHER_SYSTEM,
    RESEARCH_INVESTIGATE,
    RESEARCH_CROSS_EXAMINE,
    RESEARCH_SYNTHESIS,
    RESEARCH_FINAL,
    RESEARCH_SPECIALTIES,
)
from agent_colosseum.protocols import _clean_tags, _extract_confidence, _parse_json_response, _format_statements
from agent_colosseum.providers.base import LLMProvider

logger = logging.getLogger(__name__)


def _build_researcher_system(debater: Debater, specialty: str) -> str:
    """연구자 시스템 프롬프트."""
    spec_desc = RESEARCH_SPECIALTIES.get(specialty, specialty)
    return RESEARCHER_SYSTEM.format(
        name=debater.name,
        specialty=spec_desc,
        persona=debater.persona or "엄밀하고 객관적인 연구자.",
    )


# 역할 → 전문분야 매핑
_ROLE_TO_SPECIALTY = {
    DebaterRole.PROPONENT: "empiricist",
    DebaterRole.OPPONENT: "theorist",
    DebaterRole.SKEPTIC: "methodologist",
    DebaterRole.DEVILS_ADVOCATE: "practitioner",
    DebaterRole.WILDCARD: "synthesizer",
}


async def research_mode(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> DebateResult:
    """Research 모드 실행.

    흐름:
    1. Phase 1 (독립 조사): 각 연구자가 자기 전문 분야에서 독립 분석
    2. Phase 2 (교차검증): 서로의 분석을 읽고 문제점 지적 + 보완 (max_rounds-1 반복)
    3. Phase 3 (종합): 각자 최종 종합 → 통합 결론
    """
    start = time.time()
    total_tokens = 0
    stance_changes = 0
    rounds: list[Round] = []

    # 전문분야 할당
    specialties: dict[str, str] = {}
    spec_list = list(RESEARCH_SPECIALTIES.keys())
    for i, d in enumerate(debaters):
        specialties[d.name] = _ROLE_TO_SPECIALTY.get(d.role, spec_list[i % len(spec_list)])

    # ── Phase 1: 독립 조사 ──────────────────────────────────────────
    phase1 = Round(round_num=1, topic="[Phase 1: 독립 조사]")
    findings: dict[str, str] = {}

    for debater in debaters:
        spec = specialties[debater.name]
        system = _build_researcher_system(debater, spec)
        prompt = RESEARCH_INVESTIGATE.format(
            topic=topic,
            specialty=RESEARCH_SPECIALTIES.get(spec, spec),
        )

        resp = await provider.generate(
            system=system,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.max_tokens_per_statement,
            temperature=config.temperature,
            model=debater.model,
        )
        total_tokens += resp.input_tokens + resp.output_tokens

        content = _clean_tags(resp.content)
        findings[debater.name] = content

        stmt = Statement(
            debater_name=debater.name,
            content=content,
            statement_type=StatementType.ARGUMENT,
            confidence=_extract_confidence(resp.content),
        )
        phase1.statements.append(stmt)
        if on_statement:
            await on_statement(stmt, 1)

    rounds.append(phase1)

    # ── Phase 2: 교차검증 (max_rounds - 1 반복) ────────────────────
    for round_num in range(2, config.max_rounds + 1):
        phase2 = Round(round_num=round_num, topic=f"[Phase 2: 교차검증 R{round_num - 1}]")

        for debater in debaters:
            spec = specialties[debater.name]
            system = _build_researcher_system(debater, spec)

            # 다른 연구자들의 분석
            others = "\n\n".join(
                f"### {name} ({specialties[name]})\n{finding}"
                for name, finding in findings.items()
                if name != debater.name
            )

            prompt = RESEARCH_CROSS_EXAMINE.format(
                topic=topic,
                others_findings=others,
                my_previous=findings[debater.name],
            )

            resp = await provider.generate(
                system=system,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=config.max_tokens_per_statement,
                temperature=config.temperature,
                model=debater.model,
            )
            total_tokens += resp.input_tokens + resp.output_tokens

            content = _clean_tags(resp.content)

            # 분석 업데이트 감지
            if findings[debater.name] != content:
                stance_changes += 1
            findings[debater.name] = content

            stmt = Statement(
                debater_name=debater.name,
                content=content,
                statement_type=StatementType.ARGUMENT,
                confidence=_extract_confidence(resp.content),
            )
            phase2.statements.append(stmt)
            if on_statement:
                await on_statement(stmt, round_num)

        rounds.append(phase2)

    # ── Phase 3: 종합 ──────────────────────────────────────────────
    phase3 = Round(round_num=len(rounds) + 1, topic="[Phase 3: 연구 종합]")
    synthesis_stmts: list[Statement] = []

    all_findings = "\n\n".join(
        f"### {name} ({specialties[name]})\n{finding}"
        for name, finding in findings.items()
    )

    for debater in debaters:
        prompt = RESEARCH_SYNTHESIS.format(
            topic=topic,
            all_findings=all_findings,
            name=debater.name,
        )
        resp = await provider.generate(
            system=f"당신은 연구자 {debater.name}입니다. 연구가 끝났습니다. 최종 종합을 제시하세요.",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.max_tokens_per_statement,
            temperature=0.3,
            model=debater.model,
        )
        total_tokens += resp.input_tokens + resp.output_tokens

        stmt = Statement(
            debater_name=debater.name,
            content=_clean_tags(resp.content),
            statement_type=StatementType.CONCESSION,
            confidence=_extract_confidence(resp.content),
        )
        synthesis_stmts.append(stmt)
        phase3.statements.append(stmt)
        if on_statement:
            await on_statement(stmt, 0)

    rounds.append(phase3)

    # ── 최종 통합 ──────────────────────────────────────────────────
    synth_text = "\n\n".join(
        f"### {s.debater_name}\n{s.content}" for s in synthesis_stmts
    )
    prompt = RESEARCH_FINAL.format(
        topic=topic,
        synthesis_statements=synth_text,
    )
    resp = await provider.generate(
        system="당신은 연구 종합 편집자입니다. 반드시 JSON으로만 응답하세요.",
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
        key_arguments=final_data.get("confirmed_findings", []),
        dissenting_points=final_data.get("unresolved", []),
        total_tokens=total_tokens,
        duration_sec=time.time() - start,
        metadata={
            "protocol": "research",
            "insight": final_data.get("insight", ""),
            "probable_hypotheses": final_data.get("probable_hypotheses", []),
            "further_research": final_data.get("further_research", []),
        },
    )

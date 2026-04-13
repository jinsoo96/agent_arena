"""토론 프로토콜 — 토론이 어떻게 진행되는지를 정의한다.

3가지 검증된 프로토콜:

1. Du-style Consensus: N명이 독립 답변 → 서로 답변 공유 → 업데이트 → 반복 → 수렴
   - 강점: judge 불필요, 자연 수렴
   - Du et al. 결과: GSM8K 77% → 85%, MMLU 63.9% → 71.1%

2. MAD (Multi-Agent Debate): 찬성 + 반대 + 심판, tit-for-tat
   - 강점: 강제 반대로 Degeneration-of-Thought 방지
   - Liang 결과: GPT-3.5+MAD > GPT-4 단독

3. Freestyle: 자유 토론 — 역할 고정 없이 논쟁
   - 강점: 창의적 답변, 예측 불가능한 전개
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Awaitable

from agent_colosseum.models import (
    Debater,
    DebateConfig,
    DebateResult,
    DebaterRole,
    Judgment,
    Round,
    Statement,
    StatementType,
)
from agent_colosseum.prompts import (
    DEBATER_SYSTEM,
    DEBATE_TURN,
    DU_UPDATE,
    DISAGREEMENT_LEVELS,
    FINAL_SYNTHESIS,
    JUDGE_FINAL,
    JUDGE_ROUND,
    OPENING_TURN,
    ROLE_DESCRIPTIONS,
    SYNTHESIS_TURN,
)
from agent_colosseum.providers.base import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


@dataclass
class Protocol:
    """프로토콜 정의."""
    name: str
    description: str
    run: Callable[..., Awaitable[DebateResult]]


# ── 유틸리티 ───────────────────────────────────────────────────────────

def _extract_statement_type(text: str) -> StatementType:
    """발언에서 [argument], [rebuttal] 등 태그 추출."""
    for st in StatementType:
        if f"[{st.value}]" in text.lower():
            return st
    return StatementType.ARGUMENT


def _extract_confidence(text: str) -> float:
    """발언에서 [confidence:0.8] 태그 추출."""
    m = re.search(r"\[confidence[:\s]*([0-9.]+)\]", text, re.IGNORECASE)
    if m:
        return min(1.0, max(0.0, float(m.group(1))))
    return 0.5


def _clean_tags(text: str) -> str:
    """태그 제거."""
    text = re.sub(r"\[(argument|rebuttal|concession|question|challenge)\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[confidence[:\s]*[0-9.]+\]", "", text, flags=re.IGNORECASE)
    return text.strip()


def _build_debater_system(debater: Debater, config: DebateConfig) -> str:
    """토론자 시스템 프롬프트 생성."""
    role_desc = ROLE_DESCRIPTIONS.get(debater.role.value, debater.role.value)
    disagreement = DISAGREEMENT_LEVELS.get(config.disagreement_level, DISAGREEMENT_LEVELS[2])
    return DEBATER_SYSTEM.format(
        name=debater.name,
        role_description=role_desc,
        persona=debater.persona or "분석적이고 논리적인 사고를 하는 토론자.",
        disagreement_level=config.disagreement_level,
        disagreement_instruction=disagreement,
    )


def _format_statements(statements: list[Statement]) -> str:
    """발언 목록을 텍스트로 포맷."""
    if not statements:
        return "(아직 발언 없음)"
    lines = []
    for s in statements:
        target = f" → {s.target}" if s.target else ""
        lines.append(f"[{s.debater_name}{target}] ({s.statement_type.value}) {s.content}")
    return "\n\n".join(lines)


def _parse_json_response(text: str) -> dict[str, Any]:
    """LLM 응답에서 JSON 추출. 마크다운 코드블록 처리."""
    # ```json ... ``` 블록 추출
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    raw = m.group(1) if m else text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JSON 파싱 실패, 기본값 반환: %s", text[:200])
        return {}


async def _judge_round(
    provider: LLMProvider,
    topic: str,
    statements: list[Statement],
    config: DebateConfig,
    debater_names: list[str],
) -> Judgment:
    """심판이 라운드를 평가."""
    criteria = "\n".join(f"- {c}" for c in config.scoring_criteria)
    prompt = JUDGE_ROUND.format(
        topic=topic,
        statements=_format_statements(statements),
        criteria=criteria,
    )
    resp = await provider.generate(
        system="당신은 공정한 토론 심판입니다. 반드시 JSON으로만 응답하세요.",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=config.max_tokens_judge,
        temperature=config.judge_temperature,
    )
    data = _parse_json_response(resp.content)
    scores = data.get("scores", {})
    # 파싱 실패 시 균등 점수
    if not scores:
        scores = {name: 50.0 for name in debater_names}
    return Judgment(
        scores=scores,
        verdict=data.get("verdict", "판정 불가"),
        should_continue=data.get("should_continue", True),
        winner=data.get("winner"),
    )


async def _synthesis_round(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    rounds: list[Round],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> tuple[list[Statement], int]:
    """합의 라운드 — 싸우던 토론자들이 스스로 결론을 낸다.

    토론이 끝난 후, 각 토론자가:
    1. 상대 논점 중 인정할 것을 인정
    2. 양보 불가 핵심 주장을 밝힘
    3. 양측을 통합한 최종 결론을 제시

    Returns:
        (합의 발언 목록, 소모 토큰)
    """
    total_tokens = 0
    synthesis_statements: list[Statement] = []

    # 전체 토론 내용 정리
    all_stmts: list[Statement] = []
    for r in rounds:
        all_stmts.extend(r.statements)
    all_text = _format_statements(all_stmts)

    for debater in debaters:
        prompt = SYNTHESIS_TURN.format(
            topic=topic,
            all_statements=all_text,
            name=debater.name,
        )
        resp = await provider.generate(
            system=f"당신은 {debater.name}입니다. 토론이 끝났습니다. 이제 솔직하게 결론을 내세요.",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.max_tokens_per_statement,
            temperature=0.3,  # 합의는 차분하게
            model=debater.model,
        )
        total_tokens += resp.input_tokens + resp.output_tokens

        stmt = Statement(
            debater_name=debater.name,
            content=_clean_tags(resp.content),
            statement_type=StatementType.CONCESSION,
            confidence=_extract_confidence(resp.content),
        )
        synthesis_statements.append(stmt)

        if on_statement:
            await on_statement(stmt, 0)  # round 0 = 합의 라운드

    return synthesis_statements, total_tokens


async def _final_synthesis(
    provider: LLMProvider,
    topic: str,
    rounds: list[Round],
    synthesis_statements: list[Statement],
    config: DebateConfig,
) -> tuple[dict[str, Any], LLMResponse]:
    """최종 통합 — 토론자들의 합의문을 하나로 합친다."""
    # 토론자 합의문
    synth_text = "\n\n".join(
        f"### {s.debater_name}의 합의문\n{s.content}"
        for s in synthesis_statements
    )

    prompt = FINAL_SYNTHESIS.format(
        topic=topic,
        synthesis_statements=synth_text,
    )
    resp = await provider.generate(
        system="당신은 토론 결론 정리자입니다. 토론자들이 스스로 낸 합의를 통합하세요. 반드시 JSON으로만 응답하세요.",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=config.max_tokens_final,
        temperature=config.judge_temperature,
    )
    return _parse_json_response(resp.content), resp


async def _judge_final(
    provider: LLMProvider,
    topic: str,
    rounds: list[Round],
    config: DebateConfig,
) -> tuple[dict[str, Any], LLMResponse]:
    """최종 판정 (fallback — 합의 라운드 없이 심판이 정리)."""
    summaries = []
    for r in rounds:
        stmts = _format_statements(r.statements)
        summaries.append(f"### 라운드 {r.round_num}\n{stmts}\n\n판정: {r.judgment.verdict if r.judgment else 'N/A'}")

    prompt = JUDGE_FINAL.format(
        topic=topic,
        all_rounds_summary="\n\n".join(summaries),
    )
    resp = await provider.generate(
        system="당신은 최종 심판입니다. 반드시 JSON으로만 응답하세요.",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=config.max_tokens_final,
        temperature=config.judge_temperature,
    )
    return _parse_json_response(resp.content), resp


# ── Protocol 1: MAD (Multi-Agent Debate) ───────────────────────────────

async def mad_debate(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> DebateResult:
    """MAD 프로토콜 — 찬성 vs 반대, tit-for-tat + 심판.

    Liang et al. (EMNLP 2024):
    - Affirmative + Negative + Judge
    - 강제 반대로 Degeneration-of-Thought 방지
    - Diversity 2.6배 증가
    - GPT-3.5+MAD > GPT-4 단독

    Args:
        provider: LLM provider
        topic: 토론 주제
        debaters: 토론자 목록 (2명 이상)
        config: 토론 설정
        on_statement: 발언 콜백 (실시간 스트리밍용)

    Returns:
        DebateResult
    """
    import time as _time
    start = _time.time()
    total_tokens = 0
    stance_changes = 0
    rounds: list[Round] = []

    for round_num in range(1, config.max_rounds + 1):
        current_round = Round(round_num=round_num, topic=topic)

        for i, debater in enumerate(debaters):
            system = _build_debater_system(debater, config)

            if round_num == 1 and not current_round.statements:
                # 첫 발언
                user_msg = OPENING_TURN.format(topic=topic)
            else:
                # 이전 발언들 참조
                all_prev = []
                # 지난 라운드(마지막 1개만 — 컨텍스트 절약)
                if rounds:
                    all_prev.extend(rounds[-1].statements)
                all_prev.extend(current_round.statements)

                user_msg = DEBATE_TURN.format(
                    topic=topic,
                    stance=debater.stance or debater.role.value,
                    previous_statements=_format_statements(all_prev[-6:]),  # 최근 6개
                )

            resp = await provider.generate(
                system=system,
                messages=[{"role": "user", "content": user_msg}],
                max_tokens=config.max_tokens_per_statement,
                temperature=config.temperature,
                model=debater.model,
            )
            total_tokens += resp.input_tokens + resp.output_tokens

            st_type = _extract_statement_type(resp.content)
            confidence = _extract_confidence(resp.content)
            content = _clean_tags(resp.content)

            # 양보 감지 → 입장 변화
            if st_type == StatementType.CONCESSION:
                stance_changes += 1

            # 타겟: 직전 발언자
            target = current_round.statements[-1].debater_name if current_round.statements else None

            stmt = Statement(
                debater_name=debater.name,
                content=content,
                statement_type=st_type,
                target=target,
                confidence=confidence,
            )
            current_round.statements.append(stmt)

            if on_statement:
                await on_statement(stmt, round_num)

        # 심판 평가
        if config.auto_judge:
            judgment = await _judge_round(
                provider, topic, current_round.statements, config,
                [d.name for d in debaters],
            )
            total_tokens += 300  # 대략적 심판 토큰
            current_round.judgment = judgment

            # Adaptive break (Liang)
            if config.adaptive_break and not judgment.should_continue:
                logger.info("Round %d: 심판이 조기 종료 결정", round_num)
                rounds.append(current_round)
                break

        rounds.append(current_round)

    # ── 합의 라운드: 싸우던 애들이 스스로 결론을 낸다 ──
    synthesis_stmts, synth_tokens = await _synthesis_round(
        provider, topic, debaters, rounds, config, on_statement=on_statement,
    )
    total_tokens += synth_tokens

    # 합의문을 하나의 라운드로 기록
    synthesis_round = Round(
        round_num=len(rounds) + 1,
        topic="[합의 라운드]",
        statements=synthesis_stmts,
    )
    rounds.append(synthesis_round)

    # 토론자들의 합의문을 통합하여 최종 결론
    final_data, final_resp = await _final_synthesis(
        provider, topic, rounds, synthesis_stmts, config,
    )
    total_tokens += final_resp.input_tokens + final_resp.output_tokens

    return DebateResult(
        topic=topic,
        final_answer=final_data.get("final_answer", ""),
        confidence=final_data.get("confidence", 0.5),
        winner=final_data.get("winner"),
        scores=final_data.get("scores", {}),
        rounds=rounds,
        rounds_played=len(rounds),
        stance_changes=stance_changes,
        key_arguments=final_data.get("agreed_points", []),
        dissenting_points=final_data.get("unresolved", []),
        total_tokens=total_tokens,
        duration_sec=_time.time() - start,
        metadata={
            "protocol": "mad",
            "insight": final_data.get("insight", ""),
        },
    )


# ── Protocol 2: Du-style Consensus ────────────────────────────────────

async def du_consensus(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> DebateResult:
    """Du-style Consensus — N명이 독립 답변 → 공유 → 업데이트 → 수렴.

    Du et al. (2023):
    - Judge 없이 자연 수렴
    - GSM8K 77% → 85%
    - 크로스 모델에서도 효과적 (ChatGPT+Bard → 17/20)

    다른 프로토콜과 차이: 찬/반이 아니라, 모두 같은 질문에 답하되
    서로의 답을 보고 "니 답이 틀렸다"고 공격하며 업데이트.
    """
    import time as _time
    start = _time.time()
    total_tokens = 0
    stance_changes = 0
    rounds: list[Round] = []

    # 각 에이전트의 현재 답변 추적
    current_answers: dict[str, str] = {}

    for round_num in range(1, config.max_rounds + 1):
        current_round = Round(round_num=round_num, topic=topic)

        for debater in debaters:
            system = _build_debater_system(debater, config)

            if round_num == 1:
                # 첫 라운드: 독립적으로 답변
                user_msg = OPENING_TURN.format(topic=topic)
            else:
                # 이후 라운드: 다른 에이전트 답변을 보고 업데이트
                others = "\n\n".join(
                    f"[{name}]: {answer}"
                    for name, answer in current_answers.items()
                    if name != debater.name
                )
                user_msg = DU_UPDATE.format(
                    topic=topic,
                    my_previous=current_answers.get(debater.name, ""),
                    others_answers=others,
                )

            resp = await provider.generate(
                system=system,
                messages=[{"role": "user", "content": user_msg}],
                max_tokens=config.max_tokens_per_statement,
                temperature=config.temperature,
                model=debater.model,
            )
            total_tokens += resp.input_tokens + resp.output_tokens

            content = _clean_tags(resp.content)
            st_type = _extract_statement_type(resp.content)
            confidence = _extract_confidence(resp.content)

            # 답변 변화 감지
            if debater.name in current_answers and current_answers[debater.name] != content:
                stance_changes += 1

            current_answers[debater.name] = content

            stmt = Statement(
                debater_name=debater.name,
                content=content,
                statement_type=st_type,
                confidence=confidence,
            )
            current_round.statements.append(stmt)

            if on_statement:
                await on_statement(stmt, round_num)

        rounds.append(current_round)

    # ── 합의 라운드 ──
    synthesis_stmts, synth_tokens = await _synthesis_round(
        provider, topic, debaters, rounds, config, on_statement=on_statement,
    )
    total_tokens += synth_tokens

    synthesis_round = Round(
        round_num=len(rounds) + 1,
        topic="[합의 라운드]",
        statements=synthesis_stmts,
    )
    rounds.append(synthesis_round)

    final_data, final_resp = await _final_synthesis(
        provider, topic, rounds, synthesis_stmts, config,
    )
    total_tokens += final_resp.input_tokens + final_resp.output_tokens

    return DebateResult(
        topic=topic,
        final_answer=final_data.get("final_answer", ""),
        confidence=final_data.get("confidence", 0.5),
        winner=final_data.get("winner"),
        scores=final_data.get("scores", {}),
        rounds=rounds,
        rounds_played=len(rounds),
        stance_changes=stance_changes,
        key_arguments=final_data.get("agreed_points", []),
        dissenting_points=final_data.get("unresolved", []),
        total_tokens=total_tokens,
        duration_sec=_time.time() - start,
        metadata={
            "protocol": "du_consensus",
            "insight": final_data.get("insight", ""),
        },
    )


# ── Protocol 3: Freestyle ──────────────────────────────────────────────

async def freestyle(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> DebateResult:
    """자유 토론 — 역할 강제 없이, 자연스러운 논쟁.

    mad_debate와 거의 동일하지만:
    - 찬/반 강제 없음
    - 토론자가 자유롭게 입장 선택
    - Devil's advocate, skeptic 등 다양한 역할 가능
    """
    # freestyle은 MAD와 구조 동일, 역할만 다름
    return await mad_debate(
        provider, topic, debaters, config,
        on_statement=on_statement,
    )

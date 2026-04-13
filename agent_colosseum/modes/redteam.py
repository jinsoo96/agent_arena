"""Red Team 모드 — 1명이 주장, 나머지가 집중 공격 → 주장 강화.

흐름:
1. 방어자가 초기 주장 제시
2. 공격자들이 각자 전문 각도에서 공격
3. 방어자가 공격을 반영하여 주장 수정
4. 반복 → 공격을 견딘 최종 주장 = 더 견고한 답

증명 목표: 공격받으면 더 견고한 답이 나온다.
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
    REDTEAM_ATTACKER_SYSTEM,
    REDTEAM_ATTACK,
    REDTEAM_ATTACK_ANGLES,
    REDTEAM_DEFEND,
    REDTEAM_DEFENDER_SYSTEM,
    REDTEAM_FINAL,
    REDTEAM_INITIAL_CLAIM,
)
from agent_colosseum.protocols import _clean_tags, _extract_confidence, _parse_json_response, _format_statements
from agent_colosseum.providers.base import LLMProvider

logger = logging.getLogger(__name__)


async def redteam_mode(
    provider: LLMProvider,
    topic: str,
    debaters: list[Debater],
    config: DebateConfig,
    *,
    on_statement: Callable[[Statement, int], Awaitable[None]] | None = None,
) -> DebateResult:
    """Red Team 모드 실행.

    첫 번째 debater = 방어자, 나머지 = 공격자.
    """
    start = time.time()
    total_tokens = 0
    stance_changes = 0
    rounds: list[Round] = []

    defender = debaters[0]
    attackers = debaters[1:] if len(debaters) > 1 else [
        Debater(name="Attacker", role=DebaterRole.OPPONENT, persona="날카로운 비평가"),
    ]

    # 공격 각도 할당
    angle_list = list(REDTEAM_ATTACK_ANGLES.keys())
    attacker_angles: dict[str, str] = {}
    for i, atk in enumerate(attackers):
        attacker_angles[atk.name] = angle_list[i % len(angle_list)]

    # ── Phase 1: 초기 주장 ─────────────────────────────────────────
    defender_system = REDTEAM_DEFENDER_SYSTEM.format(
        name=defender.name,
        persona=defender.persona or "논리적이고 체계적.",
    )
    resp = await provider.generate(
        system=defender_system,
        messages=[{"role": "user", "content": REDTEAM_INITIAL_CLAIM.format(topic=topic)}],
        max_tokens=config.max_tokens_per_statement,
        temperature=config.temperature,
        model=defender.model,
    )
    total_tokens += resp.input_tokens + resp.output_tokens

    original_claim = _clean_tags(resp.content)
    current_claim = original_claim

    init_round = Round(round_num=1, topic="[초기 주장]")
    stmt = Statement(
        debater_name=defender.name,
        content=original_claim,
        statement_type=StatementType.ARGUMENT,
        confidence=_extract_confidence(resp.content),
    )
    init_round.statements.append(stmt)
    if on_statement:
        await on_statement(stmt, 1)
    rounds.append(init_round)

    # ── Phase 2: 공격 → 방어 반복 ──────────────────────────────────
    all_history: list[str] = []

    for round_num in range(2, config.max_rounds + 1):
        attack_round = Round(round_num=round_num, topic=f"[공격/방어 R{round_num - 1}]")

        # 공격자들 공격
        attacks: list[str] = []
        for atk in attackers:
            angle = attacker_angles[atk.name]
            atk_system = REDTEAM_ATTACKER_SYSTEM.format(
                name=atk.name,
                attack_angle=REDTEAM_ATTACK_ANGLES[angle],
                persona=atk.persona or "날카롭고 집요한 비평가.",
            )
            history_text = "\n\n".join(all_history[-4:]) if all_history else "(첫 공격)"

            prompt = REDTEAM_ATTACK.format(
                current_claim=current_claim,
                history=history_text,
                attack_angle=REDTEAM_ATTACK_ANGLES[angle],
            )
            resp = await provider.generate(
                system=atk_system,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=config.max_tokens_per_statement,
                temperature=config.temperature,
                model=atk.model,
            )
            total_tokens += resp.input_tokens + resp.output_tokens

            content = _clean_tags(resp.content)
            attacks.append(f"[{atk.name} — {angle}]\n{content}")

            stmt = Statement(
                debater_name=atk.name,
                content=content,
                statement_type=StatementType.CHALLENGE,
                target=defender.name,
                confidence=_extract_confidence(resp.content),
            )
            attack_round.statements.append(stmt)
            if on_statement:
                await on_statement(stmt, round_num)

        all_history.extend(attacks)

        # 방어자 방어 + 주장 수정
        prompt = REDTEAM_DEFEND.format(
            original_claim=current_claim,
            attacks="\n\n".join(attacks),
        )
        resp = await provider.generate(
            system=defender_system,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.max_tokens_per_statement,
            temperature=config.temperature,
            model=defender.model,
        )
        total_tokens += resp.input_tokens + resp.output_tokens

        new_claim = _clean_tags(resp.content)
        if new_claim != current_claim:
            stance_changes += 1
        current_claim = new_claim

        all_history.append(f"[{defender.name} — 방어]\n{new_claim}")

        stmt = Statement(
            debater_name=defender.name,
            content=new_claim,
            statement_type=StatementType.ARGUMENT,
            confidence=_extract_confidence(resp.content),
        )
        attack_round.statements.append(stmt)
        if on_statement:
            await on_statement(stmt, round_num)

        rounds.append(attack_round)

    # ── Phase 3: 최종 판정 ─────────────────────────────────────────
    prompt = REDTEAM_FINAL.format(
        topic=topic,
        original_claim=original_claim,
        final_claim=current_claim,
        all_history="\n\n".join(all_history),
    )
    resp = await provider.generate(
        system="당신은 레드팀 종합 평가자입니다. 반드시 JSON으로만 응답하세요.",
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
        key_arguments=final_data.get("improvements", []),
        dissenting_points=final_data.get("surviving_weaknesses", []),
        total_tokens=total_tokens,
        duration_sec=time.time() - start,
        metadata={
            "protocol": "redteam",
            "insight": final_data.get("insight", ""),
            "original_weaknesses": final_data.get("original_weaknesses", []),
        },
    )

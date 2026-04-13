"""벤치마크 메트릭.

두 가지 평가 축:
1. Accuracy — 정답이 있는 문제 (arithmetic, reasoning, factual)
2. Quality — 정답 없는 토론 품질 (SOTOPIA 7차원 기반)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from agent_colosseum.providers.base import LLMProvider

logger = logging.getLogger(__name__)


@dataclass
class AccuracyResult:
    """정확도 평가 결과."""
    correct: int
    total: int
    accuracy: float
    details: list[dict] = field(default_factory=list)

    def __str__(self) -> str:
        return f"{self.correct}/{self.total} ({self.accuracy:.1%})"


@dataclass
class QualityResult:
    """품질 평가 결과 — SOTOPIA 7차원 기반 변형.

    원본 SOTOPIA (Zhou et al., ICLR 2024):
    - Goal, Believability, Knowledge, Secret, Relationship, Social, Financial

    토론 라이브러리 변형:
    - Depth: 논점의 깊이 (표면적 vs 근본적)
    - Diversity: 관점의 다양성 (Liang: MAD는 diversity 2.6배 증가)
    - Evidence: 근거의 구체성
    - Logic: 논리적 일관성
    - Novelty: 단일 에이전트에서는 나오기 어려운 새로운 통찰
    - Concession: 양보의 질 — 지적 정직함 (양보 = 약점이 아님)
    - Synthesis: 최종 결론이 개별 주장보다 나은가
    """
    scores: dict[str, float]       # 차원별 점수 (0~10)
    overall: float                 # 종합 (가중 평균)
    explanation: str = ""

    def __str__(self) -> str:
        lines = [f"Overall: {self.overall:.1f}/10"]
        for dim, score in sorted(self.scores.items()):
            bar = "█" * int(score) + "░" * (10 - int(score))
            lines.append(f"  {dim:12s} {bar} {score:.1f}")
        return "\n".join(lines)


# ── Accuracy 평가 ──────────────────────────────────────────────────────

async def evaluate_accuracy(
    provider: LLMProvider,
    question: str,
    expected: str,
    actual: str,
) -> bool:
    """LLM 판정으로 정확도 평가.

    단순 문자열 비교가 아니라 LLM이 "실질적으로 같은 답인지" 판단.
    Du et al.: 답변 형식이 다를 수 있으므로 LLM 판정 사용.
    """
    resp = await provider.generate(
        system="당신은 채점관입니다. 답변이 정답과 실질적으로 같은지 판단하세요. 'correct' 또는 'incorrect'로만 답하세요.",
        messages=[{
            "role": "user",
            "content": f"질문: {question}\n정답: {expected}\n학생 답변: {actual}\n\n이 답변은 correct입니까 incorrect입니까?",
        }],
        max_tokens=10,
        temperature=0.0,
    )
    return "correct" in resp.content.lower()


# ── Quality 평가 ───────────────────────────────────────────────────────

_QUALITY_PROMPT = """\
다음 토론 결과의 품질을 평가하세요.

## 토론 주제
{topic}

## 토론 결과
{answer}

## 평가 차원 (각 0~10점)
1. **depth**: 논점의 깊이. 표면적 주장(0) vs 근본 원인까지 파고듦(10)
2. **diversity**: 관점의 다양성. 하나의 시각(0) vs 여러 각도에서 조명(10)
3. **evidence**: 근거의 구체성. 주관적 의견(0) vs 구체적 데이터/사례(10)
4. **logic**: 논리적 일관성. 자기 모순(0) vs 완전한 논리 체계(10)
5. **novelty**: 새로운 통찰. 뻔한 답(0) vs 예상치 못한 통찰(10)
6. **concession**: 양보의 질. 무조건 고집(0) vs 합리적 양보 후 더 나은 결론(10)
7. **synthesis**: 종합 결론. 한쪽 편들기(0) vs 양측을 통합한 더 나은 결론(10)

JSON으로 응답:
{{"depth": N, "diversity": N, "evidence": N, "logic": N, "novelty": N, "concession": N, "synthesis": N, "explanation": "한줄 요약"}}"""


async def evaluate_quality(
    provider: LLMProvider,
    topic: str,
    answer: str,
) -> QualityResult:
    """토론 품질 평가 — SOTOPIA 변형 7차원.

    SOTOPIA 결과: GPT-4 자동 평가와 인간 판단 상관 r=0.71 (Goal 차원).
    """
    prompt = _QUALITY_PROMPT.format(topic=topic, answer=answer)
    resp = await provider.generate(
        system="당신은 토론 품질 평가 전문가입니다. 반드시 JSON으로만 응답하세요.",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.0,
    )

    # JSON 파싱
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", resp.content, re.DOTALL)
    raw = m.group(1) if m else resp.content
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("품질 평가 JSON 파싱 실패: %s", resp.content[:200])
        data = {}

    dimensions = ["depth", "diversity", "evidence", "logic", "novelty", "concession", "synthesis"]
    scores = {d: float(data.get(d, 5.0)) for d in dimensions}

    # 가중 평균 — novelty와 synthesis에 가중 (토론의 핵심 가치)
    weights = {
        "depth": 1.0, "diversity": 1.5, "evidence": 1.0,
        "logic": 1.0, "novelty": 2.0, "concession": 1.0, "synthesis": 2.0,
    }
    weighted_sum = sum(scores[d] * weights[d] for d in dimensions)
    total_weight = sum(weights.values())

    return QualityResult(
        scores=scores,
        overall=weighted_sum / total_weight,
        explanation=data.get("explanation", ""),
    )

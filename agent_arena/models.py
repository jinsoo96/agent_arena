"""핵심 데이터 모델.

토론의 모든 구성요소를 정의한다.
- 토론자(Debater): 역할 + 성격 + 입장
- 발언(Statement): 주장/반박/양보/질문
- 라운드(Round): 한 세트의 발언들
- 판정(Judgment): 심판의 평가
- 결과(DebateResult): 최종 결론 + 메트릭
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Enums ──────────────────────────────────────────────────────────────────

class DebaterRole(str, Enum):
    """토론자 역할. Diverse role이 필수 (Chan et al. 증명: 같은 역할 = 효과 0)."""
    PROPONENT = "proponent"      # 찬성
    OPPONENT = "opponent"        # 반대
    DEVILS_ADVOCATE = "devils_advocate"  # 의도적 반대론자
    SKEPTIC = "skeptic"          # 회의론자 — 모든 주장에 근거 요구
    WILDCARD = "wildcard"        # 예측 불가능한 입장


class StatementType(str, Enum):
    """발언 유형."""
    ARGUMENT = "argument"        # 새로운 주장
    REBUTTAL = "rebuttal"        # 반박
    CONCESSION = "concession"    # 양보 — "그건 맞다, 하지만..."
    QUESTION = "question"        # 질문 — 상대 논리 허점 공격
    CHALLENGE = "challenge"      # 도전 — "근거를 대라"


class DebateStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    JUDGING = "judging"
    COMPLETED = "completed"
    FAILED = "failed"


# ── Data Classes ───────────────────────────────────────────────────────────

@dataclass
class Debater:
    """토론 참가자.

    Attributes:
        name: 식별자 (e.g. "Agent-A", "Skeptic-1")
        role: 토론에서의 역할
        persona: 성격/스타일 프롬프트 (OCEAN 기반 or 자유 텍스트)
        stance: 현재 입장 (토론 중 바뀔 수 있음)
        model: 사용할 LLM 모델 (provider별 ID)
    """
    name: str
    role: DebaterRole
    persona: str = ""
    stance: str = ""
    model: str | None = None  # None이면 config 기본 모델 사용


@dataclass
class Statement:
    """토론 중 하나의 발언.

    Du et al.: 에이전트가 다른 에이전트 답변을 보고 자기 답변을 업데이트.
    Liang (MAD): tit-for-tat 방식으로 반대 입장을 강제.
    """
    debater_name: str
    content: str
    statement_type: StatementType = StatementType.ARGUMENT
    target: str | None = None  # 누구를 향한 발언인지
    confidence: float = 0.0    # 0~1, 자기 주장에 대한 확신도
    timestamp: float = field(default_factory=time.time)


@dataclass
class Judgment:
    """심판의 라운드/최종 평가.

    Chan et al.: Diverse role + one-by-one이 최적.
    Liang: Judge가 Discriminative(계속?) + Extractive(최종답) 2가지 모드.
    """
    scores: dict[str, float]       # {debater_name: score}
    verdict: str                   # 심판 코멘트
    should_continue: bool = True   # Liang의 adaptive break
    winner: str | None = None      # 라운드 승자 (없으면 무승부)


@dataclass
class Round:
    """토론 한 라운드.

    Du et al.: 2~3 라운드가 최적, 4라운드 이후 plateau.
    """
    round_num: int
    topic: str                            # 이 라운드의 소주제/질문
    statements: list[Statement] = field(default_factory=list)
    judgment: Judgment | None = None
    summary: str = ""                     # LLM 생성 라운드 요약


@dataclass
class DebateConfig:
    """토론 설정.

    논문 근거 기반 기본값:
    - max_rounds=3: Du et al. — 2~3 라운드 최적
    - num_debaters=2: Liang — 2명 최적 (context 길이 문제로 3+ 성능 하락)
    - disagreement_level=2: Liang — Level 2 최적 (1=약한 반대, 3=과도한 반대)
    """
    max_rounds: int = 3
    disagreement_level: int = 2                   # 1~3, 반대 강도
    scoring_criteria: list[str] = field(
        default_factory=lambda: ["logic", "evidence", "persuasion"]
    )
    auto_judge: bool = True                       # LLM 자동 심판
    adaptive_break: bool = True                   # Liang: 합의 시 조기 종료
    temperature: float = 0.7                      # 토론 생성 temperature
    judge_temperature: float = 0.0                # 심판은 결정적으로 (SOTOPIA)
    max_tokens_per_statement: int = 800           # 발언당 최대 토큰
    max_tokens_judge: int = 500                   # 심판 평가 토큰
    max_tokens_final: int = 2000                  # 최종 판결 토큰


@dataclass
class DebateResult:
    """토론 최종 결과.

    토론의 가치를 증명하기 위한 메트릭을 포함한다:
    - final_answer: 토론을 거쳐 도출된 최종 답변
    - confidence: 합의 수준 (0~1)
    - rounds_played: 실제 진행된 라운드 수
    - stance_changes: 입장 변화 횟수 (많을수록 활발한 토론)
    - total_tokens: 총 소모 토큰 (비용 대비 효과 측정)
    """
    topic: str
    final_answer: str
    confidence: float                        # 0~1
    winner: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    rounds: list[Round] = field(default_factory=list)
    rounds_played: int = 0
    stance_changes: int = 0                  # 입장 변화 횟수
    key_arguments: list[str] = field(default_factory=list)
    dissenting_points: list[str] = field(default_factory=list)
    total_tokens: int = 0
    duration_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_efficiency(self) -> str:
        """토큰 대비 결과 품질 요약."""
        if not self.total_tokens:
            return "N/A"
        return f"{self.total_tokens} tokens, {self.rounds_played} rounds, confidence={self.confidence:.2f}"

"""모델 단위 테스트."""

from agent_colosseum.models import (
    Debater,
    DebateConfig,
    DebateResult,
    DebaterRole,
    Statement,
    StatementType,
)


def test_debater_creation():
    d = Debater(name="A", role=DebaterRole.PROPONENT)
    assert d.name == "A"
    assert d.role == DebaterRole.PROPONENT
    assert d.persona == ""
    assert d.model is None


def test_statement_defaults():
    s = Statement(debater_name="A", content="test")
    assert s.statement_type == StatementType.ARGUMENT
    assert s.confidence == 0.0
    assert s.target is None


def test_config_defaults():
    """논문 근거 기반 기본값 검증."""
    c = DebateConfig()
    assert c.max_rounds == 3           # Du: 2~3 최적
    assert c.disagreement_level == 2   # Liang: Level 2 최적
    assert c.adaptive_break is True    # Liang: adaptive termination
    assert c.judge_temperature == 0.0  # SOTOPIA: deterministic judge


def test_result_cost_efficiency():
    r = DebateResult(
        topic="test",
        final_answer="answer",
        confidence=0.8,
        total_tokens=5000,
        rounds_played=3,
    )
    assert "5000 tokens" in r.cost_efficiency
    assert "3 rounds" in r.cost_efficiency

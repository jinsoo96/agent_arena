"""프로토콜 유틸리티 테스트."""

from agent_colosseum.protocols import (
    _extract_statement_type,
    _extract_confidence,
    _clean_tags,
    _parse_json_response,
)
from agent_colosseum.models import StatementType


def test_extract_statement_type():
    assert _extract_statement_type("이건 틀렸다 [rebuttal]") == StatementType.REBUTTAL
    assert _extract_statement_type("동의한다 [concession]") == StatementType.CONCESSION
    assert _extract_statement_type("왜? [question]") == StatementType.QUESTION
    assert _extract_statement_type("근거를 대라 [challenge]") == StatementType.CHALLENGE
    assert _extract_statement_type("일반 텍스트") == StatementType.ARGUMENT  # 기본값


def test_extract_confidence():
    assert _extract_confidence("[confidence:0.9]") == 0.9
    assert _extract_confidence("[confidence: 0.3]") == 0.3
    assert _extract_confidence("no tag") == 0.5  # 기본값
    assert _extract_confidence("[confidence:1.5]") == 1.0  # 클램핑


def test_clean_tags():
    text = "주장입니다 [argument] [confidence:0.8]"
    cleaned = _clean_tags(text)
    assert "[argument]" not in cleaned
    assert "[confidence" not in cleaned
    assert "주장입니다" in cleaned


def test_parse_json_response():
    # 순수 JSON
    assert _parse_json_response('{"a": 1}') == {"a": 1}

    # 마크다운 코드블록
    assert _parse_json_response('```json\n{"b": 2}\n```') == {"b": 2}

    # 파싱 실패
    assert _parse_json_response("not json") == {}

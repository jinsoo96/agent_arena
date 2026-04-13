"""아레나 모드 — 토론만이 아니다.

4가지 모드:
- debate: 싸움 → 합의 (기존)
- research: 각자 조사 → 교차검증 → 종합
- redteam: 1명 주장 + 나머지 공격 → 강화
- peer_review: 1명 발표 → 나머지 리뷰 → 개선
"""

from agent_colosseum.modes.research import research_mode
from agent_colosseum.modes.redteam import redteam_mode
from agent_colosseum.modes.peer_review import peer_review_mode

__all__ = ["research_mode", "redteam_mode", "peer_review_mode"]

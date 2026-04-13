"""agent-arena: Multi-agent arena framework.

4 modes to prove multi-agent > single agent:
- debate: Fight → consensus (Du, Liang, Chan)
- research: Independent investigation → cross-examination → synthesis
- redteam: 1 defender + N attackers → hardened claim
- peer_review: 1 author → N reviewers → improved output
"""

from agent_arena.models import (
    DebateConfig,
    DebateResult,
    Debater,
    DebaterRole,
    Judgment,
    Round,
    Statement,
)
from agent_arena.executor import DebateExecutor
from agent_arena.protocols import Protocol, du_consensus, mad_debate, freestyle

__version__ = "0.1.0"

__all__ = [
    "DebateConfig",
    "DebateResult",
    "DebateExecutor",
    "Debater",
    "DebaterRole",
    "Judgment",
    "Round",
    "Statement",
    "Protocol",
    "du_consensus",
    "mad_debate",
    "freestyle",
]

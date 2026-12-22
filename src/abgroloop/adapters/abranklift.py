from __future__ import annotations

from typing import Any, Mapping

from ..errors import DeploymentGateError

class AbRankLiftAdapter:
    """Safety gate; never treats policy log-probability as final rank/affinity."""
    def __init__(self, settings: Mapping[str, Any]):
        self.settings = settings

    def require_unlocked(self) -> None:
        raise DeploymentGateError("AbRankLift remains deployment_ready=false: legal-action, AbNumber mask, parent/mutant ACRRank comparator-equivalence, and independent validation are pending")

    def propose(self, *args: Any, **kwargs: Any) -> None:
        self.require_unlocked()

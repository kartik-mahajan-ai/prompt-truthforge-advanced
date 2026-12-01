"""Keep a sentence only when NLI and MiniCheck BOTH say it is supported.

Milestone 2 tests T1 and T9 kept general-knowledge sentences ("the skeletal
system supports the body") that the NLI model scored as entailed by unrelated
passages about crab traps. Milestone 3 experiment E2 measured it: scored
against an unrelated question's passages, NLI accepted 25 of 90 claims,
calibrated MiniCheck 1 of 90, and the two together 0 of 90.

Each member is judged at its own threshold (NLI 0.5, calibrated MiniCheck at
its fitted threshold). To hand the router one probability, each score is
mapped piecewise-linearly so that its own threshold lands on 0.5, and the
smaller of the two is returned: the sentence is only as supported as its
least convinced judge.
"""

from __future__ import annotations

from typing import Sequence

from ..types import Claim, Passage
from .base import Detector


def _rescale(p: float, threshold: float) -> float:
    """Monotone map of [0, 1] onto [0, 1] that sends `threshold` to 0.5."""
    t = min(max(threshold, 1e-6), 1 - 1e-6)
    return 0.5 * p / t if p < t else 0.5 + 0.5 * (p - t) / (1 - t)


class AgreementDetector(Detector):
    name = "nli_and_minicheck"

    def __init__(self, members: Sequence[Detector], flag_threshold: float = 0.5) -> None:
        super().__init__(flag_threshold)
        if len(members) < 2:
            raise ValueError("agreement needs at least two detectors")
        self.members = list(members)

    def score_batch(self, claims: list[Claim], passages: list[Passage]) -> list[float]:
        if not claims:
            return []
        per_member = [
            [_rescale(s, m.flag_threshold) for s in m.score_batch(claims, passages)]
            for m in self.members
        ]
        return [min(col) for col in zip(*per_member)]

    def info(self) -> dict:
        return {"name": self.name,
                "members": [{"name": getattr(m, "name", type(m).__name__),
                             "threshold": m.flag_threshold} for m in self.members]}


def default_minicheck_calibration():
    """configs/calibration_minicheck.json shipped with the package checkout."""
    from pathlib import Path

    p = Path(__file__).resolve().parents[3] / "configs" / "calibration_minicheck.json"
    return str(p) if p.exists() else None

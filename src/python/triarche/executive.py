"""AI-3 — Executive Cognitive Controller (toy model).

In the canonical paper (Kowalski 2026, SSRN 6651379), AI-3 is the
reflective, deliberative arbiter: it is activated selectively, in
response to prediction error, conflict, or novelty — not continuously.
It allocates attention, evaluates competing interpretations by
utility, resolves the anomaly, and updates AI-2, converting the error
into a learned pattern. This selective engagement is the
"Consciousness Bottleneck": high-level processing is a scarce
resource, deployed only when automatic processes fail.

In the Volitional Index paper (Kowalski 2026, SSRN 7248922), IA3
integrates the perceptual representation from IA1 with the information
retrieved from IA2, evaluates utility, risk, and metacognitive
conflict, computes the decisional state, and applies the V-C decision
rule. It selects A, S, or B and issues the corresponding command or
suspension instruction. IA3 may also revise its own coefficients
(alpha, lambda, gamma, theta, epsilon) based on past performance.

This module is a DIDACTIC TOY implementing that role: it builds the
scores QA/QS/QB from the evidence, hands them to the Volitional Index
decider, and returns the decision. The optional coefficient revision
(``adapt``) is a toy illustration of the paper's self-revision remark,
not a result from the paper: after a bad outcome it raises theta
slightly (demanding more commitment before acting) and lowers epsilon
slightly (widening the neutral band is NOT done — the band is kept
fixed to preserve Proposition 2's 2*epsilon transition property).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .memory import Memory
from .volitional import (
    ACT,
    COUNTERACT,
    STOP,
    Coefficients,
    DecisionState,
    Evidence,
    VolitionalDecider,
)

__all__ = ["Executive"]


@dataclass
class Executive:
    """Toy executive controller: IA3 deciding by the Volitional Index."""

    coefficients: Coefficients = field(default_factory=Coefficients)
    adapt_enabled: bool = False
    _decider: VolitionalDecider = field(init=False)

    def __post_init__(self) -> None:
        self._decider = VolitionalDecider(self.coefficients)

    def decide(
        self,
        *,
        candidate: str,
        signal: float,
        memory: Memory,
        utility_A: float,
        utility_B: float,
        risk_A: float = 0.0,
        risk_B: float = 0.0,
        conflict: float = 0.0,
    ) -> DecisionState:
        """Decide one tick.

        ``candidate`` is AI-1's proposal ("+1" or "-1" in the trader
        example). ``signal`` is the current perceptual evidence
        (signed, roughly in [-1, 1]). Utilities and risks are supplied
        by the application; they are model inputs, not computed here.
        """
        _ = candidate  # the candidate direction is encoded in the utilities
        _ = signal
        ev = Evidence(
            HA=memory.HA,
            HB=memory.HB,
            PA_conf=memory.PA_conf,
            PB_conf=memory.PB_conf,
            E=memory.E,
            UA=max(-1.0, min(1.0, utility_A)),
            UB=max(-1.0, min(1.0, utility_B)),
            RA=max(0.0, min(1.0, risk_A)),
            RB=max(0.0, min(1.0, risk_B)),
            Psi=max(0.0, min(1.0, conflict)),
        )
        return self._decider.step(ev)

    def adapt(self, outcome: float) -> None:
        """Toy coefficient revision (paper section 3.3, illustrated).

        After a bad outcome (outcome < 0), demand slightly more
        commitment before the next action by raising theta. Bounded
        and small; disabled unless ``adapt_enabled`` is True.
        """
        if not self.adapt_enabled or outcome >= 0:
            return
        c = self.coefficients
        c.theta = min(0.9, c.theta + 0.01)

    def reset(self) -> None:
        """Forget the previous orientation (fresh episode)."""
        self._decider.reset()


# Re-exported for convenience.
__all__ += ["ACT", "STOP", "COUNTERACT"]

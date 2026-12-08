"""AI-2 — Metacognitive Memory and Insight Engine (toy model).

In the canonical paper (Kowalski 2026, SSRN 6651379), AI-2 is the
central predictive layer: it generates expectations in parallel with
AI-1's generative flow (a dynamic "constraint field"), integrates
multimodal and temporal information into a coherent model, and holds
memory in two layers — high-speed working memory and persistent
long-term storage — with offline consolidation analogous to sleep.

In the Volitional Index paper (Kowalski 2026, SSRN 7248922), IA2
supplies the decision process with:

* historical consistency (HA, HB in [0, 1]) — stored records of
  alignment with past successful decisions;
* memory-based confidence (PA_conf, PB_conf in [0, 1]) — retrieved
  from memory and updated with perceptual evidence;
* the previous decisional orientation, as M(t) = rho * V(t-1) —
  persistence of preference orientation, not of motor execution;
* normalised entropy E in [0, 1] — an uncertainty measure computed
  from the current perceptual representation.

This module is a DIDACTIC TOY implementing those inputs in the
simplest possible way: a recency-weighted record of past decisions
and their outcomes. It is not a model of human memory and makes no
claim about the papers beyond the four inputs listed above.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

__all__ = ["Memory"]


@dataclass
class Memory:
    """Toy metacognitive memory.

    Records each executed decision and whether it turned out well
    (``outcome`` in [-1, 1]: +1 = good, -1 = bad), and derives the
    IA2 inputs of the Volitional Index from that record.
    """

    window: int = 20
    _outcomes_A: deque = field(default_factory=lambda: deque(maxlen=20))
    _outcomes_B: deque = field(default_factory=lambda: deque(maxlen=20))
    _entropy: float = 0.0

    def observe(self, decision: str, outcome: float) -> None:
        """Record the outcome of an executed A or B decision.

        S (suspension) has no outcome to record: nothing was executed.
        """
        outcome = max(-1.0, min(1.0, outcome))
        if decision == "A":
            self._outcomes_A.append(outcome)
        elif decision == "B":
            self._outcomes_B.append(outcome)

    def set_entropy(self, entropy: float) -> None:
        """Set the current perceptual entropy E in [0, 1] (from IA1)."""
        self._entropy = max(0.0, min(1.0, entropy))

    @staticmethod
    def _consistency(outcomes: deque) -> float:
        """Historical consistency: fraction of past outcomes that were good."""
        if not outcomes:
            return 0.5  # no history yet: neutral
        good = sum(1 for o in outcomes if o > 0)
        return good / len(outcomes)

    @staticmethod
    def _confidence(outcomes: deque) -> float:
        """Memory-based confidence: recency-weighted mean outcome, mapped to [0, 1]."""
        if not outcomes:
            return 0.5
        weights = [0.5 ** (len(outcomes) - 1 - i) for i in range(len(outcomes))]
        mean = sum(w * o for w, o in zip(weights, outcomes)) / sum(weights)
        return (mean + 1.0) / 2.0

    @property
    def HA(self) -> float:
        """Historical consistency of A."""
        return self._consistency(self._outcomes_A)

    @property
    def HB(self) -> float:
        """Historical consistency of B."""
        return self._consistency(self._outcomes_B)

    @property
    def PA_conf(self) -> float:
        """Memory-based confidence for A."""
        return self._confidence(self._outcomes_A)

    @property
    def PB_conf(self) -> float:
        """Memory-based confidence for B."""
        return self._confidence(self._outcomes_B)

    @property
    def E(self) -> float:
        """Normalised entropy of the current perceptual representation."""
        return self._entropy

    def reset(self) -> None:
        """Forget the recorded history (fresh episode)."""
        self._outcomes_A.clear()
        self._outcomes_B.clear()
        self._entropy = 0.0

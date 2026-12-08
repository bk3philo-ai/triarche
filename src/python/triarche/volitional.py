"""The Volitional Index (V) — the decision rule of AI-3.

Faithful implementation of the formalism in:

    Kowalski, B. (2026). The Volitional Index: A Probabilistic Framework
    for Decision-making in Tripartite Systems. SSRN 7248922.
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7248922

Decision classes (mutually exclusive): Act (A), Stop (S), Counteract (B).

The internal decisional evidence is a preference distribution
(pi_A, pi_S, pi_B) with pi_A + pi_S + pi_B = 1, obtained by softmax
over scores Q_A, Q_S, Q_B. From it, two coordinates are derived:

    orientation  V = pi_B - pi_A
    commitment   C = 1 - pi_S = pi_A + pi_B

Reconstruction is exact: pi_A = (C - V) / 2, pi_B = (C + V) / 2,
pi_S = 1 - C, with |V| <= C <= 1 (a triangular region in the V-C plane).

Deterministic decision rule (paper section 2.2):

    S  if C < theta or |V| <= epsilon
    A  if C >= theta and V < -epsilon
    B  if C >= theta and V > epsilon

with theta in (0, 1) and epsilon in (0, 1).

Scores (paper section 2.3) combine perception (IA1), memory (IA2) and
deliberation (IA3):

    QA_pred = alpha_H * HA + alpha_P * PA_conf - kappa * M
    QB_pred = alpha_H * HB + alpha_P * PB_conf + kappa * M
    QS_pred = gamma_S * E

    QA_delib = lambda_U * UA - lambda_R * RA
    QB_delib = lambda_U * UB - lambda_R * RB
    QS_delib = lambda_Psi * Psi

    M(t) = rho * V(t-1)      (signed orientation memory, kept by IA2)

Global uncertainty acts through a uniformising damping factor:

    delta = (1 - gamma_E * E) * (1 - gamma_Psi * Psi)
    pi_i  = exp(delta * Q_i) / sum_j exp(delta * Q_j)

As delta -> 0 the distribution flattens toward the centroid
(1/3, 1/3, 1/3), hence V -> 0 and C -> 2/3.

Two structural properties of the rule (paper section 2.4):

* Suspension can occur even when S has the LOWEST preference weight
  (Proposition 1) — the rule is not argmax over the scores.
* A direct A<->B transition requires an orientation change greater
  than 2*epsilon between consecutive samples; if the change in V is
  at most 2*epsilon, every A-B transition passes through S
  (Proposition 2). This is the formal source of the decision
  stability demonstrated in examples/paper_trader.py.

This module implements the paper formalism only. The numeric values of
the coefficients (theta, epsilon, alpha_H, ...) are parameters of the
model; the paper does not fix them. The defaults below are toy choices
for the didactic examples in this repository, not claims from the paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "Decision",
    "Evidence",
    "DecisionState",
    "Coefficients",
    "VolitionalDecider",
    "softmax",
    "volitional_coordinates",
    "decide",
]

# Decision classes (paper section 1).
ACT = "A"        # Act: execute a candidate action.
STOP = "S"       # Stop: suspend, redirect, or abort.
COUNTERACT = "B"  # Counteract: execute a task-defined counteraction.

Decision = str  # one of "A", "S", "B"


@dataclass(frozen=True)
class Evidence:
    """Decisional evidence for one tick (paper section 2.3).

    IA1 (perception) supplies the current perceptual state; IA2 (memory)
    supplies historical consistency, confidence and the previous
    orientation; IA3 (control) evaluates utility, risk and conflict.

    All fields are model inputs, not claims that memory predicts the
    future (paper section 2.3.1).
    """

    HA: float = 0.5       # historical consistency of A, in [0, 1]
    HB: float = 0.5       # historical consistency of B, in [0, 1]
    PA_conf: float = 0.5  # memory-based confidence for A, in [0, 1]
    PB_conf: float = 0.5  # memory-based confidence for B, in [0, 1]
    E: float = 0.0        # normalised entropy / uncertainty, in [0, 1]
    UA: float = 0.0       # net expected utility of A, in [-1, 1]
    UB: float = 0.0       # net expected utility of B, in [-1, 1]
    RA: float = 0.0       # risk (severity of safety-bound violations) of A, in [0, 1]
    RB: float = 0.0       # risk of B, in [0, 1]
    Psi: float = 0.0      # metacognitive conflict, in [0, 1]


@dataclass
class Coefficients:
    """Coefficients of the Volitional Index (paper sections 2.2-2.3).

    Defaults are toy choices for the examples in this repository.
    The paper leaves every coefficient as a free parameter.
    (Mutable on purpose: IA3 may revise its own coefficients based on
    past performance — paper section 3.3.)
    """

    theta: float = 0.55    # commitment threshold, in (0, 1)
    epsilon: float = 0.15  # neutral-orientation half-width, in (0, 1)
    alpha_H: float = 1.0   # weight of historical consistency
    alpha_P: float = 1.0   # weight of memory-based confidence
    kappa: float = 0.5     # weight of orientation memory M(t)
    gamma_S: float = 1.0   # weight of entropy as evidence for Stop
    lambda_U: float = 1.0  # weight of utility
    lambda_R: float = 1.0  # weight of risk
    lambda_Psi: float = 1.0  # weight of metacognitive conflict
    gamma_E: float = 0.5   # damping from entropy, in [0, 1]
    gamma_Psi: float = 0.5  # damping from conflict, in [0, 1]
    rho: float = 0.5       # orientation-memory decay, in [0, 1]

    def __post_init__(self) -> None:
        if not 0.0 < self.theta < 1.0:
            raise ValueError("theta must be in (0, 1)")
        if not 0.0 < self.epsilon < 1.0:
            raise ValueError("epsilon must be in (0, 1)")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [0, 1]")


@dataclass(frozen=True)
class DecisionState:
    """One decision step: the preference distribution, its (V, C)
    coordinates, and the resulting decision class."""

    pi_A: float
    pi_S: float
    pi_B: float
    V: float          # orientation, V = pi_B - pi_A
    C: float          # commitment, C = 1 - pi_S
    decision: Decision
    delta: float      # damping factor applied this step
    M: float          # orientation memory M(t) used this step


def softmax(qa: float, qs: float, qb: float) -> tuple[float, float, float]:
    """Softmax over the three scores (paper section 2.1)."""
    m = max(qa, qs, qb)
    ea, es, eb = math.exp(qa - m), math.exp(qs - m), math.exp(qb - m)
    total = ea + es + eb
    return ea / total, es / total, eb / total


def volitional_coordinates(
    pi_A: float, pi_S: float, pi_B: float
) -> tuple[float, float]:
    """(V, C) from a preference distribution (paper section 2.2)."""
    V = pi_B - pi_A
    C = 1.0 - pi_S
    return V, C


def decide(V: float, C: float, theta: float, epsilon: float) -> Decision:
    """Deterministic V-C decision rule (paper section 2.2)."""
    if C < theta or abs(V) <= epsilon:
        return STOP
    if V < -epsilon:
        return ACT
    return COUNTERACT


@dataclass
class VolitionalDecider:
    """Stateful Volitional Index decider (the decision rule of AI-3).

    Keeps the previous orientation V(t-1) so that IA2's orientation
    memory M(t) = rho * V(t-1) can be applied (paper section 2.3.1).
    """

    coefficients: Coefficients = field(default_factory=Coefficients)
    _V_prev: float = 0.0

    @property
    def V_prev(self) -> float:
        """Orientation of the previous decision sample."""
        return self._V_prev

    def step(self, ev: Evidence) -> DecisionState:
        """Compute one decision step from the evidence of this tick."""
        c = self.coefficients
        M = c.rho * self._V_prev

        # Memory-informed score contributions (paper section 2.3.1).
        qa_pred = c.alpha_H * ev.HA + c.alpha_P * ev.PA_conf - c.kappa * M
        qb_pred = c.alpha_H * ev.HB + c.alpha_P * ev.PB_conf + c.kappa * M
        qs_pred = c.gamma_S * ev.E

        # Deliberative score contributions (paper section 2.3.2).
        qa_delib = c.lambda_U * ev.UA - c.lambda_R * ev.RA
        qb_delib = c.lambda_U * ev.UB - c.lambda_R * ev.RB
        qs_delib = c.lambda_Psi * ev.Psi

        qa = qa_pred + qa_delib
        qs = qs_pred + qs_delib
        qb = qb_pred + qb_delib

        # Uniformising damping from global uncertainty (section 2.3.3).
        delta = (1.0 - c.gamma_E * ev.E) * (1.0 - c.gamma_Psi * ev.Psi)
        delta = max(0.0, min(1.0, delta))
        pi_A, pi_S, pi_B = softmax(delta * qa, delta * qs, delta * qb)

        V, C = volitional_coordinates(pi_A, pi_S, pi_B)
        decision = decide(V, C, c.theta, c.epsilon)
        self._V_prev = V
        return DecisionState(
            pi_A=pi_A, pi_S=pi_S, pi_B=pi_B,
            V=V, C=C, decision=decision, delta=delta, M=M,
        )

    def reset(self) -> None:
        """Forget the previous orientation (fresh episode)."""
        self._V_prev = 0.0

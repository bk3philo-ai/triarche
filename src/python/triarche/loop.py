"""The tripartite loop — one tick of the three-part system (toy model).

One tick, following the canonical paper (Kowalski 2026, SSRN 6651379):

1. AI-1 (generator) proposes a candidate, continuously and without
   evaluating it.
2. AI-2 (memory) supplies historical consistency, confidence, and the
   previous orientation; it also holds the current perceptual entropy.
3. AI-3 (executive) integrates perception and memory, evaluates
   utility/risk/conflict, and decides by the Volitional Index rule:
   Act, Stop, or Counteract. The outcome is fed back into AI-2, so
   the error becomes a learned pattern.

AI-3 is NOT continuously active in the paper: it is engaged
selectively, when prediction error, conflict, or novelty demands it
(the Consciousness Bottleneck). In this toy loop the executive is
called every tick for simplicity; the decision it returns is often
Stop when the evidence is weak or conflicted, and the trader example
shows how that suspension suppresses overtrading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .executive import Executive
from .generator import Generator
from .memory import Memory
from .volitional import Coefficients, DecisionState

__all__ = ["Tick", "Triarche"]


@dataclass
class Tick:
    """The trace of one tick of the tripartite loop."""

    t: int
    candidate: str
    state: DecisionState
    outcome: float | None = None


@dataclass
class Triarche:
    """A minimal running tripartite system (toy model).

    ``score`` is the application-supplied function that turns a tick's
    perceptual context into the utilities/risks AI-3 evaluates. It
    receives (candidate, signal, memory) and returns a dict with keys
    ``utility_A``, ``utility_B``, ``risk_A``, ``risk_B``, ``conflict``.
    ``outcome`` turns (decision, candidate, signal) into an outcome in
    [-1, 1] that is fed back into AI-2's memory.
    """

    generator: Generator
    memory: Memory = field(default_factory=Memory)
    executive: Executive = field(
        default_factory=lambda: Executive(Coefficients())
    )
    score: object = None
    outcome: object = None
    trace: list[Tick] = field(default_factory=list)

    def step(self, t: int, signal: float) -> Tick:
        """Run one tick: generate, remember, decide, learn."""
        candidate = self.generator.propose()
        scores = self.score(candidate, signal, self.memory)  # type: ignore[misc]
        state = self.executive.decide(
            candidate=candidate,
            signal=signal,
            memory=self.memory,
            utility_A=scores["utility_A"],
            utility_B=scores["utility_B"],
            risk_A=scores.get("risk_A", 0.0),
            risk_B=scores.get("risk_B", 0.0),
            conflict=scores.get("conflict", 0.0),
        )
        outcome = None
        if state.decision in ("A", "B"):
            outcome = self.outcome(state.decision, candidate, signal)  # type: ignore[misc]
            self.memory.observe(state.decision, outcome)
            self.executive.adapt(outcome)
        self.memory.set_entropy(scores.get("entropy", self.memory.E))
        tick = Tick(t=t, candidate=candidate, state=state, outcome=outcome)
        self.trace.append(tick)
        return tick

    def run(self, signals: list[float]) -> list[Tick]:
        """Run the loop over a sequence of perceptual signals."""
        return [self.step(t, s) for t, s in enumerate(signals)]

    def reset(self) -> None:
        """Restart the system from a fresh state."""
        self.generator.reset()
        self.memory.reset()
        self.executive.reset()
        self.trace.clear()

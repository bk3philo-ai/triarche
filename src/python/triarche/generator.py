"""AI-1 — Cognitive Stream Generator (toy model).

In the canonical paper (Kowalski 2026, SSRN 6651379), AI-1 is a
continuous, probabilistic, exploratory generator: it produces candidate
cognitive states and actions in real time and does NOT evaluate the
truth, safety, or utility of what it generates. Evaluation belongs to
AI-2 (prediction) and AI-3 (decision).

The real reactive layer of AI-1 in this research programme is the
Arche-Cell, a hardware-bound component specified in Kowalski (2026),
SSRN 7212581, implemented in its own repository:

    https://github.com/bk3philo-ai/Arche-cell-cognitive-generador-for-tripartite-agi

This module is a DIDACTIC TOY, not the Arche-Cell and not a claim
about it. It implements a minimal discrete generator in the spirit of
the Arche Selector (Kowalski 2026, SSRN 7095358): from a current
state, an admissibility set L(s) of candidate successors is proposed
and the one maximising a scalar objective F is selected, with a
deterministic tie-break. The separation between admissibility,
maximisation, and tie-breaking is the contribution of the Arche
Selector paper; the tiny state space and the objective used here are
toy choices for the examples in this repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

__all__ = ["Candidate", "Generator"]

# A candidate action proposed by AI-1. In the trader example the
# candidate is a direction (+1 = long, -1 = short); in the generic
# loop it is an opaque label with a scalar score.
Candidate = str


@dataclass
class Generator:
    """Minimal discrete generator: proposes one candidate per tick.

    ``admissible`` maps the current state to the non-empty set of
    admissible successors L(s); ``objective`` scores each candidate;
    ``tie_break`` deterministically picks one element of a set of
    maximisers (default: lexicographic order).
    """

    admissible: Callable[[str], list[Candidate]]
    objective: Callable[[Candidate], float]
    tie_break: Callable[[list[Candidate]], Candidate] = field(
        default=lambda cs: sorted(cs)[0]
    )
    state: str = "start"

    def propose(self) -> Candidate:
        """Select the best admissible successor of the current state.

        This is the Arche Selector step A(s) = arg max_{s' in L(s)} F(s'),
        followed by the deterministic tie-break tau. (Toy instance.)
        """
        candidates = self.admissible(self.state)
        if not candidates:
            raise ValueError("admissibility set L(s) must be non-empty")
        best = max(self.objective(c) for c in candidates)
        maximisers = [c for c in candidates if self.objective(c) == best]
        chosen = self.tie_break(maximisers)
        self.state = chosen
        return chosen

    def reset(self, state: str = "start") -> None:
        """Restart the generator from a fresh state."""
        self.state = state


def direction_generator(signal: Callable[[], float]) -> Generator:
    """A one-line AI-1 for the trader example.

    Each tick, the generator reads the current perceptual signal and
    proposes the direction it points to (+1 or -1). It does not
    evaluate whether acting on it is wise — that is AI-2/AI-3's job.
    """
    return Generator(
        admissible=lambda s: ["+1", "-1"],
        objective=lambda c: float(signal()) if c == "+1" else -float(signal()),
    )

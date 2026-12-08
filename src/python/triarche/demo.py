"""Demo: one tripartite loop on a small synthetic scenario.

Run from the repository root:

    PYTHONPATH=src/python python -m triarche.demo

The scenario is a drifting signal (a slow sine wave plus noise):
AI-1 proposes a direction each tick, AI-2 remembers which decisions
worked, AI-3 decides by the Volitional Index. Watch the trace: most
ticks end in S (suspension). Action is the exception — that is the
Consciousness Bottleneck of the canonical paper, in miniature.
"""

from __future__ import annotations

import math
import random

from triarche import Coefficients, Executive, Memory, Triarche
from triarche.generator import direction_generator


def main() -> None:
    rng = random.Random(7)
    signal_holder = {"z": 0.0}

    def score(candidate: str, signal: float, memory: Memory) -> dict:
        # Toy utilities: acting with the signal is good, counteracting
        # is good only when the signal is a trap (here: never, so B
        # must earn its place through memory alone).
        direction = 1.0 if candidate == "+1" else -1.0
        aligned = direction * signal
        return {
            "utility_A": max(-1.0, min(1.0, aligned)),
            "utility_B": max(-1.0, min(1.0, -aligned)),
            "risk_A": 0.1,
            "risk_B": 0.1,
            "conflict": max(0.0, 1.0 - abs(signal)),
            "entropy": max(0.0, 1.0 - abs(signal)),
        }

    def outcome(decision: str, candidate: str, signal: float) -> float:
        # The world rewards acting with the signal and punishes
        # counteracting it, in this toy scenario.
        direction = 1.0 if candidate == "+1" else -1.0
        if decision == "A":
            return max(-1.0, min(1.0, direction * signal))
        return max(-1.0, min(1.0, -direction * signal))

    gen = direction_generator(lambda: signal_holder["z"])
    system = Triarche(
        generator=gen,
        memory=Memory(),
        executive=Executive(Coefficients()),
        score=score,
        outcome=outcome,
    )

    print(f"{'t':>3} {'sig':>6} {'cand':>5} {'V':>6} {'C':>5}  dec")
    counts = {"A": 0, "S": 0, "B": 0}
    for t in range(60):
        z = math.sin(t / 9.0) + rng.uniform(-0.4, 0.4)
        signal_holder["z"] = z
        tick = system.step(t, z)
        counts[tick.state.decision] += 1
        print(
            f"{t:>3} {z:>6.2f} {tick.candidate:>5} "
            f"{tick.state.V:>6.2f} {tick.state.C:>5.2f}  {tick.state.decision}"
        )

    print()
    print(f"Decisions over 60 ticks: A={counts['A']}  S={counts['S']}  B={counts['B']}")
    print("In this strong-signal scenario the system acts often; suspension")
    print("grows with uncertainty — raise the noise, theta, or epsilon to")
    print("see S dominate. B appears only when counteraction earns it")
    print("through memory (here it never did).")


if __name__ == "__main__":
    main()

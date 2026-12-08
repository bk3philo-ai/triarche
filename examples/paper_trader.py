"""Paper trader: naive agent vs. Volitional Index agent (SIMULATED).

Run from the repository root:

    PYTHONPATH=src/python python examples/paper_trader.py

WHAT THIS IS
------------
A demonstration of DECISION STABILITY, not a trading strategy and not
a promise of profit. Both agents see the SAME synthetic price series
(no real market data, no broker API, no real money — the series is
generated in the code with a fixed seed). Both agents receive the same
perceptual signal. The only difference is how they decide:

* Naive agent: position = sign(signal), every tick. It trades whenever
  the signal flips — including on noise.
* Volitional agent: the full tripartite loop. AI-1 proposes the
  direction the signal points to; AI-2 remembers which past decisions
  worked; AI-3 decides by the Volitional Index rule — Act (take the
  proposed position), Stop (do nothing, keep the current position), or
  Counteract (take the opposite position).

The Volitional Index formalism is Kowalski (2026), SSRN 7248922:
preference weights (pi_A, pi_S, pi_B); orientation V = pi_B - pi_A;
commitment C = 1 - pi_S; deterministic rule S if C < theta or
|V| <= epsilon, A if C >= theta and V < -epsilon, B if C >= theta
and V > epsilon. Two properties matter here (paper section 2.4):

* Suspension can occur even when Stop has the LOWEST preference
  weight — the rule is not argmax over scores.
* A direct A<->B transition requires an orientation change greater
  than 2*epsilon; otherwise every flip passes through S. In trading
  terms: a long->short reversal cannot happen on a tiny wobble of the
  signal. The system must first suspend.

EXPECTED OUTCOME
----------------
On a noisy series the volitional agent trades fewer times, suffers
fewer whipsaws (reversals within a few ticks), and spends part of the
time suspended. Its final equity may be higher or lower than the
naive agent's on any given seed — that is NOT the claim. The claim is
stability of decisions: fewer, better-separated actions. The metrics
below measure exactly that.

Costs: 2 bps (0.02%) of notional per unit traded — a toy assumption,
applied identically to both agents.
"""

from __future__ import annotations

import numpy as np

from triarche import Coefficients, Executive, Memory
from triarche.generator import direction_generator

COST_BPS = 0.0002       # toy transaction cost per unit traded
WHIPSAW_WINDOW = 5      # ticks: a reversal inside this window is a whipsaw
N_TICKS = 500
SEED = 20261208


def make_prices(n: int = N_TICKS, seed: int = SEED) -> np.ndarray:
    """Synthetic price series with three regimes (toy data, fixed seed).

    Regime 1 (ticks 0-149):   gentle uptrend.
    Regime 2 (ticks 150-299): choppy, no trend — pure noise.
    Regime 3 (ticks 300-499): downtrend with a mid-regime shock.
    """
    rng = np.random.default_rng(seed)
    drift = np.zeros(n)
    drift[0:150] = 0.0006
    drift[150:300] = 0.0
    drift[300:500] = -0.0008
    vol = np.zeros(n)
    vol[0:150] = 0.008
    vol[150:300] = 0.012
    vol[300:500] = 0.010
    shock = np.zeros(n)
    shock[400] = -0.05  # one sharp drop, mid-regime 3
    rets = drift + vol * rng.standard_normal(n) + shock
    return 100.0 * np.exp(np.cumsum(rets))


def signals(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perceptual signals from the price series.

    z: standardised fast-minus-slow moving-average crossover, clipped
       to [-2, 2] — the signal both agents see.
    m10: 10-tick momentum, standardised — a second opinion, used for
       entropy and conflict.
    vol: rolling 20-tick volatility of returns.
    """
    rets = np.diff(np.log(prices), prepend=np.log(prices[0]))
    n = len(prices)

    def ma(x: np.ndarray, w: int) -> np.ndarray:
        out = np.full(n, np.nan)
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[w - 1:] = (c[w:] - c[:-w]) / w
        return out

    fast, slow = ma(prices, 5), ma(prices, 20)
    sigma = np.array(
        [np.std(rets[max(0, i - 19):i + 1]) if i >= 1 else 0.01 for i in range(n)]
    )
    sigma = np.maximum(sigma, 1e-6)
    z = np.clip((fast - slow) / (sigma * prices), -2.0, 2.0)
    m10 = np.clip((prices - np.roll(prices, 10)) / (sigma * prices), -2.0, 2.0)
    z = np.nan_to_num(z)
    m10 = np.nan_to_num(m10)
    return z, m10, sigma


def run_naive(z: np.ndarray, prices: np.ndarray) -> dict:
    """Naive agent: position = sign(signal) every tick."""
    position = 0
    positions = np.zeros(len(z), dtype=int)
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    equity_curve = np.zeros(len(z))
    trades = 0
    reversals: list[int] = []

    for t in range(len(z)):
        target = 1 if z[t] > 0 else -1
        if target != position:
            trades += abs(target - position)
            if position != 0 and target == -position:
                reversals.append(t)
            equity -= COST_BPS * abs(target - position) * prices[t]
            position = target
        if t > 0:
            equity += position * (prices[t] - prices[t - 1])
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        positions[t] = position
        equity_curve[t] = equity

    whipsaws = sum(
        1 for a, b in zip(reversals, reversals[1:]) if b - a <= WHIPSAW_WINDOW
    )
    return {
        "trades": trades,
        "whipsaws": whipsaws,
        "max_drawdown": max_dd,
        "suspension": 0.0,
        "equity": equity,
        "positions": positions,
        "equity_curve": equity_curve,
    }


def run_volitional(z: np.ndarray, m10: np.ndarray, sigma: np.ndarray,
                   prices: np.ndarray) -> dict:
    """Volitional agent: the tripartite loop deciding by the Volitional Index."""
    memory = Memory()
    executive = Executive(Coefficients(theta=0.55, epsilon=0.15))
    signal_holder = {"z": 0.0}
    gen = direction_generator(lambda: signal_holder["z"])

    position = 0
    positions = np.zeros(len(z), dtype=int)
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    equity_curve = np.zeros(len(z))
    trades = 0
    suspensions = 0
    reversals: list[int] = []
    pending: tuple[str, int] | None = None  # (decision, direction) awaiting outcome

    for t in range(len(z)):
        # Outcome of the previous tick's executed decision is only
        # known after the fact: feed last tick's return into AI-2.
        if pending is not None and t > 0:
            dec, direction = pending
            outcome = float(np.sign(prices[t] - prices[t - 1]) * direction)
            memory.observe(dec, outcome)
            executive.adapt(outcome)
            pending = None

        # Perceptual evidence (IA1) and uncertainty (IA2 input E).
        signal_holder["z"] = float(z[t])
        candidate = gen.propose()
        d = 1.0 if candidate == "+1" else -1.0
        entropy = float(np.clip(1.0 - abs(z[t]) / 1.5, 0.0, 1.0))
        disagree = 0.0 if np.sign(z[t]) == np.sign(m10[t]) else 1.0
        conflict = float(np.clip(0.5 * disagree + 0.5 * entropy, 0.0, 1.0))
        memory.set_entropy(entropy)
        risk = float(np.clip(sigma[t] / 0.02, 0.0, 1.0))

        # Utilities: acting with the candidate is good when the signal
        # is strong; counteracting is good when it is weak or opposed.
        # (Toy mapping, documented as such — not from the paper.)
        ua = float(np.clip(z[t] * d, -1.0, 1.0))
        ub = float(np.clip(-z[t] * d, -1.0, 1.0))

        state = executive.decide(
            candidate=candidate, signal=float(z[t]), memory=memory,
            utility_A=ua, utility_B=ub, risk_A=risk, risk_B=risk,
            conflict=conflict,
        )

        if state.decision == "A":
            target = int(d)
        elif state.decision == "B":
            target = -int(d)
        else:  # S: suspend — keep the current position.
            target = position
            suspensions += 1

        if target != position:
            trades += abs(target - position)
            if position != 0 and target == -position:
                reversals.append(t)
            equity -= COST_BPS * abs(target - position) * prices[t]
            position = target
            if state.decision in ("A", "B"):
                pending = (state.decision, int(d) if state.decision == "A" else -int(d))
        if t > 0:
            equity += position * (prices[t] - prices[t - 1])
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        positions[t] = position
        equity_curve[t] = equity

    whipsaws = sum(
        1 for a, b in zip(reversals, reversals[1:]) if b - a <= WHIPSAW_WINDOW
    )
    return {
        "trades": trades,
        "whipsaws": whipsaws,
        "max_drawdown": max_dd,
        "suspension": suspensions / len(z),
        "equity": equity,
        "positions": positions,
        "equity_curve": equity_curve,
    }


def main() -> None:
    prices = make_prices()
    z, m10, sigma = signals(prices)
    naive = run_naive(z, prices)
    vol = run_volitional(z, m10, sigma, prices)

    print("Paper trader — naive vs. Volitional Index (SIMULATED, no real money)")
    print(f"Series: {N_TICKS} ticks, synthetic prices, seed {SEED}")
    print()
    print(f"{'metric':<28} {'naive':>10} {'volitional':>12}")
    print(f"{'trades (units)':<28} {naive['trades']:>10} {vol['trades']:>12}")
    print(f"{'whipsaws (reversal < 5 ticks)':<28} {naive['whipsaws']:>10} {vol['whipsaws']:>12}")
    print(f"{'max drawdown (points)':<28} {naive['max_drawdown']:>10.2f} {vol['max_drawdown']:>12.2f}")
    print(f"{'time suspended':<28} {'—':>10} {vol['suspension']:>11.1%}")
    print(f"{'final equity (points)':<28} {naive['equity']:>10.2f} {vol['equity']:>12.2f}")
    print()
    print(
        f"The volitional agent traded {vol['trades']} units vs. "
        f"{naive['trades']} for the naive agent "
        f"({vol['trades'] / max(1, naive['trades']):.0%} as many), "
        f"with {vol['whipsaws']} whipsaws vs. {naive['whipsaws']}."
    )
    print("Claim demonstrated: stability of decisions — not profit.")


if __name__ == "__main__":
    main()

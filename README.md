# Triarche — the Tripartite Architecture for AGI

A minimal, executable Tripartite Architecture: **AI-1** generates,
**AI-2** remembers and predicts, **AI-3** decides — by the Volitional
Index. With a simulated trader as the flagship demonstration.

## The name

**Triarche** = *Tri-* (threefold) + *Arche* (from the Greek ἀρχή:
origin, first principle, first cause). *Arche* is the signature
concept of Bob Kowalski's work — the Arche Selector, the Arche-Cell,
the Archefield. Triarche is the architecture built on that first
principle: three parts, one origin.

## The three parts

| Part | Role | In this repo |
|---|---|---|
| **AI-1** — Cognitive Stream Generator | Proposes candidate states and actions, continuously and without evaluating them | Toy discrete generator (`generator.py`); the real reactive layer is the [Arche-Cell](https://github.com/bk3philo-ai/Arche-cell-cognitive-generador-for-tripartite-agi) |
| **AI-2** — Metacognitive Memory and Insight Engine | Predictive memory: expectations, historical consistency, confidence, previous orientation M(t) = ρV(t−1) | `memory.py` |
| **AI-3** — Executive Cognitive Controller | Event-driven arbiter; decides by the Volitional Index | `volitional.py`, `executive.py` |

AI-3 is not continuously active: it engages when prediction error,
conflict, or novelty demands it — the *Consciousness Bottleneck* of
the canonical paper. Most of the time the system runs on AI-1 and
AI-2 alone.

The architecture is Kowalski (2026), *Tripartite Architecture in the
Age of Sentient Machines* (SSRN 6651379). Full specification:
[`docs/architecture.md`](docs/architecture.md).

## The Volitional Index — how AI-3 decides

AI-3 does not pick the highest score. It keeps a preference
distribution (πA, πS, πB) over three mutually exclusive classes —
**Act**, **Stop**, **Counteract** — and reads two coordinates from it:

```
V = πB − πA        orientation (which way to act)
C = 1 − πS         commitment (whether to act at all)
```

Deterministic rule (Kowalski 2026, SSRN 7248922):

```
S  if C < θ or |V| ≤ ε
A  if C ≥ θ and V < −ε
B  if C ≥ θ and V > ε
```

Two consequences that no scalar-cost system reproduces:

1. **Suspension is not argmax.** Stop can be selected even when it
   has the *lowest* preference weight.
2. **No whipsaw by construction.** A direct Act↔Counteract flip
   requires an orientation change greater than 2ε; smaller changes
   must pass through Stop.

That is why the Volitional Index stabilises agents: it gives "do
nothing" a formal, first-class status instead of treating it as a
failure to decide.

## The paper trader — decision stability, not profit

`examples/paper_trader.py` runs two agents on the **same synthetic**
price series (generated in the code; no real market data, no broker,
no real money):

* **Naive agent** — position = sign(signal), every tick.
* **Volitional agent** — the full tripartite loop above.

On the default seed (500 ticks):

| metric | naive | volitional |
|---|---|---|
| trades (units) | 61 | 47 |
| whipsaws (reversal within 5 ticks) | 10 | 2 |
| max drawdown (points) | 30.95 | 25.79 |
| time suspended | — | 25.6% |
| final equity (points) | 25.98 | 11.69 |

Read the table correctly: the volitional agent trades less, reverses
less, and draws down less — **but its final equity is lower on this
seed**. That is expected and honest: the claim demonstrated here is
**stability of decisions, not profit**. Nothing in this repository
predicts markets or promises gains. It is not investment advice.

## Quick start

Requirements: Python ≥ 3.10, numpy.

```bash
# the tripartite loop on a small synthetic scenario
PYTHONPATH=src/python python -m triarche.demo

# the paper trader: naive vs. volitional on the same series
PYTHONPATH=src/python python examples/paper_trader.py

# tests (paper formalism + trader stability across seeds)
PYTHONPATH=src/python python -m unittest discover -s tests -v
```

## Repository layout

```
triarche/
├── docs/
│   └── architecture.md     # specification of AI-1 / AI-2 / AI-3
├── src/python/triarche/
│   ├── volitional.py       # the Volitional Index (paper formalism)
│   ├── generator.py        # AI-1 toy generator (Arche-Selector-inspired)
│   ├── memory.py           # AI-2 toy memory (HA/HB, confidence, M(t))
│   ├── executive.py        # AI-3 deciding by the Volitional Index
│   ├── loop.py             # the tripartite loop
│   └── demo.py             # minimal running demo
├── examples/
│   └── paper_trader.py     # SIMULATED trader: naive vs. volitional
├── tests/
│   └── test_triarche.py
├── LICENSE                 # GNU GPL v2.0
├── CITATION.cff
└── README.md
```

## Papers

* Kowalski, B. (2026). *How To Build an AGI: the tripartite
  architecture*. SSRN 6194698.
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6194698
* Kowalski, B. (2026). *Tripartite Architecture in the Age of
  Sentient Machines*. SSRN 6651379.
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6651379
* Kowalski, B. (2026). *The Volitional Index: A Probabilistic
  Framework for Decision-making in Tripartite Systems*. SSRN 7248922.
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7248922
* Kowalski, B. (2026). *The Arche-Cell: A Hardware-Bound Reactive
  Component for Tripartite Cognitive Architectures*. SSRN 7212581.
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7212581
  (AI-1 layer — separate repository linked above)

All twelve papers by the author are listed on his SSRN author page:
https://papers.ssrn.com/sol3/cf_dev/AbsByAuth.cfm?per_id=10277736

## What is paper content and what is toy model

The roles of AI-1/AI-2/AI-3, the Volitional Index formulas, and the
decision rule are from the papers (cited above). The code is a
minimal didactic implementation: tiny state spaces, toy utilities,
toy coefficients. It is **not** the papers' implementation, and no
numeric result here is a result of the papers. The Arche-Cell has not
been implemented or tested in hardware or in closed loop; the trader
is a simulation on synthetic data.

## Citation

If you use this software, the specification, or any part of this
repository, please cite the author and creator of the Tripartite
Architecture and the Volitional Index:

```
Kowalski, B. (2026). Tripartite Architecture in the Age of Sentient
Machines. SSRN 6651379.
Kowalski, B. (2026). The Volitional Index: A Probabilistic Framework
for Decision-making in Tripartite Systems. SSRN 7248922.
```

Also cite this repository (see `CITATION.cff`).

## License

GNU General Public License v2.0 — the same license as the Linux
kernel. See `LICENSE`.

Copyright (C) 2026 Bob Kowalski.

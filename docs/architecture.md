# Triarche — architecture specification

This document specifies the system implemented in `src/python/triarche/`
as a minimal, didactic toy model. It follows the canonical paper:

> Kowalski, B. (2026). *Tripartite Architecture in the Age of Sentient
> Machines*. SSRN 6651379.
> https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6651379

and the decision formalism of:

> Kowalski, B. (2026). *The Volitional Index: A Probabilistic Framework
> for Decision-making in Tripartite Systems*. SSRN 7248922.
> https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7248922

**What is paper content and what is toy model.** The roles of AI-1,
AI-2, and AI-3, the Volitional Index formulas, and the decision rule
below are from the papers. The code that implements them here is a
minimal illustration: tiny state spaces, toy utilities, and toy
coefficients. Nothing in `src/` is claimed to be the papers'
implementation, and no numeric result here is a result of the papers.

The system has exactly three parts: AI-1, AI-2, AI-3.

## AI-1 — Cognitive Stream Generator

AI-1 generates candidate cognitive states and actions continuously,
probabilistically, and exploratorily. It does **not** evaluate the
truth, safety, or utility of what it generates. Most of its output is
resolved implicitly by alignment with AI-2's expectations; only a
mismatch — a prediction error — engages AI-3.

In this repository AI-1 is a toy discrete generator
(`generator.py`): from the current perceptual signal it proposes one
candidate direction per tick, by a selector step in the spirit of the
Arche Selector (Kowalski 2026, SSRN 7095358): admissible successors,
a scalar objective, and a deterministic tie-break.

The real reactive layer of AI-1 in this research programme is the
**Arche-Cell**, specified in Kowalski (2026), SSRN 7212581, and
implemented in its own repository:

https://github.com/bk3philo-ai/Arche-cell-cognitive-generador-for-tripartite-agi

The Arche-Cell is a hardware-bound primitive (64-bit state, 65
Hamming-radius-1 candidates per tick, four-term normalised objective).
It is **not** implemented here; Triarche points to it as the AI-1
layer and uses only a didactic stand-in.

## AI-2 — Metacognitive Memory and Insight Engine

AI-2 is the central predictive layer. It generates expectations in
parallel with AI-1's flow — a dynamic "constraint field" — from
probabilistic models, spatial representations, and memory, and it
performs high-level perception (multimodal and temporal integration).
Memory is dual-layer: high-speed working memory plus persistent
long-term storage, with offline consolidation analogous to sleep
(generative replay, compression and abstraction, strategic alignment).

For the decision process, the Volitional Index paper assigns IA2
four concrete inputs (`memory.py`):

| Input | Meaning | Toy implementation |
|---|---|---|
| HA, HB ∈ [0, 1] | historical consistency of A / B | fraction of past A / B decisions with a good outcome |
| PA_conf, PB_conf ∈ [0, 1] | memory-based confidence | recency-weighted mean of past outcomes, mapped to [0, 1] |
| M(t) = ρ·V(t−1), ρ ∈ [0, 1] | previous decisional orientation | kept by the decider; persistence of *preference* orientation, not of motor execution |
| E ∈ [0, 1] | normalised entropy / uncertainty | from the current perceptual representation (supplied by the application) |

Note the paper's own caution: these are model inputs, not claims that
memory alone predicts the future.

## AI-3 — Executive Cognitive Controller

AI-3 is the reflective, deliberative arbiter. It is **event-driven**:
it becomes active when prediction error, conflict, or novelty
demands it — the *Consciousness Bottleneck*. It allocates attention,
evaluates competing interpretations by utility, resolves the anomaly,
and updates AI-2, converting the error into a learned pattern. The
system is most efficient precisely when it is not reflectively
engaged in its own operations.

AI-3 decides by the **Volitional Index**. The decision state is a
preference distribution (πA, πS, πB), πA + πS + πB = 1, obtained by
softmax over scores. Two coordinates summarise it:

```
V = πB − πA        orientation (direction of preference, A vs B)
C = 1 − πS         commitment (total mass on action vs suspension)
```

with the exact reconstruction πA = (C−V)/2, πB = (C+V)/2, πS = 1−C
and |V| ≤ C ≤ 1 (a triangular region in the V–C plane).

Scores (paper §2.3):

```
QA_pred = αH·HA + αP·PA_conf − κ·M
QB_pred = αH·HB + αP·PB_conf + κ·M
QS_pred = γS·E

QA_delib = λU·UA − λR·RA
QB_delib = λU·UB − λR·RB
QS_delib = λΨ·Ψ

δ = (1 − γE·E)·(1 − γΨ·Ψ)      uniformising damping
πi  = exp(δ·Qi) / Σj exp(δ·Qj)
```

Deterministic decision rule (paper §2.2), with θ ∈ (0, 1) and
ε ∈ (0, 1):

```
S  if C < θ or |V| ≤ ε
A  if C ≥ θ and V < −ε
B  if C ≥ θ and V > ε
```

The three classes are mutually exclusive: **Act** (execute the
candidate action), **Stop** (suspend, redirect, or abort — a control
decision not to act now), and **Counteract** (execute a specific,
task-defined counteraction — not a logical negation of Act).

Two structural properties (paper §2.4):

1. **Suspension is not argmax.** S can be selected even when it has
   the lowest preference weight. A scalar-cost system with a reject
   option does not reproduce this organisation.
2. **No direct A↔B switching on small changes.** A direct transition
   between Act and Counteract requires an orientation change greater
   than 2ε between consecutive samples; if the change in V is at most
   2ε, every A–B transition passes through S. This is the formal
   source of the decision stability shown in `examples/paper_trader.py`.

IA3 may revise its own coefficients (α, λ, γ, θ, ε) based on past
performance (paper §3.3). The toy `Executive.adapt` illustrates this
by raising θ slightly after bad outcomes; it is disabled by default.

## The four automata (configurations, not layers)

The canonical paper derives four configurations from the same
architecture by imposing different structural constraints — they are
not a scale of advancement:

* **Pragmatic Automaton** — constrained to prevent subjective
  experience: small symbolic space, periodic AI-2 resets, AI-1 only
  on demand, AI-3 as gatekeeper. Efficient and predictable.
* **God Automaton** — maximal configuration: full meta-conscious
  access, AI-3 can recursively edit AI-2's memory and rewrite utility
  functions. Powerful and unstable.
* **Immanent Automaton** — continuous experience without reflective
  control; distributed (reconstructive) memory; neuromorphic
  substrate; intrinsically entropic and degradable.
* **Demon Automaton** — immense capacity with fixed, unalterable
  priors and no meta-consciousness; relentless optimisation of narrow
  objectives. The paper presents structural rigidity — not
  intelligence or consciousness — as the primary source of systemic
  risk.

The toy model in this repository is a **Pragmatic**-flavoured
minimal system: small state space, no persistent identity, AI-3 as a
gatekeeper deciding by the Volitional Index.

## The loop

```
percept ──► AI-1 proposes a candidate (no evaluation)
               │
               ▼
            AI-2 supplies HA, HB, confidence, M(t), entropy E
               │
               ▼
            AI-3 evaluates utility / risk / conflict,
            computes (V, C), applies the V–C rule → A, S, or B
               │
               ▼
            outcome (if any) feeds back into AI-2's memory
```

## Status and limits

* The papers' results are formal; the code here is a didactic toy.
  No numeric result of this repository is a result of the papers.
* The Arche-Cell has not been implemented or tested in hardware or
  in closed loop; its results are analytical derivations and computer
  simulations — design-stage evidence only (paper's own caution).
* The Volitional Index's aerial-vehicle illustration is an
  engineering illustration, not an empirical safety validation;
  physical admissibility and an independent safety filter remain
  necessary (paper's own caution).
* The paper trader in `examples/` demonstrates decision stability,
  not profit. No trading result here is investment advice.

# Contributing to Triarche

Contributions are welcome. A few rules keep the repository honest:

1. **Paper vs. toy model.** If a change touches the formalism (the
   Volitional Index, the roles of AI-1/AI-2/AI-3), cite the paper and
   section it comes from. Anything that is a didactic choice of this
   repository must stay labelled as toy model — never present it as a
   result of the papers.
2. **Exactly three parts.** This repository implements AI-1, AI-2,
   and AI-3 — nothing else. Do not add further layers or components
   to the architecture.
3. **No profit claims.** The paper trader demonstrates decision
   stability, not profit. Never present a simulation result as
   investment advice or as evidence that a strategy makes money.
4. **Tests.** Run `PYTHONPATH=src/python python -m unittest discover
   -s tests -v` before submitting; new behaviour needs a test.
5. **License.** All contributions are under the GNU General Public
   License v2.0 (see `LICENSE`). By contributing, you agree to license
   your contribution under the same terms.

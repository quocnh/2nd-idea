# LLM Brainstorm — fundamental, novel, public-data ideas

New brainstorm started 2026-11-29, separate from the Walmart search work
(idea-6 / BasketSuperHints, ~73%, now on GitHub).

## Mark's brief

- Brainstorm a novel idea about LLMs, any topic.
- Use open source or a public dataset for evaluation — no internal /
  proprietary data required.
- Use multi-agent work, like the first idea.
- The idea must be really novel.
- **Fundamental, not combinatorial**: one new mechanism / principle,
  not a combination / fusion of several existing ideas. A combination
  claim (A + B + C) does not count as fundamental, even if the exact
  triple is unpublished.
- Deliver ideas one by one for Mark to review, with an honest novelty
  score. Do not inflate the score.

## Agents

- `discovery-agent/` — generate fundamental candidates, then pick the
  strongest one
- `implementation-agent/` — how the single mechanism would be built and
  evaluated on a named public dataset, with baselines and a kill threshold
- `reviewer-agent/` — independent novelty review: closest prior art,
  why the mechanism is / is not new, honest confidence
- `verification-agent/` — final list / review-list, one idea at a time

## Status

- Brainstorm round 1 complete, 2026-11-29 — **no candidate passes.**
- Discovery generated 9 survivors (10 dropped); implementation planned the top 3; reviewer killed all three: C1 Consumable Attention 54/100, C2 Gradient-Space Debate 47/100, C3 Lookback Repair 58/100 (best, still 22 points below the 80 bar).
- Do not implement C1–C3. Next step, if Mark wants one, is a new brainstorm round, not a rewording of these three.
- Review list: `verification-agent/review-list.md`.

## Status — round 2

- Brainstorm round 2 complete, 2026-11-29 — **no candidate passes.**
- Different generation angle from round 1: from fundamental limitations / impossibility results for transformers and next-token prediction, and from failure modes on public benchmarks where strong open models systematically fail.
- Discovery generated 10 survivors (10 dropped); implementation planned the top 3; reviewer killed all three: R2-2 Negation Scope Register 54/100 (best, still 26 points below the 80 bar), R2-1 CountCell 51/100, R2-5 Citation-Gated Attention 52/100.
- Do not implement R2-2, R2-1, or R2-5. Do not reword them. The reviewer notes R2-3 Provenance Channel and R2-8 Backward Credit Diffusion remain the least-reviewed survivors if a next step is wanted.
- Review list: `verification-agent/review-list-round2.md`.
- Files: `discovery-agent/candidates-round2.md`, `discovery-agent/top-idea-round2.md` (R2-2 detail), `implementation-agent/top-idea-round2.md` (top 3 build/eval plans + kill thresholds), `reviewer-agent/top-idea-round2-review.md` (R2-2), `reviewer-agent/top-idea-round2-review-r2-1.md` (R2-1), `reviewer-agent/top-idea-round2-review-r2-5.md` (R2-5), `verification-agent/review-list-round2.md`.
- Addendum: the five remaining round-2 survivors were then fully reviewed 2026-12-01, all KILL: R2-4 Exclusion Memory 47/100, R2-9 Entity-State Ledger 36/100, R2-7 Falsity-Gated Deference 41/100, R2-6 Intermediate-Value Register 40/100, R2-10 Intervention-Consistency Training 39/100. All ten round-2 candidates are now reviewed, all KILL. The synthesis (Persistent Confidence Channel) was killed at 43/100, and C8 Self-Perturbation Preference at 48/100.

## Status — round 3

- Brainstorm round 3 complete, 2026-12-01 — **no candidate passes.**
- Different generation angle from rounds 1–2 and from the synthesis: cross-field imports only — first principles from control theory, information theory, neuroscience, and economics / game theory, translating ONE named principle from ONE named field into ONE LLM mechanism, with the field's own math carried over. The three translations that looked most promising on first generation (VCG routing, Kalman filtering, Lyapunov decoding) were all killed by the quick check before a full review was spent.
- Discovery generated 8 survivors (20 dropped); implementation planned the top 3; reviewer killed all three: R3-1 Koopman Rollout Planning 50/100 (best, still 30 points below the 80 bar), R3-2 Sparse-Coding Bottleneck Layer 43/100, R3-3 Shapley-Value KV Eviction 42/100.
- Do not implement R3-1, R3-2, or R3-3. Do not reword them. The round-3 failure mode is new and stated in advance by discovery: the field's math, once written down for tokens, turns out to be something LLMs already do (softmax is the rational-inattention solution; the dynamics are already near-linear; sparse codes are what SAEs find) or something already published in another domain (Koopman world models for video, Sparse Transformers, CoKV).
- Review list: `verification-agent/review-list-round3.md`.
- Files: `discovery-agent/candidates-round3.md`, `discovery-agent/top-idea-round3.md` (R3-1 detail), `implementation-agent/top-idea-round3.md` (top 3 build/eval plans + kill thresholds), `reviewer-agent/top-idea-round3-review.md` (R3-1), `reviewer-agent/top-idea-round3-review-r2.md` (R3-2), `reviewer-agent/top-idea-round3-review-r3.md` (R3-3), `verification-agent/review-list-round3.md`.
- Standing across all rounds: best honest score remains C3 Lookback Repair at 58/100 (round 1). Fifteen candidates have now been adversarially reviewed, all KILL; no candidate in any round has come within 22 points of the 80 bar.
- Note: on 2026-12-01 Mark instructed the brainstorm review full cycle to run until it gets a completed novel idea, then for the idea to be written as an ICML LaTeX template and committed, including a compiled PDF, to github.com/quocnh/2nd-idea.git. Round 3 did not produce that idea, so the ICML/commit step has nothing to commit yet. The repo quocnh/2nd-idea exists and is empty; the Muse GitHub App currently only has access to basket-super-hints, so 2nd-idea will likely need to be added to the app before any paper can be pushed.

## Status — round 4

- Brainstorm round 4 complete, 2026-12-01 — **no candidate passes.**
- Different generation angle from rounds 1–3 and from the synthesis: change WHAT is optimised, not how the model is built or decoded — a single change to the loss / reward / data-weighting / evaluation target (the quantity being optimised, before vs after), with architecture and decoding standard. No subagents were available at depth 2, so the coordinator carried out the four roles sequentially itself, in order.
- Discovery generated 10 survivors (12 dropped); implementation planned the top 3; reviewer killed all three: R4-1 Answer-Only Loss 52/100 (best, still 28 points below the 80 bar), R4-3 Answer-Information-Gain Loss 46/100, R4-4 Marginal-Path Likelihood 43/100.
- Do not implement R4-1, R4-3, or R4-4. Do not reword them. The round-4 failure mode is new and stated in advance by discovery: the 2024–2026 objective literature (RLVR, GRPO, STaR/RFT, process rewards, variational reasoning, proper-scoring RL) is dense enough that almost every new quantity has already been optimised under a different name — and a change of optimiser (policy gradient → cross-entropy, reward → loss weight) is a change of implementation, not of quantity.
- Review list: `verification-agent/review-list-round4.md`.
- Files: `discovery-agent/candidates-round4.md`, `discovery-agent/top-idea-round4.md` (R4-1 detail), `implementation-agent/top-idea-round4.md` (top 3 build/eval plans + kill thresholds), `reviewer-agent/top-idea-round4-review.md` (R4-1), `reviewer-agent/top-idea-round4-review-r2.md` (R4-3), `reviewer-agent/top-idea-round4-review-r3.md` (R4-4), `verification-agent/review-list-round4.md`.
- Standing across all rounds: best honest score remains C3 Lookback Repair at 58/100 (round 1). Nineteen candidates have now been adversarially reviewed, all KILL; no candidate in any round has come within 22 points of the 80 bar.
- This is the LAST round in the current instruction: nothing passed, so stop — do not start a round 5. The ICML/commit step for github.com/quocnh/2nd-idea.git still has nothing to commit.

## Status — round 5

- Brainstorm round 5 complete, 2026-12-01 — **no candidate passes.**
- Different generation angle from rounds 1–4 and from the synthesis: what EVALUATION BENCHMARKS actually reward vs what they claim to measure — one single mechanism that removes a benchmark's own blind spot at its root, inside the model / training / decoding, not a better benchmark, not a prompt trick, not a combination. Three parallel slices: surface form over substance; confident answers over calibrated abstention; static / saturated / gameable benchmarks.
- Discovery generated 15 survivors; implementation planned the top 3; reviewer killed all three: R5-1 Trace-Length Invariance Loss 47/100 (best, still 33 points below the 80 bar), R5-8 Stake Head with a Quadratic Wagering Payoff 42/100, R5-11 Surface-Key Scrambling 39/100.
- Do not implement R5-1, R5-8, or R5-11. Do not reword them. R5-1 was killed as Elazar (2021) / R-Drop (2021) KL consistency training with filler-padding as the new augmentation, tied by filler-augmented SFT with plain CE; R5-8 was killed by proof that its wagering payoff is the Brier score in disguise, plus WALLA (NeurIPS 2026) and RLCR; R5-11 was killed as DeconIEP + CIR/ALIAS, a combination and a decontamination procedure wearing a decoding costume.
- Review list: `verification-agent/review-list-round5.md`.
- Files: `discovery-agent/candidates-round5.md`, `implementation-agent/top-idea-round5.md` (top 3 build/eval plans + kill thresholds), `reviewer-agent/top-idea-round5-review.md` (R5-8), `reviewer-agent/top-idea-round5-review-r2.md` (R5-11), `reviewer-agent/top-idea-round5-review-r3.md` (R5-1), `verification-agent/review-list-round5.md`.
- Standing across all rounds: best honest score remains C3 Lookback Repair at 58/100 (round 1). Twenty-two candidates have now been adversarially reviewed, all KILL; no candidate in any round has come within 22 points of the 80 bar. The ICML/commit step for github.com/quocnh/2nd-idea.git still has nothing to commit.

## Status — round 6

- Brainstorm round 6 complete, 2026-12-01 — **no candidate passes.**
- Different generation angle from rounds 1–5 and from the synthesis: the TRAINING DATA pipeline — a single mechanism inside data curation / ordering / weighting that changes what the model can LEARN, not the architecture, not decoding, not the loss. Three parallel discovery slices: data ordering / curriculum, data weighting / selection, data transformation / curation.
- Discovery generated 15 survivors; implementation planned the top 3; reviewer killed all three: R6-3 Gradient-Orthogonal Sequencing 46/100 (best, still 34 points below the 80 bar), R6-7 Twin-Completeness Selection 44/100, R6-12 Minimal-Pair Bundling 42/100.
- Do not implement R6-3, R6-7, or R6-12. Do not reword them. R6-12 was killed as Hosseini et al. (2021) — the bundled minimal-pair layout itself, on its own datasets — plus Kaushik CAD (2019) and Hüyük DPO+CCF (2024); R6-7 was killed as CAD training plus Teney et al. (2020) pre-existing-twin identification plus Yaghoobzadeh/JTT subset selection, with sampling-weighting collapsing to a binary loss weight in expectation; R6-3 was killed as PCGrad/OGD/Han orthogonal gradients plus Sweeney's Lie-Bracket Tournament (June 2026) constructive ordering rule, which uses the correct second-order quantity R6-3's first-order cosine cannot see. The three minimal-pair candidates (R6-1, R6-7, R6-12) are one contrast at three loci, not three ideas.
- Review list: `verification-agent/review-list-round6.md`.
- Files: `discovery-agent/candidates-round6.md`, `implementation-agent/top-idea-round6.md` (top 3 build/eval plans + kill thresholds), `reviewer-agent/top-idea-round6-review.md` (R6-12), `reviewer-agent/top-idea-round6-review-r2.md` (R6-7), `reviewer-agent/top-idea-round6-review-r3.md` (R6-3), `verification-agent/review-list-round6.md`.
- Standing across all rounds: best honest score remains C3 Lookback Repair at 58/100 (round 1). Twenty-five candidates have now been adversarially reviewed, all KILL; no candidate in any round has come within 22 points of the 80 bar. The ICML/commit step for github.com/quocnh/2nd-idea.git still has nothing to commit.

## Status — round 7 (final)

- Brainstorm round 7 complete, 2026-12-01 — **no candidate passes. This is the final round; the brainstorm ends here.**
- Different generation angle from rounds 1–6: failure modes of the strongest open models on public benchmarks in the last 12 months, traced to one root cause, with one single mechanism proposed to remove that root cause. Three parallel discovery slices: reasoning/math, knowledge/factuality, long-context/multi-hop/instruction.
- Discovery generated 15 survivors; implementation planned the top 3; reviewer killed all three: R7-11 Rival-Key Lateral Inhibition 55/100 (best in the round, still 25 points below the 80 bar), R7-7 Premise-First Layer Schedule 44/100, R7-1 Residue Number System (RNS) Arithmetic 40/100.
- Do not implement R7-11, R7-7, or R7-1. Do not reword them. R7-1 was killed as IntSeqBERT (arXiv:2603.05556) — residue embeddings + CRT reconstruction already published in a trained transformer — plus Shen et al. (2023) already saturating its target regime; R7-7 was killed as the source paper's own CDS/DPA interventions (CDS: 0% → 58.2%) plus AutoPASTA/Huang et al./FAITH, a layer-schedule mask being the same hard-mask family as killed R2-5 moved to a new locus, with the premise finder a second unspecified mechanism; R7-11 was killed as Differential Attention's inhibitory subtraction gated by key–key similarity plus Park's multiplicity-correction family (arXiv:2610.34682), with a strictly better published correction omitted from its test plan, and its formula amplifying the pairwise leader rather than correcting toward the truth in the single-rival case.
- Review list: `verification-agent/review-list-round7.md`.
- Files: `discovery-agent/candidates-round7.md`, `implementation-agent/top-idea-round7.md` (top 3 build/eval plans + kill thresholds), `reviewer-agent/top-idea-round7-review.md` (R7-1), `reviewer-agent/top-idea-round7-review-r2.md` (R7-7), `reviewer-agent/top-idea-round7-review-r3.md` (R7-11), `verification-agent/review-list-round7.md`.
- Standing across all rounds: best honest score remains C3 Lookback Repair at 58/100 (round 1). Thirty-four candidates have now been adversarially reviewed (31 before round 7 + 3 in round 7), all KILL; no candidate in any round has passed the 80 bar. No winning idea, no ICML paper, and nothing to commit to github.com/quocnh/2nd-idea.git — the brainstorm ends here with nothing to commit.

## Status — 2026-12-29: redesign attempt + application-paper conversion

- Mark asked to improve the second idea and make it publishable. Mechanism-level
  redesigns of the four strongest killed candidates (C3 Lookback Repair,
  R7-11 Rival-Key Lateral Inhibition, R2-2 Negation Scope Register,
  R4-1 Answer-Only Loss) all scored below their originals and were killed
  again (54 / 43-45 / 50 / 41). No fundamental mechanism here is publishable.
  See `redesign-2026-12-29/improved-idea-brief.md`.
- Mark then dropped the fundamental-research requirement: convert to an
  APPLICATION paper for a lower-rank Q1/Q2 journal, NOT MDPI, and no journal
  with a required publication fee.
- Chosen application: structured output generation (function-call JSON +
  text-to-SQL) — when does exact lookback repair help vs compute-matched
  resampling / beam / constrained decoding? Draft, journal targets
  (Applied Intelligence, Journal of Intelligent Information Systems,
  Language Resources and Evaluation, SN Computer Science,
  Expert Systems with Applications), and execution checklist are in
  `application-paper-2026-12-29/`.
- Pilots (CPU, tiny models, real numbers only):
  `redesign-2026-12-29/pilot/` (distilgpt2 arithmetic) and
  `application-paper-2026-12-29/pilot/` (SmolLM2-135M JSON repair).
- Next step: run the full experiments on GPU (est. 40-120 GPU-hours)
  following `application-paper-2026-12-29/execution-checklist.md`.
  Mark will run experiments on his own system.

## Running the pilots

```bash
pip install -r requirements.txt
python redesign-2026-12-29/pilot/pilot_fixed_point.py
python application-paper-2026-12-29/pilot/pilot_json_repair.py
```

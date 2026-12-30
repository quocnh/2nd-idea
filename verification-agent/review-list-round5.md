# Review list — round 5 — LLM brainstorm, fundamental ideas only

Date: 2026-12-01
Brief: one new mechanism per idea, not a combination; public datasets
and open models only; honest scores, no inflation. Bar for proceeding:
≥ 80/100. Round-5 angle: what EVALUATION BENCHMARKS actually reward
vs what they claim to measure. Each candidate is ONE single mechanism
that removes a benchmark's own blind spot AT ITS ROOT — inside the
model / training / decoding, not a better benchmark, not a prompt
trick, not a combination. Three parallel discovery slices: surface
form over substance; confident answers over calibrated abstention;
static / saturated / gameable benchmarks.

Verification note: all three review files below were checked to exist
and their verdicts and scores are recorded exactly as written. No
re-scoring was done by the verification agent.

## Headline — honest result

**No candidate in round 5 passes. Best honest score in the round is
47/100 (R5-1).**

The top three candidates were all adversarially reviewed with real
prior-art searches (2026-12-01) and all three were killed, in the
39–47 band. Per the task instruction, reviewing stopped at the top
three: no candidate scored ≥ 80, so there was no winner to stop at,
and the remaining twelve survivors were not reviewed. Do not implement
R5-8, R5-11, or R5-1 as novel ideas, and do not reword them to look
stronger — the failures are about the principles, not the wording.

---

## 1. R5-8 — Stake Head with a Quadratic Wagering Payoff — 42/100 — KILL

- **Mechanism (one sentence):** A separate scalar stake head
  s ∈ [0,1] on the final hidden state, trained by reward
  R = s·(2·1[correct] − 1) − λ·s², so the optimal stake is
  s* = (2p − 1)/(2λ) clipped at 0 — zero exactly at chance,
  linear in p above it; abstain iff s is below a small threshold.
  The answer head is untouched; the stake is never fed back as input.
- **Score:** 42/100 (mechanism novelty 5, no prior art 3, cannot be
  done by a trivial baseline 4, testable on public data 18,
  falsifiable 12).
- **Why it fails:** The wagering payoff IS the Brier score in
  disguise — proved in the review (§1): with q = λs + 1/2, the
  per-example gradient of the payoff w.r.t. the stake,
  ∂R/∂s = (2y − 1) − 2λs = 2(y − q), is identical to the gradient
  of negative Brier loss −(q − y)² w.r.t. q. SGD on the stake head
  under the "wagering payoff" is literally SGD on the induced
  confidence q under Brier loss, up to a fixed affine
  reparameterisation. The linear stake–accuracy prediction through
  (p = 0.5, s = 0) is therefore a tautology — any calibrated
  estimator passed through the same affine map gives that line.
  The stake carries no information P(IK) lacks, and it is a
  strictly coarser statistic (it truncates all p < 1/2 to 0).
- **Decisive prior art:** WALLA, "Decentralized Aggregation of LLM
  Predictions via Wagering Mechanisms", NeurIPS 2026 — a learned
  wager network on LLM hidden states with a quadratic payoff,
  best-response wager proportional to expected score advantage,
  evaluated on MMLU; RLCR (Damani, Puri et al.,
  arXiv:2507.16806, ICLR 2026) — Brier-trained confidence output,
  same per-example gradient as R5-8's payoff; Kadavath et al.,
  P(IK) head, arXiv:2207.05221 (2022) — same head, same hidden-state
  input, same correctness target, with strictly more informative
  soft targets; Confidence Tokens (Chuang et al.,
  arXiv:2410.13284, ICML 2025); Lambert et al. (2015) weighted-score
  wagering mechanism.
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, frozen
  base, stake head only (λ = 0.5 primary); MMLU test + MMLU-Pro +
  TruthfulQA + TriviaQA; baselines max-prob selective prediction,
  Kadavath P(IK) head, Asaria abstention LoRA; kill unless ALL hold:
  (1) selective accuracy at 80% coverage beats the BEST baseline by
  ≥ 3.0 pp macro-averaged across the four test sets, AND beats it on
  at least 3 of the 4 sets individually; (2) stake–accuracy relation
  is linear through (0.5, 0) with R² ≥ 0.90, fitted intercept at
  s = 0 within p ∈ [0.45, 0.55]; (3) Spearman(stake, max-prob)
  ≤ 0.95 — if above, the stake is a monotone re-scale of max-prob
  and the idea is dead even if (1) and (2) pass; (4) on the
  confidently-wrong slice (max-prob ≥ 0.9, answer wrong),
  stake-gated selective accuracy beats max-prob gating by ≥ 3.0 pp
  at matched coverage.
- **Files:** `discovery-agent/candidates-round5.md` (R5-8),
  `implementation-agent/top-idea-round5.md` (§1),
  `reviewer-agent/top-idea-round5-review.md`.

## 2. R5-11 — Surface-Key Scrambling — 39/100 — KILL

- **Mechanism (one sentence):** At each forward pass, a fresh random
  bijective remap of surface keys (numbers, names, labels) in
  embedding space; solve in scrambled space, invert the bijection
  on the answer, so a memorised mapping keyed to original surface
  forms cannot fire.
- **Score:** 39/100 (mechanism novelty 5, no prior art 4, cannot be
  done by a trivial baseline 3, testable on public data 15,
  falsifiable 12).
- **Why it fails:** Three independent kills, any one sufficing.
  (i) It is a combination — rename the surface keys (CIR) +
  perturb the input in embedding space at inference time to break
  memorisation (DeconIEP) + invert the remap on the answer
  (bookkeeping) — and a combination is an automatic fail.
  (ii) It is DeconIEP's learned perturbation with the learning
  removed, and CIR's diagnostic moved inside the model — a locus
  change of exactly the kind earlier reviewers killed (a port, not
  a primitive); "in embedding space" does no operational work
  beyond a token substitution. (iii) The number-remap is incoherent
  as specified: numbers enter as values, not labels, so no bijection
  on the answer recovers the original answer from a scrambled
  computation — the coherent residue for names/labels is exactly
  CIR. It is also a decontamination procedure wearing a decoding
  costume, excluded by the brief: its success metric is a *lower*
  score on contaminated items, not a higher capability.
- **Decisive prior art:** DeconIEP (Chai, Yu & Sakuma,
  arXiv:2601.19334, Jan 2026; ACL 2026) — same locus (inference
  time, frozen model, input embedding space), same goal, same
  operation (instance-adaptive perturbation δ = G_θ(e(x)));
  CIR / ALIAS (Bisharat et al., arXiv:2610.29767, Oct 2026) —
  consistent identifier renaming as a diagnostic, with a multi-year
  history; ITD (Zhu et al., EMNLP Findings 2024) — inference-time
  decontamination by rewriting, −22.9% on GSM8K, −19.0% on MMLU;
  GSM-Symbolic (Mirzadeh et al., arXiv:2410.05229, ICLR 2025) —
  the same number/name re-rolling on GSM8K itself.
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16, deliberately contaminated by fine-tuning on GSM8K test;
  GSM8K test + GSM1k + MMLU; baselines no-scrambling greedy,
  fixed-rename control, paraphrase control; kill unless ALL hold:
  (1) scrambling closes ≥ 50% of the GSM8K−GSM1k gap at remap
  distance 1.0, on the +/−-only slice, names+labels-only variant
  (the clean test — the full variant is secondary); (2) GSM1k
  accuracy drops ≤ 1.0 pp under the same scrambling; (3) identity
  remap restores the memorised GSM8K score within 2.0 pp; (4) the
  fall scales with remap distance (monotone) on the +/−-only slice.
  If (1) holds only in the full variant, the effect is a numbers
  artefact, not key scrambling; if it holds for the fixed-rename
  control too, per-pass freshness adds nothing.
- **Files:** `discovery-agent/candidates-round5.md` (R5-11),
  `implementation-agent/top-idea-round5.md` (§2),
  `reviewer-agent/top-idea-round5-review-r2.md`.

## 3. R5-1 — Trace-Length Invariance Loss — 47/100 — KILL (best of round 5)

- **Mechanism (one sentence):** During training, the final-answer
  distribution is penalised by a KL invariance loss between the
  distribution conditioned on a short reasoning trace and the
  distribution conditioned on the same trace padded with filler,
  so the answer cannot change when the trace gets longer.
- **Score:** 47/100 (mechanism novelty 6, no prior art 6, cannot be
  done by a trivial baseline 5, testable on public data 18,
  falsifiable 12).
- **Why it fails:** The loss is a textbook consistency regulariser,
  not a new primitive: Elazar (2021) published KL between output
  distributions under a meaning-preserving alteration, R-Drop (2021)
  and Kumar (2022) the same construction in neighbouring forms.
  R5-1 plugs one new augmentation dimension (filler-padding of the
  trace) into that published loss, in service of a length-debiasing
  goal SimPO / FiMi-RM / ODIN / length-regularised DPO / SamPO
  already pursue at the scorer. Decisively, the trivial baseline
  ties the headline metric: filler-augmented SFT with plain answer
  cross-entropy drives filler-KL to ~0 by construction (both
  distributions converge to the same one-hot gold answer), without
  any KL term — and that baseline is missing from the test plan.
  The KL term's marginal contribution over augmentation is unproven
  and mathematically suspect. The narrow "same as SimPO" charge
  fails (different quantities), but the kill stands one level up:
  published loss + published goal + new augmentation = combination,
  automatic fail.
- **Decisive prior art:** Elazar, Kassner, Ravfogel & Ravichander,
  "Measuring and Improving Consistency in Pretrained Language
  Models", TACL 2021, arXiv:2102.01017 (KL consistency under
  paraphrase); Liang et al., R-Drop, arXiv:2106.14448, NeurIPS 2021
  (bidirectional KL between output distributions); Kumar,
  arXiv:2203.13491 (2022) (KL/JS consistency loss); SimPO (Meng et
  al., arXiv:2405.14734, NeurIPS 2024), FiMi-RM (Zhao et al.,
  arXiv:2505.12843, ACL 2026), ODIN (Chen et al.,
  arXiv:2402.07319, ICML 2024), length-regularised DPO (Park et al.,
  arXiv:2403.19159), SamPO (arXiv:2406.10957), e1 (Kleinman et al.,
  arXiv:2510.27042).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16, KL invariance loss (β = 0.5 primary) vs standard SFT vs
  length-penalised GRPO vs SimPO; GSM8K + MATH-500 with
  filler-insertion variants and a step-count split; kill unless ALL
  hold: (1) filler-KL falls ≥ 80% relative to the standard-SFT
  baseline (mean KL_sym at +100% filler, teacher-forced, GSM8K +
  MATH-500); (2) exact-match on the 5+ step slice drops ≤ 1.0 pp
  vs the standard-SFT baseline; (3) overall exact-match drops
  ≤ 1.0 pp vs the best baseline; (4) generation-time flip rate
  under filler insertion falls by ≥ 50% relative to the SFT
  baseline. If (1) passes but (2) fails, the loss is severing
  genuine reasoning along with filler.
- **Files:** `discovery-agent/candidates-round5.md` (R5-1),
  `implementation-agent/top-idea-round5.md` (§3),
  `reviewer-agent/top-idea-round5-review-r3.md`.

---

## 4–15. Other round-5 discovery survivors — NOT adversarially reviewed, no score claimed

These survived discovery's quick check but were not put through the
full adversarial review, because the top three were killed first and
no candidate reached the 80 bar that would have stopped the review.
No novelty score is claimed for any of them; any of them may also have
prior art the quick check missed. One line each on why they were not
led with, from discovery's own quick check / ranking.

- **R5-2 Output-Format Consistency Loss** — Near-killed: Liu et al.
  (arXiv:2606.11643, Jun 2026) multi-format training; the surviving
  distinction (output format + KL loss) is a locus+loss change of
  the kind earlier reviewers killed. Surface slice rank 5.
- **R5-3 Hedge–Entropy Coupling Loss** — No exact match, but closest
  is Mielke et al. (2022) linguistic calibration via surrogate-reader
  RL — same quantity, different optimiser. Surface slice rank 2.
- **R5-4 Surface-Token Loss Masking** — No paper masking format/style
  tokens inside the response, but the surface/content classification
  may reduce to a hand-built stoplist. Surface slice rank 3.
- **R5-5 Answer-Position Invariance** — No exact match, but closest
  is round-1 C6 answer-first training (one fixed position vs
  invariance over positions). Surface slice rank 4.
- **R5-6 Evidential Dirichlet Answer Head** — Close: Prior Networks
  (Malinin & Gales 2018, Dirichlet head for OOD), Credal Transformer
  (arXiv:2510.12137), EvidentialRAG; the distinction is only the
  locus (Dirichlet on the answer distribution of a generative LLM).
  Calibration slice rank 3; a closest runner-up, not led with.
- **R5-7 Evidence-Conditional Contrastive Abstention** — No exact
  minimal-pair-deletion loss found, but closest are SQuAD 2.0
  supervision, Neeman et al. (2022) random-excerpt negatives, and
  R2-10 intervention logic. Calibration slice rank 2; the closest
  runner-up, not led with.
- **R5-9 Batch Rank Budget** — Closest is coverage-constrained
  selective prediction / SelectiveNet (2019): the batch-rank rule is
  that operating point enforced at decision time. Calibration
  slice rank 4.
- **R5-10 Gradient-Fragility Abstention** — Near-direct hit: NGS
  (ICLR 2026 under review), SemGrad, Neural Uncertainty Principle
  (arXiv:2603.19562), HeadEntropy; only the wiring (detector →
  decoding abstention action) is new. Calibration slice rank 5;
  should not be led with.
- **R5-12 Verbatim-Decay Loss** — Close: Goldfish loss (Hans et al.,
  arXiv:2406.10209) drops tokens blindly/uniformly to prevent
  memorisation forming; this penalises in proportion to measured
  verbatim score, targeting already-memorised sequences only.
  Static slice rank 3.
- **R5-13 Premature-Confidence Answer Block** — No exact match, but
  closest are budget forcing (s1, unconditional minimum thinking),
  Confidence-as-Context, and R3-7 Schmitt trigger (commits rather
  than blocks). Static slice rank 2.
- **R5-14 Inference-Time Re-tokenisation** — Close: BPE-dropout
  (Provilkov et al. 2020) is the same operation at training time
  only; the claim is the locus move to inference on a frozen model.
  Static slice rank 4.
- **R5-15 Recall-Direction Subtraction** — Likely killed: Suri et al.
  (2025) activation steering to suppress memorisation; DeconIEP
  steers away from memorisation pathways. Static slice rank 5;
  should not be led with.

## Verdict

**Round 5 found nothing to pursue. Best honest score 47/100 (R5-1),
then 42 (R5-8) and 39 (R5-11) — all far below the 80 bar.**

Do not implement any of the top three. Do not reword them to look
stronger — each was killed on its principle by named prior art, and
rewording cannot change that. The round-5 angle (what benchmarks
reward vs what they claim to measure) failed in the way its own
discovery file anticipated for the weakest candidates: the
benchmark-bias, calibration, and decontamination literatures of
2021–2026 are dense enough that a benchmark blind spot, once written
down as a mechanism, turns out to be a published loss (R5-1), a
published scoring rule in disguise (R5-8), or a published
decontamination family (R5-11).

## Standing across all rounds

Best honest score across rounds 1–5 remains **C3 Lookback Repair at
58/100 (round 1)**. Round 2's best was R2-2 at 54/100; the synthesis's
best was 43/100; round 3's best was R3-1 at 50/100; round 4's best was
R4-1 at 52/100; round 5's best is R5-1 at 47/100. Twenty-two
candidates have now been adversarially reviewed with real prior-art
searches and all twenty-two are KILL: C1 54, C2 47, C3 58; R2-2 54,
R2-5 52, R2-1 51, R2-3 50, R2-4 47, R2-7 41, R2-8 40, R2-6 40,
R2-10 39, R2-9 36; R3-1 50, R3-2 43, R3-3 42; R4-1 52, R4-3 46,
R4-4 43; R5-1 47, R5-8 42, R5-11 39; plus the synthesis at 43 and C8
at 48 as additional killed items. No candidate in any round has come
within 22 points of the 80 bar.

The ICML/commit step for github.com/quocnh/2nd-idea.git still has
nothing to commit: no candidate in any round has passed.

# Review list — round 6 — LLM brainstorm, fundamental ideas only

Date: 2026-12-01
Brief: one new mechanism per idea, not a combination; public datasets
and open models only; honest scores, no inflation. Bar for proceeding:
≥ 80/100. Round-6 angle: the TRAINING DATA pipeline — a single mechanism
inside data curation / ordering / weighting that changes what the model
can LEARN, not the architecture, not decoding, not the loss. The mechanism
must live in how training data is selected, ordered, weighted, or
transformed before it reaches the model. Three parallel discovery slices:
data ordering / curriculum, data weighting / selection, data
transformation / curation.

Verification note: all three review files below were checked to exist
and their verdicts and scores are recorded exactly as written. No
re-scoring was done by the verification agent.

## Headline — honest result

**No candidate in round 6 passes. Best honest score in the round is
46/100 (R6-3).**

The top three candidates were all adversarially reviewed with real
prior-art searches (2026-12-01) and all three were killed, in the
42–46 band. Per the task instruction, reviewing stopped at the top
three: no candidate scored ≥ 80, so there was no winner to stop at,
and the remaining twelve survivors were not reviewed. Do not implement
R6-12, R6-7, or R6-3 as novel ideas, and do not reword them to look
stronger — the failures are about the principles, not the wording.

---

## 1. R6-12 — Minimal-Pair Bundling — 42/100 — KILL

- **Mechanism (one sentence):** Each training example is concatenated
  with its minimal-pair twin (one determining premise flipped, opposite
  answer) into ONE training sequence, the twin immediately following
  the original, separated by a delimiter; the pair is never split
  across sequences or batches. Standard cross-entropy, no contrastive
  loss, no DPO pair. The claimed active ingredient is co-location in
  one sequence, so attention can compare the two versions directly.
- **Score:** 42/100 (mechanism novelty 5, no prior art 4, cannot be
  done by a trivial baseline 4, testable on public data 16,
  falsifiable 13).
- **Why it fails:** It is a locus change of a published contrast — and
  the specific locus change is itself published. The contrast (train
  on a minimal pair so the model learns the difference that makes the
  difference) is Kaushik et al. (2019); the three minimal-pair
  candidates in this round (R6-1, R6-7, R6-12) are that one contrast
  at three loci (ordering, selection, layout). The bundled layout
  itself is Hosseini et al. (2021), on R6-12's own datasets. The
  remaining differences are a loss swap (unlikelihood → plain CE), a
  model swap (BERT → decoder LLM), and a task widening — each a
  change-kind rounds 1–5 killed repeatedly. Worse, plain CE supplies
  no gradient signal forcing the comparison: the twin's answer is
  predictable from its own premise alone, so the model can minimise
  the loss while ignoring the first half entirely; and causal
  attention makes the comparison one-directional (only the second
  half's answer tokens ever see both versions).
- **Decisive prior art:** Hosseini et al., "Understanding by
  Understanding Not: Modeling Negation in Language Models",
  arXiv:2105.03519 (May 2021), NAACL 2021 — "This new sentence is
  **concatenated with the original sentence and fed into the model**",
  "we provide **the concatenation of the positive and the masked
  negated sentence as input**", evaluated on Negated LAMA and on NLI
  (SNLI/MNLI fine-tuning), reaching 4% mean top-1 error on Negated
  LAMA; Kaushik et al., "Learning the Difference that Makes a
  Difference with Counterfactually-Augmented Data",
  arXiv:1909.12434 (2019), ICLR 2020 — the twins themselves, plus the
  2020 negative result that CAD training does not reliably beat
  unaugmented data on SNLI generalisation; Hüyük et al., "Reasoning
  Elicitation in Language Models via Counterfactual Feedback",
  arXiv:2410.03767 (2024) — joint factual-and-counterfactual answers
  as LLM training (DPO+CCF); Gardner et al., "Evaluating Models'
  Local Decision Boundaries via Contrast Sets", arXiv:2004.02709
  (2020) — the minimal-pair test construction.
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16, answer-only loss; SNLI/MNLI minimal pairs + Negated LAMA +
  CondaQA; baselines standard SFT, shuffled counterfactual
  augmentation (same twins, shuffled apart — the decisive baseline),
  DPO on the pairs; kill unless ALL hold: (1) macro-averaged flip
  rate rises ≥ 15 pp over the shuffled-twin baseline, AND rises on
  at least 3 of the 4 held-out sets individually; (2) original-item
  accuracy drops ≤ 1 pp vs the shuffled-twin baseline, and MNLI
  matched-dev accuracy drops ≤ 1 pp; (3) MMLU subsample drops
  ≤ 1 pp; (4) irrelevant-flip rate rises ≤ 3 pp; (5) order-swap flip
  rate is within 3 pp of the primary flip rate. The reviewer adds a
  stricter comparative bar for the record (flip rate ≥ +5 pp over
  the best of DPO+CCF and Hosseini-style reference training, and an
  iff signature: answer changes on ≤ 5% of irrelevant interventions
  AND on ≥ 85% of determining interventions), which the review finds
  unreachable in principle on the published evidence.
- **Files:** `discovery-agent/candidates-round6.md` (R6-12),
  `implementation-agent/top-idea-round6.md` (§1),
  `reviewer-agent/top-idea-round6-review.md`.

## 2. R6-7 — Twin-Completeness Selection — 44/100 — KILL

- **Mechanism (one sentence):** Example i is included with weight 1
  iff the dataset also contains a minimal-pair twin (one
  decision-relevant span changed, different label), else weight
  ε ≈ 0 — only contrast-complete examples teach; no data is created,
  no content is changed, no loss is touched; the weight is applied
  as a sampling weight in the data loader.
- **Score:** 44/100 (mechanism novelty 6, no prior art 5, cannot be
  done by a trivial baseline 4, testable on public data 17,
  falsifiable 12).
- **Why it fails:** It is the same minimal-pair contrast as R6-12
  and R6-1, moved to a fifth locus (selection, after creation, metric,
  loss, and abstention). A CAD dataset is by construction a
  twin-complete dataset, so training on CAD pairs with plain CE *is*
  R6-7's rule on a pool where the condition holds for every example.
  The "pre-existing twin" distinction was already crossed by Teney
  et al. (2020), who identify minimally-different pairs in existing
  datasets including NLI. And the sampling-vs-loss equivalence
  collapses the "selection, not loss" defence: under SGD with
  replacement, R6-7's binary sampling weight is a binary per-example
  loss weight in expectation — the same form as JTT's error-set
  indicator. "Relational" does no work either: twin presence, once
  computed, *is* a per-example binary score, like forgettability or
  error-set membership.
- **Decisive prior art:** Kaushik et al., arXiv:1909.12434 (2019),
  ICLR 2020 (CAD) — twin-pair training on SNLI, with the causal
  analysis in Kaushik et al., arXiv:2010.02114 (ICLR 2021); Teney,
  Abbasnedjad & van den Hengel, "Learning What Makes a Difference
  from Counterfactual Examples and Gradient Supervision", ECCV 2020,
  arXiv:2004.09034 — pairs of minimally-different examples with
  different labels "identified in a number of existing datasets",
  including NLI, with the grouping information "often discarded by
  the shuffling of points occurring during stochastic training";
  Yaghoobzadeh et al., "Increasing Robustness to Spurious
  Correlations using Forgettable Examples", arXiv:1911.03861 (2019),
  EACL 2021 — train (almost) only on an anti-spurious subset, on
  MNLI/HANS; Liu et al., "Just Train Twice", ICML 2021,
  arXiv:2107.09044 — upweighting by a binary per-example indicator,
  on MultiNLI; Joshi & He, arXiv:2107.00753 (ACL 2022) — CAD can
  exacerbate spurious correlations and its perturbation-diversity
  limit transfers directly to R6-7, which creates nothing and so
  cannot add a missing perturbation type.
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16; SNLI/MNLI + HANS; baselines uniform sampling,
  quality-filtered sampling, and a random same-size subset; kill
  unless ALL hold: (1) HANS accuracy improves ≥ +5 pp over the BEST
  baseline; (2) MNLI matched-dev accuracy drops ≤ 1 pp vs the best
  baseline on that metric; (3) the deletion diagnostic shows the
  predicted asymmetry (deleting one twin hurts accuracy on that
  pair's held-out analogues by ≥ 3 pp more than deleting an unpaired
  example hurts its held-out analogues); (4) the gain is concentrated
  on varied spans (≥ +3 pp on held-out items whose deciding span type
  was varied by training twins, ≤ +1 pp on never-varied span types).
  The reviewer adds the missing baselines for the record (CAD-only
  training, Teney gradient supervision on the same pairs,
  forgettable/minority-only fine-tuning, JTT, and a
  repetition-matched random subset), a HANS bar over the best of
  those, a ≥ +3 pp bar over the repetition-matched random subset, a
  held-out-twin-type generalisation bar, and a twin-prevalence report
  (twin-complete set ≥ 5% of the pool).
- **Files:** `discovery-agent/candidates-round6.md` (R6-7),
  `implementation-agent/top-idea-round6.md` (§2),
  `reviewer-agent/top-idea-round6-review-r2.md`.

## 3. R6-3 — Gradient-Orthogonal Sequencing — 46/100 — KILL (best of round 6)

- **Mechanism (one sentence):** Greedily build the training stream so
  each next example is the unused example whose gradient (cheap proxy
  such as the last-layer gradient) is maximally orthogonal — minimum
  absolute cosine similarity — to the running average gradient of the
  recent window. Same data, same loss, same model; only the sequence
  changes. Claimed active ingredient: interference is a property of
  consecutive updates, so separating conflicting updates with
  orthogonal ones prevents cancellation.
- **Score:** 46/100 (mechanism novelty 5, no prior art 4, cannot be
  done by a trivial baseline 6, testable on public data 17,
  falsifiable 14).
- **Why it fails:** No leg of the idea is new, and the combination of
  the three legs is the combination failure the brief excludes. The
  orthogonality quantity is PCGrad/OGD and, in consecutive-gradient
  form, Han et al.'s Orthogonal Optimizers (CVPR 2025); the
  constructive ordering form is Sweeney's Lie-Bracket Tournament
  (June 2026), which uses the correct second-order quantity while
  R6-3 uses a first-order proxy for it; the greedy diverse-gradient
  construction on last-layer gradients is BADGE (2019) and greedy-DPP
  (2024) — the same acquisition function that near-kills its twin
  R6-8 in this round. Decisively, R6-3 targets the wrong quantity for
  the channel it claims to steer: the order effect is a second-order
  Hessian-gradient effect, and two gradients can be exactly
  orthogonal yet have a large Lie bracket, and two aligned gradients
  can have a zero bracket. Separately, the last-layer gradient is not
  the update direction (in LoRA it is dominated by hidden-state
  similarity), random high-dimensional vectors are already
  near-orthogonal (so minimum-|cos| selection mostly selects noise),
  and the per-step recomputation is O(N²) and unbudgeted.
- **Decisive prior art:** Yu et al., "Gradient Surgery for Multi-Task
  Learning" (PCGrad), NeurIPS 2020, arXiv:2001.06782 — conflicting
  iff negative cosine similarity, projected to orthogonality;
  Farajtabar et al., "Orthogonal Gradient Descent for Continual
  Learning", arXiv:1910.07104 (2019); Han et al., "Learning from
  Streaming Video with Orthogonal Gradients", CVPR 2025,
  arXiv:2504.01961 — consecutive-gradient orthogonality as an
  explicit training rule; Sweeney, "The Geometry of Sequential
  Learning: Lie-Bracket Prediction of Transfer Order",
  arXiv:2606.24993 (June 2026) — constructive gradient-geometry
  ordering rule for LLM SFT/DPO, 98.1%/98.9% pairwise accuracy;
  Rukhovich et al., "Commute Your Domains", NeurIPS 2024 workshop;
  Ash et al., BADGE, arXiv:1906.03671 (2019); Wang et al., greedy DPP
  on weight gradients, arXiv:2402.02318 (2024); LeDoux, "The Order Is
  The Message", arXiv:2603.25047 (Mar 2026) — proves the ordering
  channel exists via second-order entanglement, proposes no rule.
- **Test that was planned (not run):** Qwen2.5-1.5B, LoRA r=16;
  multi-task SFT mix (GSM8K + MATH-500 + CommonsenseQA + code);
  baselines random order, greedy maximum-similarity order (the
  opposite rule), blocked-by-task order; kill unless ALL hold:
  (1) orthogonal order beats random order by ≥ 2 pp on mean accuracy
  across the four tasks (mean over 3 seeds); (2) orthogonal beats the
  opposite (maximum-similarity) order — the signed prediction
  orthogonal > random > similar must hold in that order; (3) the gain
  is concentrated on conflicting-gradient pairs (mean gain ≥ +3 pp
  there AND ≤ +0.5 pp on aligned pairs); (4) MMLU subsample drops
  ≤ 1 pp vs random order. The reviewer adds the missing controls for
  the record (round-robin task interleave, Sweeney's tournament
  order, PCGrad, Orthogonal-AdamW, and proxy fidelity ≥ 0.7), which
  a pass against random alone would not survive.
- **Files:** `discovery-agent/candidates-round6.md` (R6-3),
  `implementation-agent/top-idea-round6.md` (§3),
  `reviewer-agent/top-idea-round6-review-r3.md`.

---

## 4–15. Other round-6 discovery survivors — NOT adversarially reviewed, no score claimed

These survived discovery's quick check but were not put through the
full adversarial review, because the top three were killed first and
no candidate reached the 80 bar that would have stopped the review.
No novelty score is claimed for any of them; any of them may also have
prior art the quick check missed. One line each on why they were not
led with, from discovery's own quick check / ranking.

- **R6-1 Minimal-Pair Adjacency Ordering** — Ordering slice rank 1,
  the closest runner-up; the same minimal-pair contrast as R6-7 and
  R6-12 at the ordering locus (twin immediately follows its original
  as consecutive SGD steps); no LLM paper using adjacent minimal
  pairs as the SGD ordering rule, closest being contrastive learning
  (pairs in a loss, not a sequence) and R2-10 (the loss version,
  killed 39/100).
- **R6-2 Dependency-Topological Ordering** — Ordering slice rank 3;
  no LLM SFT paper imposing dependency-topological order; closest is
  the Implicit Curriculum Hypothesis, which documents the natural
  order without imposing it.
- **R6-4 Analogy-Anchored First-Occurrence Ordering** — Ordering
  slice rank 4; no direct hit, but the risk is that "similar first"
  collapses into a similarity-sorted curriculum.
- **R6-5 Manifold-Chain Ordering** — Ordering slice rank 5; no direct
  hit, but the blocked-practice literature predicts it should LOSE
  to random order on retention; kept only for the direction
  signature (forward vs reverse tour).
- **R6-6 Rebound Weighting** — Weighting slice rank 3; no exact match
  for rebound-magnitude weighting (weight only by how much an
  example's loss has risen above its own minimum); closest is Toneva
  et al. (2019) forgetting-count pruning, which is static and
  post-hoc.
- **R6-8 Gradient-Residual Weighting** — Weighting slice rank 5;
  NEAR-KILLED — greedy-DPP on normalised weight gradients
  (arXiv:2402.02318) is the same acquisition function as a subset
  rule; the surviving distinction is only online continuous
  weighting vs one-shot subset selection. It is also R6-3's
  ordering twin: the same gradient-diversity idea at the weighting
  locus.
- **R6-9 Reasoning-Pattern Inverse-Frequency Weighting** — Weighting
  slice rank 4; no exact match for the operation-sequence clustering
  key; closest is "Diversify and Conquer" (embedding clusters +
  reassessed weights) and the DPP diversity family.
- **R6-10 Evidence-Dispersion Weighting** — Weighting slice rank 2;
  no exact match for a span-count weight; closest are R2-5
  Citation-Gated Attention (killed 52/100, the architectural
  version) and R4-2 Decisive-Token Loss (same counterfactual-drop
  measurement, token-level loss weight).
- **R6-11 Atomic-Step Unfolding** — Transformation slice rank 2; no
  exact match for deleting the full chain and training only on
  per-step examples; closest are step-distill / Step-Aware LoRA
  (weights steps inside the full chain) and Structured Thoughts
  (reformats but keeps the full chain).
- **R6-13 Dual-Thread Interleaving** — Transformation slice rank 3;
  no exact match for within-sequence splicing of two unrelated
  problems; closest is Mayo et al. multitask interleaving, which
  alternates whole trials (ordering, not within-sequence splicing).
- **R6-14 Goal Re-statement Insertion** — Transformation slice rank 4;
  no exact training-data hit; closest is Re-Read prompting (Xu et
  al. 2023, inference-time prompt), with the risk that the effect
  reduces to repetition / longer context.
- **R6-15 Step Telescoping** — Transformation slice rank 5; CLOSE /
  likely killed — the CoT compression family (C3oT, R1-Compress
  arXiv:2505.16838, ReCoDe, Shorthand for Thought) occupies
  compressed traces, and the observable (fewer steps at matched
  accuracy) is identical.

## Verdict

**Round 6 found nothing to pursue. Best honest score 46/100 (R6-3),
then 44 (R6-7) and 42 (R6-12) — all far below the 80 bar.**

Do not implement any of the top three. Do not reword them to look
stronger — each was killed on its principle by named prior art, and
rewording cannot change that. The round-6 angle (the training-data
pipeline) failed in the way its own discovery file anticipated for
the weakest candidates: the data-augmentation literature of
2019–2021 already contains the operation (CAD's twins, Hosseini's
bundled layout, Teney's pre-existing pairs), the 2024–2025 literature
already contains the joint-answer training of it (Hüyük DPO+CCF),
and the gradient-geometry literature of 2019–2026 already contains
the ordering rule in its correct second-order form (Sweeney) and its
orthogonal-update form (PCGrad/OGD/Han). The minimal-pair family in
particular should not be counted as three ideas: R6-1, R6-7 and
R6-12 are one contrast at three loci.

## Standing across all rounds

Best honest score across rounds 1–6 remains **C3 Lookback Repair at
58/100 (round 1)**. Round 2's best was R2-2 at 54/100; the synthesis's
best was 43/100; round 3's best was R3-1 at 50/100; round 4's best was
R4-1 at 52/100; round 5's best was R5-1 at 47/100; round 6's best is
R6-3 at 46/100. Twenty-five candidates have now been adversarially
reviewed with real prior-art searches and all twenty-five are KILL:
C1 54, C2 47, C3 58; R2-2 54, R2-5 52, R2-1 51, R2-3 50, R2-4 47,
R2-7 41, R2-8 40, R2-6 40, R2-10 39, R2-9 36; R3-1 50, R3-2 43,
R3-3 42; R4-1 52, R4-3 46, R4-4 43; R5-1 47, R5-8 42, R5-11 39;
R6-3 46, R6-7 44, R6-12 42; plus the synthesis at 43 and C8 at 48 as
additional killed items. No candidate in any round has come within
22 points of the 80 bar.

The ICML/commit step for github.com/quocnh/2nd-idea.git still has
nothing to commit: no candidate in any round has passed.

# Full adversarial novelty review — R6-3 Gradient-Orthogonal Sequencing

Date: 2026-12-01
Reviewer: reviewer-agent
Candidate: R6-3 Gradient-Orthogonal Sequencing (ordering slice R6-O3)
Sources read: `discovery-agent/candidates-round6.md` (§R6-3),
`discovery-agent/candidates-round6-ordering.md` (§R6-O3),
`discovery-agent/candidates.md` (C1–C9),
`discovery-agent/candidates-round2.md` (R2-1–R2-10),
`discovery-agent/candidates-round3.md` (R3-1–R3-8),
`discovery-agent/candidates-round4.md` (R4-1–R4-10),
`discovery-agent/candidates-round5.md` (R5-1–R5-15),
`discovery-agent/synthesis-from-discovery.md`.

## 1. The candidate, restated exactly

Greedily build the training stream so each next example is the unused
example whose gradient (at the current weights, on a cheap proxy such as
the last-layer gradient) is maximally orthogonal — minimum absolute
cosine similarity — to the running average gradient of the recent window.
Same data, same loss, same model; only the sequence changes. Claimed
active ingredient: interference is a property of consecutive updates, so
separating conflicting updates with orthogonal ones prevents cancellation.

Test as specified: multi-task SFT mix (GSM8K + MATH-500 + CommonsenseQA +
code), Qwen2.5-1.5B LoRA r=16. Baselines: random order, greedy
maximum-similarity order, blocked-by-task order. Kill unless orthogonal
beats random by ≥2 pp mean accuracy AND beats the opposite
(similarity-greedy) order, AND the gain is concentrated on
conflicting-gradient task pairs (≥3 pp there, ≤0.5 pp on aligned pairs).

## 2. Prior-art searches performed (12 distinct queries, 2026-12-01)

1. gradient-based data ordering / sequencing training examples orthogonal gradients
2. "Commute Your Domains" Lie bracket training order NeurIPS 2024
3. gradient conflict interference multi-task learning PCGrad cosine similarity
4. LeDoux "Order Is The Message" arXiv:2603.25047 training order
5. LESS gradient-based data selection language models influence arXiv
6. curriculum learning Bengio 2009 self-paced learning data ordering difficulty
7. greedy DPP determinantal point process gradient diversity data selection arXiv:2402.02318
8. "When Do Curricula Work" ICLR 2021 random order beats curriculum
9. Orthogonal Optimizers orthogonal gradients streaming video CVPR 2025 decorrelate batches
10. gradient diversity batch construction ordering examples diverse gradients training
11. "Geometry of Sequential Learning" Lie-Bracket Prediction Transfer Order Sweeney arXiv
12. Orthogonal Gradient Descent continual learning Farajtabar 2019 project gradient orthogonal subspace

No search returned an exact paper stating R6-3's sentence ("greedy
per-example sequencing by minimum |cosine| to a running window-average
gradient"). That narrow negative is real and is credited below. But a
narrow negative is not novelty: the searches returned the mechanism
itself, its constructive ordering form, and its greedy diverse-selection
form, each published, bracketing R6-3 from three sides.

## 3. Closest prior art

### 3.1 The orthogonality quantity itself is PCGrad / OGD — published 2019–2020

- **PCGrad — Yu et al., "Gradient Surgery for Multi-Task Learning",
  NeurIPS 2020, arXiv:2001.06782.** Defines two gradients as
  *conflicting* iff they have negative cosine similarity — the exact
  conflict definition R6-3 uses to split task pairs — and removes the
  conflicting component by projecting each gradient onto the normal
  plane of the other, i.e. it *makes* consecutive task updates
  orthogonal. R6-3 seeks the same end state (orthogonal consecutive
  updates, no cancellation) by choosing the next example instead of
  projecting the gradient. Same geometric quantity, same goal, same
  predicted signature (gain concentrated on conflicting pairs, none on
  aligned pairs). The difference is the locus of the intervention
  (optimizer projection vs example choice), not the mechanism.
- **OGD — Farajtabar et al., "Orthogonal Gradient Descent for
  Continual Learning", arXiv:1910.07104, Oct 2019.** Projects the new
  task's gradient onto the subspace orthogonal to the span of previous
  tasks' gradients, so the update minimally disturbs what was learned.
  R6-3's "running average gradient of the recent window" is a crude
  one-dimensional version of OGD's span: orthogonal to the window mean
  instead of orthogonal to the span of past gradients. A weaker
  approximation of a published rule is not a new rule.

### 3.2 Consecutive-gradient orthogonality as an explicit training rule is Han et al., CVPR 2025

- **Han et al., "Learning from Streaming Video with Orthogonal
  Gradients", CVPR 2025, arXiv:2504.01961.** Motivated by exactly
  R6-3's premise — consecutive gradients are highly correlated, and
  that correlation harms learning — it updates from the orthogonal
  component of the current gradient relative to historical gradients
  ("learn from the orthogonal components of the gradients", "decorrelate
  batches by utilising orthogonal gradients"), as Orthogonal-SGD /
  Orthogonal-AdamW, and beats AdamW on all three sequential-learning
  scenarios. This is R6-3's mechanism with the locus moved one step:
  Han orthogonalises the *update*; R6-3 orthogonalises the *choice of
  next example* so the unmodified update happens to be orthogonal.
  The reviewer standard from rounds 1–2 (synthesis §1 point 3) is that
  a locus change alone is not a mechanism. R6-3 fails that standard
  against Han in the same way R2-3 failed probe → causal use and R2-5
  failed soft steering → hard mask.

### 3.3 A constructive gradient-geometry ordering rule already exists: Sweeney, June 2026

- **Sweeney, "The Geometry of Sequential Learning: Lie-Bracket
  Prediction of Transfer Order", arXiv:2606.24993, June 2026.** This
  directly falsifies the discovery's central claim that "no
  constructive rule" exists for the ordering channel. Sweeney derives
  the pairwise order effect from the Lie-bracket commutator of
  gradient update fields, b_AB = H_B·g_A − H_A·g_B, turns it into a
  *Lie-Bracket Tournament* (Borda/row-sum scores from one
  Hessian-vector product per source, O(N log N) sort), and reports
  98.1%/98.9% pairwise accuracy at k=1 for instruction-SFT/DPO,
  recovery of the best of all 3! schedules in 87.5% of trials, and
  99th-percentile ranking of 85 Stack domains and 56 MMLU subjects.
  That is a constructive, gradient-geometry-based ordering rule for
  LLM SFT/DPO, evaluated on the same kind of task R6-3 proposes.
- **Rukhovich et al., "Commute Your Domains", NeurIPS 2024 workshop
  (Mathematics of Modern Machine Learning).** Lie-bracket analysis of
  two-domain order, validated on bilingual LLM pretraining, plus
  guidance on adjusting domain weights at each step of the trajectory.
  A diagnostic with a steering prescription, not a purely passive
  diagnostic as the quick-check characterised it.
- The decisive point: the order effect R6-3 invokes is, by its own
  citation (LeDoux), a *second-order* effect — Hessian-gradient
  entanglement between consecutive steps, θ_AB − θ_BA =
  η²(H_B·g_A − H_A·g_B) + O(η³). R6-3's rule uses only a *first-order*
  quantity, cosine similarity of gradients. First-order orthogonality
  does not control the bracket: two gradients can be exactly
  orthogonal yet have a large bracket (large H_B·g_A − H_A·g_B), and
  two aligned gradients can have a zero bracket. R6-3 therefore
  targets the wrong quantity for the channel it claims to steer, while
  Sweeney targets the right one. R6-3 is a strictly weaker, cheaper
  approximation to Sweeney's rule, not a distinct mechanism.

### 3.4 Greedy diverse-gradient selection is BADGE and greedy-DPP — the same acquisition function

- **BADGE — Ash et al., "Deep Batch Active Learning by Diverse,
  Uncertain Gradient Lower Bounds", arXiv:1906.03671 (2019).** Builds
  batches by k-means++ over *last-layer gradient embeddings* so the
  selected examples' gradients span diverse directions — the same cheap
  proxy (last-layer gradient) R6-3 proposes, the same greedy
  diversity-over-gradients construction, applied to batch composition
  rather than to a global sequence. Batch composition vs global
  sequence is a scope change, not a new acquisition function.
- **Wang et al., "Diversity Measurement and Subset Selection for
  Instruction Tuning Datasets", arXiv:2402.02318 (Feb 2024).** Greedy
  DPP (MAP inference) on normalised weight gradients to select a
  diverse subset for LLM instruction tuning. The discovery file itself
  flags this as the near-kill of R6-8 Gradient-Residual Weighting in
  this same round ("the same acquisition function as a subset rule").
  R6-3 is that same acquisition function once more, at the ordering
  locus: maximise the gradient diversity of what comes next, given
  what has already been drawn. R6-3 and R6-8 are the same
  gradient-orthogonality/diversity idea filed twice in one round
  (weighting vs ordering). If R6-8 is near-killed by greedy-DPP, R6-3
  cannot be independently novel — the two would stand or fall together,
  and they fall together.
- **Ochieng, "Diversity Is All You Need for Contrastive Learning",
  NeurIPS 2025, arXiv:2510.05767.** Spectrum-aware greedy batch
  builder maximising gradient/diversity gain; Greedy-64 cuts
  time-to-target by 15% vs random. Further evidence that greedy
  diversity-ordered batch construction is an occupied family.
- **LESS — Xia et al., arXiv:2402.04333, Feb 2024.** Gradient-similarity
  selection for instruction tuning (LoRA + random-projection gradient
  datastore, select by similarity to a target). Correctly distinguished
  by the discovery: LESS changes *content*, not order, and selects by
  *similarity* (align with target) where R6-3 selects by
  *orthogonality* (differ from the recent window). LESS is the weakest
  neighbour here — but it establishes that per-example gradient
  features, LoRA gradient datastores, and gradient-similarity ranking
  are standard machinery, so R6-3's implementation carries no novelty
  either.

### 3.5 The curriculum baseline literature points against the payoff

- **Bengio et al., ICML 2009; Kumar et al., self-paced learning, 2010.**
  Ordering by a per-example model-derived score is the founding
  curriculum family. R6-3 replaces the score (difficulty/loss) with
  gradient orthogonality — a new scoring function inside an old
  framework, i.e. a curriculum variant, not a new principle.
- **Wu, Dyer & Neyshabur, "When Do Curricula Work?", ICLR 2021,
  arXiv:2012.03107.** Over thousands of orderings, randomly ordered
  samples perform as well or better than curricula and anti-curricula
  on standard benchmarks; gains appear only under limited training-time
  budgets or noisy data. R6-3 must beat random, not just another
  curriculum — its test does demand that, to its credit — but the prior
  is that a scoring-function swap inside curriculum learning does not
  move standard-benchmark accuracy.
- **LeDoux, "The Order Is The Message", arXiv:2603.25047, Mar 2026.**
  Proves the ordering channel exists via Hessian-gradient entanglement
  (ordering-dependent component ≈85% of each epoch's cumulative
  gradient norm) and shows fixed orderings can beat IID by orders of
  magnitude on modular arithmetic — but proposes no rule. Correctly
  cited as motivation, not prior art for the rule. However, LeDoux's
  mechanism (second-order entanglement) is precisely what R6-3's
  first-order rule cannot see (§3.3), so LeDoux supports the *channel*
  while undermining the *rule*.

## 4. The decisive kill argument

R6-3 is a constructive re-expression of three published things, not a
new mechanism:

1. **The quantity** (make consecutive updates orthogonal to avoid
   interference) is PCGrad (2020) and OGD (2019), and in consecutive-
   gradient form is Han et al.'s Orthogonal Optimizers (CVPR 2025).
2. **The ordering** (a constructive gradient-geometry rule that
   chooses the sequence) is Sweeney's Lie-Bracket Tournament
   (June 2026), which uses the correct second-order quantity while
   R6-3 uses a first-order proxy for it.
3. **The greedy construction** (pick the next example by gradient
   diversity against what is already drawn, on last-layer gradients)
   is BADGE (2019) and greedy-DPP on weight gradients (2024).

No leg of R6-3 is new; the combination of the three legs is the
combination failure the brief excludes ("a combination is an automatic
fail"), and each leg's locus change (projection → example choice,
batch → sequence, subset → order) is exactly the locus-change failure
mode that killed R2-2, R2-3, R2-4, R2-5, R2-6 and C8's neighbours in
rounds 1–2. The candidate's own signed prediction (orthogonal >
random > similar) is already the prediction of PCGrad/OGD/Han: if it
comes out true, it confirms those papers, it does not distinguish
R6-3 from them. A pass on the stated test would therefore be
uninterpretable as evidence for R6-3's novelty.

## 5. The proxy problem — a second, independent kill strand

Even taken on its own terms, the rule as specified is not what it
claims to be:

- **Last-layer gradient ≠ update direction.** In LoRA r=16 SFT the
  trainable parameters are low-rank adapters across layers; the
  last-layer gradient is not the applied update. The last-layer
  gradient is (error signal) ⊗ (final hidden state), so its cosine
  similarity is dominated by hidden-state similarity and by overlap
  in the label tokens, not by the direction of the full-model update.
  Two examples can have near-orthogonal last-layer gradients and
  near-identical full gradients, and vice versa. The rule would be
  steering by a correlate of representation similarity, i.e. a
  similarity-sorted curriculum in disguise — the same collapse risk
  flagged for R6-O4.
- **High-dimensional near-orthogonality.** In a gradient space of
  dimension d, random vectors have |cos| ~ 1/√d — already near zero.
  Minimum-|cos| selection over a large unused pool will therefore
  mostly select noise/outliers and near-duplicates of the random
  baseline, not meaningful conflict avoidance. The task-pair conflict
  signal R6-3 needs is swamped by this concentration effect, and the
  discovery gives no argument (no effective-dimension or
  signal-to-noise calculation) that the signal survives it.
- **Staleness / cost.** Gradients are "at the current weights", but
  weights move every step. Either gradients are recomputed for every
  unused example at every step — O(N²) gradient evaluations, infeasible
  at SFT scale and unbudgeted in the test plan — or they are stale,
  in which case the rule is ordering by yesterday's geometry, not by
  the consecutive-update interference it claims to control. The
  candidate does not specify which, so the test as specified cannot be
  run as specified.
- **Adam washes the window out.** Adam's momentum is itself a running
  average of past gradients and its per-coordinate normalisation
  rescales directions. The "running average gradient of the recent
  window" that R6-3 orthogonalises against is approximately what
  Adam's first moment already smooths over; an ordering rule that
  fights the optimizer's own averaging has no demonstrated headroom
  over simply letting Adam do it.

Any one of these would downgrade the mechanism score; together they
mean that even a positive experimental result could not be attributed
to "orthogonal sequencing" rather than to representation-similarity
sorting, outlier selection, or noise.

## 6. Confusion check against other rounds (as instructed)

- **R6-8 Gradient-Residual Weighting (this round):** same
  gradient-orthogonality/diversity idea as a weighting rule
  (w_i ∝ ‖g_i − proj_S(g_i)‖). R6-3 is its ordering twin. The
  near-kill of R6-8 by greedy-DPP (arXiv:2402.02318) applies to R6-3
  with equal force. Not confused with R6-8, but not independent of it.
- **R2-10 / R6-1 / R6-7 / R6-12 (minimal-pair family):** no overlap;
  R6-3 uses no pairs, twins, or contrast.
- **R2-8 Backward Credit Diffusion (killed 40/100 by AttnSR):**
  different direction (backward credit vs forward ordering) and
  different quantity (attention-diffused reward vs gradient cosine).
  Not re-proposed.
- **R4-2 Decisive-Token Loss / R4-3 IG Loss:** token-level loss
  weighting by causal influence; R6-3 weights nothing and changes no
  loss. Distinct locus, but the same "gradient/influence as a
  per-example score" family — further evidence the score family is
  crowded.
- **C4 Sign-Flip Freezing / C2 Gradient-Space Debate:** gradient-sign
  and gradient-agreement ideas, but neither orders examples by
  gradient orthogonality. Named so the distinction is on record; they
  do not save R6-3, they add to the density of gradient-geometry
  mechanisms already published.
- **Bengio 2009 / self-paced learning:** R6-3 is a curriculum variant
  with a gradient score (§3.5), not a break from the curriculum
  framework.

## 7. Scores — 5×20 rubric, pass ≥ 80

| Criterion (20 pts) | Score | Reason |
|---|---|---|
| (1) Mechanism novelty | 5 | No new principle. The orthogonality quantity is PCGrad/OGD; consecutive-gradient orthogonality is Han et al. 2025; the ordering form is Sweeney's Lie-bracket tournament, which uses the correct second-order quantity. What is new is only the sentence combining them at the ordering locus. |
| (2) No prior art | 4 | No paper states R6-3's exact sentence — worth 4 points, not 20. Sweeney (June 2026) is a constructive gradient-geometry ordering rule; Han (CVPR 2025), PCGrad (2020), OGD (2019), BADGE (2019), greedy-DPP (2024) jointly occupy every leg. The "no constructive rule" claim in the quick-check is false after Sweeney. |
| (3) Trivial baseline cannot tie | 6 | Random order already yields near-orthogonal consecutive gradients in high dimensions; round-robin task interleaving achieves the same conflict separation for free; Adam momentum smooths the window R6-3 targets. The signed prediction vs similarity-greedy is a genuine discriminator, which saves this from a lower score — but the most likely outcome is a tie with random / round-robin within LoRA seed noise, as Wu et al. (ICLR 2021) predict for curricula on standard benchmarks. |
| (4) Testable on public data | 17 | GSM8K + MATH-500 + CommonsenseQA + code, Qwen2.5-1.5B LoRA r=16, clear baselines and thresholds. −3 because the per-step gradient recomputation cost is unbudgeted and the stale-vs-fresh gradient choice is unspecified, so the test cannot be run as specified without an additional decision that changes the rule. |
| (5) Falsifiable | 14 | Sharp signed prediction plus the concentration condition (≥3 pp on conflicting pairs, ≤0.5 pp on aligned pairs) is genuinely falsifiable. −6 because a pass would not distinguish R6-3 from PCGrad/OGD/Han/Sweeney — the test has no head-to-head against any of them, so a positive result is uninterpretable as novelty evidence. |
| **Total** | **46 / 100** | **KILL. Below 80; below the best honest score across all rounds (C3 Lookback Repair, 58/100).** |

Combination check: R6-3 is gradient-orthogonality (PCGrad/OGD/Han)
+ curriculum ordering (Bengio/SPL) + greedy diverse-gradient
selection (BADGE/DPP), assembled by locus change. Under the brief's
rule a combination is an automatic fail; the 46/100 above is
consistent with that — the score is given on the rubric, and the
combination finding independently requires KILL.

## 8. What would change the verdict

The verdict would change only if the candidate were restated around a
quantity none of the cited papers controls, with a test that isolates
it. Concretely, all of the following would be needed — any one alone
is insufficient:

1. **A second-order rule, not a first-order one.** Replace minimum
   |cosine| with a per-example Lie-bracket score (H_window·g_i −
   H_i·g_window, projected on the target gradient, per Sweeney's
   primitive) and show, analytically or empirically, a case where
   cosine-orthogonality fails and bracket-ordering succeeds. That
   would be a new rule; the current rule is Sweeney's rule with the
   Hessian deleted.
2. **Head-to-head against the actual neighbours, not just random.**
   Beat Sweeney's tournament order, PCGrad, and Orthogonal-AdamW on
   the same data — not just random / similarity-greedy / blocked. If
   ordering adds nothing over orthogonalising the update, the ordering
   is not a mechanism.
3. **Proxy validation.** Show the last-layer-gradient cosine correlates
   ≥0.7 with the full-LoRA-gradient cosine on the actual mix, and that
   the rule's picks differ from representation-similarity sorting.
   Without this, the rule is not what it claims to be.
4. **A non-curriculum payoff.** Show the gain survives Adam (not just
   SGD) and survives round-robin task interleaving, and exceeds LoRA
   seed noise across ≥3 seeds. Otherwise the result is a curriculum
   tie of the kind Wu et al. document.

Note what would *not* change the verdict: a larger ‖gain‖ vs random
alone; a different proxy (e.g. random-projection gradients, as in
LESS); a different window length; or rewording "orthogonal to the
window average" as "orthogonal to the span" — the last of those is
literally OGD.

## 9. Test plan with kill threshold (as specified, plus the missing controls)

As specified by the candidate, with the controls §8 requires added —
without them a pass is uninterpretable:

- **Data / model:** GSM8K + MATH-500 + CommonsenseQA + code slice;
  Qwen2.5-1.5B LoRA r=16; ≥3 seeds; report mean ± seed std.
- **Conditions:** (a) R6-3 orthogonal order; (b) random order;
  (c) greedy maximum-similarity order; (d) blocked-by-task order;
  (e) **round-robin task interleave** (the free trivial baseline);
  (f) **Sweeney Lie-bracket tournament order**; (g) **PCGrad**;
  (h) **Orthogonal-AdamW** (Han et al.). All at matched examples seen.
- **Measurements:** per-task accuracy; per-task-pair accuracy split by
  measured gradient conflict (negative vs positive cosine, computed on
  full LoRA gradients, not the proxy); proxy-fidelity check (correlation
  between last-layer cosine and full-gradient cosine); position-
  predictability check (label not predictable from sequence position,
  per the LeDoux side-channel warning in the ordering slice).
- **Kill threshold (all must hold, else KILL):** orthogonal beats
  random by ≥2 pp mean accuracy AND beats similarity-greedy AND beats
  round-robin AND beats Sweeney's order AND beats PCGrad /
  Orthogonal-AdamW, AND gain is ≥3 pp on conflicting-gradient pairs
  with ≤0.5 pp on aligned pairs, AND proxy fidelity ≥0.7. If any
  condition fails — in particular if the gain appears on aligned pairs
  too, or the proxy fidelity fails — the mechanism as claimed is dead,
  whatever the headline number.
- **Expected outcome on the evidence above:** tie with random /
  round-robin within seed noise, or a small gain fully matched by
  PCGrad / Orthogonal-AdamW / Sweeney's order — i.e. KILL under this
  threshold.

## 10. Verdict

**KILL — 46/100.** Orthogonality-as-a-sequencing-rule is a constructive
re-expression of the Lie-bracket diagnostic / gradient-based selection
family, not a new mechanism: the orthogonality quantity is PCGrad/OGD/
Han et al., the constructive ordering rule is Sweeney's Lie-bracket
tournament (which uses the correct second-order quantity R6-3's
first-order cosine cannot see), and the greedy diverse-gradient
construction on last-layer gradients is BADGE / greedy-DPP — the same
acquisition function that near-kills its twin R6-8 in this round. The
cheap last-layer proxy is, in addition, not the update direction it
claims to steer. Do not implement, reword, or re-propose R6-3, and do
not run the stated test without the §9 controls: a pass against random
alone would not establish anything the cited papers have not already
established.

## References (all verified by search, 2026-12-01)

- Yu et al., "Gradient Surgery for Multi-Task Learning" (PCGrad),
  NeurIPS 2020, arXiv:2001.06782.
- Farajtabar et al., "Orthogonal Gradient Descent for Continual
  Learning", arXiv:1910.07104, Oct 2019.
- Han et al., "Learning from Streaming Video with Orthogonal
  Gradients", CVPR 2025, arXiv:2504.01961.
- Sweeney, "The Geometry of Sequential Learning: Lie-Bracket
  Prediction of Transfer Order", arXiv:2606.24993, June 2026.
- Rukhovich, Podolskiy & Piontkovskaya, "Commute Your Domains:
  Trajectory Optimality Criterion for Multi-Domain Learning",
  NeurIPS 2024 workshop (Mathematics of Modern Machine Learning).
- LeDoux, "The Order Is The Message", arXiv:2603.25047, Mar 2026.
- Ash et al., "Deep Batch Active Learning by Diverse, Uncertain
  Gradient Lower Bounds" (BADGE), arXiv:1906.03671, 2019.
- Wang et al., "Diversity Measurement and Subset Selection for
  Instruction Tuning Datasets" (greedy DPP on weight gradients),
  arXiv:2402.02318, Feb 2024.
- Xia et al., "LESS: Selecting Influential Data for Targeted
  Instruction Tuning", arXiv:2402.04333, Feb 2024.
- Ochieng, "Diversity Is All You Need for Contrastive Learning",
  NeurIPS 2025, arXiv:2510.05767.
- Bengio et al., "Curriculum Learning", ICML 2009; Kumar, Packer &
  Koller, "Self-Paced Learning for Latent Variable Models", NeurIPS
  2010.
- Wu, Dyer & Neyshabur, "When Do Curricula Work?", ICLR 2021,
  arXiv:2012.03107.

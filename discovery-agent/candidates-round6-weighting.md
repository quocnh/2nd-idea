# Discovery — round 6 fundamental LLM candidates, weighting slice

Date: 2026-12-01
Agent: discovery-agent (round 6, weighting slice)
Brief: a NEW generation angle, never used before — the TRAINING DATA
pipeline. One single mechanism inside data curation / ordering /
weighting that changes what the model can LEARN, not the architecture,
not decoding, not the loss. This slice is DATA WEIGHTING / SELECTION
only: which examples count and how much.

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/
  fusion of existing ideas. A combination claim (A+B+C) does not count
  even if that exact triple is unpublished.
- The mechanism must live in how training data is selected, ordered,
  weighted, or transformed before it reaches the model. Each candidate
  below is ONE rule that assigns a weight or an include/exclude decision
  to each example, from a property of the data or of the model's current
  state. The weighting itself is the mechanism.
- Do NOT re-propose any killed idea in any form. In particular: no
  per-token loss weighting (round 4 territory — R4-2, R4-3, and round-1
  D8); no quality-score filtering that is just data cleaning.
- Do NOT propose a new dataset, and do NOT propose a combination
  (e.g. weighting + ordering + loss).
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~12 weighting rules was generated, then
ruthlessly filtered. 5 survive below. 5 are listed as DROPPED with the
reason. Sanity checks were quick web searches only (browser.search,
2026-12-01), not a full adversarial review — that is the
reviewer-agent's job. Where a search found close prior art, it is named
honestly. Absence from a quick search is NOT a claim of proven novelty.
No novelty score is claimed here.

Round 1–5 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/candidates-round5.md` (R5-1–R5-15)
- `discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
  Channel 43/100 KILL)

## Implementation note, stated once for the whole slice

In every candidate below, the weight is applied as a SAMPLING weight
in the data loader — example i is drawn with probability proportional
to w_i, and the loss on each drawn example is unweighted — not as a
multiplier inside the loss. The rule (what w depends on) is the
claimed mechanism, not the implementation. Honest caveat, stated in
advance because it bears on the whole slice: under SGD with
replacement, sampling-weighting and loss-weighting are equal in
expectation, so a reviewer may judge any of these as "a loss-weighting
rule expressed as a sampling rule". The defence, such as it is, is
that the rules below depend on quantities no loss-weighting rule in
rounds 1–5 used (loss *rebound*, twin *presence*, gradient *residual*,
reasoning-*operation* frequency, evidence *dispersion*) — but if the
reviewer holds that the sampling/loss equivalence collapses the
distinction, the whole slice falls together, and that verdict should
be recorded rather than argued around. The same caveat applies in the
other direction: a rule that can only be computed from the data
pipeline's view of the whole dataset (twin presence, pattern
frequency) cannot be expressed as a per-example loss weight without
first computing exactly that pipeline quantity.

---

## Survivors (5)

### R6-W1 — Rebound Weighting: weight by the loss rebound after an example's own minimum — dynamic weighting / retention
- **Weighting rule (one sentence):** At each epoch, example i's sampling
  weight is w_i(t) = max(0, L_i(t) − min_{s<t} L_i(s)), the amount its
  loss has *risen* above the lowest loss it ever reached — zero if its
  loss is still falling monotonically, zero if it was never learned,
  positive only for examples the model learned and then started to
  forget.
- **What capability it changes, and why weighting (not content, not
  loss, not ordering) is the active ingredient:** Retention of
  already-learned knowledge during continued training. The active
  ingredient is the *trajectory* property (learned-then-forgotten),
  which no static property of the example can express: a hard example
  (high loss, never learned) and a forgotten example (low loss once,
  high now) have the same current loss but opposite weights under this
  rule, so the model spends its sampling budget re-consolidating
  exactly the knowledge that is slipping, rather than grinding on
  examples it never learned (which are often noise) or re-drilling
  examples it still knows. Ordering cannot do this — the rule does not
  say *when* an example appears, only *how often*, and the weight
  itself moves as the model's state moves.
- **Distinct prediction:** On a long SFT run, rebound-weighted training
  should retain accuracy on early-task held-out slices (the
  learned-then-forgotten slice) better than both uniform sampling and
  static loss-weighted sampling, while its gain on the never-learned
  slice should be zero or negative — a dissociation no static
  hard-example rule can produce, because static rules upweight the
  never-learned slice most. And causally: the weight of an example
  should predict its *future* loss rise (it rebounds again if left
  unweighted), not its current loss.
- **Test:** Dataset: GSM8K (SFT) followed by MATH-500 as the second
  phase, with GSM8K held-out accuracy as the retention measure +
  MMLU as a generalisation control. Model: Qwen2.5-7B-Instruct, LoRA
  r=16, rebound-weighted sampling vs uniform sampling vs static
  loss-weighted sampling (weight ∝ current loss) at matched total
  examples seen. Kill unless GSM8K retention after the MATH phase is
  ≥ +3 pp over the best baseline AND accuracy on the never-learned
  slice does not improve (≤ +1 pp), with no MMLU drop > 1 pp.
- **Quick-check:** No exact match found for *rebound-magnitude*
  weighting. Closest, named honestly: (i) Toneva et al. (ICLR 2019,
  arXiv:1812.05159) define a forgetting *event* (correct → incorrect)
  and prune by forgetting *count* — a static, discrete, post-hoc
  pruning score from a prior run, not a continuous, online,
  within-training weight, and its use is to *remove* unforgettable
  examples, not to upweight rebounding ones; (ii) Yaghoobzadeh et al.
  (arXiv:1911.03861), "Increasing Robustness to Spurious Correlations
  using Forgettable Examples" — identify forgettable examples in a
  prior run and train *more* on them, which is the closest in spirit,
  but again a static subset identified beforehand (forgettable =
  forgotten at least once OR never learned — the two cases this rule
  separates), not a dynamic weight that tracks the rebound as it
  happens; (iii) Sanyal, "Upweighting Easy Samples in Fine-Tuning
  Mitigates Forgetting" — upweights *easy* (low-loss) samples, the
  opposite direction, to limit drift; (iv) the general dynamic-weighting
  umbrella: "LLM Data Selection and Utilization via Dynamic Bi-level
  Optimization" (DWM, arXiv:2507.16178, ICML 2025) learns sample
  weights inside training via a bi-level loop on validation
  performance — a *learned* weighting model, not a closed-form rule
  from the loss trajectory, and its weights are a function of the batch
  and the validation objective, not of an example's own history.
  Reviewer must judge whether "rebound magnitude, online" differs
  enough from "forgetting count, post-hoc" and from "learned DWM
  weights" to be a new mechanism.

### R6-W2 — Twin-Completeness Selection: an example counts only if its minimal-pair twin is also in the data — selection / spurious-correlation
- **Weighting rule (one sentence):** Example i is included with weight
  1 if the dataset also contains a minimal-pair twin — an example
  differing from i in exactly one decision-relevant span and carrying
  a different label — and with weight ε ≈ 0 otherwise, so only
  contrast-complete examples teach, and unpaired examples (however
  high-quality) do not.
- **What capability it changes, and why weighting (not content, not
  loss, not ordering) is the active ingredient:** Learning the
  decision boundary instead of a spurious correlate. The active
  ingredient is a *relational* property of the dataset — twin
  presence — not a property of the example alone: no quality score,
  loss, or ordering of example i can express whether its twin exists,
  and the weight changes what the model can learn (the contrast
  between i and its twin is the only signal that separates the
  decision-relevant span from everything else i shares with its twin)
  without changing any example's content, without creating any new
  data, and without touching the loss. Content is held fixed; the
  selection is the intervention.
- **Distinct prediction:** On minimal-pair held-out tests (same context,
  flipped premise), the twin-selected model should beat a uniform
  baseline by a large margin while *tying* it on ordinary held-out
  accuracy — and the gain should be concentrated on exactly the
  decision-relevant spans that the twins vary, with no gain on spans
  the twins never vary; and causally, deleting one twin of a pair
  from training should hurt accuracy on that pair's held-out
  analogues far more than deleting an unpaired example.
- **Test:** Dataset: SNLI / MNLI (premise–hypothesis pairs; twins are
  pairs differing by one premise token with a different label) +
  HANS (diagnostic, spurious-correlation slice) as the OOD test.
  Model: Qwen2.5-7B-Instruct, LoRA, twin-complete selection vs
  uniform sampling vs quality-filtered sampling at matched total
  examples seen. Kill unless HANS accuracy improves ≥ +5 pp over the
  best baseline AND ordinary MNLI matched accuracy drops ≤ 1 pp.
- **Quick-check:** No paper found that *selects by pre-existing twin
  presence*. Closest, named honestly, and it is close in spirit:
  (i) Kaushik et al. (2019), "Learning the Difference that Makes a
  Difference with Counterfactually-Augmented Data" — *creates* twins
  by human minimal edits that flip the label, then trains on original
  + revised data; Joshi & He (2022) show the OOD gains are mixed and
  CAD can exacerbate spurious correlations. The distinction claimed
  is selection vs creation: this rule creates nothing, adds no data,
  and spends its budget only where the data already contains the
  contrast; (ii) CPA, "Counterfactual Pairwise Augmentation"
  (arXiv:2610.41149, 2026) — synthesises a counterfactual response
  per item and trains jointly on pointwise + pairwise data, again
  creation + a new pairwise loss, not selection; (iii) R2-10
  (intervention-consistency training, killed at 39/100) is the
  *loss* version of the same contrast idea, and R5-7 is the
  contrastive-abstention version — the reviewer must judge whether
  "the same contrast, as a data-selection rule" is a new mechanism
  or a locus change of the kind earlier reviewers killed. Ranked
  first only because the rule is relational (no per-example score
  can express it) and creates nothing.

### R6-W3 — Gradient-Residual Weighting: weight by the part of an example's gradient no other selected example already provides — dynamic weighting / diversity
- **Weighting rule (one sentence):** As training proceeds, example i's
  sampling weight is the norm of its (low-rank projected) gradient
  after projecting out the span of the gradients of the examples
  already drawn in the current epoch — w_i ∝ ‖g_i − proj_S(g_i)‖,
  where S is that span — so an example counts in proportion to the
  *new* update direction it contributes, and an example whose
  gradient is already covered counts for (nearly) nothing, however
  high its loss or quality.
- **What capability it changes, and why weighting (not content, not
  loss, not ordering) is the active ingredient:** Coverage of the
  update-direction space. The active ingredient is again relational:
  the weight depends on the example *in the context of the other
  examples already drawn*, not on the example alone — the same example
  has high weight early in an epoch (its direction is new) and low
  weight late (its direction is covered), with identical content,
  identical loss, and identical position in any ordering. A loss
  change cannot express this, because the loss sees one example at a
  time; only the data pipeline, which sees the whole drawn set, can
  compute the residual.
- **Distinct prediction:** At a fixed budget of examples seen,
  residual-weighted training should beat uniform and loss-weighted
  training specifically on held-out tasks whose required update
  direction is *rare* in the pool (the gain concentrates on rare
  directions), while tying them on tasks whose direction is dominant
  — and the effective rank of the accumulated update should be
  higher than uniform's at matched steps, a signature no per-example
  score can produce.
- **Test:** Dataset: MetaMathQA (SFT pool with diverse reasoning
  directions) + GSM8K + MATH-500 held-out, split by the rarity of
  each test item's gradient direction in the pool. Model:
  Qwen2.5-1.5B, LoRA, residual-weighted sampling vs uniform vs
  loss-weighted sampling at matched examples seen. Kill unless the
  rare-direction slice improves ≥ +3 pp over the best baseline AND
  the dominant-direction slice drops ≤ 1 pp.
- **Quick-check:** NEAR-KILLED, named honestly. "Diversity
  Measurement and Subset Selection for Instruction Tuning Datasets"
  (arXiv:2402.02318) uses determinantal point processes (DPP) on
  *normalised weight gradients* (radial-basis kernel) to select a
  diverse subset — that is gradient-diversity selection, published,
  and the residual norm is the greedy-DPP acquisition function in
  all but name. Also "Selection of LLM Fine-Tuning Data based on
  Orthogonal Rules" (Li et al., arXiv:2410.04715) applies DPP to
  rule-score orthogonality. The surviving distinction claimed is
  narrow: continuous, *online, within-training* weighting (the
  residual is recomputed as the epoch proceeds, and the weight is a
  sampling probability, not an include/exclude subset decision) vs
  one-shot *subset* selection before training. That is a locus/form
  change of exactly the kind earlier reviewers killed (R2-3, R2-4,
  R4-3). Kept only because the online-residual form makes a
  distinct prediction (weight of the same example falls within an
  epoch) that subset DPP cannot make; ranked low for that reason.

### R6-W4 — Reasoning-Pattern Inverse-Frequency Weighting: weight by the rarity of the example's reasoning-operation sequence, not its topic — selection / composition
- **Weighting rule (one sentence):** Each training example's reasoning
  trace is reduced to its sequence of operations (e.g. retrieve →
  subtract → compare), examples are clustered by that operation
  sequence, and example i's sampling weight is w_i = 1 / freq(cluster
  of i), so a rare reasoning pattern counts as much as the dominant
  pattern, however few examples exhibit it.
- **What capability it changes, and why weighting (not content, not
  loss, not ordering) is the active ingredient:** Compositional
  reasoning on rare operation combinations. The active ingredient is
  the *clustering key*: the weight flattens the distribution over
  reasoning *operations*, not over topics, tokens, or labels — two
  examples about the same topic with different operation sequences
  get different weights, and two examples about different topics with
  the same operation sequence get the same weight. No content change
  (the traces are untouched), no loss change (the same CE is computed
  on whatever is drawn), and no ordering (the weight is a frequency,
  not a sequence) can express "flatten the operation distribution",
  because only the data pipeline can count operations across the
  whole pool.
- **Distinct prediction:** Accuracy should improve specifically on
  held-out problems whose operation sequence is rare in the pool
  (the gain grows as the sequence's training frequency falls),
  while accuracy on problems using the dominant operation sequence
  should be unchanged — and the gain should *not* track topic
  rarity: a rare-topic problem using a common operation sequence
  should gain nothing, a falsifiable dissociation from
  topic-diversity weighting.
- **Test:** Dataset: GSM8K + MATH-500, with operation sequences
  extracted from gold traces (arithmetic-operation tags) and test
  items split by operation-sequence frequency in the training pool.
  Model: Qwen2.5-7B-Instruct, LoRA, operation-frequency-weighted
  sampling vs uniform vs topic-cluster-weighted sampling (k-means on
  embeddings, same budget) at matched examples seen. Kill unless the
  rarest-quartile operation slice improves ≥ +4 pp over the best
  baseline AND the dominant-operation slice drops ≤ 1 pp AND the
  rare-topic/common-operation control slice improves ≤ +1 pp.
- **Quick-check:** No exact match found for weighting by
  *reasoning-operation* frequency. Closest, named honestly:
  (i) "Diversify and Conquer" (Yu et al., arXiv:2409.11378) —
  k-means clustering of instruction data with iterative resampling
  and per-cluster sampling weights reassessed each iteration; the
  clusters there are *embedding* clusters (topic/semantic), and the
  weights are reassessed from early training signals, not from
  operation frequency — the distinction is the clustering key
  (operation sequence vs embedding) and the weight's source
  (count vs training signal); (ii) the DPP diversity family
  (R6-W3's neighbours) — diversity over embeddings/gradients, not
  over operation sequences; (iii) DoReMi / RegMix (domain-mixture
  weights) — weights over *domains*, not over reasoning patterns
  within a domain. Reviewer must judge whether "same
  inverse-frequency idea, different clustering key" is a new
  mechanism or a re-keying of cluster-based sampling.

### R6-W5 — Evidence-Dispersion Weighting: weight by how many distinct context spans the answer depends on — selection / multi-hop
- **Weighting rule (one sentence):** For each example, the number of
  distinct context spans the answer causally depends on is measured
  by leave-one-span-out answer-probability drop (a span counts if
  removing it drops the correct answer's log-probability by more
  than a threshold), and example i's sampling weight is w_i ∝ that
  count — multi-span examples count most, single-span examples count
  least.
- **What capability it changes, and why weighting (not content, not
  loss, not ordering) is the active ingredient:** Multi-evidence
  composition — the ability to combine several pieces of evidence
  rather than answer from one decisive span. The active ingredient
  is the *dispersion* property: a single-span example and a
  four-span example can have identical loss, identical quality, and
  identical length, yet this rule weights them 1:4, so the effective
  training distribution shifts toward examples that *require*
  composition, and the model cannot learn the composition skill
  from single-span examples no matter how the loss is shaped —
  the skill is absent from the data it sees, not from the objective.
  Ordering cannot do this either: presenting single-span examples
  first and multi-span examples later still teaches the same
  mixture, only in a different order.
- **Distinct prediction:** Accuracy should improve specifically on
  held-out questions requiring 3+ evidence spans (the gain grows
  with the required span count), while accuracy on single-span
  questions should be unchanged — and the gain should *not* track
  context length: a long-context single-span question should gain
  nothing, a falsifiable dissociation from length-based weighting.
- **Test:** Dataset: HotpotQA + MuSiQue (multi-hop QA, evidence spans
  annotated) + SQuAD (single-span control), with test items split by
  annotated supporting-fact count. Model: Qwen2.5-7B-Instruct, LoRA,
  dispersion-weighted sampling vs uniform vs length-weighted sampling
  at matched examples seen. Kill unless the 3+-span slice improves
  ≥ +4 pp over the best baseline AND the single-span slice drops
  ≤ 1 pp AND the long-context/single-span control improves ≤ +1 pp.
- **Quick-check:** No exact match found for weighting by evidence-span
  *count*. Closest, named honestly: (i) R2-5 Citation-Gated Attention
  (killed at 52/100) is the *architectural* version of the same
  multi-evidence idea (mask attention to cited spans) — the reviewer
  must judge whether "the same idea, as a data weight" is a new
  mechanism or a locus change; (ii) multi-hop datasets themselves
  (HotpotQA, MuSiQue) already *contain* multi-span examples, so the
  rule's effect depends on the pool containing a single-span majority
  to reweight against — if the pool is already multi-span, the rule
  does nothing, which bounds its applicability and should be part of
  the test (report the pool's span-count distribution); (iii) R4-2
  Decisive-Token Loss (direct hit: Beyond Uniform Credit, Feb 2026)
  weights by a token's causal influence on the answer — the
  *measurement* (counterfactual drop) is the same family, but the
  unit differs (span count as an example-level weight vs token
  influence as a token-level loss weight), and R4-2 is exactly the
  round-4 territory this slice must not re-propose, so the reviewer
  should weigh whether the span-count aggregation saves it.

---

## DROPPED (5) — with reason

- **D1 — Quality-score filtering (upweight high "quality" / educational
  value, downweight low).** Dropped: excluded by the brief — just data
  cleaning. QuRating, DSIR, and DataComp-LM already do this at scale,
  and a quality score is a property of the example's text, not a
  mechanism that changes what can be learned.
- **D2 — Two-model learnability-gap weighting (weight 1 iff a small
  reference model fails the example but a large reference model passes
  it; 0 if both fail or both pass).** Dropped: direct hit. RHO-Loss
  (Mindermann et al., 2022) is loss(reference) − loss(target), and
  RHO-1 Selective Language Modeling (Lin et al., NeurIPS 2024) plus
  DavIR (ACL 2025) already select by exactly that reducible-loss
  quantity; the binary small-fails/large-passes version is the same
  "high reducible loss" cell with the losses thresholded into
  correctness. A threshold is not a new mechanism.
- **D3 — Signed validation-gradient gating (weight 1 iff the example's
  gradient has positive dot product with a held-out validation
  gradient, else 0, recomputed per batch).** Dropped: direct hit.
  LESS (Xia et al., ICML 2024, arXiv:2402.04333) already selects by
  low-rank gradient similarity to a target-task set, and DWM
  (arXiv:2507.16178) already learns batch weights from validation
  performance. Signed gating is LESS with a threshold at zero.
- **D4 — Upweight easy examples to mitigate forgetting.** Dropped:
  already published (Sanyal, "Upweighting Easy Samples in Fine-Tuning
  Mitigates Forgetting", arXiv:2502.02797) — upweight low-loss samples
  to limit drift. R6-W1 is the distinct surviving form, and it weights
  the opposite slice (rebounding, not easy) for a different reason.
- **D5 — Data Shapley weighting (weight each example by its Shapley
  value over the dataset).** Dropped: already published (Ghorbani &
  Zou, 2019, Data Shapley). A Shapley weight over examples is a
  valuation, not a new weighting mechanism, and R3-3 already carried
  the Shapley idea into KV eviction.

---

## Ranking

1. **R6-W2 Twin-Completeness Selection** — cleanest quick-check: no
   selection-by-twin-presence paper found; the rule is relational
   (no per-example score can express it) and creates no data. Main
   risk: the reviewer may judge it a locus change of R2-10 / CAD
   (the contrast idea, as selection rather than loss/augmentation),
   and Joshi & He (2022) show CAD's OOD gains are mixed.
2. **R6-W5 Evidence-Dispersion Weighting** — no exact match for a
   span-count weight; the length-control dissociation is sharp.
   Main risk: R2-5 (architectural version, killed at 52) and R4-2
   (same counterfactual-drop measurement, token-level) bracket it
   from both sides.
3. **R6-W1 Rebound Weighting** — no exact match for rebound-magnitude
   weighting; the never-learned vs forgotten dissociation is sharp.
   Main risk: Toneva's forgetting count and Yaghoobzadeh's static
   forgettable-subset training occupy the same signal, and DWM is
   the learned-weighting umbrella over all dynamic rules.
4. **R6-W4 Reasoning-Pattern Inverse-Frequency Weighting** — no exact
   match for the operation-sequence clustering key; the
   rare-topic/common-operation control is sharp. Main risk: the
   reviewer may judge it a re-keying of cluster-based sampling
   (Diversify and Conquer).
5. **R6-W3 Gradient-Residual Weighting** — near-killed: greedy-DPP on
   gradients (arXiv:2402.02318) is the same acquisition function as
   a subset rule; only the online continuous-weighting form is
   claimed as new, a form change of the kind earlier reviewers
   killed.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any of
  R6-W1–R6-W5 may have prior art the searches missed — R6-W4 and
  R6-W5 were searched once each in their specific form, and the
  reviewer should check their neighbourhoods (cluster-based sampling;
  multi-hop attention masking; decisive-token weighting) carefully.
- No novelty score is claimed here. The reviewer-agent must assign one.
- The whole slice carries the sampling-vs-loss equivalence caveat
  stated in the implementation note: if the reviewer holds that a
  sampling weight is just a loss weight in expectation, the novelty
  of every candidate below rests entirely on its *rule* (what the
  weight depends on), not on the weighting implementation — and the
  reviewer should score that as such rather than hunting only for a
  same-name paper.
- Nothing in rounds 1–5 or the synthesis is re-proposed: no per-token
  loss weighting (R4-2, R4-3), no quality filtering, no RHO/LESS
  rewording (both are in the DROPPED list, D2–D3), no confidence
  channel, no KV eviction, no latent register.
- All survivors use public datasets and open models only, per the brief.

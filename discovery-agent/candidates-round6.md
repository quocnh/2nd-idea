# Discovery — round 6 fundamental LLM candidates (merged)

Date: 2026-12-01
Coordinator merge of three parallel discovery slices, each on a different
part of the round-6 angle.

## Round-6 angle

The TRAINING DATA pipeline — a single mechanism inside data curation /
ordering / weighting that changes what the model can LEARN, not the
architecture, not decoding, not the loss. The mechanism must live in how
training data is selected, ordered, weighted, or transformed before it
reaches the model.

Slices (parallel discovery subagents, 2026-12-01):
- Data ordering / curriculum: `discovery-agent/candidates-round6-ordering.md`
- Data weighting / selection: `discovery-agent/candidates-round6-weighting.md`
- Data transformation / curation: `discovery-agent/candidates-round6-transformation.md`

ID mapping (unified IDs below):
- Ordering slice R6-O1..O5 → R6-1..R6-5
- Weighting slice R6-W1..W5 → R6-6..R6-10
- Transformation slice R6-T1..T5 → R6-11..R6-15

No novelty score is claimed here. Quick checks only, not full reviews.

---

## Survivors (15)

### R6-1 — Minimal-Pair Adjacency Ordering (ordering)
- Rule: every example is immediately followed by its nearest
  counterfactual twin (one decision-relevant feature flipped, label
  flipped), so the pair is always consecutive SGD steps.
- Why order is the ingredient: the second update is computed at weights
  just moved by the first, so the shared features cancel in the
  sequential update and the single differing feature is what the pair
  jointly teaches. No contrastive loss, no pair weighting.
- Prediction: held-out minimal-pair accuracy rises sharply vs the
  separated-pairs baseline, ordinary accuracy unchanged; separation
  dose–response (1 / 10 / 100 steps) monotone toward shuffled baseline.
- Test: MNLI (minimal-pair flips) + HANS; Qwen2.5-7B-Instruct LoRA r=16.
  Baselines: pairs separated ≥100 steps, fully shuffled, contrastive-loss
  training on same pairs. Kill unless adjacent beats separated by ≥3 pp
  on held-out minimal-pair accuracy with ≤1 pp change on MNLI matched
  dev, AND the dose–response is monotone.
- Quick-check: no LLM paper using adjacent minimal pairs as the SGD
  ordering rule. Closest: contrastive learning (pairs in a loss, not a
  sequence); R2-10 (same construction as a loss, killed 39/100).
  Ordering slice rank 1.

### R6-2 — Dependency-Topological Ordering (ordering)
- Rule: examples topologically sorted by a logical-dependency DAG —
  an example appears only after every example it depends on has appeared.
- Why order is the ingredient: when the model first meets a composition,
  the weights already encode its constituents, so the composition update
  can bind them rather than learn and bind at once. Keys on dependency
  depth, not difficulty.
- Prediction: compositional gap (single-hop minus composed accuracy)
  shrinks toward zero vs random order, single-hop unchanged; gain
  largest on compositions with rare constituents; difficulty-sorted
  control does not reproduce it.
- Test: two-hop factual recall (Khandelwal & Pavlick 2025) + SCAN splits;
  Qwen2.5-1.5B from scratch / Qwen2.5-7B-Instruct LoRA. Baselines:
  random order, difficulty order, reverse topological order. Kill unless
  gap shrinks ≥50% relative vs random with no single-hop drop, AND
  difficulty order fails to match, AND reverse-topological is worse
  than random.
- Quick-check: no LLM SFT paper imposing dependency-topological order.
  Closest: Implicit Curriculum Hypothesis (arXiv:2604.08510) documents
  the natural order without imposing it; Active Curriculum Refinement
  (ICML 2026) uses prerequisite DAGs for RL environments, not LLM data.
  Ordering slice rank 3.

### R6-3 — Gradient-Orthogonal Sequencing (ordering)
- Rule: greedily build the stream so each next example is the unused
  example whose gradient is maximally orthogonal (minimum absolute
  cosine similarity) to the running average gradient of the recent window.
- Why order is the ingredient: interference is a property of consecutive
  updates; the same two conflicting updates separated by orthogonal ones
  do not cancel. Weights change magnitudes, not pairwise adjacency.
- Prediction: signed — orthogonal > random > similar (greedy
  maximum-similarity order); gain concentrated on task pairs with
  measured gradient conflict (≥3 pp there, ≤0.5 pp on aligned pairs).
- Test: multi-task SFT mix (GSM8K + MATH-500 + CommonsenseQA + code);
  Qwen2.5-1.5B LoRA r=16. Baselines: random order, greedy
  maximum-similarity order, blocked-by-task order. Kill unless orthogonal
  beats random by ≥2 pp mean accuracy AND beats the opposite rule, AND
  the gain is concentrated on conflicting-gradient pairs.
- Quick-check: no constructive per-example sequencing rule by gradient
  orthogonality found. Closest: "Commute Your Domains" (NeurIPS 2024,
  Lie-bracket diagnostic over two domains); LeDoux (arXiv:2603.25047)
  proves the ordering channel exists but proposes no rule; gradient-based
  data selection (LESS) changes content, not order. Ordering slice rank 2.

### R6-4 — Analogy-Anchored First-Occurrence Ordering (ordering)
- Rule: the first occurrence of each novel concept is placed immediately
  after its most similar already-seen example (nearest analogue in
  embedding space); later occurrences shuffled.
- Why order is the ingredient: the novel example's update is computed at
  weights just moved by its analogue, so the new concept is learned as a
  modification of the analogue's representation.
- Prediction: held-out concept accuracy beats random placement, gain
  scales with analogue similarity, misleading anchors hurt vs random,
  gain concentrated on first few exposures.
- Test: FewRel (held-out relations) + synthetic nonce-word induction;
  Qwen2.5-7B-Instruct LoRA r=16. Baselines: random placement, random
  (non-analogous) example, most-dissimilar example. Kill unless anchored
  beats random by ≥3 pp on held-out relations, AND top-tercile anchors
  beat bottom-tercile by ≥2 pp, AND misleading anchors are worse than
  random.
- Quick-check: no direct hit. Closest: analogical prompting (test-time,
  in the prompt); Bengio curriculum (similarity, not difficulty, and
  only first occurrences). Risk: "similar first" collapses into a
  similarity-sorted curriculum. Ordering slice rank 4.

### R6-5 — Manifold-Chain Ordering (ordering)
- Rule: the stream is a single nearest-neighbour tour through
  example-embedding space — each next example the most similar unused
  one to the current one.
- Why order is the ingredient: consecutive updates agree locally and
  accumulate into stable local structure; the direction signature is the
  test — forward and reverse tours (same adjacencies, opposite
  direction) must differ.
- Prediction: within-neighbourhood held-out accuracy beats random, while
  cross-neighbourhood transfer is equal or worse (crossover); forward vs
  reverse differ ≥1 pp in the recency-predicted direction.
- Test: MATH-500 + GSM8K clustered by solution template + MMLU subject
  clusters; Qwen2.5-1.5B LoRA r=16. Baselines: random order, reverse
  tour, blocked-by-cluster order. Kill unless chain beats random by ≥2 pp
  within-cluster AND shows the crossover AND forward vs reverse differ
  ≥1 pp as predicted.
- Quick-check: no direct hit, but the blocked-practice literature (Song
  et al. 2026; human contextual-interference meta-analysis) predicts
  it should LOSE to random order on retention. Kept for the direction
  signature. Ordering slice rank 5.

### R6-6 — Rebound Weighting (weighting)
- Rule: at each epoch, w_i(t) = max(0, L_i(t) − min_{s<t} L_i(s)) — weight
  only by how much an example's loss has risen above its own minimum
  (learned-then-forgotten); zero if still improving or never learned.
- Why weighting is the ingredient: the trajectory property
  (learned-then-forgotten) cannot be expressed by any static property;
  a hard example and a forgotten example have the same current loss but
  opposite weights.
- Prediction: retention on early-task held-out slices beats uniform and
  static loss-weighted sampling, while gain on the never-learned slice
  is zero or negative.
- Test: GSM8K SFT followed by MATH-500 phase, GSM8K held-out retention
  + MMLU control; Qwen2.5-7B-Instruct LoRA r=16 vs uniform and static
  loss-weighted sampling at matched examples seen. Kill unless GSM8K
  retention after the MATH phase is ≥+3 pp over best baseline AND
  never-learned slice improves ≤+1 pp, MMLU drop ≤1 pp.
- Quick-check: no exact match for rebound-magnitude weighting. Closest:
  Toneva et al. (2019) forgetting-count pruning (static, post-hoc);
  Yaghoobzadeh et al. (static forgettable-subset training); DWM
  (arXiv:2507.16178, learned weights, not a closed-form rule).
  Weighting slice rank 3.

### R6-7 — Twin-Completeness Selection (weighting)
- Rule: example i is included with weight 1 iff the dataset also
  contains a minimal-pair twin (one decision-relevant span changed,
  different label), else weight ε ≈ 0 — only contrast-complete examples
  teach.
- Why weighting is the ingredient: twin presence is a relational
  property of the dataset no per-example score can express; it changes
  what the model can learn (the contrast) without changing any content,
  creating any data, or touching the loss.
- Prediction: HANS accuracy improves sharply while ordinary MNLI accuracy
  ties; gain concentrated on spans the twins vary; deleting one twin
  hurts its held-out analogues far more than deleting an unpaired example.
- Test: SNLI/MNLI + HANS; Qwen2.5-7B-Instruct LoRA vs uniform and
  quality-filtered sampling at matched examples seen. Kill unless HANS
  improves ≥+5 pp over best baseline AND MNLI matched accuracy drops ≤1 pp.
- Quick-check: no selection-by-pre-existing-twin-presence paper found.
  Closest: Kaushik et al. (2019) CAD (creates twins — this creates
  nothing); CPA (arXiv:2610.41149, synthesises counterfactuals + pairwise
  loss); R2-10 (the loss version, killed 39/100). Weighting slice rank 1.

### R6-8 — Gradient-Residual Weighting (weighting)
- Rule: w_i ∝ ‖g_i − proj_S(g_i)‖, the norm of the example's gradient
  after projecting out the span of gradients already drawn this epoch —
  weight is the new update direction it contributes.
- Why weighting is the ingredient: relational — the same example has high
  weight early in an epoch and low weight late, with identical content,
  loss, and position; only the pipeline, seeing the whole drawn set,
  can compute the residual.
- Prediction: at fixed budget, beats uniform/loss-weighted specifically
  on held-out tasks whose required update direction is rare in the pool;
  effective rank of the accumulated update is higher than uniform's.
- Test: MetaMathQA pool + GSM8K + MATH-500 held-out, split by gradient-
  direction rarity; Qwen2.5-1.5B LoRA vs uniform vs loss-weighted at
  matched examples seen. Kill unless rare-direction slice improves ≥+3 pp
  AND dominant-direction slice drops ≤1 pp.
- Quick-check: NEAR-KILLED — greedy-DPP on normalised weight gradients
  (arXiv:2402.02318) is the same acquisition function as a subset rule.
  Surviving distinction is only online continuous weighting vs one-shot
  subset selection. Weighting slice rank 5.

### R6-9 — Reasoning-Pattern Inverse-Frequency Weighting (weighting)
- Rule: each example's reasoning trace is reduced to its sequence of
  operations; w_i = 1 / freq(operation-sequence cluster of i) — flatten
  the distribution over reasoning operations, not topics.
- Why weighting is the ingredient: the clustering key is operations —
  two same-topic examples with different operation sequences get
  different weights; only the pipeline can count operations across the
  whole pool.
- Prediction: accuracy improves on held-out problems whose operation
  sequence is rare (gain grows as frequency falls), dominant-sequence
  accuracy unchanged, and rare-topic/common-operation problems gain
  nothing (dissociation from topic-diversity weighting).
- Test: GSM8K + MATH-500, test split by operation-sequence frequency;
  Qwen2.5-7B-Instruct LoRA vs uniform vs topic-cluster-weighted sampling.
  Kill unless rarest-quartile operation slice improves ≥+4 pp AND
  dominant slice drops ≤1 pp AND rare-topic/common-operation control
  improves ≤+1 pp.
- Quick-check: no exact match for the operation-sequence clustering key.
  Closest: "Diversify and Conquer" (arXiv:2409.11378, embedding clusters
  + reassessed weights); DPP diversity family; DoReMi/RegMix (domain
  mixtures, not reasoning patterns). Weighting slice rank 4.

### R6-10 — Evidence-Dispersion Weighting (weighting)
- Rule: w_i ∝ the count of distinct context spans the answer causally
  depends on (leave-one-span-out answer-prob drop) — multi-span examples
  count most, single-span least.
- Why weighting is the ingredient: a single-span and a four-span example
  can have identical loss, quality, and length yet get weights 1:4, so
  the effective distribution shifts toward examples that require
  composition — a skill absent from the data, not from the objective.
- Prediction: accuracy improves on held-out questions requiring 3+
  evidence spans (gain grows with span count), single-span unchanged,
  and long-context single-span questions gain nothing (dissociation
  from length-based weighting).
- Test: HotpotQA + MuSiQue + SQuAD control, test split by annotated
  supporting-fact count; Qwen2.5-7B-Instruct LoRA vs uniform vs
  length-weighted sampling. Kill unless 3+-span slice improves ≥+4 pp
  AND single-span drops ≤1 pp AND long-context/single-span control
  improves ≤+1 pp.
- Quick-check: no exact match for a span-count weight. Closest: R2-5
  Citation-Gated Attention (killed 52/100, the architectural version);
  R4-2 Decisive-Token Loss (same counterfactual-drop measurement,
  token-level loss weight). Weighting slice rank 2.

### R6-11 — Atomic-Step Unfolding (transformation)
- Rule: every multi-step reasoning example is split into N separate
  training examples, one per step (input = question + steps 1..k−1,
  target = step k only); the full-chain example is deleted.
- Why transformation is the ingredient: each step becomes a standalone
  prediction problem with its own gradient — P(step k | question, gold
  prefix) as a conditional in its own right. A step-weighted loss
  changes weights inside the same joint example; unfolding changes the
  example boundary itself, which no loss weight can do.
- Prediction: step-conditional accuracy (teacher-forced gold prefix)
  rises vs full-chain SFT, gain concentrated on later steps (k ≥ 3),
  near zero on step 1; corrupting step k−1 degrades step k far more for
  the unfolded model.
- Test: GSM8K train (unfolded) + MATH-500, per-step accuracy;
  Qwen2.5-7B-Instruct LoRA r=16 vs full-chain SFT vs step-weighted SFT,
  matched on total training tokens. Kill unless step-conditional accuracy
  on steps ≥3 rises ≥3 pp with ≤1 pp drop on step-1 and no MMLU drop.
- Quick-check: no exact match for deleting the full chain and training
  only on per-step examples. Closest: step-distill / Step-Aware LoRA
  (weights steps inside the full chain); Structured Thoughts (ICLR 2026,
  reformats but keeps the full chain); process-reward models (train a
  reward model, not the generator's SFT data). Transformation slice rank 2.

### R6-12 — Minimal-Pair Bundling (transformation)
- Rule: each training example is concatenated with its minimal-pair twin
  (one determining premise flipped, opposite answer) into ONE training
  sequence, the twin immediately following the original, separated by a
  delimiter; the pair is never split across sequences or batches.
- Why transformation is the ingredient: both versions are in the same
  context window at training time, so attention can compare them directly
  and the only difference — the flipped premise — is the only thing that
  can explain the flipped answer. Standard cross-entropy, no contrastive
  loss, no DPO pair. The active ingredient is co-location in one
  sequence, a property of the data layout.
- Prediction: flip rate on held-out minimal-pair items (answer flips when
  the determining premise flips, not when an irrelevant premise flips)
  rises sharply vs a shuffled-twin baseline trained on the same twins as
  independent examples; original-item accuracy unchanged; swapping twin
  order inside the bundle preserves the effect.
- Test: SNLI/MNLI minimal pairs + Negated LAMA + CondaQA;
  Qwen2.5-7B-Instruct LoRA r=16 vs standard SFT vs shuffled
  counterfactual augmentation (same twins, shuffled apart) vs DPO on the
  pairs. Kill unless flip rate rises ≥15 pp over the shuffled-twin
  baseline with ≤1 pp drop on original-item accuracy and no MMLU drop.
- Quick-check: no exact match for adjacency/bundling as a data transform.
  Closest: contrastive pairs generally (a loss, not a layout);
  counterfactual augmentation (twins as independent shuffled examples —
  the baseline); REVTHINK (forward+backward as multi-task objectives).
  Transformation slice rank 1.

### R6-13 — Dual-Thread Interleaving (transformation)
- Rule: two unrelated training examples are spliced into one training
  sequence, alternating sentence by sentence, with both answers at the
  end in labelled order; the interleaved sequence replaces the two
  single-thread examples.
- Why transformation is the ingredient: both threads share one context
  window, so the only way to get both answers right is to keep the
  bindings separate — the data stream, not a loss or architecture,
  forces the separation. Single-thread training can never teach this.
- Prediction: on a two-problems-in-one-prompt test, cross-contamination
  errors fall sharply vs single-thread baseline, single-problem accuracy
  unchanged, gain largest when the two problems are most similar; if the
  model merely learns to ignore the second thread, second-answer accuracy
  collapses — a built-in falsifier.
- Test: GSM8K problems paired at test time + synthetic paired arithmetic
  with shared numbers; Qwen2.5-7B-Instruct LoRA r=16 vs standard SFT vs
  multi-task interleaving across batches. Kill unless cross-contamination
  errors fall ≥40% relative with ≤1 pp drop on single-problem accuracy
  and second-answer accuracy within 2 pp of first-answer accuracy.
- Quick-check: no exact match for within-sequence splicing of two
  unrelated problems. Closest: Mayo et al. multitask interleaving
  (alternates whole trials, i.e. ordering); "Interleaved Reasoning for
  LLMs via RL" (arXiv:2505.19640, alternates thinking and partial
  answers within one problem, RL reward). Transformation slice rank 3.

### R6-14 — Goal Re-statement Insertion (transformation)
- Rule: in every multi-step training example, the verbatim question is
  re-inserted after each reasoning step in the target (question, step 1,
  question, step 2, …, answer); model trained and tested in that format.
- Why transformation is the ingredient: the goal is recent at every step,
  so each step conditions on the goal as its immediate neighbour. No loss
  can make a distant token recent; attention already has the question in
  context — far away.
- Prediction: accuracy gain concentrated on long chains (≥6 steps) and
  distractor-number problems, ~0 on short chains (≤2 steps); deleting
  the re-statements at test time erases ≥80% of the gain.
- Test: GSM8K + MATH-500 split by gold chain length and distractor
  presence; Qwen2.5-7B-Instruct LoRA r=16 vs standard SFT vs Re-Read
  prompting at inference. Kill unless long-chain accuracy rises ≥3 pp
  with ≤1 pp drop on short chains, AND test-time removal erases ≥80% of
  the gain.
- Quick-check: no exact training-data hit. Closest: Re-Read prompting
  (Xu et al. 2023, inference-time prompt); agent checkpoint / goal
  re-statement practice (inference-time); Iterative Self-Questioning
  Supervision (2026, self-generated questions, not verbatim insertion).
  Risk: effect may reduce to repetition / longer context. Transformation
  slice rank 4.

### R6-15 — Step Telescoping (transformation)
- Rule: each reasoning chain is deterministically rewritten by merging
  every adjacent pair of steps into one combined leap step; original full
  chains deleted; model trained only on telescoped chains.
- Why transformation is the ingredient: what counts as "one step" is a
  property of the training target text — a length penalty prices steps
  but does not teach the model how to combine them.
- Prediction: steps per correct solution fall at matched accuracy; the
  model succeeds on two-operation-in-one-step probes where the baseline
  needs two steps.
- Test: GSM8K + MATH-500 + two-operation leap probes; Qwen2.5-7B-Instruct
  LoRA r=16 vs standard SFT vs C3oT / R1-Compress compressed-trace SFT.
  Kill unless steps per correct solution fall ≥25% with accuracy drop
  ≤1 pp AND leap-probe accuracy beats standard SFT by ≥3 pp.
- Quick-check: CLOSE / likely killed — CoT compression family (C3oT,
  R1-Compress arXiv:2505.16838, ReCoDe, Shorthand for Thought) occupies
  compressed traces; the observable (fewer steps at matched accuracy) is
  identical. Transformation slice rank 5.

---

## Ranking — top 3 for full review

1. **R6-12 Minimal-Pair Bundling** — cleanest quick-check in the round:
   no exact match for adjacency as a data transform; the shuffled-twin
   baseline isolates the claimed active ingredient (co-location) by
   construction, so the test can kill it cleanly.
2. **R6-7 Twin-Completeness Selection** — no selection-by-twin-presence
   paper found; the rule is relational (no per-example score can express
   it) and creates no data. Main risk: locus change of R2-10 / CAD.
3. **R6-3 Gradient-Orthogonal Sequencing** — no constructive rule found;
   the signed prediction (orthogonal > random > similar) is the sharpest
   in the round, and it is a rule for the ordering channel LeDoux proved
   exists. Main risk: Lie-bracket order prediction and gradient-based
   selection bracket it.

Note: the three slice leaders in the minimal-pair family (R6-1, R6-7,
R6-12) converge on the same contrast idea at three different loci
(ordering, selection, layout). R6-1 is the closest runner-up; R6-11
(Atomic-Step Unfolding) and R6-13 (Dual-Thread Interleaving) follow.
R6-8 and R6-15 are near/likely killed and should not be led with.

# Implementation — round 6 top 3

Date: 2026-12-01
Agent: implementation-agent (round 6).
Source: `discovery-agent/candidates-round6.md` (R6-12, R6-7, R6-3).
Model: Qwen2.5-7B-Instruct (open weights), LoRA r=16, unless a
candidate's definition says otherwise — R6-3 says Qwen2.5-1.5B,
so R6-3 uses the 1.5B model. No internal/proprietary data.
Nothing here has been run; these are build + evaluation plans with
pre-registered kill thresholds, for the reviewer to judge against.
No novelty is claimed and no score is given here.

Shared setup (all three): Qwen2.5-7B-Instruct (R6-3: Qwen2.5-1.5B),
chat template as shipped, greedy decoding for accuracy unless
stated, LoRA r=16, alpha 32, lr 1e-4, cosine decay, batch 32
(examples; see the per-candidate note where a bundled sequence
counts as two examples), 3 epochs unless stated. Report
exact-match with the dataset's official extractor (`#### ` for
GSM8K, `\boxed{}` for MATH, letter choice for MMLU / CommonsenseQA,
pass@1 greedy for code). All thresholds below are fixed before
training/evaluation runs; tuning a threshold on the test set
invalidates the run. Every run uses fixed seed 0 unless a seed
sweep is stated; report mean over 3 seeds for the primary metric
where the plan says so.

---

## §1 — R6-12 Minimal-Pair Bundling (transformation)

### Build
1. Base model: Qwen2.5-7B-Instruct, LoRA r=16, standard
   cross-entropy SFT. No contrastive loss, no DPO loss in the
   primary bundled run. Loss is masked to answer tokens only
   (the label token(s) of each half — see step 5); prompt tokens
   contribute no loss. This is a concrete choice: the definition
   says "standard cross-entropy on a concatenated sequence"
   without saying which tokens carry loss. Answer-only loss is
   chosen so the two halves are scored symmetrically and the
   model is not rewarded for copying the first half's premise.
2. Training twins — where they come from (primary source, no
   synthesis by the model under test). Use the human-written
   Counterfactually-Augmented SNLI (CAD, Kaushik et al. 2019):
   each original SNLI item and its human-revised twin differ by
   a minimal edit and carry a different gold label. That is a
   real minimal pair, not a constructed one. For MNLI, twins are
   constructed programmatically (see step 3) because no
   human-written CAD exists for MNLI at the same scale.
   Twin pool: all CAD SNLI train pairs + MNLI train pairs from
   step 3. Unpaired MNLI/SNLI items are also in the training
   pool as singletons (see step 6) so the bundled run does not
   silently become a different dataset.
3. Underspecified — how minimal-pair twins are
   constructed/identified (MNLI leg). The definition says "one
   determining premise flipped" without an operational rule.
   Concrete choice, applied identically to train and to the
   held-out minimal-pair test construction:
   (a) Group MNLI train items by identical hypothesis string.
   (b) Within a group, keep premise pairs whose token-level
   edit distance is exactly 1 token (one token substituted,
   inserted, or deleted) OR whose premises differ in exactly
   one contiguous span of ≤3 tokens.
   (c) Keep the pair only if the two gold labels differ.
   (d) The differing token/span must be in the premise, not
   the hypothesis; pairs differing only in the hypothesis are
   discarded.
   (e) Deduplicate: if one item has several twins, keep the
   twin with the smallest edit distance, then the first by
   dataset order; each item belongs to at most one pair.
   This rule is deliberately narrow (1 token / ≤3-token span,
   label must flip) so "twin" means what the definition says.
   Report the resulting twin count and the fraction of MNLI
   train covered; if the count is <5,000 pairs, the MNLI leg
   is too thin and the primary result is the CAD SNLI leg
   alone (pre-registered fallback, decided from the count
   before any training).
4. Held-out minimal-pair test (never in training, twins
   disjoint by premise and by hypothesis from all training
   twins): (i) CAD SNLI dev pairs; (ii) MNLI matched-dev
   pairs built by the step-3 rule from the MNLI dev set only;
   (iii) Negated LAMA (negated factual probes, as published);
   (iv) CondaQA (negation in QA, as published). For each
   held-out pair, also construct an irrelevant-flip control:
   the same item with a premise token that is NOT the
   determining span changed (a content word in a non-deciding
   clause, e.g. an adjective on an uninvolved entity, chosen
   by the same edit-distance rule but on a span that a
   reference NLI model — RoBERTa-large-MNLI, frozen, used
   only for this control construction — predicts does not
   change the label). The flip rate (see Evaluation) is
   computed on both the determining flip and the irrelevant
   flip.
5. Underspecified — how the delimiter is chosen and what a
   bundled sequence looks like. Concrete choice, frozen
   before training:
   ```
   Premise: <premise A>
   Hypothesis: <hypothesis A>
   Answer: <label A>

   ---

   Premise: <premise B>
   Hypothesis: <hypothesis B>
   Answer: <label B>
   ```
   The delimiter is exactly the literal string
   `"\n\n---\n\n"` between the two halves. No special token,
   no `[PAIR]` marker, no "Twin:" label — a plain separator,
   so the effect, if any, is co-location, not a new token the
   model can key on. Twin order inside the bundle is
   randomised per pair (50/50, seed 0) in the primary run;
   the order-swap ablation (step 8) re-runs with the order
   reversed for every pair. A bundled sequence is one
   training sequence; it is never split across sequences or
   batches (pack to a max length of 1024 tokens; pairs
   exceeding that are dropped and the drop count reported).
   Loss is on the two `Answer:` label tokens only.
6. Training mixture (fixed before training): 50% bundled
   twin sequences, 50% unpaired singleton NLI items (same
   prompt format, single item), drawn from SNLI+MNLI train.
   The 50/50 split is a concrete choice — the definition
   does not say whether unpaired items are trained on at all.
   Without singletons the model would see only paired items
   and original-item accuracy would be confounded by format
   shift. Total training examples seen (counting each twin
   half as one example) is matched across all conditions.
7. Baselines (all LoRA r=16 from the same base, same data,
   same total examples seen, same epochs, same answer-only
   loss):
   (a) Standard SFT — singleton NLI items only, no twins
   in the pool at all (twins removed, not just unbundled);
   (b) Shuffled counterfactual augmentation — the SAME twin
   pool as the bundled run, but each twin presented as an
   independent singleton example, shuffled apart (this is
   the decisive baseline: it isolates co-location, since
   content is identical);
   (c) DPO on the pairs — same twin pool, DPO (β = 0.1,
   lr 5e-7, 1 epoch over the pairs) starting from the
   standard-SFT checkpoint, preferred = correct-label
   completion, rejected = the twin's label applied to the
   original item. DPO is a baseline, not the bundled run.
8. Ablations (required, run on the bundled model):
   order-swap — every bundle reversed (twin first, original
   second); delimiter-removed — the two halves concatenated
   with only `"\n\n"` between them; singleton-only test —
   the bundled model evaluated on singletons (its normal
   format is bundled, so this checks format dependence).

### Evaluation
- Primary: flip rate on held-out minimal-pair items.
  Flip rate = fraction of held-out pairs where the model's
  predicted label changes when the determining premise is
  flipped (original → twin), computed on greedy decoding.
  Report separately for CAD SNLI dev, MNLI dev pairs,
  Negated LAMA, and CondaQA, then macro-averaged. Also
  report the irrelevant-flip rate: fraction where the
  prediction changes under the irrelevant-premise flip —
  this must stay low; a model that flips on anything is not
  contrast-sensitive.
- Secondary: original-item accuracy (accuracy on the
  unflipped member of each held-out pair, and on MNLI
  matched dev overall); MMLU (5-shot, 1,000-question
  subsample, fixed seed 0) as a general-capability control;
  order-swap flip rate (must be within 3 pp of the primary
  flip rate if the effect is co-location, not position).
- Cost: one SFT run per condition; the MNLI twin mining in
  step 3 is a CPU pass over grouped hypotheses.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Macro-averaged flip rate rises ≥ 15 pp over the
   shuffled-twin baseline (b), AND rises on at least 3 of
   the 4 held-out sets individually;
2. Original-item accuracy drops ≤ 1 pp vs the shuffled-twin
   baseline, and MNLI matched-dev accuracy drops ≤ 1 pp;
3. MMLU subsample drops ≤ 1 pp vs the shuffled-twin
   baseline (no general-capability cost);
4. Irrelevant-flip rate rises ≤ 3 pp vs the shuffled-twin
   baseline (the model flips on the determining premise,
   not on any change);
5. Order-swap flip rate is within 3 pp of the primary flip
   rate (ruling out a position artefact, as the definition
   predicts).
- If (1) passes only against standard SFT (a) and not
  against the shuffled-twin baseline (b), the gain is from
  having twins at all, not from bundling them, and the idea
  is dead. If (1) passes but (4) fails, the model has
  learned to flip indiscriminately, not contrast
  sensitivity, and the idea is dead.

---

## §2 — R6-7 Twin-Completeness Selection (weighting)

### Build
1. Base model: Qwen2.5-7B-Instruct, LoRA r=16, standard
   cross-entropy SFT, loss on answer tokens only (same NLI
   prompt format as R6-12 §1 step 5, single item per
   sequence). The weight is applied as a SAMPLING weight in
   the data loader — an example is drawn with probability
   proportional to w_i, and the loss on each drawn example
   is unweighted — per the weighting slice's stated
   implementation note. No loss multiplier, no pair loss.
2. Twin identification — the same operational rule as
   R6-12 §1 steps 2–3, applied to the SNLI+MNLI train pool:
   (a) CAD SNLI original/revised pairs count as twins by
   construction; (b) MNLI items are twins iff they share an
   identical hypothesis, their premises differ in exactly
   one token or one contiguous span of ≤3 tokens, and their
   gold labels differ; each item belongs to at most one
   pair (smallest edit distance, then dataset order).
   An item is "twin-complete" iff it has a twin under this
   rule in the same train pool. Report the twin-complete
   count and fraction before training; the rule, the pool,
   and the count are frozen before any run.
3. Underspecified — the value of ε and what happens to
   unpaired examples. Concrete choice: primary run uses
   ε = 0 exactly — unpaired examples are excluded, weight
   1 for twin-complete items, weight 0 otherwise. A
   sensitivity run with ε = 0.05 (unpaired items drawn at
   5% of the twin-complete rate) is reported alongside; the
   ε = 0 run is the primary. The definition says ε ≈ 0
   without a value; 0 is the cleanest reading of "only
   contrast-complete examples teach".
4. Underspecified — matched-examples accounting. The
   twin-complete subset is much smaller than the full pool,
   so "matched examples seen" has two readings. Concrete
   choice, pre-registered: the PRIMARY comparison matches
   total examples seen (same optimiser steps × batch size
   32 × 3 epochs' worth of draws), so the twin-selected
   model cycles through its smaller subset for more epochs
   (effective epochs = 3 × N_full / N_twin-complete).
   A secondary comparison matches epochs (3 epochs over
   each condition's own pool, fewer total examples for the
   twin run) and is reported alongside. If the primary
   passes but the epoch-matched run does not, the gain is
   repetition, not selection, and that is reported as a
   failure of the claimed mechanism, not a pass.
5. Baselines (all LoRA r=16 from the same base, same
   prompt format, same matched-examples-seen accounting as
   the primary run):
   (a) Uniform sampling — draw uniformly from the full
   SNLI+MNLI train pool;
   (b) Quality-filtered sampling — a same-size subset as
   the twin-complete set (same N), selected by a fixed
   cleaning filter, then sampled uniformly: keep only
   items with premise 8–60 tokens, hypothesis 3–30
   tokens, premise–hypothesis token overlap < 90%
   (near-duplicates removed), and labels balanced by
   downsampling the majority label to the minority
   count. This is a concrete quality filter — the
   definition names "quality-filtered sampling" without
   specifying the filter.
   (c) Random same-size subset — a uniform random subset
   of the full pool with exactly N_twin-complete items,
   sampled uniformly. This is the size control: it
   separates "twin-complete" from "smaller dataset".
   Baselines (b) and (c) are both required; beating
   uniform alone proves nothing, since uniform sees a
   larger pool.
6. Deletion diagnostic (required, from the definition's
   prediction): after the primary run, take the trained
   twin-selected model and, in a fresh run, delete one
   member of each of a random 10% of twin pairs (seed 0)
   from training and retrain; separately, delete a
   matched 10% of unpaired items from the uniform
   baseline's pool and retrain. Compare the accuracy drop
   on held-out analogues of the deleted pairs (held-out
   pairs sharing the deleted pair's differing span type,
   e.g. negation, number, antonym — span type assigned by
   a fixed keyword list frozen before training) vs the
   drop from deleting unpaired items. This is the causal
   check the definition predicts.

### Evaluation
- Primary: HANS accuracy (overall, and by heuristic
  subtype: lexical overlap, subsequence, constituent),
  greedy decoding, on the full HANS set as published.
  Secondary: MNLI matched-dev accuracy (ordinary held-out
  accuracy); SNLI test accuracy; gain by span type —
  HANS/minimal-pair accuracy split by the type of span
  the training twins varied (negation / number /
  antonym / other, by the frozen keyword list), to test
  the prediction that gain concentrates on spans the
  twins vary and is ~0 on spans they never vary.
- MMLU (5-shot, 1,000-question subsample, seed 0) as a
  general-capability control (reported; the definition's
  kill clause uses MNLI, not MMLU, as the guardrail).
- Cost: one SFT run per condition plus two retrains for
  the deletion diagnostic; twin mining is the same CPU
  pass as R6-12.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. HANS accuracy improves ≥ +5 pp over the BEST baseline
   (uniform, quality-filtered, or random same-size —
   whichever is highest);
2. MNLI matched-dev accuracy drops ≤ 1 pp vs the best
   baseline on that metric;
3. The deletion diagnostic shows the predicted asymmetry:
   deleting one twin hurts accuracy on that pair's
   held-out analogues by ≥ 3 pp more than deleting an
   unpaired example hurts its held-out analogues
   (twin-deletion drop minus unpaired-deletion drop
   ≥ 3 pp);
4. The gain is concentrated on varied spans: accuracy on
   held-out items whose deciding span type was varied by
   training twins improves by ≥ 3 pp, while accuracy on
   items whose span type was never varied improves
   ≤ 1 pp.
- If (1) passes against uniform only and not against the
  random same-size subset (c), the gain is a small-data
  effect, not twin-completeness, and the idea is dead.
  If (1) passes in the primary (matched-examples) run but
  fails in the epoch-matched secondary run, the gain is
  repetition, not selection, and the idea is dead.

---

## §3 — R6-3 Gradient-Orthogonal Sequencing (ordering)

### Build
1. Base model: Qwen2.5-1.5B (per the definition — this is
   the stated exception to the shared 7B setup), LoRA
   r=16, alpha 32, lr 1e-4, cosine decay, batch 32,
   3 epochs. Standard cross-entropy SFT, loss on answer
   tokens only. Same data, same loss, same model in every
   condition; only the sequence changes. No example is
   added or removed, no weight is changed.
2. Training mix (fixed before training): four tasks,
   equal numbers per epoch — GSM8K train (7,473),
   MATH train (the MATH training split, not MATH-500
   test problems), CommonsenseQA train (9,741), and a
   code slice (see step 3). Each epoch draws the same
   count from each task (the count is the size of the
   smallest task's usable pool per epoch; larger tasks
   are subsampled without replacement per epoch, seed
   0). Equal-per-task is a concrete choice — the
   definition names the mix without proportions, and
   equal proportions stop the largest task from
   dominating the gradient window.
3. Underspecified — what the code slice is. Concrete
   choice: MBPP train (374 problems, as published) +
   a 10,000-example sample (seed 0) of CodeSearchNet
   Python (function + docstring pairs, reformatted into
   the same instruction format as the other tasks:
   instruction = docstring, target = function body).
   HumanEval is evaluation only, never training. If
   CodeSearchNet proves unusable in that format, the
   pre-registered fallback is MBPP train + a 10,000-
   example sample of CodeAlpaca-20k (seed 0), decided
   from a format check before any training, not after
   seeing results.
4. Underspecified — how the gradient proxy is computed
   cheaply. The definition says "a cheap proxy such as
   the last-layer gradient" without specifying which
   gradient, at what weights, or over what candidate set.
   Concrete choice (frozen before training):
   (a) Proxy vector: the gradient of the example's loss
   with respect to the LoRA B-matrix of the LAST
   transformer layer only (layer 27 of 28 in Qwen2.5-
   1.5B), flattened and L2-normalised. This is one
   small matrix per example (r=16 × hidden 1536), not
   a full-model gradient.
   (b) When computed: once per epoch, at the weights at
   the start of that epoch, with the base model frozen
   and the current LoRA weights, batch size 1,
   forward+backward per example. Gradients are NOT
   recomputed per step — per-step recomputation over
   the remaining pool is O(N²) backward passes and is
   infeasible at this scale. This is an approximation
   the definition does not acknowledge; the ordering
   within an epoch therefore uses stale (epoch-start)
   gradients, and that staleness is reported as a
   limitation, not hidden.
   (c) Greedy construction: the pool is partitioned into
   blocks of 256 unused examples (seed 0). Within each
   block, greedily append the unused example whose
   proxy gradient has minimum absolute cosine
   similarity to the running average proxy gradient of
   the previous 32 selected examples (window W = 32,
   a concrete choice — the definition says "recent
   window" without a size). Blocks are concatenated in
   order. Scoring all unused examples at every step
   would be O(N²) cosine computations; the 256-block
   cap makes it O(N × 256).
   (d) The running window average is the mean of the
   L2-normalised proxy gradients of the last 32
   selected examples, re-normalised before each cosine
   computation.
5. Baselines (all Qwen2.5-1.5B LoRA r=16, same mix, same
   total examples, same epochs, same proxy pass where
   applicable):
   (a) Random order — the same pool shuffled (seed 0);
   (b) Greedy maximum-similarity order — the opposite
   rule, built by the identical block-greedy procedure
   in step 4 but selecting MAXIMUM absolute cosine
   similarity to the window average at each step;
   (c) Blocked-by-task order — all GSM8K, then all MATH,
   then all CommonsenseQA, then all code, within each
   block shuffled (seed 0).
   The opposite-rule baseline (b) is the decisive one:
   it uses the same proxy, the same blocks, the same
   window, and differs only in the sign of the rule.
6. Pre-registered gradient-conflict split (fixed before
   training, from epoch-start proxy gradients at the base
   weights, before any ordering run): compute the mean
   pairwise cosine similarity between task pairs (mean
   over 500 sampled examples per task, seed 0). A task
   pair is "conflicting" iff mean cosine < 0, "aligned"
   iff mean cosine > 0.2, and "neutral" otherwise. The
   split and the thresholds are frozen before training;
   pairs are not reclassified after seeing results.
   Report the full 4×4 task-pair cosine matrix.
7. Controls (required): position-predictability check —
   a logistic regression predicting the task label from
   position-in-epoch (binned into deciles) must score
   within 5 pp of chance (25% for 4 tasks) for the
   orthogonal order, i.e. the order must not smuggle the
   task label into position (the LeDoux side-channel
   warning in the ordering slice); gradient-proxy sanity
   — report the mean absolute cosine of consecutive
   pairs under each condition (orthogonal must be lowest,
   similar highest, random in between), as a check the
   rule did what it claims before any accuracy is read.

### Evaluation
- Primary: mean accuracy across the four tasks, greedy
  decoding — GSM8K test (1,319, exact-match), MATH-500
  (exact-match on `\boxed{}`), CommonsenseQA dev
  (1,221, letter accuracy), HumanEval (164, pass@1
  greedy) + MBPP test (500, pass@1 greedy) averaged as
  the single code score. Mean = average of the four
  task scores (GSM8K, MATH-500, CommonsenseQA, code).
  Report mean over 3 seeds (0, 1, 2) for the primary
  metric; each seed re-runs the ordering and the SFT.
- Secondary: per-task-pair gain — for each task pair,
  the accuracy gain of orthogonal over random on the
  two tasks in the pair, split by the pre-registered
  conflicting vs aligned classification in step 6;
  MMLU (5-shot, 1,000-question subsample, seed 0) as a
  general-capability control; end-of-training retention
  — accuracy on the FIRST task in the blocked order
  (GSM8K) measured after the full run, as a check that
  orthogonal ordering does not merely trade retention
  for mean accuracy.
- Cost: one extra forward+backward pass per example per
  epoch for the proxy (roughly 1× the SFT compute per
  epoch, so ~2× total for the ordering conditions), plus
   the O(N × 256) greedy cosine pass (CPU, negligible
   vs the backward passes). The random and blocked
   baselines pay no proxy cost; report wall-clock per
   condition so the cost of the rule is visible.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Orthogonal order beats random order by ≥ 2 pp on mean
   accuracy across the four tasks (mean over 3 seeds);
2. Orthogonal order beats the opposite (maximum-
   similarity) order on mean accuracy — the signed
   prediction orthogonal > random > similar must hold
   in that order (if similar ≥ random, the rule's sign
   is wrong and the idea is dead even if (1) passes);
3. The gain is concentrated on conflicting-gradient
   pairs: mean gain on conflicting pairs ≥ +3 pp AND
   mean gain on aligned pairs ≤ +0.5 pp (the
   dissociation in the definition);
4. MMLU subsample drops ≤ 1 pp vs random order.
- If (1) passes but (3) fails (gain spread evenly across
  conflicting and aligned pairs), the ordering is doing
  something generic — e.g. merely breaking task blocks —
  not gradient-orthogonal sequencing, and the idea is
  dead. If (1) passes but the position-predictability
  check in step 7 fails (task predictable from position
  above chance + 5 pp), the gain may be a side channel,
  not the ordering rule, and the idea is dead.

---

## Cross-candidate notes (for the reviewer, not a claim)

- R6-12 and R6-7 share the same twin-mining rule (R6-12 §1
  steps 2–3 = R6-7 §2 step 2) deliberately, so the two
  candidates are comparable: the same twins, used once as a
  layout (bundled into one sequence) and once as a
  selection rule (twin-complete items only). If both pass,
  the shared twin definition is a common cause to check;
  if one passes and the other fails, the locus (layout vs
  selection) is what differed. R6-12's decisive baseline
  is shuffled twins; R6-7's decisive baseline is the
  random same-size subset.
- R6-3 is the only one of the three whose model differs
  (Qwen2.5-1.5B, per its definition) and whose
  implementation is an approximation by necessity (epoch-
  start proxy gradients, 256-example blocks, window 32):
  a negative result kills the implemented rule, not
  every possible gradient-orthogonal rule, and that
  limitation is stated here so the reviewer can weigh it.
- Underspecified steps flagged in this file: twin
  construction/identification (R6-12, R6-7); delimiter
  choice and loss masking (R6-12); ε and matched-examples
  accounting (R6-7); quality-filter definition (R6-7);
  gradient-proxy definition, window size, recomputation
  frequency, block size, task-mix proportions, and code-
  slice identity (R6-3). Each flag above states the
  concrete choice made for the primary run.

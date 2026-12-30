# Discovery — round 6 fundamental LLM candidates: DATA TRANSFORMATION / CURATION slice

Date: 2026-12-01
Agent: discovery-agent (round 6, transformation slice)
Brief: Round 6 angle (new — never used before): the TRAINING DATA
pipeline — a single mechanism inside data curation / ordering /
weighting that changes what the model can LEARN, not the architecture,
not decoding, not the loss. The mechanism must live in how training
data is selected, ordered, weighted, or transformed before it reaches
the model, and it must change the learned capability in a way no
architecture or loss change does.
This slice: DATA TRANSFORMATION / CURATION — how each example is
transformed or paired before training. Each candidate is a single
transformation/curation mechanism applied to the training data itself
(a rule that rewrites, pairs, splits, or augments examples in a way
that changes what can be learned from them — the transformation, not
the model, is the mechanism).

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a
  combination/fusion of existing ideas.
- Any LLM topic, but exclude anything already covered in rounds 1–5
  (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10, R5-1–R5-15) and in the
  synthesis — none is re-proposed in any form. In particular: no
  paraphrase augmentation as the mechanism (round-5 D6 dropped it);
  no decontamination pipeline (round-5 D2 dropped it); no
  counterfactual augmentation that is just R2-10's neighbourhood.
- Do NOT propose a new dataset or a combination.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~12 transformations was generated, then
ruthlessly filtered. 5 survive below. 8 are listed as DROPPED with
the reason. Sanity checks were quick web searches only
(browser.search, 2026-12-01), not a full adversarial review — that is
the reviewer-agent's job. Where a search found close prior art, it is
named honestly. Absence from a quick search is NOT a claim of proven
novelty. No novelty score is claimed here.

Round 1–5 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/candidates-round5.md` (R5-1–R5-15)
- `discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
  Channel 43/100 KILL)

---

## Survivors (5)

### R6-T1 — Atomic-Step Unfolding: split each chain into one training example per step
- **Transformation rule (one sentence):** Every multi-step reasoning
  example is split into N separate training examples, one per step,
  where example k has input = question + steps 1..k−1 and target =
  step k only, and the full-chain example is deleted.
- **What capability it changes, and why the transformation (not the
  loss, not the architecture) is the active ingredient:** Step-
  conditional competence — the ability to produce the *correct next
  step given a correct prefix*, as opposed to producing a plausible
  whole chain. In full-chain SFT the model is trained on the joint
  likelihood of the whole chain, so an early step is graded only as
  a prefix to later tokens and its gradient is diluted across the
  chain; after unfolding, each step is a standalone prediction
  problem with its own sequence and its own gradient, so the model
  learns P(step k | question, steps 1..k−1) as a conditional in its
  own right. The loss is unchanged standard cross-entropy and the
  architecture is unchanged — only the *unit* of training changes
  (one chain → N step-examples). A step-weighted loss (R4-2/R4-3)
  or a process-reward model changes the *weights* on steps inside
  the same joint example; unfolding changes the example boundary
  itself, which no loss weight can do: a weighted step inside a
  long chain is still conditioned on the model's own earlier
  tokens as prefix, while an unfolded step k is conditioned on
  gold steps as input.
- **Distinct prediction:** Step-conditional accuracy (teacher-forced
  gold prefix, score only step k) should rise versus full-chain
  SFT, with the gain concentrated on later steps (k ≥ 3) and near
  zero on step 1 — while full-chain greedy accuracy should rise
  less, a dissociation: if both rise equally, the mechanism is
  just "more training signal", not step-conditional learning. And
  corrupting step k−1 in the input should degrade step k far more
  for the unfolded model than for the baseline, because the
  unfolded model actually conditions on the prefix.
- **Test:** Dataset: GSM8K train (unfolded) + MATH-500, step-
  conditional accuracy measured per step index on held-out
  chains. Model: Qwen2.5-7B-Instruct, LoRA r=16, unfolded SFT
  vs standard full-chain SFT vs step-weighted SFT (R4-3 style),
  matched on total training tokens. Kill unless step-conditional
  accuracy on steps ≥ 3 rises ≥ 3 pp over full-chain SFT with
  ≤ 1 pp drop on step-1 accuracy and no drop on MMLU.
- **Quick-check:** No exact match found for *deleting the full
  chain and training only on per-step examples*. Closest, named
  honestly: (i) step-distill / Step-Aware LoRA — hierarchical
  step supervision that *weights* the loss per step type, inside
  the full chain, not a data split; (ii) Structured Thoughts
  (ICLR 2026) — segments traces into <try>/<outcome> blocks and
  reformats the data, but keeps the full chain as one training
  example; (iii) process-reward models — label steps, but train
  a *reward* model, not the generator's SFT data. Reviewer must
  judge whether "split the example" differs enough from "weight
  the steps" — the same locus question that killed several
  round-4 candidates.

### R6-T2 — Minimal-Pair Bundling: twins concatenated into one training sequence
- **Transformation rule (one sentence):** Each training example is
  concatenated with its minimal-pair twin — an example differing
  in exactly one determining premise, with the opposite answer —
  into ONE training sequence, the twin immediately following the
  original, separated by a delimiter, and the pair is never split
  across sequences or batches.
- **What capability it changes, and why the transformation (not the
  loss, not the architecture) is the active ingredient:** Contrast
  sensitivity — the answer flipping exactly when the determining
  premise flips. In ordinary (counterfactual) augmentation the
  twins exist but are shuffled apart as independent examples, so
  the model never sees the two versions together and must learn
  the contrast from weights alone, across training steps it cannot
  compare. After bundling, both versions are in the *same context
  window at training time*, so attention can compare them directly
  and the only difference between the two halves — the flipped
  premise — is the only thing that can explain the flipped answer.
  There is no contrastive loss, no DPO pair, no pairing objective:
  standard cross-entropy on a concatenated sequence. The active
  ingredient is co-location in one sequence, which is a property
  of the data layout, not of the loss or the model.
- **Distinct prediction:** Flip rate on held-out minimal-pair test
  items (answer flips when the determining premise flips, and does
  *not* flip when an irrelevant premise flips) should rise sharply
  versus a shuffled-twin baseline trained on the *same twins* as
  independent examples — the dissociation isolates adjacency,
  since the two conditions differ only in layout. Accuracy on the
  original (unflipped) items should be unchanged. And swapping
  the order of the twins inside the bundle should preserve the
  effect, ruling out a position artefact.
- **Test:** Dataset: SNLI/MNLI with single-premise minimal pairs +
  Negated LAMA + CondaQA (negation in QA). Model:
  Qwen2.5-7B-Instruct, LoRA r=16, bundled SFT vs standard SFT
  vs shuffled counterfactual augmentation (same twins, shuffled
  apart) vs DPO on the pairs. Kill unless flip rate rises ≥ 15 pp
  over the shuffled-twin baseline with ≤ 1 pp drop on original-
  item accuracy and no drop on MMLU.
- **Quick-check:** No exact match found for adjacency/bundling as
  a data transform. Closest, named honestly: (i) contrastive
  pairs generally — DPO / contrastive loss scores both versions
  and pushes them apart, which is a *loss*, not a data layout;
  (ii) counterfactual augmentation (R2-10's neighbourhood) —
  twins as independent shuffled examples, which is exactly the
  baseline this candidate must beat; (iii) REVTHINK (NAACL 2025)
  — forward + backward reasoning as multi-task objectives, not
  as one concatenated sequence. Reviewer must judge whether
  adjacency is a new mechanism or a locus change of the kind
  earlier reviewers killed (text → same-sequence is, after all,
  a change of where the pair lives).

### R6-T3 — Dual-Thread Interleaving: two unrelated problems spliced into one sequence
- **Transformation rule (one sentence):** Two unrelated training
  examples are spliced into one training sequence, alternating
  sentence by sentence (problem A sentence 1, problem B sentence
  1, problem A sentence 2, problem B sentence 2, …), with both
  answers at the end in labelled order, and the interleaved
  sequence replaces the two single-thread examples.
- **What capability it changes, and why the transformation (not the
  loss, not the architecture) is the active ingredient:** Thread
  separation — maintaining two independent reasoning threads in
  one context without cross-talk (using a number or entity from
  problem B inside problem A's answer). Single-thread training
  can never teach this, because two threads never co-occur in one
  context: the model has no experience of a context that contains
  two live, competing bindings at once. After splicing, both
  threads share one context window, so the *only* way to get both
  answers right is to keep the bindings separate — the data
  stream, not a loss or an architecture, forces the separation.
  Loss and architecture are unchanged standard SFT.
- **Distinct prediction:** On a two-problems-in-one-prompt test,
  cross-contamination errors (a number/entity from problem B
  appearing in problem A's answer, or vice versa) should fall
  sharply versus a single-thread baseline, while single-problem
  accuracy is unchanged — and the gain should be largest when
  the two problems are *most similar* (same numbers, different
  operations), the hardest cross-talk case, not when they are
  dissimilar. If the model merely learns to ignore the second
  thread, single-problem accuracy would hold but the second
  answer's accuracy would collapse — a built-in falsifier.
- **Test:** Dataset: GSM8K problems paired at test time (two
  problems spliced in one prompt, answers required in order) +
  synthetic paired arithmetic with shared numbers. Model:
  Qwen2.5-7B-Instruct, LoRA r=16, dual-thread SFT vs standard
  SFT vs multi-task interleaving (examples interleaved across
  batches, not within a sequence). Kill unless cross-
  contamination errors fall ≥ 40% relative with ≤ 1 pp drop on
  single-problem accuracy and no collapse on the second answer
  (second-answer accuracy within 2 pp of first-answer accuracy).
- **Quick-check:** No exact match found for within-sequence
  splicing of two unrelated problems. Closest, named honestly:
  (i) Mayo et al., "Multitask Learning Via Interleaving" —
  alternates *trials* (whole examples) across training, i.e.
  ordering, not splicing inside one sequence; (ii) "Interleaved
  Reasoning for LLMs via RL" (Xie et al., arXiv:2505.19640) —
  alternates thinking and partial answers within *one* problem,
  with an RL reward, not two problems in one sequence; (iii)
  Pistis / alternating RL and distillation objectives — alternates
  objectives, not sentences. Honest risk: the reviewer may judge
  this a curriculum/ordering variant, and the model may learn to
  treat the interleaving as noise rather than as two threads.

### R6-T4 — Goal Re-statement Insertion: the verbatim question re-inserted after every step
- **Transformation rule (one sentence):** In every multi-step
  training example, the verbatim question is re-inserted after
  each reasoning step in the target (question, step 1, question,
  step 2, question, …, answer), and the model is trained and
  tested in that format.
- **What capability it changes, and why the transformation (not the
  loss, not the architecture) is the active ingredient:** Goal
  retention over long chains — late steps answering the question
  that was actually asked, rather than the question the drifted
  intermediate text implies. In a standard chain the question
  sits at the far end of the context by step 6 and its influence
  is diluted by every intervening token; after insertion the goal
  is *recent* at every step, so each step conditions on the goal
  as its immediate neighbour. Recency is a property of the data
  text, not of the loss (no loss can make a distant token recent)
  and not of the architecture (attention already has the question
  in context — far away). The mechanism is the insertion rule
  itself.
- **Distinct prediction:** Accuracy gain should be concentrated on
  long chains (≥ 6 steps) and on problems whose intermediate
  steps introduce distractor numbers, with ~0 gain on short
  chains (≤ 2 steps) — a falsifiable crossover. And deleting the
  re-statements at test time (same model, question stated once)
  should erase ≥ 80% of the gain, proving the re-statements in
  the data, not a general capability change, are doing the work.
- **Test:** Dataset: GSM8K + MATH-500, split by gold chain length
  (≤ 2 vs ≥ 6 steps) and by distractor-number presence. Model:
  Qwen2.5-7B-Instruct, LoRA r=16, re-statement SFT vs standard
  SFT vs Re-Read prompting at inference (Xu et al.). Kill unless
  long-chain accuracy rises ≥ 3 pp over standard SFT with ≤ 1 pp
  drop on short chains, AND test-time removal of re-statements
  erases ≥ 80% of the gain.
- **Quick-check:** No exact training-data hit found for verbatim
  question insertion after each step. Closest, named honestly:
  (i) Re-Read prompting (Xu et al., 2023) — re-reads the question
  at *inference* time via a prompt, not a training-data
  transformation; (ii) agent checkpoint / goal re-statement
  practice in long-horizon agents — re-states the goal every
  5–10 steps at *inference* time, not in SFT data; (iii)
  Iterative Self-Questioning Supervision (2026) — trains with
  self-*generated* questions and reflection, a training framework
  with new question content, not verbatim insertion of the
  original question. Honest risk: the effect may reduce to
  "longer context / repetition", and the test-time format change
  is a confound the kill threshold is designed to expose.

### R6-T5 — Step Telescoping: adjacent steps deterministically merged into single leaps
- **Transformation rule (one sentence):** Each reasoning chain is
  deterministically rewritten by merging every adjacent pair of
  steps into one combined step (step 1 + step 2 → a single leap
  step stating the combined operation and its result), the
  original full chains are deleted, and the model is trained only
  on telescoped chains.
- **What capability it changes, and why the transformation (not the
  loss, not the architecture) is the active ingredient:** Larger
  inferential leaps per step — composing two operations inside
  one step instead of emitting each separately. What counts as
  "one step" is a property of the training target text, not of
  the loss (a length penalty prices steps but does not teach the
  model *how* to combine them) and not of the architecture. After
  telescoping, the only correct continuations in the data are
  two-operation leaps, so the model must learn the composition
  itself to match the data.
- **Distinct prediction:** Steps per correct solution should fall
  at matched accuracy, and specifically the model should succeed
  on *two-operation-in-one-step* probes (a problem whose gold
  solution requires applying two operations before writing an
  intermediate result) where the baseline needs two steps — while
  if telescoping merely teaches skipping, accuracy on those
  probes should fall, not rise.
- **Test:** Dataset: GSM8K + MATH-500 + two-operation leap probes
  constructed from GSM8K (pairs of steps merged in the probe).
  Model: Qwen2.5-7B-Instruct, LoRA r=16, telescoped SFT vs
  standard SFT vs C3oT / R1-Compress compressed-trace SFT.
  Kill unless steps per correct solution fall ≥ 25% with
  accuracy drop ≤ 1 pp AND leap-probe accuracy beats standard
  SFT by ≥ 3 pp.
- **Quick-check:** CLOSE / likely killed — the CoT compression
  family occupies this space: C3oT (LLM-rewritten whole-trace
  compression), R1-Compress (arXiv:2505.16838, chunk-level
  compression + search, Qwen2.5, MATH500), ReCoDe (reversible
  reasoning codes / supertokens, arXiv:2611.27326), Shorthand
  for Thought (entropy-guided supertokens, BPE merges on traces).
  The claimed distinction is that telescoping is a *deterministic
  adjacent-step merge* (no LLM rewrite, no new tokens, no search)
  and the claim is a *capability* (larger leaps), not efficiency —
  but the reviewer will likely judge it a compression variant,
  since the training data (shorter chains) and the observable
  (fewer steps at matched accuracy) are the same. Ranked last
  for that reason.

---

## DROPPED (8) — with reason

- **D1 — Paraphrase augmentation as the mechanism.** Dropped:
  excluded by the brief (round-5 D6 dropped it); paraphrase
  groups are also R4-8's worst-paraphrase minimax neighbourhood
  and LAP (EMNLP 2025).
- **D2 — Decontamination pipeline as the mechanism.** Dropped:
  excluded by the brief (round-5 D2 dropped it); a pipeline that
  removes contaminated items is a data-cleaning step, not a
  mechanism that changes what can be learned.
- **D3 — Counterfactual augmentation as independent examples
  (twins shuffled apart).** Dropped: R2-10's neighbourhood —
  counterfactual data augmentation trains on flipped examples as
  independent items; R2-10 was killed at 39/100. Only the
  *bundled* form survives, as R6-T2, and only because adjacency
  is a different data property from existence.
- **D4 — Reverse / backward chain training (train on the chain in
  reverse order, or on inverted question↔answer pairs).**
  Dropped: direct hit. REVTHINK (NAACL 2025) augments with
  forward-backward reasoning and multi-task objectives (+13.53%
  avg over 12 datasets); "When Inverse Data Outperforms" (2025)
  builds r1k by inverting s1k examples and shows SFT on reverse
  data alone beats forward SFT. The reverse-chain data transform
  is published, twice.
- **D5 — Delexicalisation / symbol abstraction (replace entities
  and numbers with abstract symbols + a legend).** Dropped:
  already published as delexicalisation. Suntwal et al.
  (arXiv:1909.09868) replace named entities with semantic tags
  for RTE/fact verification (+10% out-of-domain); delexicalised
  data-to-text (Shimorina & Gardent) and delexicalised paraphrase
  generation are the same operation; Lazić et al. (2026) study
  unseen-token generalisation in symbolic reasoning with data
  diversity as one of the fixes. Replacing surface forms with
  placeholders is a 2019 technique, not a new mechanism.
- **D6 — Abductive premise reconstruction as the training target
  (delete one premise, target = the deleted premise, given the
  answer + remaining premises).** Dropped: near-direct hit.
  AbductionRules (arXiv:2203.12186, 2022) fine-tunes pretrained
  transformers to perform abductive reasoning over natural-
  language knowledge bases, and ADGV (Sprague et al.,
  arXiv:2211.00614, 2022) trains abductive generation to recover
  missing premises from a subset of evidence + a goal. Training
  a model to produce the missing premise is published; the only
  remaining distinction (SFT data transform on entailment data
  vs a dedicated abduction system/dataset) is a locus change of
  the kind earlier reviewers killed.
- **D7 — Distractor insertion (insert irrelevant but topical
  sentences between evidence sentences).** Dropped: direct hit
  in the RAG-training family. RAFT (Zhang et al., 2024) trains
  with distractor documents alongside the golden document; the
  operation (add distractors to the training context) is the
  method, published.
- **D8 — Re-tokenisation / BPE-dropout at training or inference
  time.** Dropped: R5-14, already covered; BPE-dropout
  (Provilkov et al., 2020) is the training-time operation and
  R5-14 is the inference-time locus move.

---

## Ranking

1. **R6-T2 Minimal-Pair Bundling** — cleanest quick-check: no exact
   match for adjacency as a data transform; the shuffled-twin
   baseline isolates the claimed active ingredient (co-location)
   by construction, so the test can kill it cleanly. Main risk:
   the reviewer may judge adjacency a locus change of the kind
   earlier rounds killed.
2. **R6-T1 Atomic-Step Unfolding** — no exact match for deleting
   the full chain and training only on per-step examples; the
   step-conditional dissociation is sharp. Main risk: step-
   weighting (step-distill) and structured-trace reformatting
   bracket it, and the reviewer may judge "split the example"
   a re-parameterisation of "weight the steps".
3. **R6-T3 Dual-Thread Interleaving** — no exact match for
   within-sequence splicing of two unrelated problems; the
   contamination-error prediction is sharp and falsifiable.
   Main risk: judged a curriculum/ordering variant (Mayo et al.
   interleave whole trials), and the model may treat the splice
   as noise.
4. **R6-T4 Goal Re-statement Insertion** — no exact training-data
   hit; Re-Read and agent checkpoints are inference-time
   neighbours, not training transforms. Main risk: the effect
   may reduce to repetition / longer context, and the test-time
   format change is a confound.
5. **R6-T5 Step Telescoping** — the deterministic-merge rule is
   distinct from LLM-rewritten compression, but C3oT /
   R1-Compress / ReCoDe / Shorthand for Thought occupy the
   compressed-trace space, and the observable (fewer steps at
   matched accuracy) is identical. Likely killed as a
   compression variant; kept only because the capability claim
   (larger leaps) and the deterministic rule differ from the
   published methods on paper.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any
  of R6-T1–R6-T5 may have prior art the searches missed — R6-T3
  and R6-T4 were searched once each with broad queries, and the
  reviewer should check their neighbourhoods (multitask
  interleaving, Re-Read / re-reading, goal-drift / checkpointing)
  carefully.
- No novelty score is claimed here. The reviewer-agent must assign
  one.
- All survivors use public datasets and open models only, per the
  brief.
- Nothing in rounds 1–5 or the synthesis is re-proposed. The three
  transformations that looked most promising on first generation —
  reverse-chain training, delexicalisation, and abductive premise
  reconstruction — were all killed or near-killed by the quick
  check and are in the DROPPED list (D4, D5, D6), which is the
  round-6 angle working as intended: the data-augmentation
  literature of 2019–2025 already contains several of these
  operations, and the quick check caught them before a full
  review was spent.
- The structural worry for the whole slice, stated in advance:
  a data transformation is, by definition, one step removed from
  the model — and several survivors may fail not because the
  operation is published, but because the reviewer judges the
  transformation a re-parameterisation of a loss weight, a
  prompt, or a curriculum ordering (the round-4 failure mode:
  a change of implementation is not a change of mechanism).
  The kill thresholds above are written so that the decisive
  baseline in each test is the *same operation in a different
  layout* (shuffled twins, full chain, single thread, once-
  stated question, compressed trace) — if the layout change
  does not matter, the candidate dies on its own terms.

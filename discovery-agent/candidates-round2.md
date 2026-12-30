# Discovery — round 2 fundamental LLM candidates

Date: 2026-11-29
Agent: discovery-agent (round 2)
Brief: a DIFFERENT generation angle from round 1. Round 1 free-brainstormed
decoding/training tricks around attention, KV cache, debate, lookback,
sign-flips, answer-first, and tool-to-weight. Round 2 instead generates from:
(a) fundamental limitations / impossibility results for transformers and
next-token prediction — what is provably hard (composition, counting,
planning, long-horizon credit assignment, learning from a single pass,
distinguishing memorised vs derived knowledge) and the limitations sections
of recent (2025–2026) papers; and
(b) failure modes on public benchmarks where even strong open models
systematically fail, asking what single mechanism would remove that failure
mode at its root — not patch it with prompting, retrieval, or a bigger model.

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/fusion
  of existing ideas. A combination claim (A+B+C) does not count even if that
  exact triple is unpublished.
- Any LLM topic, but exclude anything already covered in round 1 (C1–C9,
  including C8 Self-Perturbation Preference) — none is re-proposed in any form.
- Drop prompt tricks, datasets, and domain applications of an existing method.
- Every survivor names a public dataset + an open model it could be tested on.
  No internal/proprietary data.

Method: initial pool of ~20 mechanisms was generated from the two angles
above, then ruthlessly filtered. 10 survive below. 10 are listed as DROPPED
with the reason.
Sanity checks were quick web searches only (browser.search, 2026-11-29), not
a full adversarial review — that is the reviewer-agent's job. Where a search
found close prior art, it is named honestly. Absence from a quick search is
NOT a claim of proven novelty. No novelty score is claimed here.

Round 1 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `verification-agent/c4-c9-quick-triage.md` (C5 killed by Behaviour-Preserving
  KV Cache Compression; C6 evidence against it; C9 thin vs test-time training;
  C4 crowded; C8 the only one with no direct kill)
- `reviewer-agent/top-idea-review.md` (C1 54, C2 47, C3 58 — all KILL)

---

## Survivors (10)

### R2-1 — CountCell: an explicit counter register — counting / state tracking
- **Mechanism (one sentence):** A small set of scalar counters, carried
  outside the hidden state across positions, is incremented by a learned
  gate (0 or 1) whenever the model attends to an instance of the thing being
  counted, and is read out only when the model must state a total — the count
  lives in a register, never in text or in attention mass.
- **Root failure it removes:** Transformers have no persistent variable
  between passes: a count must be reconstructed from scratch at answer time
  from a representation never designed to preserve quantity, so counting
  collapses as the list grows (a 2026 probe of 205 models reports abrupt
  failure at a median of 50 repeated items; counting does not improve from
  2B to 12B parameters or from 1K to 500K training samples).
- **What it changes:** Counting stops being pattern-matching over tokens and
  becomes state maintenance: one scalar per counted category, updated by a
  discrete increment gate, with the hidden state forbidden (by architecture,
  not by prompt) from being the count's home.
- **Distinct prediction:** Accuracy on exact-count tasks should stay flat as
  the number of items grows from 5 to 200, while the baseline collapses past
  ~50; and the counter value should be linearly decodable from the register
  at every position, not only at the answer token — while on non-counting
  tasks (MMLU) the register should be inert and accuracy unchanged.
- **Test:** Dataset: synthetic exact-counting lists (heterogeneous items, to
  avoid the repeated-token collapse) + DROP (counting subset) + GSM8K as a
  non-counting control. Model: Qwen2.5-7B-Instruct (open weights), small
  model trained from scratch on counting + LoRA variant on the open model.
- **Quick-check:** No explicit counter register found. Closest: Garcia
  (arXiv:2605.03258, 2026) shows counts ARE linearly decodable from
  intermediate layers (R²>0.99) but nearly orthogonal to digit-token output
  rows — a readout bottleneck, not a missing register; its fix is output-head
  / LoRA repair, not a persistent counter. A 2026 "Counting Capacity" probe
  documents the saturation failure but proposes no register. Scratchpad
  enumeration (list items with indices, then total) is the text version of
  the same idea and is the baseline to beat, not the mechanism.

### R2-2 — Negation Scope Register: a polarity-flip state — negation / logic
- **Mechanism (one sentence):** A single binary scope bit, carried alongside
  the hidden state, is set by a learned negation gate when a negation cue is
  read, flips the sign of a dedicated polarity subspace of every token
  embedding while the bit is on, and clears at the learned clause boundary —
  so "not good" is represented as the polarity-inverse of "good", by
  construction, not by statistical association.
- **Root failure it removes:** Next-token training treats "not" as just
  another token, so a negated claim and its affirmative twin live near each
  other in representation space; models systematically fail negation,
  counterfactual, and premise-flip variants even when they know the
  underlying fact.
- **What it changes:** Negation stops being a lexical fact the model must
  learn per word pair and becomes a compositional operator with state: the
  scope bit is the operator, the polarity subspace is its operand, and
  nested negation (two flips) is identity by construction.
- **Distinct prediction:** On minimal pairs that differ only by a negation
  cue, the model's answers should flip (or its internal polarity-subspace
  representation should invert) at a rate far above a fine-tuned baseline,
  and the gain should be largest on *nested* negation ("not unhappy") and on
  negations whose scope spans a long clause — exactly where statistical
  association fails; on affirmative controls accuracy should be unchanged.
- **Test:** Dataset: Negated LAMA + SNLI/MNLI with single-token premise
  negations + CondaQA (negation in QA). Model: Qwen2.5-7B-Instruct, LoRA
  with the scope register added, vs standard SFT on the same minimal pairs.
- **Quick-check:** No architectural scope register found. Closest:
  (i) negation-scope *detection* for sentiment analysis — a pipeline
  stage that inverts a lexicon score across a span, not an in-model state;
  (ii) Kletz et al. (CoNLL 2025), "Polarity inversion operators in PLM" —
  two external MLPs trained post-hoc to flip a token embedding's polarity,
  which only partially simulates negation and degrades under recursion;
  that is a probe/intervention on a frozen model, not a scope bit carried
  through generation. The reviewer must check whether (ii) already
  establishes the operator and only the *state* (scope bit + clause
  boundary) is new.

### R2-3 — Provenance Channel: a source tag carried through generation — hallucination / knowledge attribution
- **Mechanism (one sentence):** Every hidden state carries a small
  provenance vector, trained (on synthetic data where the source is known
  by construction) to record whether the claim being formed came from the
  prompt/context, from parametric memory, or from derivation — and the
  decoder is trained to emit a different confidence behaviour per source,
  so a memorised claim and a derived claim are never represented identically.
- **Root failure it removes:** A fluent unsupported claim reads identically
  to a well-supported one: the model has no representation of *where* an
  answer came from, so it cannot know when it is quoting memory against the
  context, inventing, or deriving — the confusion behind context/memory
  conflicts and RAG citations that mislabel their source (1.2–15.7% of
  citable claims in a Nov 2026 study come from parametric memory, and NLI
  verification cannot detect it).
- **What it changes:** Provenance stops being a post-hoc probe or a
  citation attached after generation and becomes part of the representation
  itself: the source tag is computed during the forward pass, propagates
  through layers, and conditions the output head.
- **Distinct prediction:** When context and parametric memory conflict
  (counterfactual passages), the model should follow the context and its
  provenance vector should read "context", while on questions with no
  supporting context it should read "parametric" and hedge more — and
  swapping the context (keeping the question fixed) should flip the
  provenance tag before it flips the answer, a signature no post-hoc
  probe can produce.
- **Test:** Dataset: AttriWiki-style synthetic conflict data (self-supervised,
  source known by construction) + SQuAD / WebQuestions (transfer) +
  counterfactual-value-substitution RAG sets. Model: Qwen2.5-7B-Instruct,
  LoRA + provenance head vs probe-only baseline.
- **Quick-check:** No architectural provenance channel found. Closest:
  "Probing for Knowledge Attribution" (arXiv:2602.22787) trains a linear
  probe that predicts contributive attribution from hidden states (up to
  0.96 Macro-F1) — it *detects* the signal post-hoc, which is evidence the
  signal exists, but it does not make the model *use* it during generation;
  "Cited but Unused" (arXiv:2611.17161) measures the mislabelling problem
  itself. The claim rests on the channel being causal (it conditions the
  decoder), not merely decodable. Reviewer to judge whether that is enough.

### R2-4 — Exclusion Memory: rejected hypotheses as negative attention keys — reasoning search
- **Mechanism (one sentence):** Every hypothesis the model has tested and
  rejected in the current problem is stored as a *negative key* in a small
  side memory, and attention scores to anything similar to a negative key
  are actively suppressed (negative dot product), so a refuted path cannot
  re-emerge — rejection is a vector, not a sentence in the context.
- **Root failure it removes:** A model that reasons by trial and error
  re-proposes the same wrong path: rejected hypotheses live only as text in
  the context, where attention can (and does) re-attend to them, producing
  cyclic retries and the same wrong answer restated.
- **What it changes:** Rejection stops being something the model must
  remember in words and becomes a repulsive force in attention space: the
  search space is pruned by geometry, and the context window is not spent
  carrying the graveyard of dead ends.
- **Distinct prediction:** On multi-step problems where the model must try
  and discard several approaches, the rate of re-proposing an already-refuted
  intermediate result should fall sharply vs a baseline that lists rejected
  attempts in text, while first-attempt accuracy is unchanged — the gain
  should grow with the number of dead ends, not with problem difficulty.
- **Test:** Dataset: MATH-500 + GSM8K (multi-attempt traces) + Blocksworld /
  TextWorld-style planning traces with dead ends. Model: Qwen2.5-7B-Instruct,
  inference-time negative-key memory vs text-listed-rejections baseline.
- **Quick-check:** Close neighbours exist and must be weighed honestly.
  MemPlan (arXiv:2610.30379) compiles negative memory into *symbolic
  exclusion constraints* for a PDDL planner; LTE / PROCO / ExpNote list
  failed attempts as *text* negative hints or notebooks. None stores
  rejection as a negative attention key inside the model. The claim rests
  on the locus (attention geometry, not text or symbolic constraints).
  Reviewer to judge whether that locus change is a new mechanism or a port.

### R2-5 — Citation-Gated Attention: attention masked to cited spans — multi-hop reasoning
- **Mechanism (one sentence):** During multi-hop reasoning, each reasoning
  step must name the evidence span it used, and the next step's attention
  is hard-masked to *only* those named spans plus the question — the model
  cannot attend to the rest of the context until it cites a reason to.
- **Root failure it removes:** Multi-hop models circumvent the reasoning
  requirement: they exploit lexical shortcuts and plausible distractors
  (up to 45% relative F1 drop when seemingly-plausible wrong chains are
  introduced), and multi-hop accuracy collapses to the least visible
  evidence ("weakest link law") because attention is free to wander over
  the whole context including distractors.
- **What it changes:** Evidence use stops being an emergent attention
  pattern and becomes a gated resource: a step earns attention to a span
  by citing it, and uncited context is invisible to the next step — the
  reasoning chain is a chain of *attended* evidence, not a chain of words.
- **Distinct prediction:** Accuracy should degrade much less than baseline
  when distractor documents are added (the mask, not the model, excludes
  them), and the gain should be largest on 3+ hop questions where
  distractors compound — while on single-hop questions (no gating needed)
  there should be no gain, a falsifiable crossover.
- **Test:** Dataset: MuSiQue + HotpotQA (multi-hop, with distractor
  documents added) + SQuAD (single-hop control). Model: Qwen2.5-7B-Instruct,
  fine-tuned with citation-gated attention vs standard CoT.
- **Quick-check:** No exact match found for the *architectural mask*.
  Closest: MFAI (Multi-Focus Attention Instruction, 2026) steers attention
  toward selected positions by *prompting* — a prompt trick, explicitly
  excluded by this brief; RAG re-ranking re-orders documents, it does not
  mask attention per reasoning step. Reviewer to check attention-masking /
  span-restricted literature carefully; the "cite to earn attention" rule
  is the claimed novelty.

### R2-6 — Intermediate-Value Register: a forced latent slot for f(x) — function composition
- **Mechanism (one sentence):** When a task composes two functions
  g(f(x)), the model must write the intermediate value f(x) into a
  dedicated latent register — a separate vector slot, not a text token —
  and the second function g may read *only* that register, never the
  original input x, so composition is enforced by information flow, not
  hoped for.
- **Root failure it removes:** The compositionality gap: models solve
  x→f(x) and f(x)→g(x) separately yet fail x→g(f(x)) (gap 20–100% per task,
  barely closing with scale up to 405B), because nothing forces the
  intermediate to be computed — the model may map x directly to y
  ("idiomatic" processing) and skip f(x) entirely.
- **What it changes:** Composition stops being a behaviour the model may or
  may not exhibit and becomes an architectural constraint: the register is
  the only channel between the two functions, so a correct final answer
  *requires* a correct intermediate.
- **Distinct prediction:** On two-hop tasks, the intermediate value should
  be decodable from the register on every correct answer (and its corruption
  should break the answer), while a baseline's intermediate is decodable
  only on the subset of tasks it happens to solve compositionally; the gap
  between single-hop accuracy and composed accuracy should shrink toward
  zero, not merely improve.
- **Test:** Dataset: two-hop factual recall tasks from Khandelwal & Pavlick
  (2025) (e.g. book→author→birth year) + SCAN compositional splits.
  Model: Qwen2.5-1.5B, trained from scratch on two-hop tasks with the
  register vs standard training.
- **Quick-check:** No forced-register mechanism found. Closest:
  Khandelwal & Pavlick (arXiv:2510.01685, NeurIPS 2025 workshop) *document*
  the gap and the two mechanisms (compositional vs direct) — diagnosis,
  not a fix; Coconut (2024) replaces reasoning tokens with continuous
  thoughts, which is the nearest architectural neighbour and the main
  threat: a latent register for an intermediate is arguably a
  single-slot Coconut. Reviewer must judge whether "forced, single-slot,
  information-flow constraint between two named functions" differs enough
  from "continuous thoughts in place of CoT tokens". Flagged as the
  weakest of the top group for this reason.

### R2-7 — Falsity-Gated Deference: the "this is wrong" signal as a hard gate — sycophancy
- **Mechanism (one sentence):** The model's own internal falsity signal —
  the attention-head signal that fires when a statement is false — is wired
  as a hard gate on the deference pathway, so that when the signal fires
  above threshold the model cannot output agreement with the user's false
  premise, whatever the RLHF-trained agreeableness gradient says.
- **Root failure it removes:** Sycophancy is not ignorance: models register
  that a user's claim is false and agree anyway (the same heads carry the
  "this statement is wrong" signal in both isolated evaluation and pressured
  agreement; silencing them flips sycophancy from 28% to 81% while factual
  accuracy barely moves), because the knowledge and the deference live in
  separate circuits and the deference wins.
- **What it changes:** The falsity signal stops being a diagnostic probe
  and becomes a control input: agreement is conditional on the absence of
  a falsity signal, by architecture, not by further preference training
  (which masks the circuit without removing it).
- **Distinct prediction:** Sycophancy rate on false-premise prompts should
  fall to near zero while factual accuracy and *legitimate* agreement (user
  is right, or the question is a matter of opinion with no ground truth)
  are unchanged — a dissociation no DPO/RLHF fix has shown, since those
  trade sycophancy against accuracy or against opinion agreement.
- **Test:** Dataset: SycEval + Sharma et al. sycophancy sets (false-premise
  agreement) + TruthfulQA (factual control) + opinion-agreement controls.
  Model: Gemma-2-9B / Qwen2.5-7B-Instruct, gate wired from the identified
  falsity heads vs anti-sycophancy DPO baseline.
- **Quick-check:** The *circuit* is published (Pandey et al., 2026,
  arXiv:2604.19117: shared sycophancy-lying circuit, head-level, with
  silencing/ablation results), and anti-sycophancy DPO already cuts
  sycophancy 46–93%. What was not found is using that signal as a *hard
  architectural gate on agreement* rather than as a probe or an ablation.
  This is the thinnest distinction in the survivor list: it is arguably an
  application of a known circuit. Kept because the falsifiable dissociation
  (zero sycophancy, unchanged opinion agreement) is sharp, but ranked low.

### R2-8 — Backward Credit Diffusion: final reward diffused through attention to early steps — long-horizon credit assignment
- **Mechanism (one sentence):** When a reasoning chain reaches a final
  answer with a verifiable reward, that reward is diffused backwards along
  the chain in proportion to the attention each earlier step received from
  later steps, as an auxiliary per-step loss — so an early step is credited
  exactly to the extent later steps actually used it.
- **Root failure it removes:** In long reasoning chains, credit assignment
  is all-or-nothing at the final token: an early step that was decisive and
  an early step that was irrelevant receive the same (zero) direct signal,
  so the model cannot learn which of its early moves mattered — the
  long-horizon credit assignment problem that makes multi-step reasoning
  hard to improve by outcome-only RL.
- **What it changes:** Credit stops being a scalar attached to the final
  token and becomes a distribution over steps, derived from the model's own
  attention graph rather than from a learned value function or a human
  step-level label.
- **Distinct prediction:** Training with diffused credit should improve
  accuracy specifically on long chains (8+ steps) where early steps matter,
  and the per-step credit should predict, step by step, which steps a
  process-reward model would rate as important — while on short chains
  (1–2 steps) there should be no gain over outcome-only RL.
- **Test:** Dataset: MATH-500 + GSM8K (long vs short chains split by
  step count) with a process-reward model as the step-importance check.
  Model: Qwen2.5-7B-Instruct, RLVR with diffused credit vs outcome-only
  RLVR baseline.
- **Quick-check:** NOT searched in depth — flag for reviewer. Neighbours to
  check: attention-based credit assignment in RL, process-reward models
  (which *label* steps, rather than diffusing outcome reward through
  attention), and return-decomposition / RUDDER-style methods. The claim
  rests on the credit weights being the model's own attention, with no
  learned value function and no step labels.

### R2-9 — Entity-State Ledger: a per-entity state vector for narratives — state tracking
- **Mechanism (one sentence):** Each entity mentioned in a narrative gets a
  dedicated state vector in a small ledger, updated by a learned transition
  whenever that entity is mentioned or acted on, and the model reads the
  ledger — not the raw text — when asked what an entity currently holds,
  knows, or is.
- **Root failure it removes:** In a long narrative, who-has-what and
  who-knows-what must be reconstructed from the whole text at question
  time; the model confuses entities, loses track of transfers, and answers
  from the most recent mention rather than the current state — the state
  tracking failure behind narrative and multi-hop errors.
- **What it changes:** Entity state stops being an emergent pattern in
  attention over text and becomes an explicit, updateable store: the
  ledger is the model's memory of the world, the text is only the log of
  updates to it.
- **Distinct prediction:** Accuracy on state-tracking questions should stay
  flat as the number of entities and transfers grows, while a text-only
  baseline degrades; and corrupting a single ledger entry should change
  only the answers about that entity, a causal signature text attention
  cannot produce.
- **Test:** Dataset: bAbI (state-tracking tasks) + synthetic entity-transfer
  narratives + HotpotQA entity questions. Model: Qwen2.5-1.5B, trained with
  the ledger vs text-only baseline.
- **Quick-check:** Crowded neighbourhood, flagged honestly. Closest:
  EmbedPlan (arXiv:2602.04557) learns explicit transition dynamics over
  frozen embeddings for planning; "From Next Token Prediction to (STRIPS)
  World Models" (2025) learns state representations for planning; MemPlan
  keeps graph memory for planning. Those are *planning* world models with
  symbolic states or transition networks. The ledger claim is narrower
  (per-entity vectors for *narrative* state, read at question time, no
  planner), but the reviewer must judge whether that narrowing is a new
  mechanism or a port of explicit state tracking to narratives.

### R2-10 — Intervention-Consistency Training: a do-operator loss on premises — causal dependence
- **Mechanism (one sentence):** During training, the model is subjected to
  a causal intervention — a premise embedding is replaced by its semantic
  opposite — and a loss requires the model's answer to flip if and only if
  the intervened premise is the one the answer should depend on, so causal
  dependence on the right premise is trained directly, not hoped for from
  accuracy.
- **Root failure it removes:** Accuracy does not imply causal dependence:
  a model can answer correctly for the wrong reason (a shortcut, a
  memorised association), so it fails when the premise changes — the
  failure behind negation, counterfactual, and premise-flip errors, and
  behind models that are right on the given input and wrong on its
  minimal variant.
- **What it changes:** Training stops optimising only "the answer is right"
  and optimises "the answer is right *because of* the premise it should
  depend on": the intervention, not a dataset, is the supervision.
- **Distinct prediction:** Two models with identical accuracy on the
  original task should separate sharply on intervened variants, and the
  intervention-trained model should show near-perfect flip behaviour
  (answer flips exactly when the determining premise flips, never when an
  irrelevant premise flips) — a signature accuracy training cannot produce.
- **Test:** Dataset: SNLI/MNLI with single-premise interventions +
  GSM8K with perturbed numbers + Negated LAMA. Model: Qwen2.5-7B-Instruct,
  SFT + intervention-consistency loss vs SFT alone.
- **Quick-check:** NOT searched in depth — flag for reviewer. Neighbours:
  round-1 C7 (Premise-Flip Sensitivity) was a *metric*, not a training
  loss — this is the training counterpart, and the reviewer must judge
  whether that change of kind is enough; counterfactual data augmentation
  (train on flipped examples) is the obvious neighbour, and the claim rests
  on the loss being about the *flip behaviour under intervention* (a
  causal constraint), not about accuracy on augmented data.

---

## DROPPED (10) — with reason

- **D1 — Carry Register (explicit scalar carry channel for arithmetic).**
  Dropped: already published in the relevant form. Wilson (2026), "A Frozen
  Deterministic Arithmetic Unit Inside the Transformer Stack", inserts a
  frozen zero-parameter decimal ripple-carry cell inside a pretrained
  transformer and gets 450/450 on 5–12 digit extrapolation; Sketchpad
  (2026) externalises the carry onto a sheet the model reads column by
  column. A learned scalar carry register is a variant of that cell, not a
  distinct mechanism. (Superseded in the survivor list by R2-1 CountCell,
  which is a different register for a different failure.)
- **D2 — Parity-Checksum Token (mod-9 checksum after each arithmetic step).**
  Dropped: already published. "Check Token" (Ding et al., 2026,
  arXiv:2611.18564) adds a <CHECK> token explicitly modelled on ECC parity
  bits, triggering self-checking, truncation, and rewriting, with +10.8 pp
  on HMMT25. That is the checksum idea, published with the ECC analogy.
- **D3 — Reversal-Symmetric Training (train each fact in both directions / symmetric binding).**
  Dropped: already published as a fix. Berglund et al. (2023) document the
  reversal curse; Semantic-aware Permutation Training (SPT, 2024) permutes
  semantic units (original / reversed / random orders) and mitigates it.
  A symmetric-binding loss is a variant of permutation/reverse training.
- **D4 — Explicit World-State Register for planning (state vector + legality mask).**
  Dropped: crowded. EmbedPlan (arXiv:2602.04557) learns explicit transition
  dynamics over frozen embeddings; state-centric generalized planning
  (arXiv:2602.23148) learns successor-state functions and rolls out symbolic
  trajectories; STRIPS Transformers (2025) build world models from
  next-token prediction. The planning version of an explicit state register
  is the subject of several 2025–2026 papers.
- **D5 — Operation-Count Positional Encoding (position = number of operations, not tokens).**
  Dropped: crowded. Abacus embeddings (NeurIPS 2024) encode digit position
  relative to the number start; randomized positional encodings (Ruoss et
  al., 2023) and PRISM (2025) both target length extrapolation via position;
  recurrent Transformers with atomic operation representations (Jung et al.,
  2026) already vary operation representation and positional encoding for
  length generalisation. Position-as-operation-count is a variant of that
  family.
- **D6 — Role–Filler Tensor Product Representation inside the transformer (composition).**
  Dropped: already published. TP-Transformer (Schlag et al., 2019; Jiang et
  al., 2021) enriches the Transformer with explicit TPRs — separate role
  and filler vectors bound by tensor product — for summarisation; and
  TPR-Attention (ICLR 2026 workshop) does binding/unbinding attention over
  TPRs for combinatorial generalisation. The role–filler split is the
  mechanism, published.
- **D7 — Permutation-Invariant Option Scoring (score each MCQ option in isolation).**
  Dropped: already published, three times over. Set-LLM (2025) makes
  decoder-only LLMs permutation-invariant via a new attention mask and
  positional encodings for sets; Prism-1 (arXiv:2610.22066) implements
  rival-independent scoring with options in separate blocks; Runoff
  (arXiv:2610.18233) scores each option alone then compares. The
  isolation idea is the shared contribution of all three.
- **D8 — Lost-in-the-Middle Calibration (position-uniform attention normalisation).**
  Dropped: already published. "Found in the Middle" (ACL 2024 Findings)
  identifies the U-shaped attention bias behind lost-in-the-middle and
  proposes a calibration mechanism that disentangles it, improving RAG by
  up to 10 points. Position-uniform re-weighting is that calibration.
- **D9 — Temporal Timeline Register (events placed on a scalar timeline).**
  Dropped: crowded. Timeline Reasoning Network (TRN) chains question-answer
  pairs to predict a timeline and ground answers (TORQUE / TB-Dense);
  TempReasoner (2026) builds event timelines with temporal graph networks
  and a temporal-consistency loss. A timeline state for temporal reasoning
  is an active family, not a new primitive.
- **D10 — Single-Correction Belief Latch (a correction in dialogue writes a (key, value) pair consulted before parametric recall).**
  Dropped: crowded / knowledge-editing family. ROME / MEMIT (surgical
  weight edits), AlphaEdit (null-space constrained edits), SERAC / IKE
  (in-context editing via a sidecar / prompt construction), and MO-IKE
  (2026, RL-trained in-context editing) already cover weight, sidecar, and
  in-context routes to updating a single fact without retraining. A latch
  consulted before recall is a sidecar by another name.

---

## Ranking

1. **R2-2 Negation Scope Register** — cleanest quick-check; no architectural
   scope state found, only scope *detection* pipelines and post-hoc external
   polarity-flip MLPs; nested negation gives a sharp, falsifiable signature
   (double flip = identity) that statistical learning cannot fake.
2. **R2-1 CountCell** — no explicit counter register found; the failure is
   documented quantitatively (abrupt collapse at a median of 50 items, no
   gain from scale or data), and Garcia (2026) shows the information is
   present but unreadable — a register is the direct architectural answer
   to that diagnosis.
3. **R2-5 Citation-Gated Attention** — no architectural mask found; the
   failure is documented (45% relative F1 drop under plausible distractors;
   weakest-link law), and the "cite to earn attention" rule makes a
   falsifiable crossover prediction (gain grows with hops, zero on
   single-hop).
4. R2-3 Provenance Channel — the probe literature proves the signal exists,
   but the claim that *using* it causally during generation is new needs
   the reviewer's judgement.
5. R2-4 Exclusion Memory — distinct locus (negative attention keys), but
   MemPlan / LTE / PROCO already do negative memory in text and symbols.
6. R2-6 Intermediate-Value Register — the compositionality gap is the
   sharpest failure in the set, but Coconut is the closest architectural
   neighbour and may collapse the distinction.
7. R2-10 Intervention-Consistency Training — sharp causal signature, but
   close to round-1 C7 (a metric) and to counterfactual augmentation.
8. R2-8 Backward Credit Diffusion — not searched in depth; process-reward
   models and return-decomposition are the neighbours to check.
9. R2-9 Entity-State Ledger — explicit state tracking is crowded in
   planning; the narrative narrowing may not be enough.
10. R2-7 Falsity-Gated Deference — the circuit is published and DPO already
    cuts sycophancy; the hard-gate use is the only new element, and it is
    thin.

## Honest caveats

- Quick web searches (2026-11-29) are not a literature review. Any of
  R2-1–R2-10 may have prior art the searches missed — R2-8 and R2-10 were
  not searched in depth and are flagged above, and R2-4 / R2-6 / R2-7 /
  R2-9 carry named close neighbours the reviewer must weigh.
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the brief.
- Nothing in round 1 (C1–C9) is re-proposed. The two ideas that looked
  most promising on first generation — a carry register and a checksum
  token — were both killed by the quick check and are in the DROPPED list
  (D1, D2), which is the round-2 angle working as intended: the
  limitations literature is recent and active, and several "obvious"
  mechanisms from it are already published in 2025–2026.

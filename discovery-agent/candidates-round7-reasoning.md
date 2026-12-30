# Discovery — round 7 fundamental LLM candidates (reasoning / math slice)

Date: 2026-12-01
Agent: discovery-agent (round 7, reasoning/math slice)
Brief: the ROUND 7 ANGLE — failure modes of the STRONGEST OPEN MODELS
on public benchmarks in the last 12 months, traced to ONE root cause.
Start from a documented, measured failure, trace it to ONE root cause,
propose ONE single mechanism that removes that root cause. This slice
covers REASONING / MATH failures only (GSM8K, MATH, AIME,
Olympiad-style, multi-step reasoning).

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a
  combination/fusion of existing ideas.
- Any LLM topic within reasoning/math, but exclude anything already
  covered in rounds 1–6 (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10,
  R5-1–R5-15, R6-1–R6-15) and in the synthesis (Persistent Confidence
  Channel; latent-feedback widening; origin-gated attention;
  dynamic-token intermediate; uncertainty-targeted self-perturbation
  DPO) — none is re-proposed in any form. In particular: no lookback
  repair, no Koopman planning, no trace-length invariance, no
  atomic-step unfolding, no step telescoping, no answer-only loss,
  no count register, no carry register, no checksum token, no
  confidence channel, no exclusion memory, no credit diffusion,
  no intermediate-value register.
- Drop prompt tricks, datasets, domain applications of an existing
  method, and any candidate that is really a combination.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: failures were grounded in published measurements first
(searches 2026-12-01), then traced to a root cause, then a mechanism
was proposed. Sanity checks were quick web searches only, not a full
adversarial review — that is the reviewer-agent's job. Where a search
found close prior art, it is named honestly. Absence from a quick
search is NOT a claim of proven novelty. No novelty score is claimed
here.

Round 1–6 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/candidates-round5.md` (R5-1–R5-15)
- `discovery-agent/candidates-round6.md` (R6-1–R6-15)
- `discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
  Channel 43/100 KILL)

## A note on the angle's premise

AIME itself is nearly saturated at the frontier: AIME 2025 (Artificial
Analysis / BenchLeader, Nov–Dec 2026) has Qwen3-235B-A22B-2507
(thinking) at 91–94%, DeepSeek-R1-0528 at 87.5%, DeepSeek V3.2
Speciale at 96.7%. The systematic failures of strong open models
in the last 12 months are therefore NOT "frontier models fail AIME"
— they are (a) small-to-mid open models failing the same tasks
(Qwen3-8B ~75%, DeepSeek-R1-Distill-Qwen-7B ~55–68% on AIME 2025;
Llama-3.1-70B multiplication at 0% past 3 digits), (b) failures that
survive scale on harder sets (51.8% of correct-answer Omni-MATH
solutions contain an erroneous step, ProcessBench), and (c)
robustness failures that benchmarks hide (GSM-Symbolic variants,
unsolvable problems, constraint-violating problems). All five
candidates below are grounded in (a)–(c), not in frontier AIME
scores.

One grounding caveat, stated up front: the GSM-Symbolic finding
itself was partly re-evaluated in 2026 (Długosz et al.,
arXiv:2605.28700) — only 8 of 20 re-tested open models show a
statistically significant drop, and a shifted integer distribution
toward larger values explains about half the remaining cases. The
re-evaluation still identifies distinct per-model failure profiles,
including "fragility of variable binding" and "arithmetic
limitations", which are the profiles R7-R1 and R7-R2 below are
built on — but the headline "up to 65%" drop (Phi-3-mini, GSM-NoOp)
should be cited with the re-evaluation attached, not alone.

---

## Survivors (5)

### R7-R1 — Residue Number System (RNS) Arithmetic: a carry-free number representation — arithmetic / representation
- **Documented failure (with numbers):** Multi-digit multiplication
  collapses with operand length, and scale does not save it. Rai et
  al. (NYU, Fall 2024) tested GPT-4o-mini, LLaMA-3.1-70B,
  LLaMA-3.1-8B and Gemma-2B on an arithmetic length-generalisation
  set: addition holds to ~6 digits, but multiplication "drops to 0%
  accuracy after 3-digit numbers". A 2026 tiny-transformer study
  (arXiv:2610.09003) reports the same boundary from the other side:
  performance "collapses to 0.00% on unseen 4-digit operands".
  Calculation errors are not a corner case: in a 1,000-problem GSM8K
  error analysis (gpt-3.5-turbo, arXiv:2510.08595, Oct 2025),
  calculation error is the first point of failure in 33.1% of all
  failed traces (reasoning error 49.7%, misinterpretation 11.3%).
  The error structure is diagnostic: "Close enough?" (NeurIPS 2026,
  16,991 multiplication problems, small Qwen/Llama/Gemma models)
  finds lower-order-column errors predominantly preserve parity
  while higher-order digit errors are off-by-one carry failures —
  the carry chain is where it breaks. And Levy & Geva
  (arXiv:2410.11781, 2025) show why: LLMs represent numbers
  digit-wise in base 10, not by value, so errors are close in
  *digit space* rather than in value space (e.g. "633" for "833").
- **Single root cause traced to:** A number is represented as a
  digit string, so every arithmetic operation is a serial carry
  chain across positions: one failed carry corrupts every higher
  digit. The representation itself forces carry propagation; the
  failure mode (higher-digit off-by-one, 0% past 3–4 digits) is
  exactly the signature of a broken carry chain, not of missing
  arithmetic knowledge — the same models compute single-digit
  sub-products correctly.
- **Mechanism (one sentence):** Represent every integer as its
  residues modulo a fixed set of small pairwise-coprime moduli
  (e.g. 7, 11, 13, 17, 19, 23), embedded as a residue tuple, so
  addition, subtraction and multiplication proceed residue-wise in
  parallel with no carry chain at all, and the decimal answer is
  reconstructed only at the end by the Chinese Remainder Theorem.
- **What it changes:** Arithmetic stops being serial digit
  manipulation with carry propagation and becomes parallel
  small-modulus arithmetic: a longer operand adds residues (in
  parallel), not a longer carry chain, so digit length stops being
  the variable that kills accuracy.
- **Distinct prediction:** Accuracy on multiplication/addition
  should stay flat as operand digit-length grows from 2 to 6
  digits (baseline collapses to ~0% by 4 digits), and the residual
  error signature should change: no more off-by-one carry failures
  concentrated in higher-order digits — errors, when they occur,
  should be confined to a single residue (wrong mod one modulus)
  rather than corrupting all higher digits. And causally:
  corrupting one residue should change the answer in exactly the
  CRT-predicted way, a signature digit-string arithmetic cannot
  produce.
- **Test:** Dataset: synthetic multi-digit arithmetic (addition /
  multiplication, 1–7 digit operands, error-class split by digit
  position) + GSM8K with scaled numbers + MATH-500. Model:
  Qwen2.5-1.5B trained from scratch with RNS number embeddings
  (residue-tuple input encoding, CRT reconstruction head), vs
  standard digit-token model, vs Wilson frozen carry-unit model,
  vs the positional-encoding multiplication fix. Kill unless
  multiplication accuracy at 4–5 digits beats the best baseline
  by ≥20 pp with no drop at 1–2 digits, AND the carry-failure
  error signature is absent (higher-digit errors no longer
  dominate the error distribution).
- **Quick-check:** No LLM-arithmetic RNS paper found. RNS in ML
  is hardware inference acceleration only: Arm/Winograd INT8 CNNs,
  Residue-Net (ASPDAC 2021), "Applying the Residue Number System
  to Network Inference" (arXiv:1712.04614) — all use RNS to make
  *inference hardware* cheaper, never as a representation the model
  reasons with. Closest, named honestly: (i) Wilson (2026), "A
  Frozen Deterministic Arithmetic Unit Inside the Transformer
  Stack" — a frozen decimal ripple-carry cell, 450/450 on 5–12
  digit extrapolation — which is the *opposite* approach (it fixes
  the carry rather than eliminating it), and was already the killer
  of round-2 D1; (ii) "Positional Description Matters for
  Transformers Arithmetic" (2023) — 15-digit multiplication via
  positional-encoding changes, a different fix for the same
  failure; (iii) xVal (continuous value embeddings) and the
  Fourier/helix number representations (mechanistic findings, not
  a training representation). Reviewer must judge whether
  "carry-free representation" differs enough from "carry-fixing
  unit" (Wilson) to be a new mechanism, or is the same fix with
  the carry moved rather than removed.

### R7-R2 — Unbound-Variable Placeholder: "not yet determined" as a first-class chain state — underdetermination / premature commitment
- **Documented failure (with numbers):** ReliableMath
  (arXiv:2507.03133, Jul 2025): "LLMs fail to directly identify
  unsolvable problems and always generate fabricated responses" —
  on unsolvable math problems, models fabricate reasoning and
  answer instead of identifying unsolvability, and small models
  show no progress even with reliable prompts. Du & Hu (EMNLP
  2026, arXiv:2608.29109) explain why it is not ignorance: across
  instruction-tuned models from 1.7B to 70B, a single linear
  direction in the hidden state separates answerable from
  structurally impossible math prompts — the model *represents*
  impossibility before generation — yet that direction is nearly
  orthogonal to the safety-refusal direction, so the signal exists
  but is not routed into behaviour. The same fabrication shows up
  inside solvable problems: GSM-Symbolic's GSM-NoOp (Mirzadeh et
  al., arXiv:2410.05229) — adding one seemingly-relevant but
  irrelevant clause drops accuracy by up to 65% across 25 models —
  the model invents a use (a value, a role) for a quantity that
  has none.
- **Single root cause traced to:** The reasoning chain has no
  representation for "this quantity is not yet determined" — every
  quantity the model needs must be a concrete value, so an
  underdetermined quantity is *guessed* (fabricated) at the point
  it is first needed, and everything downstream conditions on the
  guess as if it were fact. The model cannot carry an unknown
  forward, so it cannot wait for the constraint that would
  determine it, and cannot report that none exists.
- **Mechanism (one sentence):** A learned placeholder token [?]
  with an unbound-variable embedding is emitted whenever a needed
  quantity has no determining constraint in the problem, and a
  learned binding operation replaces the placeholder with a value
  only when a later step derives one — if any placeholder is still
  unbound at the end, the model must answer "underspecified"
  instead of a number.
- **What it changes:** Underdetermination stops being invisible (a
  guessed number) and becomes a first-class state in the chain:
  the chain is a partial assignment, not a sequence of guesses —
  the model can carry an unknown forward, bind it late when its
  constraint arrives, or report it unbound.
- **Distinct prediction:** On problems with an underdetermined
  intermediate (a quantity fixed only by a later condition, or
  never fixed), the placeholder model should beat the baseline
  specifically by *not* guessing early; on ReliableMath unsolvable
  problems it should identify unsolvability far above baseline,
  while on fully-determined GSM8K problems accuracy is unchanged —
  a falsifiable crossover. And causally: replacing a bound value
  with a placeholder mid-chain should force re-derivation or an
  "underspecified" answer, never a confident guess.
- **Test:** Dataset: ReliableMath unsolvable/solvable splits +
  GSM8K (fully-determined control) + synthetic
  underdetermined-intermediate problems (a quantity fixed only by
  a later clause, vs never fixed). Model: Qwen2.5-7B-Instruct,
  LoRA, placeholder token + binding loss vs standard SFT and vs
  Asaria abstention LoRA. Kill unless unsolvable-identification
  rises ≥20 pp over the best baseline with ≤1 pp drop on solvable
  GSM8K, AND the gain is concentrated on problems with
  underdetermined intermediates.
- **Quick-check:** No in-model placeholder-and-binding mechanism
  found for word problems. Closest, named honestly: (i)
  In-Context Algebra (ICLR 2026, arXiv:2512.16902) — placeholder
  tokens as pure variables, but a *diagnostic task* about emergent
  mechanisms in tiny transformers, not a deferral mechanism for
  word problems; (ii) "Names Don't Matter" / interchangeable-token
  embeddings (OpenReview) — alpha-equivalence for formal logic, a
  renaming problem, not underdetermination; (iii) the
  "compose symbolically, execute in post-processing" proposal
  (Hacker News, 2025) — defers execution to an *external* tool,
  not an in-model placeholder; (iv) Du & Hu (2026) document the
  routing failure and steer along the recognition direction — a
  steering intervention, not a representational placeholder; (v)
  Asaria et al. abstention LoRA (round-1 D7 killer) is the
  abstention baseline, not the mechanism. Reviewer must judge
  whether "a placeholder that can be bound late or left unbound"
  differs enough from "abstention training" (Asaria) and from
  "steering along the recognition direction" (Du & Hu).

### R7-R3 — Blind Step Re-derivation: verification that cannot see the step it checks — verification gap
- **Documented failure (with numbers):** ProcessBench (Zheng et
  al., Qwen team, arXiv:2412.06559, Dec 2024; 3,400
  expert-annotated cases across GSM8K, MATH, OlympiadBench,
  Omni-MATH): GPT-4o as a critic scores only 61.9 F1 at
  identifying the earliest erroneous step. Worse, the failure is
  invisible to final-answer accuracy: on the harder subsets,
  32.2% (OlympiadBench) and 51.8% (Omni-MATH) of solutions with a
  *correct* final answer still contain an erroneous intermediate
  step (18.8% on MATH, 3.5% on GSM8K). The model can generate a
  step it cannot judge — generation and verification are
  asymmetric, and the asymmetry grows with difficulty.
- **Single root cause traced to:** A verifier that *reads* the
  step being judged re-derives the same error — the check shares
  the generator's representations and attends to the step itself,
  so agreement with the step is the default. Verification is not
  independent of generation: the checker sees the answer it is
  supposed to check.
- **Mechanism (one sentence):** To check step k, run a fresh
  forward pass conditioned on the problem and steps 1..k−1 only —
  with step k itself hidden — generate step k independently, and
  accept the original step only if the independent re-derivation
  agrees with it; disagreement rejects the step and restarts
  generation from step k−1.
- **What it changes:** Verification stops being a judgement *about*
  a visible step (a score, a probe, a PRM) and becomes an
  independent re-derivation *without* the step — the checker
  cannot copy the error because it cannot see it; agreement
  between two independent derivations is the evidence, not a
  scalar.
- **Distinct prediction:** It should catch exactly the errors a
  score-based verifier misses — steps the model generates wrongly
  but scores as correct — so its gain over the best PRM should
  concentrate on steps where the model's independent re-derivation
  differs from its stated step, and it should raise ProcessBench
  F1 specifically on the "correct final answer, erroneous step"
  slice; on steps where re-derivation agrees, there should be no
  change.
- **Test:** Dataset: ProcessBench (earliest-error F1) + GSM8K +
  MATH-500. Model: Qwen2.5-7B-Instruct (frozen, decoding-time
  procedure) vs Qwen2.5-Math-PRM-72B (78.3 F1 on ProcessBench),
  ScalePRM (67.5 F1), self-consistency@8, and Weng et al.
  backward verification. Kill unless ProcessBench F1 beats the
  best baseline by ≥5 pp AND the gain is concentrated on the
  correct-answer/erroneous-step slice, with GSM8K/MATH accuracy
  not dropping.
- **Quick-check:** Crowded neighbourhood, flagged honestly.
  Closest: (i) PRMs generally — Qwen2.5-Math-PRM-72B (78.3 F1),
  TIPS-Qwen3-4B (85.2 F1, arXiv:2609.36641) — both *score* steps,
  neither re-derives them blind; (ii) ScalePRM
  (arXiv:2512.03244) — multiple independent verifications per
  step aggregated, but the verifications *see* the step; (iii)
  Weng et al. (EMNLP 2023) — backward verification by masking
  problem conditions and re-predicting them, prompting-based,
  answer-level, and the checker *uses* the conclusion as a
  condition — the opposite information flow from hiding the step;
  (iv) CoVe / verify-and-edit — prompt-based verification loops.
  The claim rests on blindness (the step is hidden) + generative
  re-derivation (not a score) as the active ingredients. Reviewer
  must judge whether that pair differs enough from ScalePRM's
  "multiple independent verifications" and from Weng's backward
  verification, or is the same verification with the input masked.

### R7-R4 — Semantic-Type Plausibility Gate: derived quantities carry a type, and a type violation invalidates the step — constraint violation
- **Documented failure (with numbers):** "Unlicensed Repair"
  (ICLR 2027 under review): on math word problems containing
  impossible quantities (e.g. negative physical quantities),
  across 17 models, pooled accuracy is 49.4% on constraint-
  violating problems (V) vs 88.3% on same-legal controls (S) —
  a ~39 pp gap — and the gap is 63.2 pp on problems with
  inconsistent premises (I) vs 11.8 pp where a repair is justified
  (R). The damning detail: 79.3% of incorrect V responses are
  classified as *acknowledging* a contradiction or relevant
  constraint, and among incorrect I-V responses that recognised
  the inconsistency, 94.8% performed an "unlicensed repair" —
  inventing an unjustified assumption so the problem makes sense
  — instead of stopping. The model recognises the violation and
  answers anyway, by rewriting the problem.
- **Single root cause traced to:** Derived quantities carry no
  semantic type, so a value that violates its type (a negative
  length, a probability above 1, a non-integer count of people) is
  just another token — nothing in the representation marks it
  illegal. With no type to violate, the only available move is to
  "repair" the problem around the impossible value.
- **Mechanism (one sentence):** Each derived quantity is assigned
  a semantic type by a learned head (count, length, money,
  probability, rate, time), and a step whose derived value
  violates its type's constraints (count ∈ ℕ₀, probability ∈
  [0,1], length > 0, money ≥ 0) is rejected and re-derived — a
  type violation invalidates the step, it can never be "repaired"
  by adjusting an assumption.
- **What it changes:** Type legality stops being something the
  model may notice in prose and becomes a property of every
  derived value: an impossible intermediate is a hard error at
  the point it is produced, not a contradiction to be papered
  over downstream.
- **Distinct prediction:** The gain should concentrate on the
  constraint-violating (V) condition and the unlicensed-repair
  rate should fall toward zero, while accuracy on same-legal (S)
  controls is unchanged — a falsifiable crossover. And causally:
  corrupting a derived value to violate its type (e.g. flipping
  a count negative) should trigger rejection at that step, while
  the same corruption on an untyped baseline is accepted.
- **Test:** Dataset: the Unlicensed Repair V/S/T conditions +
  GSM8K (control) + MATH-500. Model: Qwen2.5-7B-Instruct, LoRA,
  type head + rejection rule vs standard SFT, vs Asaria
  abstention LoRA, vs Check Token. Kill unless V accuracy rises
  ≥20 pp toward S with ≤1 pp drop on S, AND the unlicensed-
  repair rate falls ≥50% relative.
- **Quick-check:** No typed-quantity mechanism found. Closest,
  named honestly: (i) PRMs (Qwen2.5-Math-PRM-72B; TIPS) — score
  steps, do not type their quantities; (ii) "Check Token" (Ding
  et al., arXiv:2611.18564) — a generic post-step self-check, not
  a type check; (iii) R2-7 Falsity-Gated Deference (killed
  41/100) — a hard gate on a falsity signal, but it gates
  *agreement with the user*, not the validity of a derived
  quantity; the reviewer must judge whether "type the value,
  invalidate the step" differs enough from "gate on the falsity
  signal". (iv) Du & Hu (2026) recognition-without-routing is the
  same *pattern* (signal exists, behaviour doesn't follow) at a
  different locus — this candidate gives the signal a
  representational home (the type) rather than a steering
  direction.

### R7-R5 — Magnitude–Digit Consistency Gate: the rough-size pathway checks the exact-digit pathway — magnitude errors
- **Documented failure (with numbers):** Anthropic's 2025
  interpretability work (summarised in the "Close enough?"
  literature) finds addition runs on (at least) two internal
  pathways — one estimating the rough size of the answer, one
  computing the last digit — and the model's own explanation of
  how it added does not match what happened inside. "Close
  enough?" (NeurIPS 2026, 16,991 multiplication problems, small
  Qwen/Llama/Gemma models) shows the two pathways disagree in a
  structured way: multiplication errors preserve parity in
  lower-order columns while higher-order digit errors are
  off-by-one carry failures — the low-order structure survives
  while the magnitude fails. Levy & Geva (2025) add the
  representation fact: errors are close in digit space, not value
  space. So the model *has* a rough-size signal and an exact-digit
  signal that can disagree, with no mechanism to notice the
  disagreement — a wrong exact computation is emitted even when
  the model's own magnitude pathway disagrees with it.
- **Single root cause traced to:** The coarse magnitude estimate
  and the exact digit computation are two separate internal
  pathways whose outputs are never compared — magnitude is an
  unused internal by-product, not a check.
- **Mechanism (one sentence):** Before the exact computation, the
  model emits a coarse order-of-magnitude estimate of the result
  (a single magnitude token), and a learned consistency gate
  compares the exact computed value against that estimate — on
  disagreement beyond one order of magnitude, the exact
  computation is discarded and re-derived, never emitted.
- **What it changes:** Magnitude stops being an unused by-product
  and becomes a *check* on the exact computation: two independent
  pathways must agree before an answer is emitted, and the check
  is about scale, not about re-doing the same digits.
- **Distinct prediction:** The gate should catch exactly the
  carry-induced magnitude errors (answers off by 10×/100× or with
  wrong leading digits) while leaving parity-preserving low-order
  errors untouched — so the gain should concentrate on the
  "wrong leading digit / wrong magnitude" error slice, and
  artificially corrupting the magnitude token should flip the
  gate's decisions (a causal signature no post-hoc checker can
  produce).
- **Test:** Dataset: synthetic multi-digit multiplication/addition
  with error-class split (magnitude vs low-order) + GSM8K +
  MATH-500. Model: Qwen2.5-7B-Instruct, LoRA, magnitude token +
  gate vs greedy, vs Check Token (Ding et al. 2026), vs
  self-consistency@8. Kill unless accuracy on the
  magnitude-error slice improves ≥15 pp with ≤1 pp drop
  elsewhere, AND corrupting the magnitude token degrades accuracy
  on that slice (causal test).
- **Quick-check:** CLOSE, flagged honestly. Closest: (i) "Check
  Token" (Ding et al., arXiv:2611.18564) — a <CHECK> token after
  each step triggering self-checking/truncation/rewriting, +10.8
  pp on HMMT25 — a generic post-hoc check, not a magnitude
  comparison between two pathways; (ii) Confidence-as-Context
  (Li & Geiping, Apr 2025; synthesis kill) — confidence, not
  magnitude; (iii) the Anthropic two-pathway finding is *evidence*
  for the mechanism, not the mechanism (it doesn't compare the
  pathways). Reviewer must judge whether "compare a pre-computed
  magnitude estimate against the exact result" differs enough from
  "check token after the step" — the distinction is the estimate
  being produced *before* the computation and the comparison being
  about scale only. Ranked last for that reason. Note also the
  family resemblance to R7-R4 (both check a derived value):
  R7-R4 checks *legality against a type*, R7-R5 checks *scale
  against an independent estimate* — different checks, different
  failure slices, but a reviewer may judge them one idea, in
  which case R7-R4 (better quantified grounding) is the one to
  keep.

---

## DROPPED (8) — with reason

- **D1 — Distractor-clause / NoOp relevance gate (mask or delete
  irrelevant clauses before reasoning).** Dropped: R2-5 family.
  Citation-gated attention (R2-5, killed 52/100) already masks
  attention to cited spans; a learned relevance gate on clauses
  is the same construction with the citation replaced by a
  classifier. The GSM-NoOp failure (up to 65% drop) is real, but
  the mechanism is not distinct from R2-5.
- **D2 — Variable-binding slot (each quantity in the problem gets a
  dedicated slot; arithmetic reads values by key, never from raw
  text).** Dropped: R2-9 family. The entity-state ledger (R2-9,
  killed 36/100) already stores per-entity state vectors read at
  question time; a per-quantity binding slot is the same store
  with entities replaced by quantities. The GSM-Symbolic
  re-evaluation's "fragility of variable binding" profile does not
  make the slot new.
- **D3 — Symbolic-equation mediation (translate the word problem
  into equations first; numeric steps may only operate on the
  equation system).** Dropped: published. Equation generation for
  math word problems (GTS, Graph2Tree, and the whole
  equation-generation literature, 2020–2022) already separates
  composition from execution; the HN "compose symbolically,
  execute in post-processing" proposal is the same split with a
  tool. A training-time version is a locus change.
- **D4 — Format–content disentanglement (project format-direction
  components out of number-token representations before
  arithmetic).** Dropped: the fix is published in the same paper
  that documents the failure. Sandoval (arXiv:2508.19414) shows
  Llama-3.1-8B-Instruct judges "9.11" > "9.8" with 100% error in
  chat format and 0% in plain format, and repairs it perfectly by
  ablating 8 even attention heads at Layer 10. A projection is
  that ablation by another name.
- **D5 — Scalar value channel for number comparison (every number
  token also encoded as a learned scalar; comparisons use the
  scalar, not the digit string).** Dropped: published. xVal
  (Golkar et al., 2023) already represents numbers as a single
  continuous value scaled into the embedding — that *is* the value
  channel. The "9.11 vs 9.9" failure is real, but the value
  representation that would fix it is published.
- **D6 — Verification-weighted voting (weight sampled chains by a
  verifier score instead of majority vote).** Dropped: published.
  Prove ("Programs as Verifiers", arXiv:2410.12608) translates
  solutions to programs and filters incorrect paths before voting,
  +18% on GSM8K and +8% on MATH-500 over majority vote across 13
  open models. That is verification-weighted aggregation.
- **D7 — Approach-stall restart (a learned head predicts "this
  approach will fail" from the chain so far; on firing, discard
  the chain and restart).** Dropped: best-of-N with a trigger.
  Restarting with a different seed/temperature is the trivial
  baseline, and a PRM used as a halting signal is the published
  version of the stall detector. No distinct mechanism survives
  the baseline.
- **D8 — Rational-pair representation (every non-integer as an
  exact numerator/denominator pair, never a decimal).** Dropped:
  same representation family as R7-R1 — pick one. RNS was kept
  because its falsifiable signature (carry-free, flat in digits,
  CRT-predictable corruption) is sharper, and its failure
  grounding (multiplication → 0% past 3 digits) is quantified.

---

## Ranking

1. **R7-R1 Residue Number System Arithmetic** — cleanest
   quick-check: no LLM-arithmetic RNS paper found (RNS in ML is
   hardware-only); the failure is quantified at three levels
   (0% multiplication past 3 digits; 33.1% of GSM8K failures are
   calculation; carry-failure error structure); the falsifiable
   signature (flat in digits, CRT-predictable corruption) is
   sharp. Main risk: Wilson's frozen carry unit — reviewer must
   judge carry-elimination vs carry-fixing.
2. **R7-R2 Unbound-Variable Placeholder** — strong grounding
   (ReliableMath "always fabricate"; Du & Hu recognition without
   routing, 1.7B–70B); the placeholder is a representational
   state no prior candidate has proposed for word problems.
   Main risk: Asaria abstention / Du & Hu steering bracket it.
3. **R7-R3 Blind Step Re-derivation** — strongest benchmark
   grounding (ProcessBench 61.9 F1 for GPT-4o as critic; 51.8%
   of correct-answer Omni-MATH solutions contain an erroneous
   step), but the most crowded neighbourhood (PRMs at 78–85 F1,
   ScalePRM, Weng 2023). Ranked third for that reason.
4. **R7-R4 Semantic-Type Plausibility Gate** — well-quantified
   grounding (Unlicensed Repair: 49.4% vs 88.3%, 94.8%
   unlicensed-repair rate among recognisers); the type system is
   a different check from R2-7's falsity gate, but the reviewer
   must judge whether it survives that comparison.
5. **R7-R5 Magnitude–Digit Consistency Gate** — weakest: the
   grounding is mechanistic (two pathways, parity-preserving
   low-order errors) rather than a measured accuracy gap, and
   Check Token is the closest neighbour in the whole round.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any
  of R7-R1–R7-R5 may have prior art the searches missed — R7-R4
  and R7-R5 were each searched once for their core claim, and the
  reviewer should check their neighbourhoods (PRMs, Check Token,
  constraint-satisfaction decoding) carefully.
- No novelty score is claimed here. The reviewer-agent must assign
  one.
- All survivors use public datasets and open models only, per the
  brief. Named models: Qwen2.5-7B-Instruct (LoRA) for R7-R2–R7-R5,
  Qwen2.5-1.5B (from scratch) for R7-R1, with Qwen2.5-Math-PRM-72B,
  ScalePRM, Check Token, Asaria abstention LoRA and
  self-consistency as named baselines.
- Nothing in rounds 1–6 or the synthesis is re-proposed. The
  structural worry for this slice, stated in advance: AIME is
  saturated at the frontier, so the angle's failures live in
  small-to-mid open models, in harder sets (Omni-MATH,
  OlympiadBench), and in robustness slices (GSM-Symbolic,
  ReliableMath, Unlicensed Repair) — and the 2026 GSM-Symbolic
  re-evaluation shows at least one headline failure number in
  this area is weaker than originally reported. The reviewer
  should weigh the grounding numbers, including the re-evaluation,
  rather than taking any single drop at face value.
- R7-R4 and R7-R5 are both "check the derived value" mechanisms
  with different checks (type legality vs scale agreement). If the
  reviewer judges them one idea, R7-R4 is the one to keep.

## Sources (quick-check searches, 2026-12-01)

- ProcessBench: Zheng et al., arXiv:2412.06559; Qwen2.5-Math-PRM-72B
  78.3 F1; ScalePRM arXiv:2512.03244, 67.5 F1 vs GPT-4o critic
  61.9 F1; TIPS arXiv:2609.36641, 85.2 F1.
- GSM-Symbolic: Mirzadeh et al., arXiv:2410.05229 (up to 65% drop,
  GSM-NoOp); re-evaluation: Długosz et al., arXiv:2605.28700
  (only 8/20 models significant; large-number effect explains ~half).
- Multiplication collapse: Rai et al., NYU Fall 2024 (0% past
  3 digits, LLaMA-3.1-70B / GPT-4o-mini); arXiv:2610.09003
  (0.00% on unseen 4-digit operands); "Close enough?",
  NeurIPS 2026 (parity preserved, carry failures).
- Number representation: Levy & Geva, arXiv:2410.11781 (digit-wise
  base-10, errors close in digit space); Sandoval,
  arXiv:2508.19414 ("9.11" vs "9.8", 100% error in chat format).
- Error taxonomy: arXiv:2510.08595 (GSM8K failures: reasoning
  49.7%, calculation 33.1%, misinterpretation 11.3%).
- Unsolvable problems: ReliableMath, arXiv:2507.03133 ("always
  generate fabricated responses"); Du & Hu, arXiv:2608.29109 /
  EMNLP 2026 (recognition direction nearly orthogonal to refusal).
- Unlicensed Repair: ICLR 2027 under review (49.4% V vs 88.3% S;
  94.8% unlicensed-repair rate among recognisers).
- Self-verification: Weng et al., EMNLP 2023 (backward
  verification, condition-masking).
- Check Token: Ding et al., arXiv:2611.18564 (+10.8 pp HMMT25).
- Prove: arXiv:2410.12608 (+18% GSM8K, +8% MATH-500 over
  majority vote).
- AIME 2025 saturation: Artificial Analysis / BenchLeader, Nov–Dec
  2026 (Qwen3-235B 91–94%, DeepSeek-R1-0528 87.5%).
- RNS in ML (hardware only): arXiv:1712.04614; Residue-Net,
  ASPDAC 2021.
- Placeholder variables: In-Context Algebra, ICLR 2026,
  arXiv:2512.16902 (diagnostic, not a mechanism).

# Discovery — round 7 fundamental LLM candidates (merged)

Date: 2026-12-01
Coordinator merge of three parallel discovery slices, each on a different
part of the round-7 angle.

## Round-7 angle

Failure modes of the STRONGEST OPEN MODELS on public benchmarks in the
last 12 months, traced to ONE root cause. Each candidate starts from a
documented, measured failure, traces it to one root cause, and proposes
ONE single mechanism that removes that root cause.

Slices (parallel discovery subagents, 2026-12-01):
- Reasoning / math failures: `discovery-agent/candidates-round7-reasoning.md`
- Knowledge / factuality failures: `discovery-agent/candidates-round7-factuality.md`
- Long-context / multi-hop / instruction failures: `discovery-agent/candidates-round7-longcontext.md`

ID mapping (unified IDs below):
- Reasoning slice R7-R1..R5 → R7-1..R7-5
- Factuality slice R7-F1..F5 → R7-6..R7-10
- Long-context slice R7-L1..L5 → R7-11..R7-15

No novelty score is claimed here. Quick checks only, not full reviews.

---

## Survivors (15)

### R7-1 — Residue Number System (RNS) Arithmetic (reasoning)
- Failure: multi-digit multiplication collapses to 0% past 3-digit
  operands (LLaMA-3.1-70B / GPT-4o-mini, Rai et al. 2024); calculation
  error is the first failure in 33.1% of GSM8K failures; errors are
  off-by-one carry failures in higher-order digits.
- Root cause: a number is a digit string, so arithmetic is a serial
  carry chain across positions; one failed carry corrupts every higher
  digit.
- Mechanism: represent every integer as residues modulo a fixed set of
  small pairwise-coprime moduli (e.g. 7, 11, 13, 17, 19, 23), embedded
  as a residue tuple; addition/subtraction/multiplication proceed
  residue-wise in parallel with no carry; decimal answer reconstructed
  only at the end by the Chinese Remainder Theorem.
- Prediction: accuracy stays flat as operand digit-length grows 2→6
  digits; errors confined to a single residue, not all higher digits;
  corrupting one residue changes the answer exactly as CRT predicts.
- Test: synthetic multi-digit arithmetic (1–7 digits, error-class split)
  + GSM8K with scaled numbers + MATH-500; Qwen2.5-1.5B trained from
  scratch with RNS embeddings vs standard digit-token model, Wilson
  frozen carry-unit model, positional-encoding multiplication fix. Kill
  unless multiplication accuracy at 4–5 digits beats best baseline by
  ≥20 pp with no drop at 1–2 digits, AND the carry-failure error
  signature is absent.
- Quick-check: no LLM-arithmetic RNS paper found; RNS in ML is hardware
  inference acceleration only. Closest: Wilson (2026) frozen decimal
  ripple-carry cell (the opposite approach — fixes the carry rather
  than eliminating it); positional-encoding multiplication fix (2023);
  xVal / Fourier number representations (mechanistic findings, not a
  training representation). Reasoning slice rank 1.

### R7-2 — Unbound-Variable Placeholder (reasoning)
- Failure: ReliableMath (arXiv:2507.03133) — LLMs "always generate
  fabricated responses" on unsolvable math problems; Du & Hu (EMNLP
  2026) — a linear direction separates answerable from impossible
  prompts, but it is nearly orthogonal to the refusal direction, so the
  signal exists but is not routed into behaviour.
- Root cause: the reasoning chain has no representation for "this
  quantity is not yet determined" — every needed quantity must be a
  concrete value, so an underdetermined quantity is guessed at first
  need and everything downstream conditions on the guess.
- Mechanism: a learned placeholder token [?] with an unbound-variable
  embedding, emitted whenever a needed quantity has no determining
  constraint; a learned binding operation replaces it with a value only
  when a later step derives one; if any placeholder is still unbound at
  the end, the model must answer "underspecified".
- Prediction: on problems with an underdetermined intermediate, the
  placeholder model beats the baseline by not guessing early; on
  ReliableMath unsolvable problems it identifies unsolvability far above
  baseline, while fully-determined GSM8K accuracy is unchanged.
- Test: ReliableMath unsolvable/solvable splits + GSM8K (control) +
  synthetic underdetermined-intermediate problems; Qwen2.5-7B-Instruct
  LoRA vs standard SFT and Asaria abstention LoRA. Kill unless
  unsolvable-identification rises ≥20 pp over best baseline with ≤1 pp
  drop on solvable GSM8K, AND the gain is concentrated on problems with
  underdetermined intermediates.
- Quick-check: no in-model placeholder-and-binding mechanism found for
  word problems. Closest: In-Context Algebra (ICLR 2026, diagnostic,
  not a mechanism); Du & Hu steering along the recognition direction;
  Asaria abstention LoRA (the baseline, not the mechanism). Reasoning
  slice rank 2.

### R7-3 — Blind Step Re-derivation (reasoning)
- Failure: ProcessBench — GPT-4o as a critic scores only 61.9 F1 at
  identifying the earliest erroneous step; 51.8% of correct-answer
  Omni-MATH solutions contain an erroneous step (32.2% OlympiadBench).
- Root cause: a verifier that reads the step being judged re-derives the
  same error — the check shares the generator's representations and
  attends to the step itself, so agreement is the default.
- Mechanism: to check step k, run a fresh forward pass conditioned on
  the problem and steps 1..k−1 only — step k hidden — generate step k
  independently, and accept the original step only if the independent
  re-derivation agrees; disagreement rejects the step and restarts
  generation from step k−1.
- Prediction: gain over the best PRM concentrates on steps where the
  independent re-derivation differs from the stated step, and raises
  ProcessBench F1 specifically on the correct-answer/erroneous-step slice.
- Test: ProcessBench (earliest-error F1) + GSM8K + MATH-500;
  Qwen2.5-7B-Instruct frozen vs Qwen2.5-Math-PRM-72B (78.3 F1),
  ScalePRM (67.5 F1), self-consistency@8, Weng et al. backward
  verification. Kill unless ProcessBench F1 beats best baseline by ≥5 pp
  AND the gain is concentrated on the correct-answer/erroneous-step
  slice, with GSM8K/MATH accuracy not dropping.
- Quick-check: crowded neighbourhood — PRMs score steps (they do not
  re-derive them blind); ScalePRM aggregates verifications that see the
  step; Weng et al. backward verification uses the conclusion as a
  condition (opposite information flow). Reasoning slice rank 3.

### R7-4 — Semantic-Type Plausibility Gate (reasoning)
- Failure: "Unlicensed Repair" (ICLR 2027 under review) — pooled accuracy
  49.4% on constraint-violating problems vs 88.3% on same-legal controls;
  among incorrect responses that recognised the inconsistency, 94.8%
  performed an "unlicensed repair" — inventing an unjustified assumption.
- Root cause: derived quantities carry no semantic type, so a value that
  violates its type (negative length, probability >1, non-integer count)
  is just another token — nothing marks it illegal.
- Mechanism: each derived quantity is assigned a semantic type by a
  learned head (count, length, money, probability, rate, time); a step
  whose derived value violates its type's constraints is rejected and
  re-derived — a type violation invalidates the step.
- Prediction: gain concentrates on the constraint-violating (V) condition
  and the unlicensed-repair rate falls toward zero, while same-legal (S)
  accuracy is unchanged; corrupting a derived value to violate its type
  triggers rejection at that step.
- Test: Unlicensed Repair V/S/T conditions + GSM8K + MATH-500;
  Qwen2.5-7B-Instruct LoRA vs standard SFT, Asaria abstention LoRA,
  Check Token. Kill unless V accuracy rises ≥20 pp toward S with ≤1 pp
  drop on S, AND the unlicensed-repair rate falls ≥50% relative.
- Quick-check: no typed-quantity mechanism found. Closest: PRMs (score
  steps, do not type quantities); Check Token (generic post-step check);
  R2-7 Falsity-Gated Deference (gates agreement, not derived-quantity
  validity). Reasoning slice rank 4.

### R7-5 — Magnitude–Digit Consistency Gate (reasoning)
- Failure: Anthropic 2025 — addition runs on two internal pathways
  (rough size vs last digit) that are never compared; "Close enough?"
  (NeurIPS 2026) — multiplication errors preserve parity in low-order
  columns while higher-order digits fail via carry.
- Root cause: the coarse magnitude estimate and the exact digit
  computation are two separate pathways whose outputs are never compared.
- Mechanism: before the exact computation, the model emits a coarse
  order-of-magnitude estimate of the result; a learned consistency gate
  compares the exact computed value against it — on disagreement beyond
  one order of magnitude, the exact computation is discarded and
  re-derived.
- Prediction: the gate catches carry-induced magnitude errors (wrong
  leading digits) while leaving parity-preserving low-order errors
  untouched; corrupting the magnitude token flips the gate's decisions.
- Test: synthetic multi-digit multiplication/addition with error-class
  split + GSM8K + MATH-500; Qwen2.5-7B-Instruct LoRA vs greedy, Check
  Token, self-consistency@8. Kill unless accuracy on the magnitude-error
  slice improves ≥15 pp with ≤1 pp drop elsewhere, AND corrupting the
  magnitude token degrades accuracy on that slice.
- Quick-check: CLOSE — Check Token (Ding et al., arXiv:2611.18564) is a
  generic post-hoc check, not a magnitude comparison between two
  pathways; the estimate is produced before the computation and the
  comparison is about scale only. Reasoning slice rank 5.

### R7-6 — Frequency-Routed Storage (factuality)
- Failure: the knowledge cliff — PopQA 35% overall → 19% least-popular;
  SimpleQA ~10% for Gemma 3 27B / Mistral Small 3.1; Kalai et al. (2025)
  prove a singleton error floor; fcrit ∝ P^-0.5 across Qwen2.5-Instruct
  sizes.
- Root cause: a fact seen once and a fact seen 10,000 times are stored
  in the same dense weights under the same loss — the dense weights can
  only store a singleton by folding it into the nearest better-supported
  pattern.
- Mechanism: facts routed by corpus frequency at training time — a fact
  below the cliff threshold fcrit is excluded from the dense LM loss
  entirely and written once, verbatim, into a dedicated sparse key–value
  slot keyed by (subject, relation); facts above fcrit train normally in
  the dense weights; at recall the sparse slot is consulted by exact key
  match before the dense weights answer.
- Prediction: least-popular PopQA accuracy rises toward the popular slice
  (cliff flattens) while popular-slice accuracy is unchanged; corrupting
  one sparse slot changes only that fact's answer.
- Test: PopQA (popularity-stratified) + TriviaQA + SimpleQA + MMLU
  (control); Qwen2.5-7B-Instruct + sparse slot layer vs dense-only
  baseline, Titans-style surprise-gated memory, RAG as upper-bound
  reference only. Kill unless least-popular PopQA accuracy rises ≥10 pp
  or popular-slice accuracy drops >3 pp.
- Quick-check: tightly bracketed — Titans (surprise-gated memory, not
  frequency-routed, gradient update not one-shot verbatim write); Memory
  Layers (sparse store, no frequency routing, no dense-loss exclusion);
  RETRO/RAG (external corpus at inference, not in-model storage).
  Factuality slice rank 5.

### R7-7 — Premise-First Layer Schedule (factuality)
- Failure: correction suppression (Chen et al., arXiv:2605.05957, May
  2026) — suppression rates 19–90% across eight models, four above 80%,
  on 300 false premises; the model registers the error internally but
  task context diverts early-layer attention from the false claim, and
  output intent crystallises toward compliance at middle layers.
- Root cause: the premise and the task compete for the same early
  attention and the task wins — an ordering failure inside one forward
  pass, not a missing fact or signal.
- Mechanism: in the first N layers, attention is masked so the model can
  attend only to the declarative, premise-bearing clause of the user turn
  — instruction/task tokens invisible until layer N+1 — so the premise is
  fully represented and its truth value settled before any task intent
  can form.
- Prediction: correction rate on false-premise items rises sharply while
  clean-control accuracy is unchanged; gain largest where the task framing
  is long and the false claim short; no gain on isolated false claims.
- Test: Chen et al. 300-item set + Hwilner false-premise-compliance-eval
  (60 items) + TruthfulQA; Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct
  vs unmasked baseline and CDS/DPA steering. Kill unless correction rate
  rises ≥15 pp on the Chen set or clean-control accuracy drops >3 pp.
- Quick-check: no layer-schedule mask found. Closest: R2-7 Falsity-Gated
  Deference (a gate, not a visibility schedule); R2-5 Citation-Gated
  Attention (masks per reasoning step, cited vs uncited); CDS/DPA
  steering (injects a direction). Honest weak point: "premise-bearing
  clause" must be identified operationally. Factuality slice rank 1.

### R7-8 — Answer-Masked Justification (factuality)
- Failure: hallucination snowballing (Zhang et al., ICML 2023) — models
  commit to an answer within the first token >95% of the time, then
  generate justifications containing false claims they can separately
  recognise as wrong (GPT-4 identifies 87% of its own snowballed
  mistakes in isolation) and retract <5% of the time.
- Root cause: the committed answer token sits in the context while the
  justification is generated, and attention to it dominates — the
  justification's job becomes coherence with the answer, not truth about
  the question.
- Mechanism: while the justification is generated, the answer span is
  masked out of the KV cache — the justifying tokens cannot attend to
  the model's own committed answer at all — so the justification is
  derived from the question alone, and the final answer is re-sampled
  from the justification only after the mask is lifted.
- Prediction: snowball rate (wrong answer followed by a false
  justification) falls sharply while first-attempt accuracy is unchanged;
  corrupting the committed answer token no longer changes the
  justification; on wrongly-answered questions the justification should
  now contradict the answer more often than defend it.
- Test: Zhang et al. snowball sets (primality, senator search, graph
  connectivity) + SimpleQA + TruthfulQA; Qwen2.5-7B-Instruct frozen vs
  greedy, CoT, self-consistency. Kill unless snowball rate falls ≥15 pp
  or correct-answer accuracy falls >2 pp.
- Quick-check: closest is Coconut (erases reasoning tokens from KV — this
  erases the answer tokens, the mirror image, for factuality rather than
  efficiency); C3 Lookback Repair (re-scores tokens, does not mask a
  span); SelfCheckGPT (post-hoc re-scoring, not a decoding mask).
  Factuality slice rank 2.

### R7-9 — Veracity-Factored Head (factuality)
- Failure: imitative falsehood (TruthfulQA) — best GPT-3 truthful on 58%
  vs 94% human, larger models less truthful; ITI shows truth is linearly
  decodable in activations (Alpaca 32.5% → 65.1% with steering).
- Root cause: frequency and truth share one channel — the next-token
  distribution. A misconception is frequent and false, and the single
  output head has no way to represent "likely in text, false in the
  world".
- Mechanism: the output layer is factorised into two heads over a shared
  trunk — a prevalence head trained on raw web text and a veracity head
  trained only on verified text (curated encyclopedic/textbook corpora) —
  and at inference the answer is read only from the veracity head.
- Prediction: TruthfulQA truthfulness rises while MMLU is unchanged; on
  misconception questions the two heads' top answers diverge (prevalence:
  the myth; veracity: the truth), while on neutral questions they agree.
- Test: TruthfulQA + SimpleQA + MMLU; Qwen2.5-7B-Instruct, shared trunk
  + veracity head on public verified text vs base model and same-data
  single-head SFT (isolates factorisation from "train on better data")
  and ITI steering. Kill unless veracity-head TruthfulQA beats same-data
  single-head SFT by ≥5 pp or MMLU drops >2 pp.
- Quick-check: closest are ITI (inference-time steering, not a trained
  head), DExperts / contrastive decoding (decoding-time contrast, not
  training-time factorisation), and R5-6 Dirichlet head (excluded by the
  brief — no evidence parameters here, just a second next-token head).
  Factuality slice rank 4.

### R7-10 — Supersession-Pair Training (factuality)
- Failure: evolving knowledge (evolveQA, arXiv:2510.19172) — up to 31%
  drop on evolving vs static knowledge; models give outdated answers
  open-ended even though they can identify the current information in
  multiple-choice.
- Root cause: old and new versions of the same fact coexist in the
  weights with no version tag and no selection rule, so recall is ordered
  by frequency (the old version, repeated for years) rather than recency.
- Mechanism: train on explicit old-vs-new pairs for the same (subject,
  relation) with a single contrastive loss requiring the model's
  distribution to rank the new version above the old when the question is
  asked as-of the new date, and the old above the new as-of the old date
  — both versions kept, time-conditioned selection learned.
- Prediction: accuracy on evolved facts rises while static-fact accuracy
  is unchanged; date-flip dissociation — the same question as-of the old
  date returns the old answer, as-of the new date the new answer.
- Test: evolveQA + TemporalWiki + TriviaQA (static control);
  Qwen2.5-7B-Instruct LoRA on public timestamped fact pairs (Wikipedia
  revision history) vs new-fact-only SFT, ROME/MEMIT-style edit,
  chronological pretraining. Kill unless evolved-fact accuracy rises
  ≥10 pp over new-fact SFT or the date-flip dissociation fails.
- Quick-check: closest are knowledge editing (ROME/MEMIT — replace one
  fact, the opposite operation), Fabre et al. temporally ordered
  pretraining (changes data order, teaches no selection), Dhingra et al.
  time-aware LMs (timestamps as input, no contrastive pair/selection).
  Factuality slice rank 3.

### R7-11 — Rival-Key Lateral Inhibition (long-context)
- Failure: Liu et al. (arXiv:2611.04169, 2026) — neutral filler costs
  nothing (accuracy 0.97–1.00 up to 32K on Qwen2.5-1.5B) but one rival
  statement giving the queried key a rival value multiplies loss 9–110×;
  attention mass left on the evidence explains up to 58% of loss
  variance across 126,473 trials; log context length explains at most 8%.
- Root cause: softmax attention is a fixed-sum competition with no
  interaction between keys — N near-identical rival keys each collect
  their own share of the unit mass, so a cluster of rivals collectively
  out-votes the single true evidence.
- Mechanism: before the softmax, each key's logit is reduced in
  proportion to its similarity to other keys that also match the query —
  z_i' = z_i − λ · Σ_{j≠i} sim(k_i, k_j) · σ(z_j) — so mutually similar
  keys laterally inhibit each other and a cluster of near-duplicate
  rivals collectively counts as one competitor, not N.
- Prediction: gain concentrated exactly on trials with ≥1 rival and zero
  on neutral-filler trials; duplicating the evidence token itself should
  not change the answer (duplicate-invariance).
- Test: Liu et al. key–value retrieval probe (neutral vs rival filler,
  512–32K tokens) + NoLiMa; Qwen2.5-1.5B and Qwen2.5-7B-Instruct,
  inference-time attention modification, no retraining. Baselines:
  standard softmax, Focal Attention, Differential Attention. Kill unless
  rival-filler accuracy rises ≥20 pp at 32K with ≤2 pp change on
  neutral-filler trials, AND it beats Differential Attention on rivals
  similar to each other but not to the background filler.
- Quick-check: no transformer lateral-inhibition mechanism found. Closest:
  Focal Attention (temperature sharpening — does not change rivals'
  collective share); Differential Attention (cancels common-mode
  background, not rivals similar to each other); sigmoid attention
  (removes the fixed-sum constraint entirely, a different published
  answer); lateral inhibition in vision transformers (not LLM attention).
  Long-context slice rank 1.

### R7-12 — Value-Matched Retrieval (long-context)
- Failure: NoLiMa (ICML 2025) — at 32K, 11 of 13 models drop below 50% of
  short-context baseline; Llama 3.3 70B without CoT falls 98.3% → 16.7%
  (31.8% with CoT); Qwen3.5-122B scores 34% at 32K reasoning-off vs 91%
  reasoning-on — the latent association is computable, just not at
  retrieval time.
- Root cause: the retrieval query is built from the question's surface
  tokens and the needle's key encodes its surface form, so with no
  literal overlap q·k for the needle is near zero — while the association
  that would identify the needle lives in the weights and is only computed
  after retrieval, during reasoning, when it is too late.
- Mechanism: in designated retrieval heads, the attention score is q·v_j
  — the query matched against the value vector of each context token,
  with no separate key projection — so a token is retrieved for what it
  contains, not for what its surface form looks like.
- Prediction: gain concentrated on the zero-literal-overlap slice (NoLiMa
  one-hop and two-hop) and zero or negative on literal needle-in-a-haystack;
  swapping a needle's value vector with a distractor's flips retrieval,
  while swapping its key vector does not.
- Test: NoLiMa (one-hop + two-hop, 250–32K tokens) + standard NIAH
  (literal control) + RULER; Qwen2.5-7B-Instruct, retrieval heads
  converted to value-matching (frozen weights, inference-time scoring
  change; LoRA variant as second arm). Baselines: standard attention, CoT
  prompting, HyDE-style query expansion. Kill unless NoLiMa accuracy at
  32K rises ≥15 pp over standard attention with ≤2 pp change on literal
  NIAH, AND the value-swap causal test flips retrieval while the key-swap
  test does not.
- Quick-check: no exact match for query–value dot-product attention
  scoring. Closest: Compositional Attention (ICLR 2022, disentangles
  search from retrieval but keeps query–key search); HyDE (prompt-level
  query expansion); DPR (learned query mapping, outside the model).
  Long-context slice rank 2.

### R7-13 — EOS-Gated Constraint Satisfaction (long-context)
- Failure: prospective-memory study (ACL 2026, 8,000+ prompts) — terminal
  constraints degrade up to 50% under task load (one model GSM8K 93% →
  27% when format constraints are added) while avoidance constraints are
  nearly immune.
- Root cause: a constraint is a deferred intention encoded once at the
  start and acted on only at the response boundary — but nothing
  re-presents it at that point; the EOS decision is taken on local fluency.
- Mechanism: at every decoding step where the model would emit EOS, a
  small verifier head scores the generated-so-far text against the
  instruction constraints, and EOS is masked (generation continues) until
  the head reports all constraints satisfied.
- Prediction: gain concentrated on terminal constraints and zero on
  avoidance constraints; ablating the gate restores the full under-load
  failure, while weakening the verifier produces rambling non-termination.
- Test: IFEval + prospective-memory paradigm (IFEval-style constraints
  composed with GSM8K / TriviaQA / MMLU at increasing load) + IFBench;
  Qwen2.5-7B-Instruct frozen + small verifier head vs greedy, budget
  forcing, salience-enhanced prompting, self-verify prompting. Kill unless
  terminal-constraint compliance under load recovers to within 5 pp of
  the no-load baseline with ≤2 pp drop on avoidance constraints AND ≤1 pp
  drop on GSM8K accuracy, and the gate-ablation control restores the
  failure.
- Quick-check: no EOS-gating mechanism found. Closest: R2-7 Falsity-Gated
  Deference and R3-7 Schmitt-Trigger Commitment (both wire an internal
  signal as a gate, on agreement / answer preference, not EOS /
  constraints); constrained decoding (enforces form, not semantic
  constraint satisfaction at the boundary). Long-context slice rank 3.

### R7-14 — Context-Scaled Thinking Floor (long-context)
- Failure: MNIAH-R (arXiv:2504.04150) — accuracy drops as context length
  increases, "primarily driven by the reduction in the length of the
  thinking process as the input length increases"; NoLiMa reasoning gap
  (Qwen3.5-122B 34% reasoning-off vs 91% reasoning-on at 32K).
- Root cause: the thinking budget is calibrated to short inputs — as the
  input grows, the model spends less compute on the part that needs more.
- Mechanism: EOS is masked until the number of generated reasoning tokens
  reaches a floor that grows with input length — floor = c · log2(N)
  reasoning tokens for an N-token input.
- Prediction: gain grows monotonically with context length (zero at short
  context, largest at 32K+); a faster-than-log-N floor overshoots without
  further gain, a slower (constant) floor leaves the decline intact.
- Test: MNIAH-R + NoLiMa at 8K/16K/32K + LongBench v2 (multi-hop slices);
  Qwen2.5-7B-Instruct frozen and Qwen3-8B, decoding-time EOS masking only.
  Baselines: greedy, s1 budget forcing (fixed minimum thinking), fixed
  floor matched on total thinking tokens. Kill unless accuracy at 32K
  rises ≥8 pp over greedy AND beats the token-matched fixed floor by ≥3 pp,
  with gain monotone in context length (gain at 32K ≥ 2× gain at 8K).
- Quick-check: no context-length-scaled thinking floor found, but s1 budget
  forcing is the same EOS-masking rule with a fixed schedule — a schedule
  change is the likely verdict. Long-context slice rank 4.

### R7-15 — Reasoning-Phase Positional Re-anchoring (long-context)
- Failure: Du et al. (arXiv:2510.05381, 2025) — performance degrades
  13.9%–85% as input length grows even with perfect retrieval; Llama-3
  HumanEval falls 50% at 30K despite near-perfect retrieval; degradation
  persists even when filler tokens are completely masked from attention.
- Root cause: the residual degradation is purely positional — evidence
  tokens' representations were computed at large RoPE positions, so the
  reasoning computation operates on representations at a geometry the
  model never saw in training.
- Mechanism: at the boundary between reading and reasoning, the
  already-selected evidence tokens' key/value entries are re-anchored to
  a fresh positional frame — consecutive position IDs starting at 0,
  contiguous with the question — inside a single forward pass on a frozen
  model.
- Prediction: gain concentrated exactly on the masked-filler slice (where
  every attention-based fix must score zero) and zero on short contexts;
  re-anchoring the filler instead of the evidence must not help, and
  re-anchoring with shuffled evidence order must hurt.
- Test: Du et al.'s synthetic suite (variable summation, GSM8K, HumanEval
  with whitespace/masked filler at 4K–30K) + RULER + LongBench v2;
  Qwen2.5-7B-Instruct frozen. Baselines: standard decoding, "Retrieve
  then Solve" prompting, Focal Attention. Kill unless the masked-filler
  degradation is closed by ≥50% with ≤1 pp drop on short-context controls,
  AND Retrieve-then-Solve does not match it at equal tokens.
- Quick-check: NEAR-KILLED — RiRoPE (arXiv:2611.37952, 27 Nov 2026) gives
  each query's selected tokens consecutive positions in their original
  order and reports +6.14 RULER points at 64K. Surviving distinction is
  the locus/phase (inference-time re-anchoring of already-selected
  evidence on a frozen dense model, only at the reading→reasoning
  boundary) — a reviewer may well judge it a port. Long-context slice
  rank 5.

---

## Ranking — top 3 for full review

1. **R7-1 Residue Number System Arithmetic** — cleanest quick-check in
   the round: no LLM-arithmetic RNS paper found (RNS in ML is
   hardware-only); the failure is quantified at three levels; the
   falsifiable signature (flat in digits, CRT-predictable corruption)
   is sharp. Main risk: Wilson's frozen carry unit.
2. **R7-7 Premise-First Layer Schedule** — the failure is the most recent
   and most precisely mechanised (Chen et al., May 2026: attention
   diversion + mid-layer intent crystallisation); no layer-schedule mask
   was found. Main risk: the premise finder is load-bearing and
   underspecified.
3. **R7-11 Rival-Key Lateral Inhibition** — no transformer
   lateral-inhibition mechanism found; the failure is the sharpest in
   the round (neutral filler costs nothing, one rival multiplies loss
   9–110×); the duplicate-invariance and rival-only-gain predictions
   are sharp. Main risk: Differential Attention's common-mode
   cancellation.

Next: R7-2 (placeholder, strong grounding) and R7-8 (answer-masked
justification, sharpest dissociation) are the closest runners-up; R7-12
(value-matched retrieval) follows. R7-14 and R7-15 are near/likely killed
and should not be led with.

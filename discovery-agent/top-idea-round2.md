# Top idea — round 2: Negation Scope Register (R2-2)

Date: 2026-11-29
Agent: discovery-agent (round 2)
Status: discovery only. No novelty score is claimed; the reviewer-agent
must assign one. Quick web searches only (2026-11-29), not a literature
review.

## 1. The idea in one sentence

A single binary scope bit, carried alongside the hidden state, is set by a
learned negation gate when a negation cue is read, flips the sign of a
dedicated polarity subspace of every token embedding while the bit is on,
and clears at the learned clause boundary — so "not good" is represented
as the polarity-inverse of "good", by construction, not by statistical
association.

## 2. The root failure

Next-token prediction treats "not" as just another token. There is no
architectural difference between a claim and its negation: "the capital of
Australia is Sydney" and "the capital of Australia is not Sydney" differ by
one token, and their representations live near each other. The model must
learn, separately for every word pair and every construction, that negation
inverts meaning — and it systematically fails to do so. The symptoms are
well documented: models fail negation and counterfactual variants of
questions they answer correctly in affirmative form, fail premise-flip
variants (round-1 C7's motivation), and give the affirmative answer to a
negated question. Scaling does not fix it, because the failure is not a
capacity shortage: it is the absence of an operator. Human language has a
compositional negation operator with a scope; the transformer has none, so
negation is learned as a statistical regularity and breaks exactly where
regularities are thinnest — long scopes, nested negation, and negations of
uncommon predicates.

The impossibility angle: a fixed-depth transformer with no persistent
operator state cannot, in general, implement a scope-dependent inversion
that composes (two negations cancel) without dedicating representation
capacity to it per construction. The scope register supplies exactly that
missing state: one bit, one subspace, one gate, one boundary rule.

## 3. The mechanism, precisely

Components (all small, added to a standard decoder-only transformer):

1. **Polarity subspace.** A fixed, low-dimensional subspace P of the
   residual stream (e.g. 32 of 4096 dimensions in a 7B model), designated
   at initialisation. Only P carries polarity information; the rest of the
   residual stream is untouched by the mechanism. A learned linear probe
   on P, trained on affirmative/negative minimal pairs, reads the polarity
   of the current claim.
2. **Scope bit s ∈ {0, 1}.** A single binary state, carried across positions
   alongside the hidden state (not in the text, not in attention). It is
   initialised to 0 at the start of a sequence.
3. **Negation gate.** A small learned gate g(h_t) ∈ [0, 1] computed from the
   hidden state at position t. When g fires (above 0.5), s flips: s ← 1 − s.
   The gate is trained to fire on negation cues ("not", "never", "no",
   "without", "n't", "hardly", "fail to", …) — but the cue list is *not*
   hard-coded; the gate learns which contexts flip polarity from the
   training signal (see §4). A second, separate boundary gate b(h_t) clears
   s to 0 at clause boundaries (learned: conjunctions, punctuation, clause
   ends), so scope does not leak across clauses.
4. **Polarity flip.** While s = 1, every token embedding's projection onto
   P is multiplied by −1 before it enters the next layer's computation.
   That is the whole operator: negation is sign-flip on P, conditional on s.
   Nested negation is therefore identity by construction: two flips return
   P to its original sign, with no extra machinery.

What it is not:
- Not a prompt trick ("think about what 'not' means") — the bit and the
  flip are architectural state, present on every forward pass.
- Not negation-scope *detection* for sentiment analysis — that is a
  pipeline stage that inverts a lexicon score across a span; this is an
  in-model state that conditions generation.
- Not Kletz et al.'s polarity-inversion operators (CoNLL 2025) — those are
  two external MLPs trained post-hoc to flip a frozen model's token
  embeddings, which only partially simulate negation and degrade under
  recursion. Here the flip is inside the model, the scope bit is carried
  through generation, and recursion is exact by construction.
- Not round-1 C7 (Premise-Flip Sensitivity) — that was a *metric* (score a
  model by its accuracy drop under a premise flip). This is a *mechanism*
  that changes the representation. (Round-2 R2-10 is the training-loss
  counterpart; this candidate is the architectural one.)
- Not a combination: one operator (scope-conditioned sign-flip on a
  polarity subspace), with one bit of state. The gate and the boundary
  rule are parts of that single operator, not separate ideas bolted on.

## 4. How it is trained

Training data (all public / synthetic, no proprietary data):
- **Minimal pairs, synthetic.** Templates generate affirmative/negative
  pairs across many predicates, entities, and clause lengths, e.g.
  "X is Y" / "X is not Y", "X can Y" / "X cannot Y", nested forms
  "X is not unhappy", "It is not the case that X is Y". The pair differs
  only by the negation cue, so the only signal that distinguishes them is
  the scope bit — the gate and the flip are forced to do the work.
- **Natural data.** SNLI/MNLI premise–hypothesis pairs with negated
  premises; Negated LAMA; CondaQA. These supply realistic scope (long
  clauses, varied cues, scope ambiguity).
- **Losses.** (i) Standard next-token loss on all data. (ii) A polarity
  loss: the probe on P must predict the polarity label (affirmative /
  negative) of the current claim, which trains P to carry polarity and
  nothing else. (iii) A scope-consistency loss: on minimal pairs, the
  representation of the negated claim's P-projection must be the negative
  of the affirmative claim's P-projection (cosine ≈ −1), and on doubly
  negated pairs it must match the affirmative (cosine ≈ +1). This is what
  teaches the gate where scope opens and closes, and it is the loss that
  makes nested negation exact rather than approximate.

Training procedure: start from Qwen2.5-7B-Instruct (open weights), add the
register (gate + boundary gate + polarity head, a few hundred thousand
parameters), fine-tune with LoRA on the base model plus full training of
the register components, on the mixed synthetic + natural data above.
Baseline for comparison: the same model, same data, same LoRA, *without*
the register — so any gain is attributable to the mechanism, not to the
minimal-pair data (which the baseline also sees).

## 5. Test plan (public data, open model)

- **Model:** Qwen2.5-7B-Instruct (open weights).
- **Datasets:**
  - Negated LAMA (negated factual probes) — primary.
  - SNLI / MNLI with single-token premise negations (constructed from the
    public sets by negating one premise token) — primary.
  - CondaQA (negation in QA) — secondary.
  - MMLU (affirmative, no negation) — control: the register must be inert
    here, accuracy unchanged.
- **Baselines:** (a) base Qwen2.5-7B-Instruct; (b) LoRA SFT on the same
  minimal-pair + natural data without the register; (c) Kletz-style
  post-hoc polarity-flip MLPs applied to the frozen model.
- **Pre-registered kill threshold:** the register must beat baseline (b) by
  ≥ 5 points on negated minimal-pair accuracy AND by ≥ 3 points on
  Negated LAMA, with no drop > 1 point on MMLU. If it beats (b) only on
  the synthetic pairs it was trained on and not on Negated LAMA / CondaQA,
  it is a template-memorisation result and the idea is killed.
- **Falsifiable distinct predictions:**
  1. **Nested negation:** accuracy on doubly-negated items ("not unhappy",
     "not impossible") should be close to affirmative accuracy, while
     baseline (b) should be near chance — the double-flip-is-identity
     signature. If the register does not show this, the operator is not
     what is doing the work.
  2. **Scope length:** the gain over baseline should *grow* with the length
     of the negated clause (long scopes are where statistical association
     fails hardest). If the gain is flat or shrinks with scope length, the
     mechanism is not operating as a scope operator.
  3. **Causal signature:** flipping the scope bit s by hand at inference
     (intervening on one bit) should flip the model's answer on a negated
     item and leave affirmative items unchanged. If intervening on s does
     nothing, the bit is decorative and the idea is killed.
  4. **No affirmative cost:** MMLU accuracy must not drop — the register
     is inert when s = 0, by construction.

## 6. Prior art (quick check only)

- **Negation-scope detection (sentiment analysis):** identifies the span a
  negation covers and inverts a lexicon score across it. A pipeline stage,
  not an in-model state; it does not condition generation and does not
  compose (no nested-negation identity).
- **Kletz et al., "Polarity inversion operators in PLM" (CoNLL 2025):**
  two external MLPs (a "Negator" and an "Affirmator") trained to transform
  a frozen BERT's token embeddings to the opposite polarity. The authors
  report it only partially simulates negation and that applying it
  recursively degrades representations — i.e. it lacks exactly the scope
  state and the exact double-flip property this candidate supplies. It is
  a post-hoc intervention on a frozen model, not an architectural operator
  carried through generation. This is the closest prior art and the main
  threat; the reviewer must judge whether "scope bit + in-model flip +
  exact recursion" is a new mechanism or a port of the Negator into the
  architecture.
- **Coverage (Tu et al. 2016 / See et al. 2017):** a state (cumulative
  attention) that modulates future attention. A stateful mechanism, but
  for a different operator (repetition suppression, not polarity inversion).
  Not prior art for this candidate; noted only because round-1 C1 was
  killed by coverage, so the reviewer should check whether any
  "state modulates representation" paper already claims the general form.
- **Round-1 C7 (Premise-Flip Sensitivity):** a metric, not a mechanism.
  No conflict.

## 7. Failure modes (honest)

- **Scope-boundary errors:** the boundary gate may clear s too early
  (negation leaks out of its clause) or too late (scope bleeds into the
  next clause). This is the most likely failure, and it is measurable:
  scope-boundary accuracy on the synthetic pairs is reported separately,
  and a boundary-error rate above ~10% would explain any accuracy shortfall.
- **Polarity is not always a sign flip:** some negations change meaning in
  ways that are not pure inversion ("not good" ≠ "bad" in all contexts;
  "not all X" ≠ "no X"). The subspace flip is an approximation for
  scalar / gradable predicates; the test plan's CondaQA split is where
  this should show up, and a failure concentrated there (with success on
  binary predicates) would bound the claim honestly rather than kill it
  outright — but it must be reported as a bound, not hidden.
- **The gate may learn the template, not the operator:** if the gate fires
  only on the synthetic cue list and not on natural negation, the natural
  datasets (Negated LAMA, CondaQA) will show no gain and the kill
  threshold in §5 applies.
- **Interference:** flipping P could distort non-polarity information if
  P is not cleanly separated. The polarity loss (§4) is designed to prevent
  this, and the MMLU control is the check: a drop there means the flip is
  leaking outside polarity.

## 8. Why this is the #1 candidate

- Cleanest quick-check in the round-2 pool: no architectural scope state
  was found, only a pipeline stage and a post-hoc external operator that
  explicitly fails at recursion — the exact property this candidate makes
  exact by construction.
- The failure it removes (negation / premise-flip / counterfactual) is
  documented on public benchmarks and is a root cause, not a symptom:
  it is the same failure behind round-1 C7's motivation and behind a
  large class of hallucination and reasoning errors.
- It makes three falsifiable predictions that a statistical baseline
  cannot fake (nested-negation identity, gain growing with scope length,
  one-bit causal intervention flipping the answer), plus a pre-registered
  kill threshold and an inert-on-affirmative control.
- It is cheap to test: one small register on an open 7B model, public
  datasets, no retraining from scratch.

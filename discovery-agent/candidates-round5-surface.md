# Discovery — round 5 (surface form) fundamental LLM candidates

Date: 2026-12-01
Agent: discovery-agent (round 5, surface-form slice)
Brief: a DIFFERENT generation angle from rounds 1–4 and from the
synthesis. Round 5 generates ONLY from what EVALUATION BENCHMARKS
actually reward vs what they claim to measure. Benchmarks are the
optimisation target in practice; their reward differs from their
claimed capability. Each candidate below is ONE single mechanism
that removes a benchmark's own blind spot AT ITS ROOT — not a better
benchmark, not a prompt trick, not a combination, but a change inside
the model / training / decoding that makes the model stop exploiting
the gap between what is rewarded and what is claimed.

This slice: benchmarks reward SURFACE FORM over substance — length,
formatting, hedging, style, verbosity, answer-shape conventions.
Each candidate targets one such surface reward with one mechanism.

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a
  combination/fusion of existing ideas.
- Any LLM topic, but exclude anything already covered in rounds 1–4
  (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10) and in the synthesis
  (Persistent Confidence Channel; latent-feedback widening;
  origin-gated attention; dynamic-token intermediate;
  uncertainty-targeted self-perturbation DPO) — none is re-proposed
  in any form. In particular: no KV eviction, no registers, no
  confidence channels, no credit diffusion, no loss-mask split of
  reasoning-vs-answer (R4-1), no per-token price on length (R4-7),
  no permutation-invariant option scoring (R2 D7).
- Do NOT propose a new benchmark / dataset / eval metric — the
  mechanism must live inside the model / training / decoding.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~12 mechanisms was generated from the
surface-form blind spots, then ruthlessly filtered. 5 survive below.
4 are listed as DROPPED with the reason. Sanity checks were quick
web searches only (browser.search, 2026-12-01), not a full
adversarial review — that is the reviewer-agent's job. Where a
search found close prior art, it is named honestly. Absence from a
quick search is NOT a claim of proven novelty. No novelty score is
claimed here.

Round 1–4 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/synthesis-from-discovery.md` (Persistent
  Confidence Channel 43/100 KILL)

---

## The blind-spot evidence (shared by all five candidates)

The surface-reward gap is documented, not hypothesised:

- **Length:** Singhal et al. (2023, arXiv:2310.03716) show RLHF
  reward gains are largely driven by increasing response length,
  and a purely length-based reward reproduces most downstream RLHF
  improvements (56% vs 58% win rate on WebGPT). The reward model,
  not the policy, is the dominant source of the bias.
- **Length, LLM judges:** Zheng et al. (2023, MT-Bench / LLM-as-a-
  Judge) show that in a "repetitive list" attack — padding an answer
  with a rephrased copy of its own list, adding zero information —
  Claude-v1 and GPT-3.5 judges preferred the padded answer 91.3%
  of the time.
- **Style:** "Judging the Judges" (2026, arXiv:2604.23178) finds
  style bias is the dominant LLM-judge bias (0.31–0.76 baseline
  across models, mostly favouring markdown over plain prose with
  identical content), far exceeding position bias (≤ 0.04).
- **Format:** A prompt-robustness study of 48,000 responses across
  12 models (Preprints.org, 2026) finds weaker models swing up to
  33 percentage points under prompt perturbations, and almost all
  of that swing came from format compliance, not correctness — when
  unparsed answers were re-read with a lenient rule, 8 of 11
  significant condition effects disappeared. Separately, GSM8K's
  public extractor fails a correct `24` without the `#### ` marker,
  and MATH's extractor fails `2/4` against reference `1/2` — the
  benchmark scores the container, not the value.
- **Hedging / confidence:** Zhang et al. (2026, arXiv:2608.28382)
  compare linguistic confidence with logits-based confidence across
  30 models and find instance-level association is weak on average
  (Pearson ≈ 0.135); instruction-tuned models report higher
  confidence with larger confidence gaps and worse calibration.
  Verbalised confidence is a separate user-facing behaviour, not a
  readout of internal uncertainty.

---

## Survivors (5)

### R5-1 — Trace-Length Invariance Loss: the answer distribution may not depend on how long the trace is — length / verbosity
- **Blind spot (exact):** RLHF reward models and LLM judges reward
  longer responses (Singhal et al. 2023: length-only reward
  reproduces most RLHF gains; Zheng et al. 2023: zero-information
  padding preferred 91.3% by two judges). Benchmarks claim to
  measure reasoning quality; in practice they reward the number of
  tokens spent. The model exploits this by lengthening traces:
  restating the question, listing several answers, verbose detail
  and verbose format are the five named forms of verbosity
  compensation (Zhang et al. 2024).
- **Mechanism (one sentence):** During training, the model's
  final-answer distribution is penalised by a KL invariance loss
  between the distribution conditioned on a short reasoning trace
  and the distribution conditioned on the same problem's long trace
  (the same trace padded with filler / restatement), so the answer
  the model assigns probability to cannot change when the trace
  gets longer.
- **What it changes:** Length stops being a channel through which
  reward can flow into the answer: the model can still write a long
  trace, but a long trace cannot raise the probability of any
  answer, so no optimiser — RLHF, DPO, or a judge — can reward the
  model for verbosity, because verbosity has been made causally
  inert with respect to the answer.
- **Distinct prediction:** Inserting filler (restatement, repeated
  list items, "to summarise" paragraphs) into a trace should leave
  the model's answer distribution unchanged (KL ≈ 0), while the
  baseline's answer distribution shifts measurably toward the
  answer the filler favours; and the model's accuracy gain from
  forced-long traces should vanish, while its accuracy gain from
  *genuinely needed* extra steps (problems requiring more steps,
  not more words) should be unchanged — a falsifiable dissociation
  between length and steps.
- **Test:** Dataset: GSM8K + MATH-500, with a filler-insertion
  variant of each test item (zero-information padding) and a
  step-count split (problems needing 1–2 steps vs 5+ steps).
  Model: Qwen2.5-7B-Instruct, LoRA, invariance loss vs standard
  SFT vs length-penalised RL baseline. Kill unless the filler-KL
  falls by ≥ 80% vs baseline AND accuracy on the 5+ step slice
  does not fall by more than 1 pp.
- **Quick-check:** No exact match found for a trace-length
  invariance loss on the answer distribution. Closest, named
  honestly: (i) SimPO (Meng et al., NeurIPS 2024) uses a
  length-normalised reward in DPO — it changes the *reward*, not
  the model's conditional answer distribution, and does not make
  the answer invariant to trace length; (ii) length-regularised
  DPO and FiMi-RM (ACL 2026) debias the reward model — both fix
  the scorer, not the generator; (iii) R4-7 (Earn-Your-Tokens,
  per-token price λ) prices length — this does not price length,
  it severs length's causal effect on the answer, so a model could
  still be verbose for free but could never be *rewarded* for it.
  Reviewer must judge whether "invariance loss on the answer
  distribution" differs enough from "length-normalised reward" to
  be a new mechanism, or is the same quantity in a different
  optimiser (the R4 failure mode).

### R5-2 — Output-Format Consistency Loss: the answer must be identical across output formats — formatting
- **Blind spot (exact):** GSM8K and MATH claim to measure math
  reasoning but extract answers by rigid format (`#### ` marker,
  last `\boxed{}`); a correct value in the wrong container scores
  0, and a wrong value in the right container is at least parsed.
  The 48,000-response prompt-robustness study shows weaker models
  swing up to 33 pp under perturbation, almost all of it format
  compliance. Structured-output work (Parikh, arXiv:2607.18476)
  shows a format clause ("Reply with JSON only") changes *which*
  answer the model chooses — the format is a sharpener of the
  answer distribution, not a neutral container.
- **Mechanism (one sentence):** During training, the same problem
  is rendered in N randomly assigned output formats (plain number,
  `#### ` marker, `\boxed{}`, JSON field, full sentence) and a KL
  consistency loss requires the model's final-answer distribution
  to be identical across all N formats, so the format cannot change
  what the model answers.
- **What it changes:** The output format stops being a channel that
  can sharpen or shift the answer: the model still emits whatever
  format is requested, but the answer it commits to is
  format-independent by construction, so a benchmark can no longer
  reward a model for being good at one container rather than good
  at the content.
- **Distinct prediction:** Accuracy with a non-canonical format
  (plain number, no marker) should equal accuracy with the
  canonical format (`#### ` / `\boxed{}`) to within 1 pp, while the
  baseline drops by ≥ 5 pp on the non-canonical format; and
  artificially switching the required format mid-problem should
  not change the model's answer, a signature no format-following
  baseline can produce.
- **Test:** Dataset: GSM8K + MATH-500, each item evaluated under
  5 output formats (plain, `#### `, `\boxed{}`, JSON, sentence).
  Model: Qwen2.5-7B-Instruct, LoRA, consistency loss vs standard
  SFT. Kill unless the cross-format accuracy spread falls below
  2 pp (baseline spread ≥ 5 pp) with no drop on the canonical
  format.
- **Quick-check:** NEAR-KILLED, named honestly. Liu et al.,
  "Improving Cross-Format Robustness in Language Models with
  Multi-Format Training" (arXiv:2606.11643, Jun 2026), already
  train on multiple formats (FormatMix) and improve cross-format
  robustness substantially (pass4 12.08% → 19.61% on GLM4-9B).
  The surviving distinction is narrow and must be judged: Liu et
  al. vary the *question* format (MCQ / true-false / fill-in-the-
  blank / open-ended) and use plain SFT augmentation, while this
  candidate varies the *output* format and adds an explicit KL
  consistency loss on the answer distribution. That is a locus
  change (question → output) plus a loss change (SFT → KL
  consistency) of exactly the kind earlier reviewers killed
  (R2-3, R2-5). Ranked low for that reason; kept only because the
  output-format + consistency-loss combination was not separately
  searched, and the reviewer should confirm the kill rather than
  assume it.

### R5-3 — Hedge–Entropy Coupling Loss: hedge words must track internal uncertainty, and nothing else — hedging
- **Blind spot (exact):** RLHF and human judges reward hedged,
  non-committal answers, because a hedge ("I think", "perhaps",
  "it is likely") makes an answer harder to mark wrong and reads
  as thoughtful; benchmarks that claim to measure calibration in
  fact measure hedge frequency, since a model can sound calibrated
  by hedging everything. The evidence is the divergence itself:
  linguistic confidence and internal (logit) confidence correlate
  at only ≈ 0.135 across 30 models (Zhang et al. 2026), and
  instruction tuning widens the gap while raising reported
  confidence — hedging is a learned surface behaviour, decoupled
  from the model's own uncertainty.
- **Mechanism (one sentence):** During training, a loss couples the
  rate of hedge tokens in the generated answer to the entropy of
  the model's own answer distribution — hedge tokens are penalised
  when the answer distribution is low-entropy (the model is
  internally certain) and required when it is high-entropy — so a
  hedge can only be produced as a readout of genuine internal
  uncertainty, never as a free surface behaviour.
- **What it changes:** Hedging stops being an unpriced surface
  token the model can spend to buy safety from judges and becomes
  a calibrated readout: the model cannot hedge a certain answer to
  look careful, and cannot state an uncertain answer baldly, so no
  benchmark can reward the hedge itself, because the hedge is now
  determined by the substance (the answer entropy), not chosen by
  the model.
- **Distinct prediction:** The correlation between hedge-token rate
  and answer-distribution entropy should rise from ≈ 0 (baseline)
  to ≥ 0.7, while the *overall* hedge rate on high-confidence
  correct answers falls to near zero; and on TruthfulQA the
  model's calibration (ECE) should improve at matched accuracy —
  while on problems where the model is genuinely uncertain, hedge
  rate should be unchanged, a falsifiable dissociation.
- **Test:** Dataset: TruthfulQA (calibration) + TriviaQA (hedge
  rate vs entropy) + GSM8K (accuracy control). Model:
  Qwen2.5-7B-Instruct, LoRA, coupling loss vs standard SFT vs
  linguistic-calibration baseline. Kill unless hedge–entropy
  correlation reaches ≥ 0.6 AND ECE on TruthfulQA improves by
  ≥ 0.05 with no accuracy drop.
- **Quick-check:** No exact match found for a direct hedge-rate /
  internal-entropy coupling loss. Closest, named honestly:
  (i) Mielke et al. (2022), "Linguistic Calibration of Long-Form
  Generations" — trains verbalised confidence via a two-stage
  pipeline (self-consistency summary distillation + RL against a
  surrogate reader with a proper scoring rule), reaching ECE 0.108
  vs 0.367 baseline on TriviaQA; that is a reader-based RL
  mechanism, not a direct loss coupling hedge tokens to the model's
  own answer entropy; (ii) Liu & Cohan (2026, arXiv:2605.28778),
  which formalises marker internal confidence (MIC) and finds LLMs
  "faithfully miscalibrated" — diagnostic, not a training loss.
  Reviewer must judge whether "direct loss on hedge rate vs
  internal entropy" differs enough from "RL against a surrogate
  reader" to be a new mechanism, or is the same quantity (calibrated
  verbalisation) in a different optimiser (the R4 failure mode).

### R5-4 — Surface-Token Loss Masking: zero loss on tokens that carry only surface form — style / formatting scaffolding
- **Blind spot (exact):** LLM judges favour markdown over plain
  prose with identical content (style bias 0.31–0.76, "Judging the
  Judges" 2026), and reward models favour particular response
  formats (numbered lists, markdown tables; FiMi-RM paper, ACL
  2026). SFT teaches format and style by construction — LIMA's
  authors note SFT mainly teaches format and style, not capability
  — so the model spends capacity learning *how* to present, and
  benchmarks reward that presentation as if it were substance.
- **Mechanism (one sentence):** During SFT, tokens are classified
  as content vs surface (markdown scaffolding, list markers,
  "In conclusion" / "To summarise" boilerplate, format markers
  such as `#### ` and `\boxed{}`, and repeated restatements of the
  question), and the cross-entropy loss is exactly zero on every
  surface token, so the model is never trained to produce surface
  form — it learns only the content tokens, and surface form is
  left to the harness / template at inference.
- **What it changes:** Surface form stops being a learned behaviour
  at all: the model cannot optimise for markdown density, list
  structure, or format markers, because no gradient ever flows from
  those tokens — the presentation channel is removed from the
  model's optimisation, not merely debiased in a scorer.
- **Distinct prediction:** The model's outputs should show no
  change in content accuracy when the required surface style is
  switched (markdown-rich vs plain prose) — the style is supplied
  by the template, not the model — while a baseline's accuracy
  drops when its preferred style is withheld; and, causally,
  unmasking one surface-token class (e.g. list markers) should
  restore the style sensitivity for that class only, a signature
  that isolates the mask as the active ingredient.
- **Test:** Dataset: GSM8K + MATH-500 + AlpacaEval prompts,
  each evaluated under two required styles (markdown-rich vs
  plain prose) and two formats (`#### ` vs plain). Model:
  Qwen2.5-7B-Instruct, LoRA, surface-masked SFT vs standard SFT.
  Kill unless cross-style accuracy spread falls below 2 pp with no
  content-accuracy drop on the canonical style.
- **Quick-check:** No paper found masking format/style tokens
  *inside* the response. Closest, named honestly: (i) standard
  SFT loss masking is prompt-vs-completion only (TRL
  `completion_only_loss`) — the mask boundary is the prompt, not
  the surface/content split inside the response; (ii) R4-1
  (Answer-Only Loss) masks *reasoning* tokens and keeps answer
  tokens — this masks a different, orthogonal token class
  (surface tokens) and keeps reasoning *and* answer content, so
  the two masks are complementary, not the same; (iii) "Reasoning-
  Trace Collapse" (Twist et al. 2026) studies loss masking on
  reasoning regions — a neighbouring mask, different region.
  The hard question for the reviewer: the surface/content token
  classification itself is a judgement call (which tokens count as
  surface?), and if the classifier is a heuristic, the mechanism
  may reduce to "SFT with a hand-built stoplist" — a data
  cleaning step, not a mechanism. Ranked below the top 3 for that
  reason.

### R5-5 — Answer-Position Invariance: the answer must be the same wherever it sits in the response — answer-shape conventions
- **Blind spot (exact):** Math benchmarks extract the answer from
  a fixed position — GSM8K takes the number after the final
  `#### `, MATH takes the last `\boxed{}` — so the convention
  "answer comes last, in one marker" is part of what is scored.
  A model that states the correct answer early and then elaborates
  is mis-extracted; a model that restates a wrong number last is
  scored on the restatement. The benchmark claims to measure
  whether the model knows the answer; in practice it measures
  whether the model puts the answer in the last slot.
- **Mechanism (one sentence):** During training, the final answer
  is placed at a uniformly random position in the response
  (first, middle, or last, with reasoning before or after it) and
  a consistency loss requires the model's answer distribution to be
  identical across positions, so the answer the model commits to
  cannot depend on where in the response it sits.
- **What it changes:** Answer position stops being a convention
  the model must obey to be scored: the model can state the answer
  first and then justify it, or last after reasoning, with the same
  answer either way — so the benchmark's positional extraction can
  no longer reward the shape (answer-last) instead of the content
  (the answer itself).
- **Distinct prediction:** Accuracy with the answer placed first
  (answer-then-justify) should equal accuracy with the answer last
  to within 1 pp, while the baseline drops by ≥ 5 pp on
  answer-first; and corrupting the reasoning *after* an
  answer-first answer should not change that answer, while
  corrupting the reasoning *before* an answer-last answer should —
  a causal signature that position, not content, was driving the
  baseline's behaviour.
- **Test:** Dataset: GSM8K + MATH-500, each item evaluated with
  the answer required first vs required last. Model:
  Qwen2.5-7B-Instruct, LoRA, position-invariance training vs
  standard SFT (answer-last only). Kill unless the
  answer-first / answer-last accuracy gap falls below 2 pp with no
  drop on answer-last.
- **Quick-check:** No exact match found for answer-position
  invariance training. Closest, named honestly: (i) R4-1's
  neighbour C6 (Answer-First Consistency Training, round 1) trains
  the model to emit the answer *before* reasoning with a
  consistency loss — that fixes the answer to one position
  (first), while this candidate randomises the position and
  requires invariance across all of them; the distinction is
  "one fixed position" vs "invariance over positions", and the
  reviewer must judge whether that is a new mechanism or a
  generalisation of C6; (ii) the format-robustness literature
  (Liu et al. 2026; the 48,000-response study) is diagnostic or
  question-format training, not answer-position training.
  Ranked below the top 3 for the C6 neighbourhood.

---

## DROPPED (4) — with reason

- **D1 — Length-normalised decoding (score completions by average
  log-probability of the answer).** Dropped: already published and
  standard. SimPO (2024) uses average log-probability as the
  reward; lm-eval-harness `acc_norm` already scores multiple-choice
  by length-normalised log-likelihood. A decoding-side normaliser
  is the existing evaluation practice, not a new mechanism.
- **D2 — Permutation-invariant option scoring (score each MCQ option
  in isolation).** Dropped: already killed in round 2 (D7) — Set-LLM
  (2025), Prism-1 (arXiv:2610.22066), Runoff (arXiv:2610.18233).
  The MCQ letter-guessing blind spot is real, but the mechanism is
  published three times over.
- **D3 — Length-matched preference pairs (DPO pairs matched on
  length so length cannot be the distinguishing feature).**
  Dropped: a data-selection change, and the length-debiasing
  literature already covers it — length-regularised DPO (2024),
  FiMi-RM (ACL 2026), SimPO's length-normalised reward. Matching
  pairs on length is a filter on the same quantity those papers
  already debias.
- **D4 — Hedge-stripped reward (compute the reward on the answer
  with hedge tokens removed).** Dropped: a reward change of the
  kind round 4 already covered, and it collapses into R5-3's
  neighbourhood — stripping hedges before scoring is a scorer fix,
  while R5-3 couples the hedge to internal entropy inside the
  model. The scorer version is also gameable (the model can hedge
  in ways the stripper misses).

---

## Ranking

1. **R5-1 Trace-Length Invariance Loss** — cleanest quick-check:
   no exact match; the blind spot is the best-documented of the
   five (length-only reward reproduces most RLHF gains; 91.3%
   judge preference for zero-information padding). The mechanism
   severs length's causal effect on the answer rather than pricing
   it (R4-7) or debiasing the scorer (SimPO, FiMi-RM). Main risk:
   the reviewer may judge it the same quantity as
   length-normalised reward in a different optimiser.
2. **R5-3 Hedge–Entropy Coupling Loss** — no exact match for a
   direct hedge-rate / internal-entropy loss; the divergence
   evidence is sharp (Pearson ≈ 0.135) and the falsifiable
   prediction (correlation ≥ 0.7, ECE gain at matched accuracy)
   is clean. Main risk: Linguistic Calibration (Mielke et al.
   2022) already trains calibrated verbalisation via a surrogate
   reader + RL — the same quantity in a different optimiser.
3. **R5-4 Surface-Token Loss Masking** — no paper found masking
   surface tokens inside the response; the mask is orthogonal to
   R4-1's reasoning mask. Main risk: the surface/content
   classification may reduce the mechanism to a hand-built
   stoplist, i.e. data cleaning rather than a mechanism.
4. R5-5 Answer-Position Invariance — no exact match, but C6
   (answer-first training) is a close neighbour and the
   distinction (one fixed position vs invariance over positions)
   may be judged a generalisation.
5. R5-2 Output-Format Consistency Loss — near-killed by Liu et
   al. (2026) multi-format training; the surviving distinction
   (output format + KL consistency loss, vs question format +
   SFT augmentation) is the thinnest in the set and the reviewer
   should confirm the kill.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review.
  Any of R5-1–R5-5 may have prior art the searches missed —
  R5-4 was searched once and the surface-token classification
  literature was not checked in depth; R5-5's C6 neighbourhood
  needs the reviewer's judgement.
- No novelty score is claimed here. The reviewer-agent must
  assign one.
- All survivors use public datasets and open models only, per the
  brief. Nothing in rounds 1–4 or the synthesis is re-proposed;
  R5-2 is the one candidate that came closest to a re-proposal
  (Liu et al. 2026) and is ranked last for that reason.
- The structural worry for the whole round, stated in advance:
  the surface-form literature of 2023–2026 is dense — length
  bias, verbosity bias, style bias, format sensitivity, and
  linguistic calibration each have a measurement paper, a scorer
  fix, and usually a training fix already. The candidates above
  survive only where the fix is inside the model's own conditional
  distribution (invariance / coupling / masking) rather than in
  the scorer — and the reviewer should score whether that locus
  change is a new mechanism or a port, as in rounds 1–4.

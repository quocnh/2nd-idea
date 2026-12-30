# Discovery — round 5 (static-benchmark slice) fundamental LLM candidates

Date: 2026-12-01
Agent: discovery-agent (round 5, static slice)
Brief: Round 5 angle (new — never used before): what EVALUATION BENCHMARKS
actually reward vs what they claim to measure. Benchmarks are the
optimisation target in practice; their reward differs from their claimed
capability. Find ONE single mechanism that removes a benchmark's own blind
spot AT ITS ROOT — not a better benchmark, not a prompt trick, not a
combination, but a change inside the model / training / decoding that makes
the model stop exploiting the gap between what is rewarded and what is
claimed.

YOUR SLICE: benchmarks are STATIC, SATURATED and GAMEABLE — the model is
evaluated on fixed test sets it may have memorised, and the score rewards
memorisation / pattern-matching over generalisation, while claiming to
measure reasoning. Generate 4–5 candidates, each a single mechanism inside
the model / training / decoding that removes this static-benchmark blind
spot at its root (e.g. a mechanism that makes memorised answers unusable,
or that forces the model to re-derive rather than retrieve — NOT a new
benchmark, NOT a data decontamination pipeline, NOT a combination).

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/
  fusion of existing ideas. A combination claim (A+B+C) does not count
  even if that exact triple is unpublished.
- Any LLM topic, but exclude anything already covered in rounds 1–4
  (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10) and in the synthesis
  (Persistent Confidence Channel; latent-feedback widening; origin-gated
  attention; dynamic-token intermediate; uncertainty-targeted
  self-perturbation DPO) — none is re-proposed in any form. In
  particular, nothing about confidence channels, credit diffusion,
  provenance channels, negation/count registers, KV eviction,
  citation-gated attention, exclusion memory, answer-only loss,
  marginal-path likelihood, or latent registers under a new name.
- NOT a new benchmark, NOT a data decontamination pipeline (train-time
  filtering / n-gram removal), NOT a prompt trick, NOT a dataset.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~12 mechanisms was generated from the slice,
then ruthlessly filtered. 5 survive below. 7 are listed as DROPPED with
the reason. Sanity checks were quick web searches only
(browser.search, 2026-12-01), not a full adversarial review — that is
the reviewer-agent's job. Where a search found close prior art, it is
named honestly. Absence from a quick search is NOT a claim of proven
novelty. No novelty score is claimed here.

Round 1–4 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
  Channel 43/100 KILL)
- All adversarially reviewed candidates so far are KILL; best honest
  score across all rounds remains C3 Lookback Repair at 58/100.

---

## The blind spot, with evidence (shared by all five candidates)

Static benchmarks present the same fixed items at every evaluation, and
those items are public — hosted on GitHub / Hugging Face, hence crawled
into web-scale pretraining corpora. The score therefore rewards
retrieving a memorised (question → answer) mapping, while the benchmark
claims to measure reasoning / knowledge in general. Evidence, from the
quick checks:

- **GSM8K vs GSM1k** (Zhang et al., Scale AI, 2024): GSM1k is a fresh
  set of 1,000 grade-school problems matched to GSM8K in style and
  difficulty, written without LLM assistance. Several model families
  score up to **8 percentage points lower on GSM1k than on GSM8K**
  (13 pp in the paper's first version); Mistral and Phi show systematic
  overfitting. The gap is a direct signal of memorisation, not a
  capability gap.
- **MMLU contamination** (Johns Hopkins, NAACL 2024): **29.1% of MMLU
  test items** show signs of contamination; a clean-mirror re-measurement
  drops Mistral by as much as 13 pp on GSM8K. Llama-2's own analysis
  found >10% of MMLU test samples highly contaminated; GPT-4's technical
  report records 25% of HumanEval contaminated in training.
- **Aleph Alpha (2026) controlled experiment:** restoring 1.5M
  near-verbatim benchmark documents to a mid-training pool inflated
  **HumanEval by 45 points and MMLU by 28 points**, and the gain reached
  even questions that never leaked. Decontamination of mid-training was
  not enough: memorisation from pre-training resurfaced through the
  decontaminated mid-training run.
- **Saturation:** Hugging Face retired the original Open LLM Leaderboard
  benchmarks (MMLU, HellaSwag, ARC-Challenge) in 2024 and launched a v2
  with harder tests, because scores had piled up near the ceiling and
  stopped discriminating models — the cycle (release → scrape into
  training → inflate → replace) repeats.

The shared test design for all five candidates below exploits the
GSM8K/GSM1k pair: deliberately contaminate a small open model by
fine-tuning it on GSM8K test items (a controlled, disclosed
contamination — the experiment creates the memorisation it studies),
then measure the **GSM8K − GSM1k gap**. A mechanism that removes the
blind spot at its root must close that gap from the top (contaminated
accuracy falls toward the clean level) WITHOUT lowering clean accuracy
(GSM1k, MMLU-Pro) — the dissociation that separates "stops exploiting
memorisation" from "makes the model worse overall".

---

## Survivors (5)

### R5-S1 — Surface-Key Scrambling: a random bijective remap of surface identifiers inside the model, inverted on the answer — decoding
- **Blind spot:** GSM8K (and MMLU) reward retrieving a memorised
  (question-string → answer-string) mapping. The mapping is keyed to
  exact surface forms: the specific numbers, names, and phrasings of
  the item as published. A model that has seen the item can match the
  key and emit the answer without computing anything.
- **Mechanism (one sentence):** At each forward pass, the model applies
  a fresh random bijective remap to the surface keys of the prompt —
  every number, entity name, and option label is replaced by a different
  surface form through a random bijection in embedding space — solves
  the problem in the scrambled space, and inverts the bijection on the
  answer before emitting it, so a memorised mapping keyed to the original
  surface forms cannot fire.
- **What it changes:** Memorisation stops being usable at inference
  time, by construction: the input the model actually computes over is
  never the input string it may have memorised, and the answer is
  produced by computation over the scrambled form plus an exact inverse
  map — not by retrieving the stored answer. The remap is internal (a
  per-pass transformation inside the model, not a rewritten prompt) and
  semantics-preserving (the bijection preserves all relations, only the
  surface keys change).
- **Distinct prediction:** On deliberately contaminated items, accuracy
  should fall from the memorised level toward the model's clean-item
  level, while accuracy on genuinely novel items (GSM1k) should be
  unchanged — and the fall should scale with the *distance* of the
  remap (a remap that changes only one number should hurt memorised
  items less than a remap that changes all of them), a signature no
  generic perturbation produces. And causally: applying the *identity*
  remap should restore the memorised score exactly.
- **Test:** Dataset: GSM8K test (contaminated split) + GSM1k (clean
  control) + MMLU (generalisation control). Model: Qwen2.5-7B-Instruct,
  fine-tuned on GSM8K test items to create disclosed contamination;
  scrambling vs plain greedy decoding vs paraphrase baseline.
  Kill unless scrambling closes ≥ 50% of the GSM8K − GSM1k gap with
  ≤ 1 pp drop on GSM1k.
- **Quick-check:** No exact match found for an internal, invertible,
  per-pass surface-key remap as an anti-memorisation mechanism.
  Closest, named honestly, and they bracket it tightly: (i)
  **consistent identifier renaming (CIR)** as a *diagnostic* — Bisharat
  et al., "ALIAS" (arXiv:2610.29767, Oct 2026) rename every identifier
  in a task and treat a lower score as evidence of recall (Claude Opus
  4.8 drops 28% → 18% on TLA+ tasks) — but CIR is an external,
  one-off *test* for memorisation, not an internal mechanism that
  prevents the model exploiting it, and it has no inverse map; (ii)
  semantic-preserving data augmentation for code models (renaming
  variables, Jain et al. / Liu et al.) — a *training-time* augmentation,
  not an inference-time remap; (iii) **DeconIEP** (ACL 2026,
  arXiv:2601.19334) — inference-time decontamination by a learned,
  bounded perturbation in embedding space, guided by a less-contaminated
  reference model — the closest mechanism in the same family, but it
  learns an approximate perturbation from a reference model, while S1
  is an exact, invertible, semantics-preserving remap needing no
  reference model and no learned generator. Reviewer must judge
  whether "exact invertible remap" differs enough from DeconIEP's
  "learned bounded perturbation" and from CIR's diagnostic renaming.

### R5-S2 — Verbatim-Decay Loss: a training penalty on sequences the model can already reproduce verbatim — training objective
- **Blind spot:** Static benchmarks reward verbatim reproduction of
  training sequences: a model that can complete a benchmark item
  verbatim from a short prefix scores, whether or not it can derive
  the answer. Next-token training actively *builds* this ability — low
  loss on an exact sequence is the objective's success case.
- **Mechanism (one sentence):** During training, the loss gains a
  penalty term proportional to the model's own verbatim-reproduction
  score on each sequence — the log-probability of completing the exact
  sequence from a short prefix — so a sequence the model can already
  reproduce verbatim is penalised in proportion to how memorised it
  already is, forcing the model to retain the underlying rule while
  forgetting the exact surface.
- **What it changes:** Memorisation stops being free and becomes
  priced *in proportion to itself*: the more verbatim a sequence is,
  the more the loss pushes against reproducing it, while sequences the
  model cannot reproduce verbatim (i.e. ones it must generalise to
  answer) are untouched. The penalty is measured by the model's own
  behaviour, not by an external contamination list — so it applies to
  near-duplicates and paraphrases too, which n-gram decontamination
  misses.
- **Distinct prediction:** Verbatim completion accuracy on training
  sequences should collapse while paraphrase-of-the-same-fact accuracy
  stays flat — a dissociation no data filter can produce, since the
  filter removes the sequence entirely (losing the fact too) — and the
  collapse should be largest exactly on the sequences with the highest
  pre-penalty verbatim score, with no change on sequences the model
  never memorised.
- **Test:** Dataset: GSM8K train (deliberately memorised by
  multi-epoch fine-tuning) + GSM1k (clean control) + MMLU.
  Model: Qwen2.5-1.5B, fine-tuned with the verbatim-decay penalty vs
  standard SFT vs Goldfish loss (baseline). Kill unless verbatim
  completion on GSM8K train falls by ≥ 50% relative with ≤ 1 pp drop
  on GSM1k.
- **Quick-check:** CLOSE, named honestly: **Goldfish loss** (Hans et
  al., arXiv:2406.10209, NeurIPS 2024) randomly excludes a subset of
  tokens (e.g. 1 in 4) from the loss, so the model never learns to
  reproduce a complete chain — 84/100 Wikipedia articles memorised
  verbatim under standard training, 0/100 under k=4 Goldfish, with
  little benchmark impact. The distinction claimed is that Goldfish
  drops tokens *blindly and uniformly* (it prevents memorisation from
  forming), while S2 penalises *in proportion to measured verbatim
  reproduction* (it targets sequences already memorised, and only
  those). Also near: machine unlearning / gradient ascent on memorised
  data (post-hoc removal of specific sequences, not a training
  penalty). Reviewer must judge whether "penalty proportional to the
  model's own measured verbatim score" differs enough from Goldfish's
  blind token-dropping to be a new mechanism, or is Goldfish with a
  targeted mask.

### R5-S3 — Premature-Confidence Answer Block: mask the answer until derivation exists, triggered only by confidence-before-derivation — decoding
- **Blind spot:** A static benchmark rewards the correct answer token
  however it was produced — instantly, from memory, counts exactly as
  much as after derivation. The signature of a memorised answer is
  that it is *high-confidence before any derivation exists*: at
  position 0, before a single reasoning token, the model already
  assigns high probability to the final answer. A derived answer
  cannot have that signature, because the answer does not exist until
  the derivation produces it.
- **Mechanism (one sentence):** At decoding time, if the model's
  probability on an answer token exceeds a threshold *before any
  derivation token has been generated*, the answer tokens are masked
  and the model is forced to generate a derivation first — the
  premature confidence itself is the trigger, and the mask lifts only
  once a derivation of minimum length exists.
- **What it changes:** The answer stops being emittable on the
  strength of recognition alone: high confidence with no derivation
  is treated as evidence of retrieval, not of knowledge, and the
  model must earn the answer by deriving it in the current pass.
  The trigger is conditional (only fires on premature confidence),
  unlike a blanket minimum-thinking rule — so genuinely easy items
  the model can derive in one step are unaffected, and the mechanism
  spends its cost exactly where memorisation lives.
- **Distinct prediction:** The gain (contaminated-item accuracy falling
  toward the clean level, clean accuracy unchanged) should be
  concentrated *exactly* on items where the pre-derivation answer
  probability was above threshold, and zero on items where it was
  below — while a blanket minimum-thinking baseline should show the
  same effect spread across all items. And causally: raising the
  threshold should monotonically shrink the effect, with the effect
  vanishing when the threshold exceeds the memorised items' confidence.
- **Test:** Dataset: GSM8K test (contaminated split) + GSM1k (clean
  control). Model: Qwen2.5-7B-Instruct, deliberately contaminated by
  fine-tuning on GSM8K test items; premature-confidence block vs
  greedy decoding vs budget-forcing minimum-thinking baseline.
  Kill unless the block closes ≥ 50% of the GSM8K − GSM1k gap with
  ≤ 1 pp drop on GSM1k, and the effect is concentrated (≥ 80% of the
  change) on above-threshold items.
- **Quick-check:** No exact match found for a *premature-confidence*
  trigger that masks the answer. Closest, named honestly: (i)
  **budget forcing** (Muennighoff et al., s1, 2025) — suppresses the
  end-of-thinking token and appends "Wait" to force a minimum number
  of thinking tokens — but it is *unconditional* (fires on every item,
  regardless of confidence) and it extends thinking rather than
  masking the answer; (ii) **Confidence-as-Context** (Li & Geiping,
  Apr 2025) — feeds per-token confidence forward into generation —
  the synthesis's killed idea, which *uses* confidence as input rather
  than treating premature confidence as a trigger to block the answer;
  (iii) **R3-7 Schmitt-trigger commitment** (round 3, this brainstorm)
  — a two-threshold latch on answer preference — a decoding state on
  answer preference, but it *commits* the model to an answer rather
  than blocking one, and its trigger is oscillation, not premature
  confidence. Reviewer must judge whether "conditional on
  confidence-before-derivation, mask the answer" differs enough from
  budget forcing's unconditional minimum.

### R5-S4 — Inference-Time Re-tokenisation: randomise the BPE merges per forward pass, so the memorised token sequence never occurs — decoding
- **Blind spot:** Memorised answers are keyed not just to the surface
  string but to its *exact tokenisation*: the same word always splits
  the same way under deterministic BPE, so a memorised (token-sequence
  → answer) mapping fires identically on every evaluation of the same
  item. The benchmark claims to test the words; it actually tests one
  fixed segmentation of them.
- **Mechanism (one sentence):** At inference time, the input is
  re-tokenised with a randomly sampled BPE merge order on every forward
  pass — the same word is cut a different way each time — and the
  answer is read off the re-tokenised pass, so the exact token sequence
  the model may have memorised never occurs, while the semantic content
  (the words) is unchanged.
- **What it changes:** Tokenisation stops being a fixed, memorisable
  key and becomes a per-pass random variable: retrieval keyed to a
  token sequence cannot fire, because the key is re-drawn each pass,
  while computation over the words survives — the model must process
  the *content*, not match the *segmentation*. The randomisation is
  at inference, on a frozen model, with no retraining.
- **Distinct prediction:** Contaminated-item accuracy should fall
  toward the clean level, and the fall should scale with the
  tokenisation distance (more merges dropped → larger fall on
  memorised items, flat on novel items) — while a model trained with
  subword regularisation (which has already seen many segmentations)
  should show a *smaller* effect, a falsifiable interaction. And
  causally: the deterministic (p = 0) tokenisation should restore the
  memorised score exactly.
- **Test:** Dataset: GSM8K test (contaminated split) + GSM1k (clean
  control). Model: Qwen2.5-7B-Instruct, deliberately contaminated;
  inference-time re-tokenisation at several dropout rates p vs
  deterministic tokenisation vs a BPE-dropout-trained model (baseline).
  Kill unless re-tokenisation closes ≥ 50% of the GSM8K − GSM1k gap
  with ≤ 1 pp drop on GSM1k.
- **Quick-check:** CLOSE, named honestly: **BPE-dropout** (Provilkov
  et al., 2020) randomly skips BPE merges so the same word is cut many
  ways — but strictly at *training* time, as a regulariser, with
  inference kept deterministic ("off at inference, p = 0"); and
  **subword regularisation** (Kudo, 2018) samples segmentations during
  training. The claimed distinction is the locus and purpose:
  inference-time randomisation on a *frozen* model, used not to
  regularise training but to break a memorised retrieval key at
  evaluation. Also near: test-time augmentation generally (same input,
  perturbed, aggregate). Reviewer must judge whether "BPE-dropout
  moved from training to inference, on a frozen model, as an
  anti-memorisation mechanism" is a new mechanism or a port — the
  same locus-change question that killed several round-1/round-2
  candidates, flagged here in advance.

### R5-S5 — Recall-Direction Subtraction: subtract the hidden-space direction that distinguishes verbatim recall from derivation, at the answer token only — decoding
- **Blind spot:** Same as the slice: a memorised answer and a derived
  answer are different computations, but the benchmark scores them
  identically — and, inside the model, recall and derivation may be
  different *directions* in hidden space that the output head treats
  the same.
- **Mechanism (one sentence):** Identify, contrastively, the hidden-space
  direction that separates verbatim recall of an item from derivation
  of the same item (same question, memorised phrasing vs re-derived
  phrasing), and at decoding time subtract that direction's projection
  from the hidden state at the answer token only, so the recall pathway
  cannot drive the output while the derivation pathway is untouched.
- **What it changes:** Recall stops being a usable pathway to the
  answer: the component of the hidden state that carries "I have seen
  this exact item" is removed at the one position where it matters
  (the answer token), while everything else — including the derivation
  that produces the same answer — is left alone.
- **Distinct prediction:** Contaminated-item accuracy should fall
  toward the clean level with clean accuracy unchanged, and the effect
  should be specific to the identified direction (a random
  norm-matched direction should do nothing) — and causally, *adding*
  the direction back should restore the memorised score, a signature
  no generic perturbation produces.
- **Test:** Dataset: GSM8K test (contaminated split) + GSM1k (clean
  control). Model: Qwen2.5-7B-Instruct, deliberately contaminated;
  recall-direction subtraction vs random-direction control vs plain
  greedy. Kill unless the subtraction closes ≥ 50% of the
  GSM8K − GSM1k gap with ≤ 1 pp drop on GSM1k, and the
  random-direction control shows ≤ 10% of the effect.
- **Quick-check:** LIKELY KILLED, named honestly — kept only to
  document the boundary. **Suri, Anand & Bhaskar, "Mitigating
  Memorization in LLMs using Activation Steering" (2025)** already
  use activation steering to suppress memorised content and encourage
  general knowledge-based responses (Gemma; later layers more resistant
  to memorisation than earlier ones). The claimed distinction is
  narrow: the direction is identified *contrastively from the same item
  in recalled vs re-derived form* and applied *only at the answer
  token*, rather than as a general steering vector. That is a
  locus/identification change of exactly the kind the round-1/round-2
  reviewers killed (R2-3 probe → causal use; R2-4 text → attention
  geometry). Also near: **DeconIEP** (ACL 2026, arXiv:2601.19334),
  which steers inference away from memorisation-driven shortcut
  pathways in embedding space. Ranked last for that reason; the
  reviewer should confirm the kill rather than assume the distinction
  saves it.

---

## DROPPED (7) — with reason

- **D1 — A new benchmark / fresh test set (e.g. GSM1k-style held-out
  set, dynamic benchmark, one-time exam).** Dropped: excluded by the
  brief — a new benchmark is not a mechanism inside the model, and
  GSM1k itself already exists as the diagnostic. The brief asks for a
  change that makes the model stop exploiting the gap, not a new exam.
- **D2 — Data decontamination pipeline (n-gram / embedding filtering
  of training data, stronger LLM-based decontaminator).** Dropped:
  excluded by the brief, and published: Yang et al. (2023) show
  rephrased samples evade n-gram decontamination and propose an
  LLM-based decontaminator; Aleph Alpha (2026) show decontamination
  of mid-training is not enough because pre-training memorisation
  resurfaces. A pipeline is not a model mechanism.
- **D3 — Memorisation detection as a metric (shard-order test,
  log-probability of the original benchmark order, Oren et al.).**
  Dropped: a diagnostic, not a mechanism — it *detects* that a model
  memorised a benchmark (original order preferred over permutations)
  but changes nothing inside the model. Same family as round-1 C7
  (a metric, not a model change).
- **D4 — Unlearning / gradient ascent on memorised benchmark items.**
  Dropped: post-hoc removal of specific sequences, not a mechanism
  that makes memorised answers unusable in general; and the unlearned
  information is recoverable by activation steering (NeurIPS 2024,
  "Extracting Unlearned Information from LLMs with Activation
  Steering"), so it does not remove the blind spot at its root.
- **D5 — Permutation-invariant MCQ option scoring (score each option
  in isolation).** Dropped: already published three times over
  (round-2 D7: Set-LLM 2025; Prism-1, arXiv:2610.22066; Runoff,
  arXiv:2610.18233). The MCQ-order / option-position gameability
  slice is occupied.
- **D6 — Train on paraphrases of benchmark items (paraphrase
  augmentation).** Dropped: training-data augmentation, not a
  mechanism; and Yang et al. (2023) show a 13B model trained on
  rephrased test samples reaches GPT-4-level benchmark scores — the
  augmentation *is* the contamination vector, not the cure.
- **D7 — Two-model cross-check (a second model re-derives the answer
  from a disjoint context; accept only on agreement).** Dropped:
  combination (two models + a verifier/agreement rule), and
  self-consistency / multi-agent debate already cover agreement as a
  selector. A second model is not a single mechanism.

---

## Ranking

1. **R5-S1 Surface-Key Scrambling** — cleanest quick-check in this
   slice: no exact match for an internal, invertible, per-pass remap;
   CIR is a diagnostic (not a mechanism) and DeconIEP is a learned
   approximate perturbation (not an exact invertible remap). The
   identity-remap causal test is sharp.
2. **R5-S3 Premature-Confidence Answer Block** — no exact match for a
   confidence-before-derivation trigger that masks the answer; budget
   forcing is unconditional and Confidence-as-Context uses confidence
   rather than blocking on it. The concentration prediction (effect
   only on above-threshold items) is falsifiable.
3. **R5-S2 Verbatim-Decay Loss** — the targeted-penalty distinction
   from Goldfish's blind dropping is real on paper, but Goldfish is a
   direct hit on the same quantity (verbatim reproduction) and the
   reviewer may judge the targeting as a mask variant.
4. **R5-S4 Inference-Time Re-tokenisation** — BPE-dropout is the same
   operation at training time; the inference-time-on-a-frozen-model
   move is a locus change of the kind earlier reviewers killed.
5. **R5-S5 Recall-Direction Subtraction** — likely killed by Suri et
   al. (2025) activation steering for memorisation; kept to document
   the boundary. The contrastive-identification + answer-token-only
   distinction is the thinnest in the set.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any of
  R5-S1–R5-S5 may have prior art the searches missed — the
  inference-time decontamination literature is active in 2025–2026
  (DeconIEP, ACL 2026; Zhu et al. 2024/2025), and the reviewer should
  check it carefully, since it is the closest family to three of the
  five candidates (S1, S4, S5 all intervene at inference to suppress
  memorisation).
- The structural worry for the whole slice, stated in advance: the
  candidates attack memorisation *at evaluation time*, which is one
  step away from "a better benchmark" — the reviewer should score
  whether an inference-time intervention that makes memorised answers
  unusable is a mechanism inside the model (as claimed) or a
  decontamination procedure wearing a decoding costume (excluded by
  the brief). S2 is the only candidate that changes training rather
  than evaluation, and S3 the only one whose trigger is a property of
  the model's own computation (premature confidence) rather than a
  property of the input.
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the brief.
- Nothing in rounds 1–4 or the synthesis is re-proposed. The two ideas
  that looked most promising on first generation — a new benchmark and
  a decontamination pipeline — were both excluded by the brief and are
  in the DROPPED list (D1, D2), which is the slice working as intended:
  the obvious answers to "static benchmarks are gameable" are benchmark
  construction and data filtering, and the brief forces the mechanism
  inside the model instead.

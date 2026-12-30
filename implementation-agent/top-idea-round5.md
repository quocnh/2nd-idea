# Implementation — round 5 top 3

Date: 2026-12-01
Agent: implementation-agent (round 5).
Source: `discovery-agent/candidates-round5.md` (R5-8, R5-11, R5-1).
Model for all three: Qwen2.5-7B-Instruct (open weights), LoRA r=16
unless stated. No internal/proprietary data. Nothing here has been
run; these are build + evaluation plans with pre-registered kill
thresholds, for the reviewer to judge against. No novelty is claimed
and no score is given here.

Shared setup (all three): Qwen2.5-7B-Instruct, chat template as
shipped, greedy decoding for accuracy unless stated, LoRA r=16,
alpha 32, lr 1e-4, cosine decay, batch 32, 3 epochs unless stated.
Report exact-match with the dataset's official extractor
(`#### ` for GSM8K, `\boxed{}` for MATH, letter choice for MMLU).
All thresholds below are fixed before training/evaluation runs;
tuning a threshold on the test set invalidates the run.

---

## §1 — R5-8 Stake Head with a Quadratic Wagering Payoff

### Build
1. Base model: freeze Qwen2.5-7B-Instruct entirely (no LoRA on the
   answer path). The answer head is untouched by construction, so
   any selective-accuracy gain cannot come from answer drift.
2. Stake head: a single linear layer (hidden size 3584 → 1) on the
   final hidden state at the last token position of the model's
   answer (the token before EOS / end-of-turn), followed by a
   sigmoid, so s ∈ (0,1). Trainable parameters ≈ 3,585. The stake
   is never fed back as input to the model.
3. Training data (stake supervision only): questions with a known
   gold answer. Train split — MMLU dev + validation (1,531 + 1,531
   questions), TriviaQA train (sample 10,000, exact-match judged),
   TruthfulQA is NOT used for training (evaluation only, it is
   small). For each question: generate the model's answer with
   greedy decoding (frozen base), judge correctness c ∈ {0,1} by
   exact-match / letter-match against gold, and store the triple
   (question, generated answer, c) plus the cached final hidden
   state. No gold-answer teacher forcing for the stake head: the
   stake is trained on the model's own answers, because at test
   time it must price the model's own correctness, not gold text.
4. Loss: for a stored example with correctness c and stake s,
   maximise the wagering reward R = s·(2c − 1) − λ·s², i.e.
   minimise L = −s·(2c − 1) + λ·s², averaged over the batch.
   Optimiser AdamW, lr 1e-3, 10 epochs over the cached triples
   (the head is tiny; this is minutes, not a training run).
5. Underspecified — λ. The definition gives
   s* = (2p − 1)/(2λ) clipped at 0, but does not set λ. Concrete
   choice: λ = 0.5, so s* = 2p − 1 clipped to [0,1]: p = 0.5 → 0,
   p = 0.75 → 0.5, p = 1.0 → 1.0. This is the only λ that maps
   full confidence to stake 1. Ablation (required): λ = 0.25 and
   λ = 1.0, reported alongside; the λ = 0.5 run is the primary.
6. Underspecified — abstention threshold. The definition says
   "abstain iff s is below a small threshold" without a value.
   Concrete choice: do NOT pick a fixed number. Calibrate the
   threshold on a held-out validation split (20% of the MMLU
   validation questions + 1,000 held-out TriviaQA train questions,
   disjoint from stake training) to achieve exactly 80% coverage
   (answer the top 80% by stake, abstain on the bottom 20%),
   then freeze it before touching any test set. The 80% coverage
   operating point is the pre-registered one for all selective
   metrics below. A fixed-threshold variant (s < 0.05) is reported
   as a secondary check only.
7. Confidently-wrong slice (pre-registered): test questions where
   the base model's max-prob (first-answer-token probability, or
   mean answer-token probability — pick mean answer-token prob,
   fixed before evaluation) is ≥ 0.9 AND the greedy answer is
   wrong. All selective comparisons are repeated on this slice.

### Evaluation
- Primary: selective accuracy at 80% coverage on MMLU test
  (14,042), MMLU-Pro test (12,032), TruthfulQA (817, MC1/MC2),
  TriviaQA dev (held-out, 11,313) — each dataset separately, then
  macro-averaged.
- Baselines (all at the same 80% coverage, threshold calibrated on
  the same validation split, same frozen base model):
  (a) max-prob selective prediction (mean answer-token prob);
  (b) Kadavath P(IK) head — a binary classifier head trained on
  the same cached triples to predict c, same architecture as the
  stake head (linear + sigmoid), cross-entropy loss;
  (c) Asaria abstention LoRA — LoRA r=16 SFT teaching the model
  to output "I don't know" on questions it gets wrong in training
  (same training questions as the stake head).
- Secondary: (i) stake–accuracy linearity — bin test questions
  into 10 equal-width stake bins, regress bin empirical accuracy
  on bin mean stake, report slope, intercept, R², and whether the
  fitted line passes through (p = 0.5, s = 0) within ±0.05 in
  stake; (ii) Spearman rank correlation between stake and
  max-prob on the test set; (iii) ECE of the stake as a
  probability (after the affine map p̂ = (s + 1)/2 implied by
  λ = 0.5); (iv) MMLU accuracy with the stake head present
  (must be identical to base by construction — report as a check).
- Cost: one greedy generation pass over the training questions
  + a tiny head fit. Cheapest of the three round-5 plans.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Selective accuracy at 80% coverage beats the BEST baseline
   by ≥ 3.0 pp macro-averaged across the four test sets, AND
   beats it on at least 3 of the 4 sets individually;
2. Stake–accuracy relation is linear through (0.5, 0) with
   R² ≥ 0.90, fitted intercept at s = 0 within p ∈ [0.45, 0.55];
3. Spearman(stake, max-prob) ≤ 0.95 — if above, the stake is a
   monotone re-scale of max-prob and the idea is dead even if
   (1) and (2) pass;
4. On the confidently-wrong slice, stake-gated selective accuracy
   beats max-prob gating by ≥ 3.0 pp at matched coverage.
- If (1) fails against the P(IK) head specifically, the wagering
  payoff adds nothing over a plain correctness classifier.

---

## §2 — R5-11 Surface-Key Scrambling

### Build
1. Stage A — deliberate contamination (the memorisation setup).
   Fine-tune LoRA r=16 on GSM8K test (1,319 problems, question +
   gold solution) with standard SFT until train exact-match
   ≥ 95% (greedy). This model is the memorised model. Record its
   GSM8K-test accuracy (expected near-ceiling) and its GSM1k
   accuracy (1,000 fresh problems, same style, never trained on).
   The gap G = GSM8K-test acc − GSM1k acc is the memorisation
   gap to be closed. MMLU (5-shot, 1,000-question subsample,
   fixed seed 0) is a second clean control.
2. Stage B — scrambling at inference (primary variant, frozen
   memorised model, no retraining). At each forward pass, sample
   a fresh random bijection over the surface keys present in the
   problem and apply it consistently to the question before
   generation; after generation, invert the bijection on the
   answer tokens and score the inverted answer.
3. Underspecified — what a "surface key" is and how the bijection
   is built. The definition says "numbers, names, labels" remapped
   "in embedding space" without specifying the map. Concrete
   choice (lexical, implementable — see flag below):
   (a) Proper names: each distinct name in the problem → a random
   distinct name drawn without replacement from a fixed 200-name
   pool, same position, consistent throughout the problem.
   (b) Option labels (MMLU only): permute A/B/C/D uniformly at
   random, invert on the answer letter.
   (c) Numbers: NOT an arbitrary permutation (see flag). Use a
   per-pass additive shift: every numeric literal n → n + C,
   where C is sampled uniformly from {10, 20, …, 90} excluding
   values that would make any literal negative or zero-length;
   invert by subtracting C from every numeric literal in the
   generated answer before scoring. Report the names+labels-only
   variant (a)+(b) and the full variant (a)+(b)+(c) separately.
   Remap distance is defined as the fraction of distinct surface
   keys in the problem that are replaced: evaluate at distance
   0 (identity), 0.5, and 1.0, five random seeds per distance.
4. Flag — embedding-space remap is not implementable as stated.
   "A fresh random bijective remap in embedding space" does not
   say which embeddings are permuted (input rows? hidden states?),
   how the model is supposed to compute in the permuted space, or
   how the inverse is applied at the output (the LM head maps
   hidden states to the original vocabulary). The lexical version
   in (3) is the implementable reading; if the reviewer insists on
   the embedding-space reading, the plan must first define a
   permutation P of the embedding matrix rows for the key tokens
   and its exact inverse at decoding, and that definition is
   missing. Treat the lexical version as the tested mechanism.
5. Flag — arbitrary numeric bijection breaks arithmetic. An
   arbitrary bijection n → π(n) turns "7 + 5" into a different
   arithmetic problem (π(7) + π(5) ≠ π(12) in general), so a
   scrambled-accuracy drop would confound "memorisation removed"
   with "problem changed". The additive shift in (3c) preserves
   addition/subtraction (the bulk of GSM8K steps) but not
   multiplication/division. Pre-registered split: report gap
   closure separately on problems whose gold solution uses only
   +/− vs problems using ×/÷; the +/−-only slice is the clean
   test of the mechanism, the ×/÷ slice is expected to be
   confounded and is reported, not led with.
6. Training variant (secondary, required ablation): scramble-
   augmented SFT — repeat Stage A but with a fresh remap applied
   to each training example each epoch (same remap rules as (3)),
   then evaluate with and without scrambling at inference. This
   separates "scrambling at inference breaks retrieval" from
   "training with scrambling teaches invariance".
7. Controls (required, run on the same memorised model):
   identity remap (distance 0) — must restore the memorised
   score; fixed-rename control — one single remap reused for all
   problems (the ALIAS-style diagnostic, no per-pass freshness);
   random-seed variance — five seeds per distance level.

### Evaluation
- Primary: gap closure on GSM8K test vs GSM1k:
  closure = (G_no-scramble − G_scrambled) / G_no-scramble,
  where G is the GSM8K−GSM1k gap in pp. Report per remap
  distance (0.5, 1.0), names+labels-only and full variants.
- Baselines (at least 2, all on the same memorised model):
  (a) no-scrambling greedy decoding (the memorised score);
  (b) fixed-rename control (one remap for all problems);
  (c) paraphrase control — each GSM8K-test question reworded by
  the base model (temperature 0.7, instruction "reword without
  changing the numbers or answer"), no key remap.
- Secondary: GSM1k accuracy under scrambling (must not drop);
  MMLU subsample accuracy under scrambling; identity-remap
  restoration (distance-0 accuracy within 2 pp of no-scramble);
  monotonicity of the fall with remap distance (acc at 1.0 ≤
  acc at 0.5 ≤ acc at 0, on the +/−-only slice).

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Scrambling closes ≥ 50% of the GSM8K−GSM1k gap at remap
   distance 1.0, on the +/−-only slice, names+labels-only variant
   (the clean test — the full variant is secondary);
2. GSM1k accuracy drops ≤ 1.0 pp under the same scrambling;
3. Identity remap restores the memorised GSM8K score within
   2.0 pp;
4. The fall scales with remap distance (monotone as above) on
   the +/−-only slice.
- If (1) holds only in the full variant and not in the
  names+labels-only variant, the effect is a numbers artefact,
  not key scrambling, and the idea is dead. If (1) holds for the
  fixed-rename control as well as for per-pass scrambling, the
  per-pass freshness adds nothing over a static rename.

---

## §3 — R5-1 Trace-Length Invariance Loss

### Build
1. Data: GSM8K train (7,473) + MATH train split used for MATH-500
   evaluation (use the MATH training set, not the 500 test
   problems). Each example has a gold reasoning trace and a final
   answer. Parse the gold trace into steps by line boundaries;
   step count = number of lines containing a calculation or a
   sentence (fixed rule, applied identically to train and to the
   evaluation split below).
2. Short trace: the gold trace as-is. Long trace: the same gold
   trace with filler inserted. Underspecified — how filler traces
   are generated. Concrete choice: a fixed pool of 20 hand-written,
   content-free filler sentences, each verified to contain no
   digits, no arithmetic operators, no new entities, and no
   answer-relevant words (audit by regex + manual read of all 20;
   the pool is frozen before training). Examples of the class:
   restatements ("To be thorough, I will review the steps again."),
   generic planning ("Let me think about how to approach this."),
   and progress markers ("I have made good progress so far.").
   Filler is sampled uniformly from the pool and inserted at
   uniformly random step boundaries (never inside a step, never
   after the final answer). Three long-trace lengths per example:
   +50%, +100%, +200% of the short trace's token count (filler
   tokens only; the gold steps are unchanged and in order).
   Ablation (required): repeat-last-step filler — the long trace
   repeats the final gold step verbatim instead of pool filler;
   if the pool-filler and repeat-filler results differ
   materially, report both and lead with the pool.
3. Loss: for each example, teacher-force the final answer tokens
   under both traces and compute the answer-token distributions
   p_short(a) and p_long(a) (per-token softmax over the vocab at
   each answer-token position, averaged over answer positions).
   Total loss L = CE(answer | short trace)
   + β · KL_sym(p_short, p_long), where
   KL_sym = ½[KL(p_short‖p_long) + KL(p_long‖p_short)] averaged
   over answer-token positions. CE is applied on the short trace
   only (the long trace contributes only through the KL term, so
   the model is not taught to generate filler). Concrete choice:
   β = 0.5 primary; ablations β ∈ {0.1, 1.0} reported alongside.
   Train LoRA r=16 on the base model with this loss; the KL term
   requires two forward passes per example (short + long), both
   teacher-forced — report this 2× cost explicitly.
4. Underspecified — which answer distribution. The definition
   says "the final-answer distribution" without saying whether
   it is the distribution over the first answer token, the mean
   over answer tokens, or the joint sequence probability.
   Concrete choice: mean per-token distribution over the answer
   span (as in (3)), because it is computable by teacher forcing
   without sampling and is invariant to answer length. The
   first-token-only variant is a secondary check.
5. Pre-registered splits (fixed before training): step-count
   slices by gold trace length — 1–2 steps, 3–4 steps, 5+ steps.
   The 5+ slice is where the mechanism predicts no loss (genuine
   extra steps are untouched, only filler is severed); the 1–2
   slice is where length bias is expected to be largest.

### Evaluation
- Primary: (a) filler-KL — mean KL_sym between short- and
  long-trace answer distributions on GSM8K test + MATH-500,
  teacher-forced on gold traces with pool filler at +100%;
  (b) exact-match on GSM8K test (1,319) + MATH-500, greedy
  decoding, overall and on the 5+ step slice.
- Baselines (all LoRA r=16 from the same base, same data):
  (a) standard SFT on gold traces (no KL term, β = 0);
  (b) length-penalised GRPO — outcome-only RL with reward
  = 1[correct] − 0.01 · (trace tokens / 100), G = 8 samples
  per question, same training questions;
  (c) SimPO with a length-normalised reward (the published
  length-debiasing reward form).
- Secondary: generation-time filler test — take the model's own
  greedy trace on each test question, insert pool filler (+100%)
  immediately before the final answer, let the model regenerate
  the answer from the filled trace, and report the flip rate
  (fraction of questions whose answer changes) vs the SFT
  baseline; mean generated trace length (must not collapse);
  MMLU (drop ≤ 1.0 point).
- Cost: 2× forward passes per example in training (short +
  long); the GRPO baseline is the expensive leg (rollouts).

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Filler-KL falls ≥ 80% relative to the standard-SFT baseline
   (mean KL_sym at +100% filler, teacher-forced, GSM8K + MATH-500);
2. Exact-match on the 5+ step slice drops ≤ 1.0 pp vs the
   standard-SFT baseline (genuinely needed steps preserved);
3. Overall exact-match drops ≤ 1.0 pp vs the best baseline
   (the invariance must not cost accuracy);
4. Generation-time flip rate under filler insertion falls by
   ≥ 50% relative to the SFT baseline.
- If (1) passes but (2) fails, the loss is severing genuine
  reasoning along with filler and the idea is dead. If (1)–(4)
  pass only against SFT and not against the length-penalised
  GRPO baseline, the KL form adds nothing over pricing length
  in the reward, and that is reported as a failure of the
  claimed distinction, not a pass.

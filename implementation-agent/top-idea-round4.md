# Implementation — round 4 top 3

Date: 2026-12-01
Agent: implementation-agent (round 4), coordinator acting sequentially.
Source: `discovery-agent/candidates-round4.md` (R4-1, R4-3, R4-4).
Model for all three: Qwen2.5-7B-Instruct (open weights), LoRA r=16
unless stated. No internal/proprietary data. Nothing here has been
run; these are build + evaluation plans with pre-registered kill
thresholds, for the reviewer to judge against.

---

## §1 — R4-1 Answer-Only Loss

### Build
1. Data: GSM8K train (7,473 problems with gold reasoning traces)
   + MATH-500 train split. Parse each gold solution into
   (reasoning tokens, final-answer tokens) by the boxed-answer /
   final-line convention used by the dataset; verify the parse by
   re-deriving the answer from the answer tokens alone.
2. Tokenise with the Qwen2.5 chat template. Loss mask m_t = 1 iff
   token t is a final-answer token (including the end-of-turn
   token), else 0. Reasoning tokens are inputs (they condition the
   answer) but never targets.
3. Train LoRA r=16, lr 1e-4, 3 epochs, batch 32, cosine decay —
   identical hyperparameters to the standard-SFT baseline, so the
   ONLY difference is the mask.
4. Noisy-trace slice (pre-registered before training): problems
   whose gold trace contains a self-correction, a restatement, or
   a step whose removal does not change the answer (measured by
   teacher-forced answer log-prob with/without the step, under the
   base model). This slice is where the mechanism predicts its gain.

### Evaluation
- Primary: exact-match on GSM8K test (1,319) + MATH-500, greedy
  decoding, vs (a) standard SFT on the same traces, (b) RLVR/GRPO
  outcome-only RL from the same checkpoint (same objective, RL
  form), (c) reasoning-only SFT (mirror-image control).
- Secondary: reasoning-validity rate (Twist et al. structural
  parsing: valid / empty / missing / truncated), mean trace length,
  MMLU (must not drop > 1.0 point).
- Cost: one LoRA SFT run per treatment; the RLVR baseline is the
  expensive leg (rollouts) — use the published DeepSeek-R1-style
  GRPO recipe at small scale (G=8 samples/question) and report
  compute.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. ≥ +2.0 pp exact-match over the BEST baseline overall on
   GSM8K + MATH-500;
2. ≥ +4.0 pp over the best baseline on the noisy-trace slice, AND
   ≤ +0.5 pp on the clean-trace slice;
3. Reasoning validity falls as predicted (valid-trace rate drops
   ≥ 10 points vs standard SFT) — the dissociation signature;
4. MMLU drop ≤ 1.0 point.
- If (1) fails against RLVR specifically, the SFT-mask form adds
  nothing over the published RL form, even if it beats standard SFT.

---

## §2 — R4-3 Answer-Information-Gain Loss

### Build
1. Data: GSM8K train + MATH-500 train split, gold traces segmented
   into steps (by line/sentence boundaries, as in Guo 2025).
2. For each step s_k, compute IG_k = H(answer | question, steps
   ≤ k−1) − H(answer | question, steps ≤ k), where H is the mean
   token entropy of the gold answer span under teacher forcing by
   the frozen base model (the inspector, as in Guo 2025).
   Clamp IG_k ≥ 0; normalise per trace to mean 1.
3. Train LoRA r=16 with per-token loss weight w_t = IG of the step
   containing t (answer tokens get w = 1). Identical
   hyperparameters to the uniform-SFT baseline; the ONLY difference
   is the weight.
4. Ablation (required): the same weights computed with a *shuffled*
   step order (IG assigned to the wrong step) — if shuffled weights
   tie, the gain is not from information gain.

### Evaluation
- Primary: exact-match on GSM8K test + MATH-500 vs (a) uniform
  SFT, (b) length-penalised SFT (same mean trace length), (c)
  InfoDensity-style RL (the same signal as a reward, published).
- Secondary: accuracy per reasoning token (accuracy / mean trace
  length), IG-weighted vs unweighted step-removal test (removing a
  high-IG step should break the answer more often than removing a
  low-IG step), MMLU (drop ≤ 1.0).
- Cost: one extra teacher-forced forward pass per step to compute
  H(answer | prefix) — O(steps) passes per example, all under
  no_grad; the dominant cost, reported explicitly.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. ≥ +2.0 pp exact-match over the best baseline overall;
2. ≥ +4.0 pp accuracy-per-token improvement (same accuracy with
   shorter traces, or higher accuracy at matched length) vs the
   length-penalised baseline;
3. Step-removal signature: removing the highest-IG step breaks the
   answer ≥ 20 points more often than removing the lowest-IG step;
4. Shuffled-IG ablation does NOT tie (it must lose by ≥ 1.0 pp);
5. MMLU drop ≤ 1.0 point.
- If (1) fails against InfoDensity-RL specifically, the loss-weight
  form adds nothing over the published reward form.

---

## §3 — R4-4 Marginal-Path Likelihood

### Build
1. Data: GSM8K train + MATH-500 train split, questions + correct
   final answers only (gold traces NOT used as targets).
2. For each question, sample K=8 reasoning paths from the current
   model (temperature 0.7), keep the paths reaching the correct
   answer, and train to maximise the marginal log-likelihood
   log Σ_z p(answer, z | question) over the kept paths, via the
   IWAE bound (K trajectories) with a variational posterior
   q(z | question, answer hint) as in "Variational Reasoning for
   Language Models" (ICLR 2026) — or, for the plain version, the
   direct Monte-Carlo marginal estimate over the kept paths.
   LoRA r=16 on the policy; the posterior is a second LoRA of the
   same size (this is a cost and a combination risk, flagged for
   the reviewer).
3. Identical data and compute budget to the baselines; report the
   number of sampled paths and the posterior's parameter count.

### Evaluation
- Primary: exact-match on GSM8K test + MATH-500 vs (a) single-path
  SFT on gold traces, (b) GRPO outcome-only RL, (c) self-consistency
  majority vote at test time (K=8, the test-time marginalisation
  baseline).
- Secondary: path diversity (distinct correct paths per question),
  gain on multi-path problems vs unique-path problems (pre-registered
  split by the number of distinct correct gold/teacher paths),
  MMLU (drop ≤ 1.0).
- Cost: K=8 rollouts per question per step + a second LoRA for the
  posterior — the most expensive of the three round-4 plans.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. ≥ +2.0 pp exact-match over the best baseline overall;
2. ≥ +4.0 pp over the best baseline on the multi-path slice, AND
   ≤ +0.5 pp on the unique-path slice;
3. Path diversity rises (mean distinct correct paths per question
   ≥ 1.5× single-path SFT) without accuracy loss;
4. Beats test-time self-consistency (K=8) by ≥ +1.0 pp — otherwise
   the marginalisation is better done at test time, for free;
5. MMLU drop ≤ 1.0 point.
- If (1) fails against the published variational-reasoning method
  specifically, the plain marginal version adds nothing.

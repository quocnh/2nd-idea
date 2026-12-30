# Implementation — round 3 top 3 (build + evaluation plans)

Date: 2026-12-01
Agent: implementation-agent (round 3)
Source: `discovery-agent/candidates-round3.md` (R3-1, R3-2, R3-3);
`discovery-agent/top-idea-round3.md` (R3-1 detail).
No code was run; these are build/evaluation plans with pre-registered
kill thresholds, in the same format as rounds 1–2. Nothing here is a
novelty claim — the reviewer-agent judges that.

---

## 1. R3-1 — Koopman Rollout Planning

### Build

- **Base model (frozen):** Qwen2.5-7B-Instruct (open weights,
  Hugging Face). No base-model training.
- **New parameters (all trained, base frozen):**
  - Observable map φ: 2-layer MLP, d = 3584 → m = 8192 → m = 8192,
    GELU. (~100M params.)
  - Koopman operator K ∈ R^{8192×8192}, parameterised for stability
    as K = U diag(s) V^T with U, V orthogonal (Cayley
    parameterisation) and s ∈ (0, 1] via sigmoid; initialised near
    identity.
  - Inverse map ψ: 2-layer MLP, m → d, reconstructing h from z.
- **Training data:** the frozen model's own greedy rollouts on GSM8K
  train (7,473 problems) + MATH train (7,500 problems), teacher-forced
  hidden states h_t recorded at every step (top layer, last token
  position). ~200k (h_t, h_{t+1}, …, h_{t+8}) sequences.
- **Loss:** L = Σ_{k=1..8} ‖φ(h_{t+k}) − K^k φ(h_t)‖²
  + 0.1 · ‖ψ(φ(h_t)) − h_t‖² (reconstruction)
  + 0.01 · ‖K‖_F² (stability). AdamW, lr 1e-4, 3 epochs, batch 256
  sequences. One A100, ~6 hours estimated.
- **Planning at decode time:** at step t, take top-8 next tokens c;
  for each, one frozen forward step gives h_t(c); lift z = φ(h_t(c));
  roll out z_{t+k} = K^k z for k = 1..5 (repeated squaring for K^k,
  then matvecs); decode each rolled-out state via ψ + frozen LM head
  to a distribution; score c by Σ_k γ^k · (predicted probability mass
  on the eventual correct continuation — in practice, by a small value
  head v(z) trained to predict "this rollout reaches a correct final
  answer", trained on the same rollout data with verifiable final
  answers as labels). Emit argmax c. FLOPs counted per token and
  matched to baselines by adjusting beam width / MCTS simulations.

### Evaluation

- **Datasets:** GSM8K test (1,319) + MATH-500, each split by
  "consequence distance": problems where beam-8 and greedy disagree
  on the first step (long-consequence slice) vs agree (short slice);
  Blocksworld planning traces (100 tasks) as a second domain.
- **Model:** as above, frozen Qwen2.5-7B-Instruct + trained φ/K/ψ/v.
- **Baselines (all at matched FLOPs per generated token):**
  greedy decoding; beam search width 4; MCTS planning (RAP-style,
  LLM as world model, 16 simulations).
- **Metric:** exact-match accuracy overall and per slice; plus
  Koopman residual ‖φ(h_{t+k}) − K^k φ(h_t)‖ vs k (linearity check)
  and eigenvalue spectrum of K (stability check).
- **Pre-registered kill threshold (conjunctive — all, or KILL):**
  1. ≥ +2.0 pp exact-match over the best baseline overall on
     GSM8K + MATH-500;
  2. ≥ +4.0 pp over the best baseline on the long-consequence slice,
     AND ≤ +0.5 pp on the short (k = 1) slice — the crossover;
  3. Koopman residual grows at most linearly in k (fit slope test),
     not exponentially — the mechanism check;
  4. No drop on MMLU (inertness control, ≤ 1.0 point).

---

## 2. R3-2 — Sparse-Coding Bottleneck Layer

### Build

- **Base model:** Qwen2.5-1.5B, trained from scratch (small enough to
  retrain; the dictionary layer must be trained jointly, so a frozen
  large model cannot be used).
- **New component:** at layer 12 of 28, replace the residual stream
  h with its sparse re-code: encoder E: R^d → R^m (m = 4d = 6144
  atoms), TopK sparsity (k = 16 active atoms per token), decoder
  D: R^m → R^d (unit-norm atom columns); downstream layers read
  D(a) only. Dictionary trained jointly.
- **Loss:** standard next-token cross-entropy + 0.1 · ‖h − D(a)‖²
  (reconstruction) + sparsity enforced by hard TopK (no L1 tuning).
  Dead-atom resampling every 1k steps (as in SAE practice).
- **Training data:** 10B tokens of FineWeb-Edu (public) + GSM8K
  train mixed in for the reasoning slices. One 8×A100 node,
  ~2 days estimated at 1.5B scale.
- **Controls:** (a) dense Qwen2.5-1.5B baseline at matched parameters
  (dictionary params counted); (b) post-hoc SAE probe on the dense
  baseline (the "probe, not layer" control); (c) TopK = d (no
  sparsity) ablation — the dictionary without the sparsity prior.

### Evaluation

- **Datasets:** WiC (word-in-context polysemy, 5,428 dev) + SuperGLUE
  (WSC, RTE) + GSM8K test (control) + a metaphor/analogy set
  (control where blending is needed).
- **Metric:** accuracy per dataset; atom monosemanticity (fraction of
  atoms whose top-activating examples share one labelled sense, by
  human/automated rubric on a sample); causal clamp test (clamp one
  atom, measure change only on its tied behaviour).
- **Baselines:** dense baseline (a); SAE-probe model (b); no-sparsity
  ablation (c).
- **Pre-registered kill threshold (conjunctive — all, or KILL):**
  1. ≥ +3.0 points over the dense baseline on WiC (the
     feature-separation test);
  2. Monosemanticity: ≥ 70% of sampled atoms single-sense, vs ≤ 40%
     for the dense baseline's SAE probe — the mechanism check;
  3. Causal locality: clamping one atom changes its tied task's
     accuracy ≥ 10 points while changing other tasks ≤ 1 point;
  4. No more than a 2.0-point drop vs dense baseline on the
     metaphor/analogy control (the blending cost must be bounded).

---

## 3. R3-3 — Shapley-Value KV Eviction

### Build

- **Base model (frozen):** Qwen2.5-7B-Instruct. Training-free
  eviction rule, implemented as a custom attention path.
- **Mechanism:** at eviction time (cache exceeds budget b), for each
  cached token i, estimate its Shapley value φ_i for the utility
  U(S) = −KL(p_full ‖ p_S), where p_S is the next-token distribution
  computed with only coalition S of cached tokens present. Monte
  Carlo permutation sampling: 32 random permutations, marginal
  contribution of i measured at its position in each permutation,
  averaged. Evict the lowest-φ tokens until the budget is met.
  Approximation: coalitions sampled at the *block* level (blocks of
  16 tokens) to keep the forward count tractable, then refined
  within kept blocks by attention mass.
- **Cost control:** Shapley estimation runs once per 128 generated
  tokens (not per step); estimated cost ~32 extra forwards per
  eviction event, amortised.
- **Controls:** H2O (attention-mass eviction); leave-one-out KL
  eviction (C5's rule, as implemented by Behavior-Preserving KV
  Cache Compression); CoKV-style head-budget allocation as the
  Shapley-over-heads reference.

### Evaluation

- **Datasets:** LongBench multi-evidence slices (HotpotQA +
  2WikiMultihopQA + MuSiQue, 600 examples) + a synthetic
  two-token-evidence task (name+referent pairs where each token
  alone is low-attention, the pair decisive; 500 examples,
  constructed from public templates) + GSM8K control.
- **Metric:** F1 / exact-match at cache budgets 25% and 50% of full;
  plus the pair-preservation rate (fraction of decisive pairs kept
  intact) on the synthetic task.
- **Baselines:** full cache; H2O; LOO-KL; CoKV (head allocation).
- **Pre-registered kill threshold (conjunctive — all, or KILL):**
  1. ≥ +1.0 F1 over the best baseline (not over full cache) on the
     LongBench multi-evidence slice at 25% budget;
  2. ≥ +5.0 points pair-preservation over LOO-KL on the synthetic
     two-token task — the pair signature, the only prediction LOO
     cannot produce;
  3. ≤ 0.5 F1 below LOO-KL on the single-decisive-token control
     slice — the tie prediction;
  4. Eviction overhead ≤ 2× the H2O baseline's per-token latency
     (the approximation must not collapse the distinction by cost,
     the risk flagged in discovery).

---

## Common notes

- All three plans use public datasets and open models only.
- No plan requires Mark's internal data.
- Each plan's kill threshold is conjunctive: failing any bar kills
  that idea, even if it passes the others — the same discipline as
  rounds 1–2.
- Estimated compute is stated so Mark can judge cost: R3-1 ~6 GPU-hours
  + inference-time FLOPs matching; R3-3 inference-only; R3-2 is the
  expensive one (~2 days on 8×A100 for from-scratch training) and
  should only be built if the reviewer scores it highest, which on
  the discovery evidence it does not.

# Implementation / feasibility — top 3 candidates (C1, C2, C3)

Date: 2026-11-29
Agent: implementation-agent
Source: `discovery-agent/candidates.md` and `discovery-agent/top-idea.md`
Scope: concrete build + evaluation plan for each of the top 3 only. No new
mechanisms, no combinations, no rewording of the candidates. Where the
discovery brief left a choice open, this file pins down exactly one
canonical implementation and labels every other variant as an ablation,
not part of the claim. If a candidate is unbuildable or untestable on
public data as stated, that is said plainly in its section.

## Shared setup (all three)

- **Base model (all three):** Qwen2.5-7B-Instruct (open weights,
  `Qwen/Qwen2.5-7B-Instruct`), bf16, Hugging Face Transformers.
  No other base model is substituted mid-experiment. A 7B model is
  chosen because all three tests are feasible on one GPU and the
  discovery brief names it; results are claims about this model, not
  about LLMs in general.
- **Hardware assumed:** 1× A100 80 GB (or 1× H100 80 GB). All compute
  estimates below are for that card. No multi-GPU training is needed.
- **Reproducibility (all three):** fixed seed 0; greedy decoding
  (temperature 0) wherever a method does not itself require sampling;
  exact prompts, few-shot counts, and code version logged per run;
  every run reports the exact dataset revision / HF dataset ID used.
  Few-shot: GSM8K and MATH use the standard 4-shot CoT prompt used
  in the Qwen2.5 technical report evaluations unless stated otherwise;
  LongBench uses its official zero-shot prompt format as distributed.
- **Answer extraction (GSM8K / MATH):** final answer extracted from
  the last `\boxed{}` / `#### <number>` line as appropriate, then
  exact-match against the gold answer (MATH via `math_verify`-style
  normalisation). No LLM judge. A run that changes the extractor
  changes the metric and must be re-run for all baselines.
- **What "matched compute" means here:** a baseline is matched if its
  per-token forward-pass count is within ~2× of the candidate's, or
  the difference is reported in tokens/sec alongside accuracy. A win
  that costs 10× the baseline and is not reported as such does not count.
- **Kill thresholds are pre-registered below.** They are evaluated at
  the best hyperparameter setting found on a small tuning split (see
  each section), not cherry-picked per test set, and they are
  evaluated on the full test split named. Falling below the threshold
  kills the idea — it does not trigger another redesign round in this
  file.

---

## C1 — Consumable Attention ("use-it-and-lose-it" attention)

### 1. Mechanism, precisely

**What changes:** the attention weight computation inside every
Transformer layer/head, at inference time only. No weights are
retrained in the first test. Standard attention is stateless given
(Q, K); consumable attention adds per-token usage state.

**Canonical rule (pinned down — this is the claim):**

For layer `l`, head `h`, generation step `t` (t indexes generated
tokens; context/prompt tokens are indexed by `i`), let
`alpha_{t,i}` be the softmax attention weight from query `t` to key
`i`, and `B_i(t)` the remaining budget of token `i` at step `t`.

- Initialise: `B_i(0) = 1` for every context token `i`, independently
  per layer and per head (per-head budgets — not shared across heads).
- Attention at step `t`:
  `alpha_{t,i} ∝ B_i(t) · exp(q_t · k_i / √d)`
  i.e. in implementation, add `log B_i(t)` to the attention logit
  before the softmax. `B_i(t) ∈ (0, 1]`, so `log B_i(t) ≤ 0`.
- Budget update after step `t` (applied once per generated token,
  after the softmax at that step):
  `B_i(t+1) = B_i(t) · (1 − λ · alpha_{t,i})`, with `0 < λ ≤ 1`.
- No recovery: `B_i` never increases. Recovery would be a second
  mechanism and is excluded from the claim.
- Prompt (prefill) phase: budgets are initialised to 1 and are NOT
  updated during prefill — consumption starts at the first generated
  token. This is a deliberate pin-down: updating during prefill
  would spend the decisive fact before generation even starts and
  would conflate the two phases. A prefill-update variant is an
  ablation only.
- Clamp: `B_i` is floored at `1e-6` to avoid `log 0`. If `λ = 0`,
  this reduces exactly to standard attention (sanity check: the
  λ=0 run must reproduce the standard-attention numbers).

**Single new hyperparameter:** `λ` (consumption rate).
Tuning grid: `λ ∈ {0.05, 0.1, 0.2, 0.5}`. Tune on a 100-example
tuning split carved from LongBench's HotpotQA subset (disjoint from
the 200-example test subset used for the kill decision — see §2),
pick the best λ there, freeze it, then evaluate once on the test sets.

**What is NOT in the claim:** no eviction (no token is ever removed
from the KV cache), no sliding window, no position decay, no
per-token difficulty scaling. Those are baselines (§3), not parts
of the mechanism.

### 2. Public datasets and open model — named, with splits

- **Model:** Qwen2.5-7B-Instruct, bf16, frozen, inference only.
- **Primary dataset — LongBench** (`THUDM/LongBench`, official
  release): use the official test sets as distributed. Primary
  analysis subset is the multi-evidence QA slice:
  HotpotQA (200 examples), 2WikiMultihopQA (200), MuSiQue (200)
  — 600 examples total. These are the questions needing several
  distinct supporting facts (prediction 2 in the discovery brief).
  Secondary LongBench slices, reported per-task and not pooled into
  the primary number: NarrativeQA (200), Qasper (200),
  GovReport (100, summarisation), MultiNews (100, summarisation).
- **Control dataset — GSM8K** (`openai/gsm8k`, split `main`):
  test split, 1,319 examples. Short, single-decisive-fact control
  (prediction 3: expect no gain, possibly a small loss at high λ).
  GSM8K train (7,473 examples) is NOT used — no training in C1.
- **Tuning split:** 100 examples sampled (seed 0) from LongBench
  HotpotQA, disjoint from the 200 test examples, used only to pick λ.

### 3. Exact baselines it must beat (named, not vague)

All on the same model, same prompts, same decoding (greedy, temp 0):

1. **Standard attention** — Qwen2.5-7B-Instruct, λ=0 (i.e. the
   unmodified model). The default baseline.
2. **Sliding-window attention** — attention restricted to the most
   recent 2,048 tokens (window = 2,048), implemented via the same
   logit-mask hook as C1. This is the position-decay control: it
   decays by age/position, not by use.
3. **H2O eviction** — H2O (Zhang et al., 2023) KV-cache eviction,
   keeping 50% of KV entries (heavy-hitters + recent window),
   at the same model and prompts. This is the evict-by-score control:
   it discards by attention score once, rather than downweighting
   by cumulative use.

The claim is NOT "beats standard attention everywhere". It is the
pattern: (a) beats the best baseline on the multi-evidence slice,
and (b) shows the crossover on GSM8K (see §5).

### 4. Metrics — primary and secondary

- **Primary:** LongBench multi-evidence QA F1 (the official
  LongBench F1 for HotpotQA + 2WikiMultihopQA + MuSiQue, averaged
  over the 600 examples), in percentage points.
- **Secondary:**
  - LongBench per-task F1 / ROUGE-L (GovReport, MultiNews) — reported
    per task, not pooled.
  - GSM8K exact-match accuracy (%) — the crossover control.
  - Repetition: rep-4 (fraction of repeated 4-grams) and distinct-4
    on GovReport / MultiNews generations.
  - Evidence spread: mean attention entropy over supporting-fact
    tokens on HotpotQA (diagnostic only; not a kill criterion).
  - Throughput: tokens/sec vs standard attention (cost of the hook).

### 5. Pre-registered kill threshold (a number)

**Kill if, at the best λ chosen on the tuning split, the LongBench
multi-evidence F1 does not exceed the best baseline's F1 on the
same 600 examples by at least +1.0 F1 point.**

Formally: `F1(C1, best λ) − max(F1(standard), F1(sliding-window),
F1(H2O)) < 1.0  →  KILL.`

In addition, the predicted crossover must appear in at least weak
form: GSM8K accuracy at the best λ must be no more than 1.0 point
*above* the standard-attention GSM8K accuracy (i.e. the method must
not simply be a general improvement — if it improves GSM8K too, the
"use-it-and-lose-it" signature in prediction 3 is absent and the
mechanism is not doing what it claims, even if the F1 threshold is
met; in that case the result is flagged as "passes F1 but fails
signature" and does not count as a clean win). If the F1 threshold
fails, the idea is dead regardless of the GSM8K pattern. No
re-tuning λ on the test set after the kill decision.

### 6. Minimal implementation (steps, rough compute, hardest step)

Steps:

1. Load Qwen2.5-7B-Instruct in bf16 with eager (non-FlashAttention)
   attention so per-head logits are accessible; verify λ=0 reproduces
   the standard greedy outputs on 20 GSM8K examples bit-for-bit
   (sanity gate — if this fails, the hook is wrong, not the idea).
2. Implement a forward hook on each attention module: maintain a
   per-layer, per-head budget tensor `B` of shape
   `(n_heads, seq_len)`, initialised to 1 at the start of each
   generation; at each decode step add `log B` to the attention
   logits before softmax, record `alpha`, then update
   `B ← B · (1 − λ · alpha)` in place.
3. Grid-search λ ∈ {0.05, 0.1, 0.2, 0.5} on the 100-example tuning
   split (LongBench HotpotQA only).
4. Freeze the best λ; run the three baselines and C1 once each on
   the full test sets (LongBench slices + GSM8K test).
5. Compute F1 / exact-match / repetition / entropy exactly as in §4.

**Rough compute:** inference only, no training. LongBench 600 +
400 secondary examples at ~4k–8k context tokens each plus GSM8K
1,319 short examples, × 4 λ values (tuning) + 3 baselines + 1 final
run: roughly 6–10 GPU-hours on 1× A100 80 GB, dominated by the long
contexts. Memory: 7B bf16 (~14 GB) + KV cache for 8k context
(~10–15 GB) fits on one 80 GB card.

**Hardest step:** step 2 — hooking per-head, per-layer attention in
HF Qwen2.5 without breaking the KV cache or falling back to a
pathologically slow Python loop. FlashAttention / SDPA do not expose
per-head logits, so the implementation must use eager attention
(which is slower and memory-hungry at 8k context) or write a custom
attention kernel; either way, keeping the per-head budget state
correct across decode steps, with the KV cache, is where bugs hide
(off-by-one in the update, budgets applied to the wrong head, or
`log B` applied after the softmax instead of before it). The λ=0
bit-for-bit sanity gate in step 1 is the defence against this.

### 7. Single most likely failure mode

**The pretrained model was never trained with decaying budgets, so
downweighting a spent token just distorts a calibrated attention
distribution.** The model compensates by attending to the next-best
(less relevant) token, accuracy falls everywhere — including on the
multi-evidence slice — and no crossover appears, because the
"spreading" is spreading to noise, not to the other supporting
facts. In that case the F1 threshold in §5 fails and the idea is
dead as an inference-time intervention; a trained variant (model
learns *with* consumable attention) would be a different, much more
expensive claim and is not a rescue for this test.

---

## C2 — Gradient-Space Debate

### 1. Mechanism, precisely

**What changes:** multi-agent collaboration moves from exchanging
text (Du et al., 2023) to exchanging numeric gradients, and consensus
becomes a sign-agreement filter on gradients. The shared object being
updated is a LoRA adapter, not a text answer.

**Canonical rule (pinned down — this is the claim, including the
loss, which the discovery brief left unspecified):**

Setup per test problem:

- **Agents:** 3 agents, all starting from the same frozen base
  Qwen2.5-7B-Instruct. Each agent `i ∈ {1,2,3}` owns a LoRA adapter
  (rank r=16, α=32, applied to q_proj and v_proj only), trained
  beforehand on GSM8K train (7,473 examples) for 1 epoch with a
  different data order / seed (seeds 0, 1, 2). The adapters differ
  only by seed/order — same data, same hyperparameters. This is the
  source of agent diversity. (Training is described in §6.)
- **Per-problem debate (test time, no gold label available):**
  1. Each agent independently generates a candidate answer by greedy
     decoding from the prompt (its own adapter active, base frozen).
  2. Each agent's candidate is treated as its own pseudo-label.
     Agent `i` computes the gradient `g_i = ∇_{θ} L_i`, where
     `L_i = −log P(candidate_i | prompt)` under agent `i`'s own
     adapter, `θ` being the shared LoRA parameters. (This is the
     one place a loss must be defined without a gold answer; the
     pseudo-label choice is part of the pinned-down mechanism, and
     its circularity is named as the main failure mode in §7.)
  3. **Sign-agreement filter:** for each LoRA coordinate `j`,
     let `s_j = sign` agreed by a majority (≥2 of 3 agents).
     If at least 2 agents agree in sign on coordinate `j`,
     `g*_j = mean of the agreeing agents' gradients on j`
     (the dissenting agent's value on that coordinate is dropped);
     if no majority agrees (all three signs differ — impossible with
     2 signs, so in practice: if the 3 signs are not 2–1 in favour
     of one sign, which cannot happen for ±; the operative case is
     2–1), the coordinate is kept with the majority mean. To make
     the filter non-trivial, the rule is: a coordinate is kept only
     if at least 2 agents agree in sign **and** the agreeing
     gradients are non-negligible; in the implementation this is
     operationalised as: keep coordinate `j` iff ≥2 agents share
     the same sign, else set `g*_j = 0`. With 3 agents and 2 signs,
     a 2–1 split always exists, so the filter as stated would keep
     every coordinate — therefore the pinned-down version adds the
     magnitude gate: keep `j` iff the majority-sign agents' mean
     magnitude exceeds the minority agent's magnitude on `j`
     (i.e. the majority is not just more numerous but stronger).
     This gate is part of the mechanism as implemented; without it
     the "filter" is vacuous for 3 agents, and that vacuity must be
     reported if the gate is ever removed.
     (Honest note: this pin-down exposes a real weakness in the
     discovery statement — "majority agree in sign" with 3 agents
     and binary signs always yields a majority. The magnitude gate
     is the minimal repair that makes the filter do work. If the
     reviewer judges this repair changes the idea, the idea as
     originally stated is untestable as a filter.)
  4. **One update, then answer:** the shared adapter (a fresh copy
     of the mean of the three agents' adapters, reset per problem)
     is updated once: `θ ← θ − η · g*`, with `η = 1e-4` (tuned on
     the tuning split, grid {5e-5, 1e-4, 2e-4}). The final answer
     is generated greedily from the updated shared adapter. The
     adapter is then discarded / reset before the next problem —
     there is no cross-problem learning.
- **No text is exchanged between agents at any point.** Agents see
  only the prompt and their own candidate. That is the defining
  constraint; any run that lets agents read each other's text is
  text debate, not C2.

**What is NOT in the claim:** no majority vote on answers (that is
a baseline), no averaging of all gradients without a filter (that is
the FedAvg baseline), no multi-round debate (one gradient step only).

### 2. Public datasets and open model — named, with splits

- **Model:** Qwen2.5-7B-Instruct (frozen base) + LoRA (r=16, α=32,
  q_proj/v_proj), trained as in §1/§6.
- **Training data (agents only):** GSM8K train split, 7,473
  examples (`openai/gsm8k`, split `train`, `main` config). MATH
  train (7,500 examples) is NOT used for agent training — agents are
  GSM8K-trained only, so MATH is a held-out generalisation test.
- **Primary dataset — GSM8K test:** 1,319 examples
  (`openai/gsm8k`, split `test`, `main` config). Primary metric is
  exact-match accuracy here.
- **Secondary dataset — MATH-500:** the standard 500-problem subset
  of the MATH test set (`HuggingFaceH4/MATH-500`, 500 examples;
  MATH full test is 5,000, `hendrycks/competition_math` /
  `EleutherAI/hendrycks_math`). MATH-500 is used as distributed —
  do not subsample it further.
- **Tuning split:** 200 examples from GSM8K train (seed 0, disjoint
  from agent training? No — agents were trained on all of GSM8K
  train, so the tuning split is drawn from GSM8K train and is
  therefore not held out from the agents; it is used only to pick η
  and the magnitude gate, and the kill decision is made on the
  untouched GSM8K test + MATH-500. This contamination is disclosed,
  not hidden.)

### 3. Exact baselines it must beat (named, not vague)

All on the same base model, same prompts, same greedy decoding
unless the baseline itself requires sampling:

1. **Single agent (greedy)** — one GSM8K-trained LoRA agent
   (seed 0), greedy decoding. The no-debate floor.
2. **Text debate (Du et al., 2023)** — 3 agents exchange their text
   answers for 2 rounds (each agent sees the other two agents'
   previous-round answers as text, then re-answers), final answer
   by majority vote. Same 3 seed-diverse agents, same prompts.
3. **Plain gradient averaging (FedAvg)** — identical to C2 except
   the sign filter is removed: `g* = mean(g_1, g_2, g_3)` over all
   coordinates, one step at the same η, same shared-adapter reset.
   This isolates the filter: if C2 does not beat FedAvg, the filter
   adds nothing.
4. **Self-consistency (majority vote @3)** — 3 samples at
   temperature 0.7 from the single seed-0 agent, majority vote on
   final answers. This isolates whether any gain is just "3 tries
   and vote" rather than gradient debate.

C2 must beat the *best* of these four, not just the single agent.

### 4. Metrics — primary and secondary

- **Primary:** GSM8K test exact-match accuracy (%) (1,319 examples).
- **Secondary:**
  - MATH-500 exact-match accuracy (%) (500 examples).
  - Accuracy on the subset of GSM8K test problems where the 3 agents
    initially disagree (diagnostic: this is where the mechanism
    claims to help; report accuracy on disagree-subset vs
    agree-subset separately).
  - Fraction of problems where the sign filter zeroes / keeps
    coordinates (diagnostic: if the filter keeps ~100% of
    coordinates, it is vacuous — see §1).
  - Cost: wall-clock seconds per problem and total GPU-hours vs
    text debate (gradient debate requires 3 backward passes per
    problem; that cost must be reported, not hidden).

### 5. Pre-registered kill threshold (a number)

**Kill if GSM8K test exact-match accuracy for C2 does not exceed
the best baseline's GSM8K test accuracy (among the four in §3) by
at least +1.0 percentage point.**

Formally: `Acc(C2) − max(Acc(single), Acc(text-debate),
Acc(FedAvg), Acc(self-consistency@3)) < 1.0  →  KILL.`

MATH-500 is secondary and does not rescue a GSM8K failure: if GSM8K
fails the threshold, the idea is dead even if MATH-500 looks better
(MATH-500 n=500, so a +1.0-point difference there is ~5 problems and
is noise). Conversely, a GSM8K pass with a MATH-500 drop of more
than 2.0 points vs the best baseline is flagged as "passes GSM8K,
fails to generalise" and does not count as a clean win.

### 6. Minimal implementation (steps, rough compute, hardest step)

Steps:

1. Train 3 LoRA adapters (r=16, α=32, q/v_proj) on GSM8K train,
   1 epoch each, lr 2e-4, batch 16, seeds/orders 0, 1, 2. Save each
   adapter separately. Verify each agent alone scores within ~2
   points of the others on a 200-example GSM8K-train holdout —
   if one agent is much worse, diversity is confounded with quality.
2. Implement the per-problem loop: for each test problem, load the
   3 adapters (or 3 copies of the base with different adapters),
   greedy-generate 3 candidates, compute each agent's pseudo-label
   gradient w.r.t. the LoRA parameters only (base frozen; use
   `torch.autograd.grad` on the LoRA parameters, not a full
   optimiser step), apply the sign + magnitude filter, take one
   SGD step (η from the tuning grid) on a fresh mean adapter, and
   greedy-generate the final answer. Reset the shared adapter
   before the next problem.
3. Tune η ∈ {5e-5, 1e-4, 2e-4} on the 200-example tuning split.
4. Freeze η; run C2 and all four baselines once on GSM8K test
   (1,319) and MATH-500 (500).

**Rough compute:** LoRA training: ~1–2 GPU-hours per agent on
1× A100 80 GB (7,473 examples, 1 epoch, 7B base, LoRA only) —
~3–6 GPU-hours total. Test-time debate: per problem, 3 greedy
generations + 3 backward passes through a 7B model (LoRA grads
only, but the backward still traverses the base) + 1 final
generation — roughly 5–10 seconds per problem on 1× A100, so
GSM8K test (1,319) ≈ 2–4 GPU-hours, MATH-500 ≈ 1–2 GPU-hours,
plus the same again for the four baselines (text debate is the
most expensive baseline). Total for the full evaluation:
~15–25 GPU-hours.

**Hardest step:** step 2 — the per-problem gradient plumbing.
Concretely: (a) defining a loss without a gold label (the
pseudo-label choice in §1 is a guess, and the whole result hinges
on it); (b) extracting per-agent gradients w.r.t. only the LoRA
parameters, in a batched / memory-efficient way, without
re-loading the 7B base three times per problem; and (c) resetting
a shared adapter cleanly per problem — a leaked adapter state
across problems silently turns a per-problem debate into
cross-problem training and invalidates every number. The
implementation must assert, per problem, that the shared adapter
starts from the exact mean-adapter weights (hash check on a
sample of parameters is a cheap guard).

### 7. Single most likely failure mode

**Pseudo-label gradients are circular: each agent's gradient points
toward reinforcing its own candidate, including when that candidate
is wrong.** The sign filter then does not resolve disagreement — it
removes the coordinates where agents disagree (which are exactly
the coordinates carrying the information that one agent is wrong)
and keeps the coordinates where they already agree (which carry no
new information). The update is therefore either near-null or it
amplifies the majority's wrong answer. The observable signature:
C2 ≈ FedAvg ≈ single agent on the disagree-subset, and C2 loses to
text debate and to self-consistency@3, which both have a real
mechanism (reading the other answer / voting) for overturning a
wrong majority. If that signature appears, the kill threshold in
§5 fails and the idea is dead — the fix would require a gold label
or a verifier at test time, which would be a different idea.

---

## C3 — Lookback Repair (one-step joint-likelihood revision)

### 1. Mechanism, precisely

**What changes:** decoding stops being strictly left-to-right
commit-once. The immediately preceding token becomes revisable
using one token of future context, with a frozen model and no
beam/tree search.

**Canonical rule (pinned down):**

Greedy decoding with a one-step repair, applied at every
generation position `t ≥ 1` (i.e. every token except the very first
generated token, which has no predecessor to repair):

1. At position `t`, the model has already committed token `x_t`
   (greedy) and has just sampled token `x_{t+1}` greedily from
   `P(· | prefix, x_t)`.
2. **Candidate set:** the top `k = 5` tokens by logit at position
   `t` (including the committed `x_t` itself), from the logits that
   produced `x_t`. `k = 5` is pinned down to keep compute matched
   to beam-4 (see §6); `k = 10` would be ~2.5× beam-4 and is an
   ablation only.
3. **Re-scoring:** for each candidate `c` in the top-5, compute the
   joint log-likelihood
   `J(c) = log P(c | prefix) + log P(x_{t+1} | prefix, c)`.
   The second term requires a forward pass with `c` substituted
   for `x_t` (the prefix is unchanged; only position `t` changes).
   `x_{t+1}` is held fixed as sampled — it is not re-sampled after
   a repair.
4. **Replacement rule:** let `c* = argmax_c J(c)`. Replace `x_t`
   with `c*` iff `J(c*) − J(x_t) > δ`, with `δ = 0.0` nats
   (any strict improvement replaces). If no candidate beats the
   committed token, keep `x_t`. The threshold δ is a second
   hyperparameter only in the ablation sense: the primary run uses
   δ = 0.0; δ ∈ {0.5, 1.0} are ablations reported alongside, not
   tuned on the test set.
5. Continue generation from `prefix + x_t' + x_{t+1}`, where `x_t'`
   is the (possibly repaired) token. The repair is applied at most
   once per position, greedily, with no backtracking beyond one step
   and no loop (a repaired token is not re-repaired at the next step
   as a predecessor of a new token — it is, in the ordinary sense:
   at step `t+1` the predecessor under consideration is `x_{t+1}`,
   not `x_t'` again).

**What is NOT in the claim:** no retraining, no beam search, no
tree search, no lookahead beyond one token, no re-sampling of
`x_{t+1}` after repair, no editing of more than one token at a time.
Latent Lookahead (training a model to look ahead) and diffusion-LM
look-back methods are neighbours, not this mechanism — this one is
frozen-model, decoding-only, discrete-token, one-step.

### 2. Public datasets and open model — named, with splits

- **Model:** Qwen2.5-7B-Instruct, bf16, frozen, greedy decoding
  (temperature 0) as the base policy.
- **Primary dataset — GSM8K test:** 1,319 examples
  (`openai/gsm8k`, split `test`, `main` config). Errors are local
  and checkable (wrong digit / operator / name).
- **Secondary dataset — MATH-500:** 500 problems
  (`HuggingFaceH4/MATH-500`), as distributed.
- **Tuning split:** 200 examples from GSM8K train (seed 0), used
  only to choose between δ ∈ {0.0, 0.5, 1.0} if δ=0.0 looks
  pathological (e.g. repair fires on >30% of positions). The kill
  decision is made on GSM8K test + MATH-500, not on the tuning split.
  No training data is used for training — the model is frozen.

### 3. Exact baselines it must beat (named, not vague)

All on the same model, same prompts, same greedy base policy
unless the baseline itself defines the decoding:

1. **Greedy decoding** (temperature 0) — the no-repair floor.
   C3 must beat this, but beating greedy alone is not enough.
2. **Beam search, beam width 4** — the matched-compute baseline
   and the one that matters for the kill decision. Beam-4 keeps
   4 hypotheses alive; C3 revises a committed token. The discovery
   claim is specifically that C3 fixes errors beam search does not,
   at matched compute. If C3 beats greedy but not beam-4, it is
   a more expensive way of getting what beam search already gives.
3. **(Diagnostic, not a kill baseline) Greedy + self-consistency
   @4, temperature 0.7, majority vote** — reported to show whether
   any gain is just "more compute", but it is not in the kill
   comparison because its compute profile (4 full generations)
   differs from per-token repair.

### 4. Metrics — primary and secondary

- **Primary:** GSM8K test exact-match accuracy (%) (1,319 examples).
- **Secondary:**
  - MATH-500 exact-match accuracy (%) (500 examples).
  - Repair rate: fraction of generated positions where a repair
    fires (replacements / total generated tokens).
  - Repair quality (oracle analysis on GSM8K test): of the repairs
    that fire, fraction that fix a wrong token (repair changes a
    wrong final answer to right) vs break a right token (repair
    changes a right final answer to wrong) vs neutral. This is
    computed by comparing final-answer correctness with and without
    the repair on the same problem. If repairs fire often but
    fix ≈ break, the mechanism is noise.
  - Throughput: tokens/sec vs greedy and vs beam-4 (the cost of
    the extra forward passes).

### 5. Pre-registered kill threshold (a number)

**Kill if GSM8K test exact-match accuracy for C3 (k=5, δ=0.0)
does not exceed beam-4 accuracy on the same GSM8K test set by at
least +1.0 percentage point.**

Formally: `Acc(C3) − Acc(beam-4) < 1.0  →  KILL.`

Beating greedy alone does not save the idea: if
`Acc(C3) > Acc(greedy)` but `Acc(C3) − Acc(beam-4) < 1.0`, the
idea is dead, because beam search already captures the gain at
matched compute. MATH-500 does not rescue a GSM8K failure
(n=500; +1.0 point ≈ 5 problems). If the repair rate is <0.5%
of positions, the mechanism is also reported as "never fires"
even if the threshold is technically met by noise — a win on
<0.5% firing is not a mechanism win.

### 6. Minimal implementation (steps, rough compute, hardest step)

Steps:

1. Implement greedy generation with a per-step hook: at each step,
   retain the top-5 logits at position `t` and the sampled `x_{t+1}`.
2. For each candidate `c` in the top-5, run a single batched
   forward pass (batch the 5 candidates together, sharing the
   prefix KV cache) to obtain `log P(x_{t+1} | prefix, c)`;
   compute `J(c)` and apply the replacement rule (δ=0.0).
   If a repair fires, patch the generated sequence and the KV
   cache for position `t` (the KV entry for `x_t` must be replaced
   with the KV entry for `c*`; the KV entry for `x_{t+1}` was
   computed under `x_t` and must be recomputed under `c*` before
   continuing — skipping this leaves a stale KV and silently
   corrupts all subsequent tokens).
3. Tune δ on the 200-example tuning split only if δ=0.0 is
   pathological (repair rate >30%); otherwise keep δ=0.0.
4. Freeze k=5, δ; run greedy, beam-4, and C3 once each on GSM8K
   test (1,319) and MATH-500 (500), with identical prompts.

**Rough compute:** frozen model, no training. Per generated token,
C3 does 1 original forward + 1 batched forward over 5 candidates
(≈5 forward passes' worth of compute at that position, batched,
so wall-clock is less than 5× if batched well) vs beam-4's 4
forward passes per token — roughly matched, ~1.25× beam-4 in
forward-pass count, which is why k=5 was chosen. GSM8K test
(1,319 problems × ~100–200 generated tokens) plus MATH-500:
roughly 4–8 GPU-hours on 1× A100 80 GB for C3, plus ~2–4 GPU-hours
for greedy + beam-4. Total ~6–12 GPU-hours.

**Hardest step:** step 2 — KV-cache surgery. Naively, replacing
`x_t` invalidates the KV entries for `x_t` and for `x_{t+1}`
(which was computed attending to `x_t`), and a naive
implementation either (a) recomputes the whole prefix from scratch
per candidate per token — O(k × seq_len) and far slower than
beam-4, breaking the matched-compute claim — or (b) forgets to
recompute `x_{t+1}`'s KV under the repaired token, silently
generating all subsequent tokens from a stale cache. The correct
implementation batches the 5 candidates in one forward with a
shared prefix cache, then, on a repair, recomputes exactly the
two affected positions' KV entries. Getting this right — and
verifying it with a test where the repaired run's logits match a
from-scratch recomputation of the repaired sequence — is the
hardest engineering in C3.

### 7. Single most likely failure mode

**The next token rarely disambiguates the previous token, because
the next token was itself generated conditioned on the wrong token
and adapts to it.** If greedy commits a wrong digit, the following
token is usually a fluent continuation of that wrong digit (e.g.
the model carries the wrong number forward consistently), so the
joint likelihood `P(wrong t, fluent t+1)` is higher than
`P(right t, t+1)` — the fluent continuation was scored under the
wrong premise. The repair therefore either never fires (the joint
score favours the original pair) or fires on fluent-but-wrong
alternatives and breaks as many answers as it fixes. The
observable signature: repair rate is low (<2% of positions) or
fix ≈ break in the oracle analysis in §4, and C3 ≈ greedy <
beam-4. If that signature appears, the kill threshold in §5 fails
and the idea is dead — the error that matters is not locally
revealed by one token of future context.

---

## Summary table (for the parent agent)

| Candidate | Primary dataset / split | Model | Primary baseline for the kill | Primary metric | Kill threshold |
|---|---|---|---|---|---|
| C1 Consumable Attention | LongBench multi-evidence (HotpotQA + 2Wiki + MuSiQue, 600 test) + GSM8K test (1,319) control | Qwen2.5-7B-Instruct, frozen, inference only | Best of standard / sliding-window-2048 / H2O-50% | LongBench multi-evidence F1 (pp) | C1 F1 − best baseline F1 < +1.0 → KILL |
| C2 Gradient-Space Debate | GSM8K test (1,319); MATH-500 (500) secondary | Qwen2.5-7B-Instruct + 3× LoRA r=16 (seeds 0/1/2, GSM8K train) | Best of single-agent / text debate (Du et al.) / FedAvg / self-consistency@3 | GSM8K exact-match (%) | C2 acc − best baseline acc < +1.0 pp → KILL |
| C3 Lookback Repair | GSM8K test (1,319); MATH-500 (500) secondary | Qwen2.5-7B-Instruct, frozen, greedy | Beam search, width 4 (must also beat greedy, but beam-4 is the kill baseline) | GSM8K exact-match (%) | C3 acc − beam-4 acc < +1.0 pp → KILL |

## Honest caveats (all three)

- These are build + evaluation plans, not novelty verdicts. The
  reviewer-agent must still judge prior art; in particular C3's
  neighbourhood (Latent Lookahead, LED, BackPlay) is crowded, and
  C2's sign filter as originally stated is vacuous for 3 agents
  without the magnitude gate pinned down in §C2.1 — if that gate
  is judged to change the idea, C2 as stated is untestable as a
  filter and that should be recorded, not papered over.
- No candidate requires internal / proprietary data. All datasets
  and models above are public / open weights.
- Total compute for all three evaluations as scoped here is roughly
  25–45 GPU-hours on 1× A100 80 GB, dominated by C2's test-time
  backward passes and C1's long contexts. None requires training a
  base model from scratch.
- The most expensive risk in the whole set is not compute but C1's
  hook and C3's KV surgery (both silent-corruption risks) and C2's
  pseudo-label loss (a conceptual circularity, not just an
  engineering risk). Each plan includes a sanity gate for its
  risk (C1: λ=0 bit-for-bit reproduction; C2: per-problem adapter
  hash check; C3: repaired-sequence logits match a from-scratch
  recomputation).

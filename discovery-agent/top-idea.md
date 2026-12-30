# Top idea — C1: Consumable Attention ("use-it-and-lose-it" attention)

Date: 2026-11-29
Agent: discovery-agent
Status: #1 ranked candidate from `candidates.md` — brief for the
implementation-agent and reviewer-agent. Not a proven-novel claim;
a quick web check only.

## The mechanism (one sentence)

Each context token carries a finite attention budget that is
multiplicatively decayed in proportion to the attention mass it has
already received, so a token that has been heavily used becomes
progressively harder to attend to again.

## Formal sketch (for the implementation-agent to pin down)

Standard attention at step t, head h, layer l:

    alpha_{t,i} ∝ exp(q_t · k_i / √d)

Consumable attention adds a per-token budget state B_i (initialised to 1
for every context token i, per head/layer or shared — implementation
choice to be fixed):

    alpha_{t,i} ∝ B_i(t) · exp(q_t · k_i / √d)
    B_i(t+1) = B_i(t) · (1 − λ · alpha_{t,i})      with 0 < λ ≤ 1

i.e. the mass a token just received is subtracted from its future
budget. λ is the single new hyperparameter (consumption rate).
Variants to consider and to *not* silently multiply into the claim:
per-head vs shared budgets, and whether B_i recovers slowly over time
(recovery would be a second mechanism — default: no recovery, so the
claim stays one mechanism).

## Why it is fundamental (not a combination, prompt, dataset, or application)

- It changes a *primitive* of the Transformer — attention itself — rather
  than adding a module, a prompt, a dataset, or a pipeline around a
  frozen model.
- It is one mechanism: usage-proportional decay of a per-token budget.
  It is not "sliding window + H2O + …". The closest relatives differ
  in the *variable* that drives decay:
  - Sliding window / RWKV time-decay: decay by *position / age*.
  - H2O / SnapKV eviction: discard by *attention score* (a proxy, once).
  - Thermodynamic Attention (HF discussion post, speculative): evict
    tokens that are *ignored*.
  - Consumable attention: decay by *cumulative use*. It is the opposite
    direction from thermodynamic eviction (used tokens decay, ignored
    tokens keep their budget) and it never evicts — it downweights.
- It introduces *state* into attention: the attention weight at step t
  depends not only on q_t and k_i but on the history of how much i has
  already been attended to. Standard attention is history-free given
  (q, k); this is not.

## What it predicts that existing methods do not

1. **Repetition / copying should fall on long, repetitive contexts,**
   above and beyond what a sliding window achieves — because the window
   still lets the model re-attend to the same salient token inside the
   window indefinitely, while consumable attention cannot.
2. **Evidence use should spread:** on multi-hop / multi-evidence QA,
   attention mass should distribute more evenly across supporting facts
   than under standard attention, and accuracy should rise specifically
   on questions needing *several* distinct facts, not on single-fact ones.
3. **A falsifiable crossover:** on short contexts with a *single*
   decisive fact (one number, one name, one negation), consumable
   attention should *hurt* — the decisive token gets "spent" by early
   use and is then under-weighted when it matters most. Position-decay
   and eviction baselines do not predict this specific crossover in the
   same way: a sliding window does not spend a token inside the window,
   and H2O keeps heavy-hitters.
4. **No benefit from merely attending more:** increasing the number of
   generation steps should not re-surface an already-spent token — the
   budget is the constraint, not the compute.

If prediction 3 does not appear (no crossover, or the model is simply
worse everywhere), the mechanism is wrong as stated, not merely
under-tuned. That is the kill signal for the implementation-agent to use.

## Public dataset + open model for testing

- **Model:** Qwen2.5-7B-Instruct (open weights). Inference-time
  implementation: an attention-bias / scaling hook, no retraining
  required for the first test — this is what makes it cheap to falsify.
  (A trained variant, where the model learns *with* consumable
  attention, is a follow-up, not the first test.)
- **Datasets (public only):**
  - LongBench — long-context QA / summarisation (repetition and
    multi-evidence predictions 1–2).
  - GSM8K — short, decisive-fact control (prediction 3: expect no gain,
    possibly a small loss at high λ).
  - HotpotQA (multi-hop) — the cleanest test of prediction 2 (several
    distinct supporting facts).
- **Baselines (matched compute):** standard attention; sliding-window
  attention; H2O eviction at a matched effective budget. The claim is
  *not* "beats standard attention everywhere" — it is the pattern in
  predictions 1–3, especially the crossover.
- **Kill threshold (suggested, for implementation-agent to confirm):**
  if, at the best λ, LongBench multi-evidence accuracy does not beat
  both baselines *and* the GSM8K crossover in prediction 3 does not
  appear, stop — the mechanism adds complexity without the predicted
  signature.

## Quick novelty check (honest, not a review)

- Searches on 2026-11-29 for usage-based / refractory / consumable
  attention found no exact match. Closest hits: RWKV time-decay
  (position-based), Thermodynamic Attention (speculative HF post,
  evicts *ignored* tokens), CLT attention-budget (scales by token
  difficulty, not cumulative use).
- **Uncertainty:** a quick search is not a literature review. The
  reviewer-agent must check: attention-decay / forgetting literature,
  KV-cache eviction (H2O, SnapKV, KVMerger), linear-attention / RNN
  decay (RWKV, Mamba), and neuroscience-inspired refractory attention.
  Any of these could contain the same rule under a different name.
- No novelty score is claimed here.

## What the next agents should do

- **Implementation-agent:** pin down the exact budget update (per-head
  vs shared, λ range, normalisation after decay), the hook into
  Qwen2.5-7B-Instruct attention, the three datasets + baselines above,
  and the kill threshold.
- **Reviewer-agent:** adversarial novelty review against the neighbours
  named above; judge whether "decay by cumulative use" is distinct
  enough from "decay by age" and "evict by score" to count as a new
  mechanism, and assign an honest confidence.

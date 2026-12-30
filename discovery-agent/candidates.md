# Discovery — fundamental LLM candidates

Date: 2026-11-29
Agent: discovery-agent
Brief: one SINGLE new mechanism / principle per candidate, not a combination,
not a prompt trick, not a dataset, not an application of an existing method to a
new domain. Spread across LLM areas, NOT only search/retrieval, and NOT
variations of BasketSuperHints / superlative hints / basket selection /
hint-augmented re-ranking (excluded by brief).
Testability: every survivor names a public dataset + an open model.
No internal / proprietary data is needed for any survivor.

Method: initial pool of 19 mechanisms was generated, then ruthlessly filtered.
9 survive below. 10 are listed as DROPPED with the reason.
Sanity checks were quick web searches only (browser.search, 2026-11-29), not a
full adversarial review — that is the reviewer-agent's job. Where a search
found close prior art, it is named honestly. Absence from a quick search is
NOT a claim of proven novelty.

---

## Survivors (9)

### C1 — Consumable Attention ("use-it-and-lose-it" attention) — attention / memory
- **Mechanism (one sentence):** Each context token carries a finite attention
  budget that is multiplicatively decayed in proportion to the attention mass
  it has already received, so a token that has been heavily used becomes
  progressively harder to attend to again.
- **What it changes:** Attention stops being stateless and purely
  similarity-driven (QK^T); it becomes a consumable resource with
  usage-history state, per token, per layer/head — the model cannot keep
  re-using the same piece of evidence indefinitely.
- **Distinct prediction:** On long, repetitive or copy-heavy contexts the model
  should repeat itself less and spread evidence use more evenly than a
  sliding-window or recency-decay baseline, which decays by *position*,
  not by *use*; on short contexts with a single decisive fact, it should
  hurt (the fact gets "spent") — a falsifiable crossover.
- **Test:** Dataset: LongBench (long-context QA/summarisation) + GSM8K
  (short, decisive-fact control). Model: Qwen2.5-7B-Instruct (open weights),
  inference-time attention-bias implementation, no retraining required.
- **Quick-check:** No exact match found. Closest: RWKV time-decay (decays by
  *age/position*, not use); Thermodynamic Attention (HF discussion post,
  speculative, evicts tokens *ignored* — the opposite direction: mine decays
  *used* tokens); CLT attention-budget (scales by token difficulty, not
  cumulative use). Cleanest of the pool on this check.

### C2 — Gradient-Space Debate — multi-agent
- **Mechanism (one sentence):** Agents never exchange text; each agent
  computes the gradient of its own loss on the shared prompt and agents
  update a shared adapter by averaging only the gradient coordinates on
  which a majority of agents agree in sign, discarding the rest.
- **What it changes:** Multi-agent collaboration moves from language
  (Du et al. debate, 2023) to numeric gradients, and consensus becomes a
  sign-agreement filter on gradients rather than a vote on answers.
- **Distinct prediction:** Sign-filtered gradient debate should beat both
  text debate and plain gradient averaging (federated averaging) on problems
  where agents start from different wrong answers, because disagreeing
  coordinates — the locus of the disagreement — are exactly what gets
  removed, rather than averaged away.
- **Test:** Dataset: GSM8K + MATH (reasoning, verifiable answers).
  Model: Qwen2.5-7B-Instruct, 3 copies fine-tuned with different seeds /
  data orders as the agents, shared LoRA adapter.
- **Quick-check:** No exact match found. Closest: RecursiveMAS (collaboration
  in *latent* hidden-state space, not gradients); TextGrad (gradients are
  *textual* feedback, not numeric); federated averaging (averages all
  gradients, no debate / no sign filter). The medium (numeric gradients)
  + the sign-agreement rule together are the claim.

### C3 — Lookback Repair (one-step joint-likelihood revision) — decoding
- **Mechanism (one sentence):** After sampling token t+1, re-score token t
  given t+1 and replace t if a different token gives higher joint likelihood
  P(t, t+1 | prefix), before continuing generation — a single backward
  repair step, applied greedily at decode time.
- **What it changes:** Decoding stops being strictly left-to-right
  commit-once; the immediately preceding token becomes revisable using
  one token of future context, with no retraining and no beam/tree search.
- **Distinct prediction:** It should fix local errors that greedy decoding
  locks in (wrong digit / operator / name) at a rate above beam search of
  matched compute, specifically on errors where the *next* token reveals
  the mistake — beam search keeps alternatives, it does not revise a
  committed token after seeing the future.
- **Test:** Dataset: GSM8K + MATH (errors are local and checkable).
  Model: Qwen2.5-7B-Instruct, frozen, greedy + repair vs greedy vs beam-4.
- **Quick-check:** CLOSEST PRIOR ART IS STRONG — rank accordingly.
  Latent Lookahead (Noci et al., Apple) trains a model to look ahead in
  *latent* space and revise early predictions before committing; LED
  (2026) does lookahead editing for diffusion LMs; BackPlay does
  look-back correction for diffusion LMs. None is the frozen-model,
  decoding-only, one-step *discrete-token* joint-likelihood repair stated
  here, but the idea family is crowded and the reviewer must judge whether
  the training-free / discrete distinction is enough.

### C4 — Sign-Flip Freezing — training dynamics
- **Mechanism (one sentence):** During fine-tuning, a parameter is permanently
  frozen for the rest of training the second time its gradient changes sign
  within a short window, on the principle that a sign flip marks oscillation
  / noise rather than signal.
- **What it changes:** Optimisation gains a per-parameter, irreversible
  stopping rule driven by gradient-sign history, instead of a global
  learning-rate schedule or gradient clipping.
- **Distinct prediction:** It should reach the same held-out accuracy with
  fewer effective updates and less late-training degradation than AdamW
  with cosine decay, specifically by preventing noisy parameters from
  oscillating around their optimum in the final phase.
- **Test:** Dataset: GSM8K (SFT) + MMLU (held-out generalisation).
  Model: Qwen2.5-1.5B, full fine-tuning with the freezing rule vs AdamW baseline.
- **Quick-check:** No exact match found in a quick search (hits were
  weight-sign freezing in low-bit shift networks, gradient-conflict
  gauge analysis, and Loss Change Allocation — none is a sign-flip
  freezing rule). Uncertainty is higher here: the search was narrow and
  the reviewer should check optimiser literature (e.g. signSGD, freeze-out)
  carefully.

### C5 — Leave-One-Out Eviction — efficiency / memory
- **Mechanism (one sentence):** A KV-cache token is evicted only if removing
  it leaves the model's next-token distribution (nearly) unchanged, measured
  by KL divergence between the distribution with and without that token —
  eviction by *counterfactual influence*, not by attention score.
- **What it changes:** KV-cache eviction stops using attention mass as a
  proxy for importance (H2O, SnapKV) and uses the actual causal effect of
  the token on the output distribution.
- **Distinct prediction:** At a fixed cache budget it should preserve
  accuracy better than attention-score eviction on tasks where a
  low-attention token is decisive (e.g. a negation or a single number),
  because attention mass and causal influence diverge exactly there.
- **Test:** Dataset: LongBench. Model: Qwen2.5-7B-Instruct, training-free
  eviction rule vs H2O baseline at matched budgets.
- **Quick-check:** No exact match found for the *influence* criterion;
  attention-score eviction (H2O) and similarity merging (KVMerger, see
  dropped D10) are the named neighbours. Cost is the obvious risk:
  leave-one-out scoring is expensive unless approximated (e.g. batched /
  sampled), and the reviewer should weigh whether the approximation
  collapses the distinction.

### C6 — Answer-First Consistency Training — reasoning
- **Mechanism (one sentence):** Train the model to emit its final answer
  *before* its reasoning, and apply the loss to the reasoning only insofar
  as the reasoning is consistent with the already-committed answer.
- **What it changes:** Reasoning stops being a path *to* an answer and
  becomes a justification *of* a committed answer; the training objective,
  not a prompt, enforces the order and the consistency constraint.
- **Distinct prediction:** It should reduce post-hoc rationalisation that
  contradicts the answer and improve calibration on problems where the
  model "knows" the answer before it can articulate why, relative to
  standard CoT training — while failing (by design) on problems where the
  answer genuinely emerges only through step-by-step work.
- **Test:** Dataset: GSM8K + CommonsenseQA. Model: Qwen2.5-7B-Instruct,
  SFT with answer-first ordering vs standard CoT SFT.
- **Quick-check:** NOT searched in depth — flag for reviewer. Neighbours
  to check: "answer then explain" prompting, reverse-CoT, and faithfulness
  literature. The claim rests on it being a *training* objective with a
  consistency loss, not a prompt ordering.

### C7 — Premise-Flip Sensitivity as a Metric — evaluation
- **Mechanism (one sentence):** Score a model not by accuracy but by the
  accuracy drop caused by swapping a *single* premise token for its
  semantic opposite, with no retraining — a causal-sensitivity score.
- **What it changes:** Evaluation stops measuring "gets the right answer on
  the given input" and measures "does the answer *causally depend* on the
  premise that should determine it" — the metric itself, not a dataset.
- **Distinct prediction:** Two models with identical accuracy should
  separate on this score, and the score should predict failure on
  negation / counterfactual variants better than accuracy does.
- **Test:** Dataset: SNLI / MNLI (premise–hypothesis, single-token
  premise flips are constructible) + GSM8K with perturbed numbers.
  Model: Qwen2.5-7B-Instruct (any open model; the metric is model-agnostic).
- **Quick-check:** NOT searched in depth — flag for reviewer. Neighbours:
  adversarial robustness (gradient-based attacks, not single-token semantic
  flips as a *metric*) and counterfactual datasets (data, not a metric).
  Risk: the metric may be too easy to game by memorising flip patterns.

### C8 — Self-Perturbation Preference — alignment
- **Mechanism (one sentence):** Create a preference pair by taking the
  model's own response and perturbing *one token* in it, then train the
  model (DPO) to prefer its unperturbed response over the perturbed one —
  no human pairs, no judge model, no second model.
- **What it changes:** Preference learning stops needing external
  preference data; the supervision signal is the model's own output
  versus a minimally corrupted version of itself.
- **Distinct prediction:** It should improve output coherence / factual
  stability on held-out prompts without any human labels, and the gain
  should scale with perturbation *minimality* (one-token perturbations
  teach more than random corruptions, which just teach "prefer fluent text").
- **Test:** Dataset: UltraFeedback (prompts only; pairs are self-generated)
  + TruthfulQA (held-out). Model: Qwen2.5-7B-Instruct, DPO on
  self-perturbation pairs vs DPO on human pairs (baseline).
- **Quick-check:** No exact text-only match found. Closest: VisualDeltas
  (preference from *input* quality perturbation, multimodal) and TEMPLE
  (preference from *video* temporal perturbation). Both perturb the
  *input* in another modality; this perturbs the *output text* by one
  token. Reviewer must judge whether that change of locus is enough.

### C9 — Tool-to-Weight Transfer — tool use
- **Mechanism (one sentence):** A tool's result is never fed back as text;
  instead it is distilled into the model by a single gradient step on a
  small frozen-base adapter, and generation continues from the updated
  weights — tool output enters *weights*, not *context*.
- **What it changes:** Tool use stops consuming context window and stops
  being text the model can quote or be distracted by; the tool result
  becomes a weight update, like a one-shot memory write.
- **Distinct prediction:** On multi-step tool tasks it should outperform
  text-feedback tool use as the number of tool calls grows, because context
  does not fill with tool output — while failing when the exact tool text
  (a code, a number) must be reproduced verbatim, since weights cannot
  store verbatim strings as reliably as context can.
- **Test:** Dataset: ToolBench (public tool-use tasks) / GSM8K with a
  calculator tool. Model: Qwen2.5-7B-Instruct + LoRA adapter, one gradient
  step per tool result vs text-feedback baseline.
- **Quick-check:** NOT searched in depth — flag for reviewer. Neighbours:
  test-time training (Titans, TTT) — the distinction claimed is that the
  update is *only* from a tool result, *only* one step, on a *separate*
  adapter, and the base model never sees the tool text. That distinction
  may be thin; reviewer to judge.

---

## DROPPED (10) — with reason

- **D1 — Multi-token prediction + CoT + retrieval fusion for reasoning.**
  Dropped: combination (A+B+C). Each leg exists; the triple is not a new
  mechanism, per the brief.
- **D2 — "Think step by step in French, then translate back" and similar
  prompting recipes.** Dropped: prompt trick, not a mechanism.
- **D3 — Curate a Walmart-style superlative-query dataset to prove
  BasketSuperHints.** Dropped: dataset curation, and the topic itself is
  excluded by the brief.
- **D4 — Elastic test-time memory: LoRA updated on surprising tokens with
  exponential decay to base weights.** Dropped: already published.
  Titans (Behrouz et al., arXiv:2501.00663) already does surprise-driven
  gradient updates with momentum and a forgetting / weight-decay gate on a
  neural memory module; TTT-for-LLMs is the same family.
- **D5 — Ephemeral CoT: generate reasoning tokens, then erase them from
  the KV cache so the model must distil them into hidden state.**
  Dropped: too close to published work. Coconut (Hao et al., 2024,
  arXiv:2412.06769) replaces reasoning tokens with continuous thoughts;
  iCoT gradually removes reasoning tokens during training. Erasure from
  KV is a variant of that removal curriculum, not a distinct mechanism
  on the evidence of a quick search.
- **D6 — Fork token: a learned token that forks hidden state into two
  branches, explores both, then merges.** Dropped: too close to published
  work. Local Branch Routing (arXiv:2606.25354) does token-level branching
  with a learned router; Soft Thinking / Multiplex Thinking merge
  branches into continuous tokens. The fork/merge family is active.
- **D7 — Label-free abstention: teach the model an [ABSTAIN] token using
  only its own self-disagreement / confidence, no labels.** Dropped:
  already published. Asaria et al. (2026, arXiv:2608.26121) fine-tune
  models to abstain using only frozen confidence, no correctness labels,
  matching label-supervised abstention; Self-Disagreement RLVR
  (arXiv:2611.17563) trains dialectical competence from self-generated
  opposition.
- **D8 — Curvature- / surprise-weighted token loss for training.**
  Dropped: crowded. SuRe (surprise-aware reweighting in distillation,
  arXiv:2608.25643), DRaFT-Q (curvature signals + reward-weighted loss),
  and CurveTQ (curvature-weighted search) all use curvature / surprise
  signals to weight learning. A token-level variant is an application,
  not a new mechanism.
- **D9 — BasketSuperHints + RAG + self-consistency for search.**
  Dropped: combination, and the base idea is excluded by the brief.
- **D10 — KV-cache merging of near-duplicate tokens by value-vector
  similarity.** Dropped: already published. KVMerger (Wang et al., 2024,
  arXiv:2407.08454), SelKV, and SimCalKV all merge similar KV entries
  (Gaussian-kernel / cosine-gated merging) for long-context inference.

---

## Ranking

1. **C1 Consumable Attention** — cleanest quick-check; no exact match;
   testable at inference time with no retraining; makes a falsifiable
   prediction (helps on repetitive long context, hurts on single-decisive-fact
   short context) that position-decay baselines do not make.
2. **C2 Gradient-Space Debate** — no exact match; the medium (numeric
   gradients) + sign-agreement filter is distinct from text debate,
   latent-space collaboration, and federated averaging; testable with
   small open models.
3. **C3 Lookback Repair** — the most immediately testable (frozen model,
   one decoding rule), but the crowded neighbourhood (Latent Lookahead,
   LED, BackPlay) is the main risk; kept at #3 for that reason.
4. C4 Sign-Flip Freezing — no exact match found, but search was narrow.
5. C8 Self-Perturbation Preference — distinct locus (output-token
   perturbation), but VisualDeltas / TEMPLE are close in spirit.
6. C5 Leave-One-Out Eviction — distinct criterion, but cost of the
   approximation may collapse the distinction.
7. C6 Answer-First Consistency Training — needs a check against
   answer-then-explain / faithfulness literature.
8. C7 Premise-Flip Sensitivity — a metric, not a model change; weaker as
   a "fundamental LLM idea" than the mechanism candidates above.
9. C9 Tool-to-Weight Transfer — thinnest distinction from test-time
   training; needs the closest scrutiny.

## Honest caveats

- Quick web searches (2026-11-29) are not a literature review. Any of
  C1–C9 may have prior art the searches missed, especially in optimiser,
  evaluation, and tool-use literature (C4, C6, C7, C9 were not searched
  in depth — flagged above).
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the brief.

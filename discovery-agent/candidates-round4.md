# Discovery — round 4 fundamental LLM candidates

Date: 2026-12-01
Agent: discovery-agent (round 4), coordinator acting in all four roles
sequentially (no subagents available at depth 2 — see coordinator report).
Brief: a DIFFERENT generation angle from rounds 1–3 and from the
synthesis. Round 4 generates ONLY from the OPTIMISATION TARGET:
what does next-token prediction actually reward, what does RLHF/RLVR
reward actually select for, what do benchmark metrics actually measure
— and what single mechanism changes the QUANTITY being optimised
(the loss / reward / data-weighting / evaluation target), while the
architecture and the decoding stay standard. The mechanism must be a
change to the loss / reward / data-weighting / evaluation target,
stated as one principle — not a new module, not a new attention
variant, not a new register or memory.

## Why this angle is different

- **Round 1** free-brainstormed decoding/training tricks (attention,
  KV cache, debate, lookback, sign-flips, answer-first, tool-to-weight)
  with the objective fixed: next-token cross-entropy on the gold
  sequence, or a standard reward. Its top three were killed as
  re-parameterisations of decade-old mechanisms (coverage, signSGD,
  deliberation networks).
- **Round 2** generated from the limitations / impossibility literature
  for transformers and next-token prediction, and from benchmark
  failure modes. Its top candidates were killed because the limitations
  literature of 2025–2026 is active enough that the "obvious" mechanism
  for each failure is already published — usually in the same paper that
  documents the failure.
- **The synthesis** gap-filled from the kill patterns (what the killed
  ideas had in common, what no candidate had tried). Its headline idea
  was killed by direct prior art (Confidence-as-Context, Apr 2025),
  and all four further attempts were killed the same way.
- **Round 3** generated from first principles in OTHER FIELDS
  (control theory, information theory, neuroscience, economics),
  translating one named principle into one LLM mechanism. It failed
  in a new way: the field's math, once written down for tokens,
  turns out to be something LLMs already do, or something already
  published in another domain.
- **Round 4** does none of those. It does not start from an LLM trick,
  an LLM limitation, an LLM kill pattern, or another field's principle.
  It starts from the objective itself and asks, for one quantity at a
  time: before, the model is trained/evaluated to maximise/minimise
  quantity Q_old; after, it is trained/evaluated to maximise/minimise
  quantity Q_new, with Q_new ≠ Q_old, and the architecture, the
  attention, the decoding, and the data are unchanged. Every candidate
  below states Q_old vs Q_new explicitly. The test of the angle is
  whether changing *what is optimised* — the one thing rounds 1–3 all
  held fixed — yields a mechanism nobody has built. The honest risk,
  visible already in the quick checks below, is the opposite failure
  mode from round 3: the objective literature of 2024–2026 (RLVR,
  GRPO, STaR/RFT, process rewards, variational reasoning) is so dense
  that almost every Q_new has already been optimised, under a
  different name, by a reward, a loss weight, or a data filter — and
  a change of optimiser (policy gradient → cross-entropy, reward →
  loss weight) is a change of implementation, not of quantity.

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/
  fusion of existing ideas. A combination claim (A+B+C) does not count
  even if that exact triple is unpublished.
- Any LLM topic, but exclude anything already covered in rounds 1–3
  (C1–C9, R2-1–R2-10, R3-1–R3-8) and in the synthesis (Persistent
  Confidence Channel; latent-feedback widening; origin-gated attention;
  dynamic-token intermediate; uncertainty-targeted self-perturbation
  DPO) — none is re-proposed in any form. In particular, nothing about
  confidence channels, credit diffusion, provenance, negation,
  counting, KV eviction, or latent registers under a new name.
- Drop prompt tricks, datasets, domain applications of an existing
  method, architecture changes, and any candidate that is really a
  combination.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~22 objective changes was generated, then
ruthlessly filtered. 10 survive below. 12 are listed as DROPPED with
the reason. Sanity checks were quick web searches only
(browser.search, 2026-12-01), not a full adversarial review — that is
the reviewer-agent's job. Where a search found close prior art, it is
named honestly. Absence from a quick search is NOT a claim of proven
novelty. No novelty score is claimed here.

Round 1–3 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
  Channel 43/100 KILL)
- `verification-agent/review-list.md`, `review-list-round2.md`,
  `review-list-round3.md`
- All fifteen adversarially reviewed candidates so far are KILL;
  best honest score across all rounds remains C3 Lookback Repair
  at 58/100 (round 1).

---

## Survivors (10)

### R4-1 — Answer-Only Loss: cross-entropy on the final answer only, zero loss on reasoning tokens — objective: SFT loss mask
- **Mechanism (one sentence):** In supervised fine-tuning on
  reasoning data, the cross-entropy loss is computed ONLY on the
  final-answer tokens and is exactly zero on every reasoning token,
  so reasoning is optimised only through its effect on the answer,
  never by imitation of a gold reasoning trace.
- **Quantity optimised, before vs after:** Before: mean CE over all
  response tokens (reasoning + answer), i.e. maximise
  log p(reasoning, answer | question) — imitate the gold trace.
  After: CE over answer tokens only, i.e. maximise
  log p(answer | question, reasoning-as-context) — the reasoning
  tokens are context the model must generate but is never directly
  graded on producing.
- **What it changes:** Reasoning stops being a target to imitate and
  becomes an instrumental, ungraded intermediate: the model is
  rewarded only for getting the answer right, in SFT, with no RL
  loop and no verifier — the SFT analogue of outcome-only RL.
- **Distinct prediction:** Answer accuracy should rise on problems
  where gold reasoning traces are noisy or stylistically misleading
  (the model is freed from imitating bad traces), while the model's
  generated reasoning should become shorter and less gold-like —
  and, by design, reasoning *validity* (not accuracy) should fall
  or collapse, a falsifiable dissociation: if reasoning validity
  does not fall, the mechanism is not doing what it claims.
- **Test:** Dataset: GSM8K + MATH-500 (gold reasoning traces) +
  MMLU (generalisation control). Model: Qwen2.5-7B-Instruct, LoRA
  r=16, answer-only SFT vs standard SFT on the same traces.
- **Quick-check:** No exact SFT paper found that splits the loss
  mask *inside* the response (reasoning vs answer). Closest, named
  honestly: (i) standard SFT already masks the loss to response
  tokens only — but the response includes the reasoning, so the
  split is new as stated; (ii) RLVR / DeepSeek-R1 (2025) is the
  outcome-only objective in RL form — reward only on the final
  answer, reasoning never directly supervised — which is the same
  quantity optimised, by a different optimiser; (iii) "Reasoning-
  Trace Collapse" (Twist et al., arXiv:2605.21127, 2026) studies
  loss masking on reasoning regions and finds answer-only fine-
  tuning collapses valid reasoning while accuracy stays high —
  which is both the closest empirical precedent and evidence
  against the payoff. Reviewer must judge whether "RLVR's
  objective, expressed as an SFT loss mask" is a new mechanism
  or a change of optimiser.

### R4-2 — Decisive-Token Loss: CE weighted by a token's causal influence on the final answer — objective: token loss weighting
- **Mechanism (one sentence):** Each reasoning token's CE loss is
  weighted by its causal influence on the final answer, measured
  by counterfactual intervention — replace/remove the token (or
  its span) and measure the drop in log-probability of the correct
  final answer — so decisive tokens are weighted up and filler
  tokens down to near zero.
- **Quantity optimised, before vs after:** Before: mean CE over all
  tokens, every token equally responsible for the loss. After:
  Σ_t w_t · CE_t, where w_t = the interventional drop in
  log p(correct answer) when token t is removed — the loss is the
  causal contribution of each token to the outcome.
- **What it changes:** Token weighting stops being a function of
  the token's own surprise (its CE) and becomes a function of the
  token's *effect on the outcome*: a token the model already
  predicts confidently but that decides the answer counts most.
- **Distinct prediction:** Accuracy should improve specifically on
  long chains where most tokens are filler and few are decisive
  (the gain concentrates on the decisive-token slice), while on
  short chains where every token is decisive there should be no
  gain — and corrupting a high-weight token should break the
  answer far more often than corrupting a low-weight token.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA,
  decisive-weighted SFT vs uniform SFT vs surprise-weighted SFT.
- **Quick-check:** DIRECT HIT, named honestly: "Beyond Uniform
  Credit: Causal Credit Assignment for Policy Optimization"
  (Khandoga et al., Feb 2026) introduces Counterfactual Importance
  Weighting — span detection, counterfactual replacement with pad
  tokens, answer-probability drop D(s_k), normalised per-token
  weights in [0.5, 4.0], answer-token boost — which is this
  mechanism in RL form. Also AttnSR (Wu et al., arXiv:2611.07932,
  2026) diffuses final reward through attention (R2-8's killer).
  Ranked below the top 3 for that reason; kept in the list only
  because the SFT-loss-weighting (vs policy-gradient) form was
  not separately searched, and the reviewer should confirm the
  kill rather than assume it.

### R4-3 — Answer-Information-Gain Loss: CE weighted by the entropy the token removes about the final answer — objective: token loss weighting
- **Mechanism (one sentence):** Each reasoning step's CE loss is
  weighted by its information gain about the final answer —
  IG = H(answer | prefix) − H(answer | prefix + step), the
  reduction in the conditional entropy of the answer distribution
  caused by that step — so steps that narrow down the answer count
  and steps that leave the answer distribution unchanged count
  for (nearly) nothing.
- **Quantity optimised, before vs after:** Before: mean CE over all
  tokens, regardless of whether a token helps determine the answer.
  After: Σ_t IG_t · CE_t, where IG_t is the step's measured
  entropy reduction over the answer — the loss is the information
  each token contributes toward the answer.
- **What it changes:** Token weighting stops being about predicting
  the token itself and becomes about the token's *informativeness
  for the answer*: filler, hedging, and restatement are
  automatically down-weighted by the model's own answer entropy,
  with no labels and no verifier.
- **Distinct prediction:** Accuracy per reasoning token should rise
  (same accuracy with shorter traces), and the gain should be
  largest on traces with long uninformative stretches — while on
  traces where every step is informative there should be no gain;
  and a step's IG should predict, step by step, whether removing
  that step breaks the answer.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA,
  IG-weighted SFT vs uniform SFT vs length-penalised SFT.
- **Quick-check:** CLOSE, named honestly: Guo, "Measuring Reasoning
  Utility in LLMs via Conditional Entropy Reduction" (arXiv:
  2508.20395) formalises exactly this quantity,
  I(Y;Z|X) = H(Y|X) − H(Y|X,Z), per step, on MATH — as a
  *measurement*, not a training loss; and InfoDensity (arXiv:
  2603.17310) turns the same entropy-reduction signal into an RL
  reward (AUC + monotonicity rewards, length-scaled) and reports
  matching/surpassing baselines at lower token usage. The
  remaining distinction is loss-weighting (SFT) vs reward (RL)
  and per-token vs per-step — a locus change of the kind earlier
  reviewers killed. Reviewer to judge.

### R4-4 — Marginal-Path Likelihood: optimise log P(correct answer), marginalised over all reasoning paths — objective: SFT/RL loss
- **Mechanism (one sentence):** Instead of CE on one gold reasoning
  chain, train to maximise the marginal likelihood of the correct
  final answer, log Σ_z p(answer | question, z) · p(z | question),
  summed over the model's own sampled reasoning paths z that reach
  the correct answer — no single gold path is ever imitated.
- **Quantity optimised, before vs after:** Before: log p(gold chain,
  answer | question) — one path, imitated exactly. After:
  log P(correct answer | question) = log Σ_z p(answer, z |
  question) — the answer's total probability over every path
  that leads to it.
- **What it changes:** Reasoning stops being a supervised target and
  becomes a latent variable: the model is free to discover its own
  paths, and a path is good only insofar as it raises the total
  probability of the correct answer — the probabilistic statement
  of "the answer is what matters, not the path".
- **Distinct prediction:** Accuracy should improve over single-path
  SFT specifically on problems with many valid paths (the model
  pools probability across them instead of betting on one), and
  the model's sampled paths should diversify rather than converge
  on the gold style — while on problems with a unique path there
  should be no gain.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA,
  marginal-path training (ELBO/IWAE over K=8 sampled paths) vs
  single-path SFT vs GRPO outcome-only RL.
- **Quick-check:** DIRECT HIT, named honestly: "Variational
  Reasoning for Language Models" (ICLR 2026) treats CoT as a
  latent variable and the correct answer as the observation,
  derives the training objective from the ELBO, introduces a
  variational posterior with an answer hint, updates with IWAE
  multi-trajectory bounds, and proves RFT and GRPO are special
  cases — that is this mechanism, with the variational machinery
  included. Also JEPO (Tang et al., Jensen's ELBO for Policy
  Optimization) and LaTRO (Chen et al., Latent Reasoning
  Optimization) in the same family, and self-consistency (Wang et
  al., 2022) already marginalises over paths at test time.
  Ranked third only because the discovery statement (plain marginal
  likelihood, no variational posterior) is simpler than the
  published ELBO version; the reviewer should confirm the kill.

### R4-5 — Hindsight-Optimal Token Loss: CE to the token that maximises the eventual outcome, found by hindsight search — objective: SFT target
- **Mechanism (one sentence):** At each step, the training target
  is not the gold token but the token that, in hindsight (after a
  search over continuations from that step), maximises the
  probability of reaching the correct final answer — the loss is
  CE to the hindsight-optimal token.
- **Quantity optimised, before vs after:** Before: CE to the gold
  token at each position — imitate the demonstrator's choice.
  After: CE to the hindsight-optimal token at each position —
  imitate the choice that, knowing the outcome, was best.
- **What it changes:** The target stops being "what the human wrote"
  and becomes "what would have worked best, knowing how the
  problem ends" — the supervision is the outcome, back-projected
  onto the token that caused it.
- **Distinct prediction:** Accuracy should improve over gold-token
  SFT specifically on steps where the gold token and the
  hindsight-optimal token differ (the model learns the better
  move, not the demonstrator's move), while on steps where they
  agree there should be no gain.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA,
  hindsight-target SFT vs gold-target SFT.
- **Quick-check:** CLOSE, named honestly: the hindsight family is
  active in 2026 — SEED (self-evolving hindsight distillation),
  HindSearch (hindsight critique for search RL), TRIAL
  (trajectory-relative hindsight distillation, arXiv:2608.07371)
  — all use hindsight-conditioned log-probability gaps as
  token-level supervision, and expert iteration / STaR already
  replace gold targets with outcome-selected ones. The remaining
  distinction (per-token hindsight-optimal target via search,
  in SFT) is thin. Ranked below the top 3.

### R4-6 — Verifier-Conditional Likelihood: CE only on model samples the verifier accepts — objective: data selection / loss
- **Mechanism (one sentence):** Train with CE only on the model's
  own sampled completions that a programmatic verifier accepts,
  and zero loss on everything else — the optimised quantity is
  log p(y | question, verifier accepts y), the verifier-conditional
  likelihood, not the gold likelihood.
- **Quantity optimised, before vs after:** Before: log p(gold y |
  question). After: log p(model-sampled y | question, V(y)=1).
- **What it changes:** The data distribution, not the loss formula:
  the model imitates only its own verified successes, so the
  target is the verifier's judgement, not the demonstrator's text.
- **Distinct prediction:** Same as RFT/STaR by construction (see
  quick-check) — no distinct prediction beyond theirs.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA.
- **Quick-check:** EXACT HIT, named honestly: rejection-sampling
  fine-tuning (RFT), STaR (Zelikman et al., 2022), ReST, expert
  iteration — generate, verify, fine-tune on accepted samples —
  is this mechanism, published and standard. Kept in the list
  only to document the exclusion; ranked near the bottom.

### R4-7 — Earn-Your-Tokens Loss: each reasoning token costs λ, offset only by the answer-probability gain it buys — objective: RL/SFT loss
- **Mechanism (one sentence):** The optimised quantity is
  log p(correct answer | question, reasoning) − λ · (number of
  reasoning tokens), so a reasoning token is worth generating
  only if it raises the answer's log-probability by more than λ.
- **Quantity optimised, before vs after:** Before: answer accuracy
  (or CE) with no price on length. After: answer log-probability
  minus a per-token price — the net reward J = E[R − λT].
- **What it changes:** Reasoning length stops being free and becomes
  a priced resource inside the objective: the model must earn
  each token by improving the answer, and the price λ is the knob
  that trades accuracy against cost.
- **Distinct prediction:** At matched accuracy the traces should be
  shorter than a length-penalised baseline's, and the gain should
  be largest on easy problems (where few tokens earn their price)
  — while on hard problems the model should still spend tokens.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, GRPO
  with the net-reward objective vs uniform length penalty.
- **Quick-check:** CLOSE, named honestly: e1 (arXiv:2510.27042,
  "Learning Adaptive Control of Reasoning Effort") frames exactly
  J = E[R − λT] as the right objective and trains adaptive effort
  control by RL, reducing CoT length 1.9–3.7× at matched accuracy;
  TokenProbe / Token Value Inequality (arXiv:2609.33970) prices
  tokens by log-probability value and compresses redundant tokens
  (76% reduction). The per-token price is published; the
  remaining distinction is the exact λ-per-token accounting.
  Ranked below the top 3.

### R4-8 — Worst-Paraphrase Minimax Loss: optimise the worst loss over a paraphrase group, not the mean — objective: loss aggregation
- **Mechanism (one sentence):** For each question, the loss is the
  MAXIMUM CE over its paraphrase group (semantically equivalent
  rewordings), not the mean — the model is optimised for its worst
  phrasing, not its average phrasing.
- **Quantity optimised, before vs after:** Before: mean CE over
  examples. After: max over the paraphrase group of each example —
  a minimax objective over surface form.
- **What it changes:** Aggregation stops being averaging and becomes
  worst-case: a phrasing the model fails on dominates the loss
  until it is fixed, however well the model does on the other
  phrasings.
- **Distinct prediction:** Worst-paraphrase accuracy should rise
  sharply while mean accuracy rises little or not at all — a
  dissociation no mean-loss baseline can produce.
- **Test:** Dataset: GSM8K paraphrase groups + RobustAlpaca,
  Qwen2.5-7B-Instruct, LoRA, minimax SFT vs mean SFT.
- **Quick-check:** CLOSE, named honestly: group DRO (Sagawa et al.,
  2020) is minimax over groups; Latent Adversarial Paraphrasing
  (LAP, EMNLP 2025) optimises worst-case paraphrases for prompt
  robustness (+0.5–4% worst-case win-rate); adversarial training
  generally (R3 D18) is worst-case over perturbations. The
  paraphrase-group instantiation is a port of DRO. Ranked below
  the top 3.

### R4-9 — Brier-Score Answer Loss: train the final-answer distribution with the Brier score, not cross-entropy — objective: scoring rule
- **Mechanism (one sentence):** The final answer is trained with
  the Brier score — squared error between the model's answer
  distribution and the one-hot correct answer — instead of the log
  score (cross-entropy), so the optimised quantity is a proper
  scoring rule that penalises confident wrong answers quadratically
  rather than logarithmically.
- **Quantity optimised, before vs after:** Before: −log p(correct
  answer) — the log score. After: Σ_a (p(a) − 1[a=correct])² —
  the Brier score.
- **What it changes:** The scoring rule changes, not the target:
  both are strictly proper (both are maximised by the true
  distribution), but Brier punishes overconfidence on wrong
  answers far harder than log loss punishes it, and rewards
  calibrated uncertainty.
- **Distinct prediction:** Calibration (ECE, Brier on held-out
  answers) should improve at matched accuracy, and the gain
  should be largest on problems where the model is confidently
  wrong — while accuracy itself should be unchanged (both rules
  share the same population optimum).
- **Test:** Dataset: GSM8K + MATH-500 (answer distribution over
  sampled answers) + MMLU, Qwen2.5-7B-Instruct.
- **Quick-check:** DIRECT HIT, named honestly: "Beyond Sharpening:
  Proper Scoring Policy Optimization for Online LLM Reasoning"
  (arXiv:2611.37158) decomposes pass@1 as ½·Brier + ½·sharpening
  term and proposes PSPO — training with the Brier score alone
  for most of training — and outcome-based RL with a Brier reward
  is published for forecasting (Turtel et al.). Since both
  scoring rules share the same optimum, the mechanism cannot
  change what is learned in the limit — only the optimisation
  path. Ranked near the bottom.

### R4-10 — Self-Agreement Distribution Loss: optimise toward the model's own consensus answer distribution, not the gold — objective: loss target
- **Mechanism (one sentence):** Sample K completions per question,
  take the consensus (majority-vote) answer distribution as the
  target, and train with KL(model's single-sample answer
  distribution || consensus distribution) — the model is optimised
  toward its own agreement, not toward the gold answer.
- **Quantity optimised, before vs after:** Before: CE to the gold
  answer. After: KL to the self-consensus distribution over
  answers — agreement across samples is the target.
- **What it changes:** The target stops being external (gold) and
  becomes internal (consensus): the model learns to be the answer
  it most often gives, sharpening its own majority.
- **Distinct prediction:** Self-consistency (majority-vote) accuracy
  should rise while single-sample (greedy) accuracy rises less —
  and on problems where the majority is wrong, accuracy should
  FALL, a falsifiable signature no gold-target baseline can
  produce.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA,
  consensus-KL training vs gold SFT.
- **Quick-check:** CLOSE, named honestly: self-consistency (Wang et
  al., 2022) already marginalises over paths at test time;
  self-distillation / self-training (pseudo-labelling) already
  trains on the model's own outputs; and the "sharpening"
  literature (PSPO paper above) shows GRPO already sharpens the
  most frequent answer even when wrong — this loss is that
  sharpening, made explicit as the objective. Ranked last: the
  mechanism's own distinct prediction is that it makes the model
  worse where its majority is wrong.

---

## DROPPED (12) — with reason

- **D1 — Surprise- / curvature-weighted token loss.** Dropped:
  already killed in round 1 (D8): SuRe, DRaFT-Q, CurveTQ. A
  token-weighting by surprise is not a new objective.
- **D2 — Intervention-consistency loss (answer must flip iff the
  determining premise flips).** Dropped: R2-10, killed at 39/100;
  re-proposing it as an objective change does not change it.
- **D3 — Backward credit diffusion as a loss weight (diffuse final
  reward through attention to early steps).** Dropped: R2-8,
  killed at 40/100 by AttnSR (arXiv:2611.07932), exact hit.
- **D4 — Confidence- / uncertainty-weighted DPO.** Dropped:
  synthesis attempt 5, killed by DetailDPO / TARS / CW-DPO.
- **D5 — MDL training objective (minimise L(model) + L(data|model)).**
  Dropped: R3-6 neighbours — MDL training objectives for
  transformers (ICLR 2026); a training-time MDL objective is
  published, and the decoding-time version was R3-6.
- **D6 — Multi-token prediction loss (predict token t+k, not t+1).**
  Dropped: already published (multi-token prediction, Gloeckle et
  al. 2024); changing the prediction horizon is not a new quantity.
- **D7 — "Apply DPO / GRPO / RLVR" as the idea.** Dropped: applying
  an existing optimiser is not a mechanism; the quantity (human
  preference / verifiable reward) is unchanged.
- **D8 — Focal loss / hard-example mining at token level.**
  Dropped: focal loss (Lin et al., 2017) and hard-example mining
  are the same quantity change (up-weight hard tokens); a
  max-token variant is the same family.
- **D9 — Length penalty / concise-CoT reward.** Dropped: published
  many times over (token-budget RL, concise CoT, L1); R4-7 is the
  closest surviving form and is itself near-killed by e1.
- **D10 — Self-perturbation DPO (prefer own response over its
  one-token perturbation).** Dropped: C8, killed at 48/100.
- **D11 — Premise-flip sensitivity as a training loss.** Dropped:
  C7 (metric) + R2-10 (loss) — the same quantity, already covered
  twice.
- **D12 — Optimise the verifier's judgement by training a verifier
  (learned reward model) and RL against it.** Dropped: RLHF
  (Ouyang et al., 2022); the quantity (learned human preference)
  is the standard one.

---

## Ranking

1. **R4-1 Answer-Only Loss** — cleanest quick-check: no exact SFT
   paper found splitting the loss mask inside the response
   (reasoning vs answer); the closest hits are the same objective
   in RL form (RLVR) and a loss-masking study that documents the
   failure mode (reasoning collapse). The distinction (SFT mask vs
   RL reward) is real on paper but thin, and the collapse finding
   points against the payoff.
2. **R4-3 Answer-Information-Gain Loss** — the quantity (per-step
   conditional entropy reduction) is published as a measurement
   (Guo 2025) and as an RL reward (InfoDensity), but not as an SFT
   loss weight; the locus change (reward → loss weight) is the
   claimed distinction, of the kind earlier reviewers killed.
3. **R4-4 Marginal-Path Likelihood** — the plain marginal-likelihood
   statement is simpler than the published ELBO version, but
   "Variational Reasoning for Language Models" (ICLR 2026) is the
   same objective with the variational machinery included, plus
   JEPO and LaTRO in the same family. Ranked third only for that
   simplicity.
4. R4-2 Decisive-Token Loss — direct hit (Beyond Uniform Credit,
   Feb 2026, counterfactual importance weighting in RL form).
5. R4-5 Hindsight-Optimal Token Loss — hindsight distillation family
   active in 2026 (SEED, HindSearch, TRIAL).
6. R4-7 Earn-Your-Tokens Loss — e1 frames exactly J = E[R − λT].
7. R4-8 Worst-Paraphrase Minimax Loss — group DRO + LAP.
8. R4-6 Verifier-Conditional Likelihood — exact hit (RFT / STaR).
9. R4-9 Brier-Score Answer Loss — direct hit (PSPO, arXiv:2611.37158);
   both scoring rules share the same optimum.
10. R4-10 Self-Agreement Distribution Loss — self-consistency +
    self-distillation + GRPO sharpening; its own prediction is a
    degradation where the majority is wrong.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any of
  R4-1–R4-10 may have prior art the searches missed — R4-5 and R4-10
  were searched once each, and the reviewer should check their
  neighbourhoods (hindsight distillation, self-distillation) carefully.
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the brief.
- Nothing in rounds 1–3 or the synthesis is re-proposed. The objective
  angle's structural worry, stated in advance: the 2024–2026 objective
  literature (RLVR, GRPO, STaR/RFT, process rewards, variational
  reasoning, proper-scoring RL) is dense enough that almost every
  Q_new has already been optimised under a different name — and a
  change of optimiser is not a change of quantity. The reviewer should
  score that as such rather than hunting only for a same-name paper.

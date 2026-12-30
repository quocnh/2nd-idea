# Adversarial review — round 4 candidate: Answer-Information-Gain Loss (R4-3)

Date: 2026-12-01
Agent: reviewer-agent (round 4), coordinator acting sequentially.
Scope: R4-3 ONLY (second review in round 4; R4-1 scored 52/100, below
the 80 bar, so reviewing continues per the task order). Sources
reviewed: `discovery-agent/candidates-round4.md`, section R4-3;
`implementation-agent/top-idea-round4.md`, §2 (build/eval plan);
`reviewer-agent/top-idea-round4-review.md` (R4-1, for the standard
applied). Prior-art search: web/arXiv, 2026-12-01, six queries —
information gain per token / conditional entropy reduction reasoning;
InfoDensity; Measuring Reasoning Utility via Conditional Entropy
Reduction; entropy-guided reasoning compression; token value
inequality. This is a real literature search, not a re-read of the
discovery agent's quick check — which named Guo (2025) and InfoDensity
honestly and claimed no score.

## Verdict: KILL — 46 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 6 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 17 |
| 5 | Falsifiable | 14 |
| **Total** | | **46 / 100** |

Pass requires ≥ 80. This is not close, and it is below R4-1 (52).
R4-3 is killed the same way R2-3 and R4-1 were killed: the quantity
is published, and the remaining distinction is a change of locus —
here, from an RL reward to an SFT loss weight — of exactly the kind
earlier reviewers judged a port, not a primitive.

## What R4-3 actually is

Each reasoning step's CE loss is weighted by its information gain
about the final answer — IG = H(answer | prefix) − H(answer |
prefix + step), the reduction in the conditional entropy of the
answer distribution caused by that step — so steps that narrow down
the answer count and steps that leave the answer distribution
unchanged count for (nearly) nothing. Test: Qwen2.5-7B-Instruct,
LoRA r=16; GSM8K + MATH-500; baselines uniform SFT, length-penalised
SFT, InfoDensity-style RL.

The claim rests entirely on the weighting: the *quantity* (per-step
entropy reduction over the answer) is admitted to be published as a
measurement, and the *use* of that quantity as a training signal is
admitted to be published as an RL reward. What is claimed as new is
the conjunction: the published quantity, used as an SFT loss weight.
This review judges that conjunction to be a locus change, not a new
mechanism — for the same reason the R2-3 review judged probe → causal
use to be a port and the R4-1 review judged reward → loss mask to be
a change of optimiser.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **The quantity — per-step conditional entropy reduction over the
   answer.** Guo, "Measuring Reasoning Utility in LLMs via
   Conditional Entropy Reduction" (arXiv:2508.20395, 2025)
   formalises exactly this: I(Y;Z|X) = H(Y|X) − H(Y|X,Z), "the
   utility of a reasoning chain Z … via conditional mutual
   information", computed per step as H(Y|X,Z≤k) on MATH, with
   GPT-4o / Qwen2.5-32B as generators and Qwen3-8B as inspector.
   "Reasoning paths leading to correct answers consistently show a
   clear decrease in answer-span conditional entropy … incorrect
   reasoning paths often exhibit flat or increasing entropy
   trajectories." The quantity, its per-step decomposition, its
   estimation by teacher-forced answer entropy, and its correlation
   with correctness are all in this paper. R4-3's IG_t *is* Guo's
   ΔH per step.
2. **The use of that quantity as a training signal — InfoDensity.**
   "InfoDensity: Rewarding Information-Dense Traces for Efficient
   Reasoning" (arXiv:2603.17310) "conduct[s] an empirical study
   tracking the conditional entropy of the answer distribution
   across reasoning steps", finds "high-quality reasoning traces
   exhibit … low uncertainty convergence and monotonic progress",
   and proposes "a reward framework for RL training that combines
   an AUC-based reward and a monotonicity reward as a unified
   measure of reasoning quality, weighted by a length scaling term".
   It "matches or surpasses state-of-the-art baselines in accuracy
   while significantly reducing token usage". That is R4-3's
   training signal — reward traces whose steps reduce answer
   entropy monotonically and efficiently — in RL form.
3. **Token weighting by a per-token signal.** Per-token loss
   weighting is the standard operation (round-1 D8: surprise /
   curvature weighting, SuRe, DRaFT-Q, CurveTQ — all killed as
   crowded). R4-3's weight happens to be IG instead of surprise;
   but IG, measured by the model's own entropy, is itself a
   function of the model's confidence — a step that reduces answer
   entropy is a step the model is confident about — so the weight
   collapses toward confidence/surprise weighting, the family
   round 1 already killed.

What remains that is arguably new is the conjunction: ingredient 1's
quantity, used as ingredient 3's loss weight, instead of ingredient
2's reward. The brief is explicit: "A combination claim (A+B+C) does
not count even if that exact triple is unpublished." And here the
triple is barely unpublished in substance: Guo is ingredients 1 (+
the estimation recipe), InfoDensity is ingredients 1+2, and the
loss-weighting operation is ingredient 3. The "SFT loss weight"
locus is the only element no cited paper states for this quantity —
and §4(i) shows it is not a mechanism difference but a change of
where the same number enters the optimiser.

## 2. Closest prior art (full citations)

### (a) The quantity, as a measurement — Guo (2025)

Guo, "Measuring Reasoning Utility in LLMs via Conditional Entropy
Reduction" (arXiv:2508.20395). "We present an oracle study on MATH
dataset, using Qwen2.5-32B and GPT-4o to generate reasoning chains,
and then employing a separate model (Qwen3-8B) to quantify the utility
of these chains for final accuracy. Specifically, we measure the
model's uncertainty on the answer span Y at each reasoning step using
conditional entropy … with context C expanding step by step." The
paper's stated purpose is to "serve as a foundation to inspire future
work on designing efficient reasoning pipelines that detect and avoid
unproductive reasoning early" — i.e. it publishes the quantity
*in order that* it be used as a training/selection signal. R4-3 is
that future work, in the most direct form (use the quantity as a
weight), and InfoDensity (§2b) already did it first.

### (b) The quantity, as a training signal — InfoDensity (2026)

"InfoDensity: Rewarding Information-Dense Traces for Efficient
Reasoning" (arXiv:2603.17310). "We argue that verbosity is not merely
a length problem, but a symptom of poor intermediate reasoning
quality… high-quality reasoning traces are informationally dense, that
is, each step contributes meaningful entropy reduction relative to the
total reasoning length. Motivated by this, we propose InfoDensity, a
reward framework for RL training that combines an AUC-based reward
and a monotonicity reward…" The paper's empirical study is the same
study R4-3's implementation plan proposes (track conditional entropy
of the answer distribution across reasoning steps), and its reward is
the same signal R4-3 proposes as a weight. The difference is the
optimiser (RL reward vs SFT loss weight) and the granularity (trace-
level AUC/monotonicity vs per-step weight) — a re-parameterisation
of the same signal, of exactly the kind the round-1/round-2 reviewers
killed (C1's decay form, R2-5's α = 0 endpoint, R2-3's
discrete-vs-continuous tag).

### (c) The family — entropy/token-value efficiency

"Shorthand for Thought" (arXiv:2604.26355): reasoning tokens split
into low-entropy structural tokens and higher-entropy organic tokens,
compressed by entropy-guided supertokens. "On the Token Value
Inequality in Efficient Reasoning" (arXiv:2609.33970, TokenProbe):
"the value of tokens within a CoT reasoning sequence is highly
non-uniform, and this non-uniformity can be effectively characterized
by token-level log probability signals", with a GRPO objective that
"selectively compress[es] redundant tokens", reducing token usage by
76%. The token-value family — price tokens by what they contribute
to the answer, compress the rest — is occupied at every locus
(measurement, reward, compression, loss weight by log-probability).

## 3. A trivial / established baseline can do the same

1. **InfoDensity RL** — the proposal's own named baseline (c), and
   the one that already trains on this signal, with published
   accuracy-at-lower-token-usage results. Any accuracy-per-token
   gain R4-3 could show, InfoDensity shows first, with the
   exploration RL provides and SFT loss-weighting lacks.
2. **Length-penalised SFT** — the proposal's own named baseline (b).
   IG is strongly correlated with length: a trace with long
   uninformative stretches has low mean IG per token *because* it
   is long. A length penalty already down-weights exactly the
   traces R4-3 targets, and the implementation plan's kill
   threshold (2) requires beating the length-penalised baseline on
   accuracy-per-token — the quantity a length penalty optimises
   directly.
3. **Surprise-weighted SFT (round-1 D8 family)** — SuRe, DRaFT-Q,
   CurveTQ weight tokens by surprise/curvature. IG_t is computed
   from the model's own answer entropy, so a step with high IG is
   a step after which the model is confident about the answer —
   i.e. a low-surprise step. The weight is, to first order, a
   monotone function of the model's confidence about the answer,
   and the D8 family already weights by confidence/surprise. The
   shuffled-IG ablation in the implementation plan is the right
   control, and it is also the most likely failure: if shuffled
   weights tie, the gain was never from information gain.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct: most reasoning tokens are filler, and the
model's own answer entropy is a label-free, verifier-free signal of
which steps matter. The test plan is sound (the step-removal
signature and the shuffled-IG ablation are the right controls, and
the discovery agent named Guo and InfoDensity honestly). Credit where
due: the discovery agent flagged the reward → loss-weight locus
change itself instead of hiding it.

It still fails, for three mechanism problems:

**(i) The quantity is published, and its use as a training signal is
published.** §1: Guo publishes IG per step; InfoDensity publishes
training on it. The remaining move is the locus (reward → loss
weight), which earlier reviewers killed as a port.

**(ii) The signal is self-referential, and it rewards committing to
a wrong answer.** IG is measured by the model's *own* answer
entropy. A step that makes the model confidently wrong reduces
answer entropy just as much as a step that makes it confidently
right — entropy reduction measures commitment, not correctness.
Guo's correlation (entropy decrease ↔ correct answers) is an
*oracle-study* correlation on generated traces, not a causal
guarantee that rewarding entropy reduction produces correct
answers. A model trained to maximise IG per token can earn its
reward by committing early to a plausible wrong answer and then
restating it — the entropy collapses, the IG is high, the answer
is wrong. InfoDensity guards against this with the correctness
reward underneath (the AUC/monotonicity rewards are *added* to an
outcome reward); R4-3's pure loss-weighting has no such guard,
because the weight multiplies CE to the gold trace, which is the
only correctness signal, and the weight is largest exactly where
the model is already confident.

**(iii) The weight collapses into the D8 family.** IG_t is a function
of the model's answer distribution; surprise-weighting is a function
of the model's token distribution. Both are per-token weights
computed from the model's own probabilities, with no external
signal. Round 1 killed surprise/curvature weighting as crowded
(SuRe, DRaFT-Q, CurveTQ); R4-3 is the same operation with a
different probability (answer entropy instead of token surprise)
plugged in. A change of which probability is not a change of
mechanism.

## 5. Scoring rationale

- **(1) Mechanism novelty — 6/20.** The exact form (per-step IG as
  an SFT loss weight) has no exact published match, which earns
  partial credit. But the quantity is Guo's, the training use is
  InfoDensity's, and the weighting operation is the D8 family's.
  Below R4-1 (7), above R2-9 (4).
- **(2) No prior art — 5/20.** No single paper states "IG as an SFT
  loss weight" — the honest finding. But Guo + InfoDensity bracket
  it tightly from both sides (measurement and reward), and
  TokenProbe occupies the token-value family. Below R4-1 (6).
- **(3) Cannot be done by a trivial baseline — 4/20.** InfoDensity RL
  already trains on this signal; length-penalised SFT already
  targets the same traces; surprise-weighted SFT already weights
  by the model's own probabilities. Below R4-1 (5).
- **(4) Testable on public data — 17/20.** GSM8K, MATH-500, MMLU,
  Qwen2.5-7B-Instruct — all public, the step-removal signature and
  shuffled-IG ablation are the right controls. Loses 3 points
  because the IG computation (O(steps) teacher-forced passes per
  example, inspector model) is the dominant cost and the plan does
  not say which model is the inspector (frozen base vs the model
  being trained — a choice that changes the quantity, since IG is
  model-relative).
- **(5) Falsifiable — 14/20.** The accuracy-per-token crossover and
  the step-removal signature are real and measurable. Loses 6
  points because passing them would not distinguish R4-3 from
  InfoDensity (same crossover) or from length-penalised SFT (same
  accuracy-per-token gain), and because the shuffled-IG ablation —
  the control that would isolate IG specifically — is also the most
  likely failure, per §3 route 3.

**Total: 46/100 — KILL.** Below R4-1 (52) and below every round's
best except R3-2/R3-3. Do not build, do not reword, do not re-propose
information-gain weighting in another optimiser: the quantity is
Guo's, the training signal is InfoDensity's, and the weight is the
D8 family's.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct greedy as the control; **uniform SFT** on the
same traces; **length-penalised SFT** at matched mean trace length;
**InfoDensity RL** (arXiv:2603.17310) as the same-signal baseline;
and **surprise-weighted SFT** (SuRe/DRaFT-Q family) as the
same-operation baseline. All comparisons on GSM8K test (1,319) +
MATH-500, with MMLU and the shuffled-IG ablation reported alongside.

Pre-registered conjunctive kill threshold — all five, or KILL (as in
the implementation plan):

1. **≥ +2.0 pp** exact-match over the best baseline overall;
2. **≥ +4.0 pp** accuracy-per-token improvement vs the
   length-penalised baseline;
3. **Step-removal signature:** removing the highest-IG step breaks
   the answer ≥ 20 points more often than removing the lowest-IG
   step;
4. **Shuffled-IG ablation does NOT tie** (it must lose by ≥ 1.0 pp);
5. **No drop on MMLU** (≤ 1.0 point).

On the published evidence this threshold was unreachable in principle
for the accuracy bars against InfoDensity: InfoDensity already trains
on this signal with RL exploration and an outcome reward underneath,
while R4-3's loss-weighting has no outcome guard and rewards
commitment (entropy reduction) whether the commitment is right or
wrong.

## 7. Next candidate to review

Per the task order, the next review is R4-4 Marginal-Path Likelihood
(`reviewer-agent/top-idea-round4-review-r3.md`). Its objective
(log P(correct answer), marginalised over reasoning paths) is stated
directly by "Variational Reasoning for Language Models" (ICLR 2026),
which derives it from the ELBO and proves RFT and GRPO are special
cases — so the review must weigh whether the plain marginal statement
(without the variational posterior) differs enough from the published
ELBO version, and whether test-time self-consistency already does the
marginalisation for free.

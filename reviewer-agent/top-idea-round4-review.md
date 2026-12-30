# Adversarial review — round 4 candidate: Answer-Only Loss (R4-1)

Date: 2026-12-01
Agent: reviewer-agent (round 4), coordinator acting sequentially.
Scope: R4-1 ONLY. Sources reviewed:
`discovery-agent/candidates-round4.md`, section R4-1;
`discovery-agent/top-idea-round4.md` (R4-1 detail);
`implementation-agent/top-idea-round4.md`, §1 (build/eval plan);
`verification-agent/review-list.md`, `review-list-round2.md`,
`review-list-round3.md` (scoring rubric and prior reviews — same
5×20=100 rubric, bar ≥ 80).
Prior-art search: web/arXiv, 2026-12-01, eight queries — answer-only
loss / loss only on final answer tokens / reasoning tokens masked;
outcome-only supervision / RLVR / GRPO / DeepSeek-R1; loss masking
and reasoning-trace collapse; SFT loss masking generally. This is a
real literature search, not a re-read of the discovery agent's quick
check — which, to its credit, named RLVR and the collapse paper
honestly and claimed no score.

## Verdict: KILL — 52 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 7 |
| 2 | No prior art | 6 |
| 3 | Cannot be done by a trivial baseline | 5 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 16 |
| **Total** | | **52 / 100** |

Pass requires ≥ 80. This is not close. It is the best round-4 score,
and it sits in the same 50–54 band every round's best candidate has
landed in (C3 58, R2-2 54, R3-1 50). Where round 3 was killed because
the field's math collapsed into something LLMs already do, R4-1 is
killed a new way, and it is the failure mode the round-4 discovery
file itself predicted: the quantity being optimised is already
optimised, under a different name, by a different optimiser — and
changing the optimiser (policy gradient → cross-entropy) is a change
of implementation, not of quantity.

## What R4-1 actually is

In SFT on reasoning data, compute cross-entropy ONLY on the final-
answer tokens and exactly zero on every reasoning token, so reasoning
is optimised only through its effect on the answer, never by imitation
of a gold reasoning trace. Test: Qwen2.5-7B-Instruct, LoRA r=16;
GSM8K + MATH-500; baselines standard SFT, RLVR/GRPO outcome-only RL,
reasoning-only SFT.

The claim rests entirely on the loss mask: the *split* of the mask
inside the response (reasoning vs answer), as opposed to the standard
SFT split (prompt vs response). Everything else — the quantity
(log p(correct answer)), the data, the model, the decoding — is
unchanged. This review judges that split to be a change of optimiser
for an already-optimised quantity, not a new mechanism, and the
closest literature points against the payoff as well as against the
novelty.

## 1. It is the same objective RLVR already optimises — in RL form

The quantity R4-1 optimises is log p(correct answer | question,
reasoning-as-context), with reasoning ungraded. That is the RLVR
objective, stated in SFT notation:

1. **RLVR / DeepSeek-R1 (Guo et al., 2025; Shao et al., 2024).**
   Reinforcement Learning with Verifiable Rewards "directly
   optimizes policies to pass symbolic or numerical checks at the
   level of final answers" (MR-RLVR, arXiv:2511.17473, §1, quoting
   Shao et al. 2024); "standard RLVR provides a reward only at the
   end of a generation, once the final answer has been verified"
   and "terminally verifiable rewards primarily constrain the final
   answer" (ibid.). DeepSeek-R1-Zero trains with GRPO on
   rule-checked answers "with no supervised data", the reward
   being accuracy on the boxed answer plus a format reward; "the
   intermediate chain-of-thought … is never directly supervised.
   The model figures out, through trial and error, that producing
   structured reasoning steps helps it arrive at correct final
   answers" (DeepSeek-R1 summary, 2025). That is R4-1's quantity —
   answer correctness only, reasoning instrumental — optimised at
   scale, with the headline result of the field (AIME 2024 pass@1
   15.6 → 77.9 for R1-Zero). R4-1's only move is to express the
   same quantity as a cross-entropy loss mask instead of a policy-
   gradient reward. The optimiser is not the mechanism: the brief
   asks what is optimised, and the answer is the same.
2. **Tulu 3 / Olmo 3 (Allen Institute for AI, 2024–2025).**
   RLVR is "the final post-training stage, following supervised
   instruction tuning and preference tuning" in the open recipes,
   "popularized first by the Tulu 3 paper … in November 2024 and
   then brought to global attention by DeepSeek-R1 in January
   2025" (RLVR wiki summary of the literature). The outcome-only
   objective is the dominant post-training paradigm for reasoning
   models, not an unexploited quantity.
3. **Standard SFT loss masking is the same operation, one split
   coarser.** SFT is "next-token prediction on curated prompt and
   response pairs, with the loss counted only on the response"
   (SFT tutorials, 2026); "the loss is the same next-token loss,
   except computed only on answer tokens, because we want the
   model to learn to produce answers, not to imitate user prompts"
   (ibid.). R4-1 moves the mask boundary one step further in —
   from response-vs-prompt to answer-vs-reasoning. A mask boundary
   is a hyperparameter of the same operation (label = −100), not a
   new primitive. The discovery file concedes this framing itself.

The reply that "SFT is not RL" does not save it, for the same reason
the round-1/round-2 reviewers rejected locus changes: moving a signal
from probe → causal use (R2-3), from text → attention geometry
(R2-4), from reward → loss weight (R4-3, below) were all judged ports,
not primitives. Here the signal (answer correctness) is moved from a
reward to a loss mask. The quantity is identical; the gradient
estimator differs. A reviewer who accepted this as novel would have
to accept every RL objective re-expressed as an SFT mask as a new
idea — which would make the round-4 angle trivially gameable.

## 2. Closest prior art (full citations)

### (a) The objective, published at scale — RLVR / DeepSeek-R1

Shao et al. (2024), "DeepSeekMath: Pushing the Limits of Mathematical
Reasoning in Open Language Models" (RLVR); Guo et al. (2025),
"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via
Reinforcement Learning" (R1-Zero: GRPO, rule-checked math/code/logic
answers, no SFT, AIME 2024 15.6 → 77.9). Tulu 3 (Lambert et al.,
Allen Institute for AI, Nov 2024) names and releases the RLVR
paradigm at 8B/70B/405B. The MR-RLVR paper (Wang et al.,
arXiv:2511.17473, Nov 2025) states the limitation R4-1 inherits:
"RLVR's scalability is limited: intermediate reasoning is crucial,
while final answers are difficult to directly and reliably verify"
and "token-level SFT often degenerates into rote memorization rather
than inducing longer chains of thought" — and its fix is to *add*
process-level signals to RLVR, i.e. the opposite direction from
R4-1 (which removes the process signal entirely). The field's
direction of travel is away from answer-only, not toward it.

### (b) The failure mode, documented — Reasoning-Trace Collapse

Twist, Yannakoudakis & Zhang, "Reasoning-Trace Collapse: Evaluating
the Loss of Explicit Reasoning During Fine-Tuning" (arXiv:2605.21127,
May 2026, NeurIPS 2026). "When open-weight reasoning models are
fine-tuned on data lacking explicit reasoning chains (standard
supervised fine-tuning), answer accuracy can remain high — or even
improve — while the models' internal step-by-step reasoning rapidly
degrades", with "the valid reasoning rate fall[ing] sharply while
answer-only metrics stay stable". Their mitigation is loss masking
on reasoning regions — the same operation R4-1 uses, deployed to
*prevent* the collapse R4-1 predicts as its signature. R4-1's
distinct prediction (reasoning validity falls) is therefore not a
novel signature but a documented failure mode of answer-only
fine-tuning, and the paper's lesson is that the dissociation is a
reason not to do it, not a mechanism to exploit. The implementation
plan's kill threshold (3) requires the collapse as a *pass*
condition, which means the experiment's success condition is a
capability loss.

### (c) The operation, standard — SFT loss masking

LLaVA-1.5, Qwen2-VL, Idefics2: "we only compute the loss on the
tokens of the answers in the Q/A pairs" (Idefics2, quoted in VLM SFT
tutorials, 2026); the mask is the label value −100, which PyTorch's
cross-entropy ignores. Every SFT recipe masks *something*; R4-1
masks more. No paper was found that splits the mask inside the
response as R4-1 states — that is the honest finding, and it earns
the (6) on "no prior art" rather than a (2) — but the absence of a
paper doing exactly this split is weak evidence, because the split
is a one-line change to a standard operation, and the literature
documents the *consequence* of that change (collapse) rather than
celebrating it as a method.

## 3. A trivial / established baseline can do the same

1. **RLVR/GRPO outcome-only RL** — the proposal's own named baseline
   (b), and the one that already optimises this quantity, with the
   headline results in the field. Any accuracy gain R4-1 could show
   over standard SFT, RLVR shows first, and RLVR also *generates*
   its own reasoning (exploration), while R4-1's teacher-forced
   answer loss cannot teach the model to generate reasoning it was
   never graded on producing.
2. **Standard SFT with the loss on all response tokens** — the
   control that already teaches reasoning generation. R4-1 must beat
   it on accuracy while *losing* on reasoning validity; the
   implementation plan concedes the trade, and Twist et al. show
   the trade is what answer-only fine-tuning already does.
3. **The cheapest baseline of all: direct-answer SFT** (no reasoning
   in the data at all). If reasoning tokens carry zero loss, the
   model's optimal behaviour under teacher forcing is to emit
   minimal or empty reasoning and answer directly — which is what
   direct-answer SFT trains explicitly, with no reasoning tokens to
   confuse the issue. R4-1's expected endpoint is direct-answer
   behaviour with vestigial reasoning, and direct-answer SFT is the
   trivial baseline that gets there without the pretence of a
   reasoning mechanism.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: gold reasoning traces are
noisy, and imitating them token-by-token forces the model to learn
their style and their mistakes as well as their content. The test
plan is sound (the noisy-trace slice is the right slice, the RLVR
baseline is the right baseline, the reasoning-validity dissociation
is honestly specified as a prediction rather than hidden). Credit
where due: the discovery agent named RLVR and the collapse paper
honestly, claimed no score, and flagged the SFT-vs-RL distinction
itself instead of hiding it. That honesty is why R4-1 was worth the
full review.

It still fails, for three mechanism problems:

**(i) The quantity is already optimised.** §1: log p(correct answer),
reasoning ungraded, is RLVR. The SFT mask is a different optimiser
for the same quantity. The round-4 brief asks what is optimised;
R4-1's answer is "the same thing DeepSeek-R1 optimises".

**(ii) The mechanism is self-defeating under teacher forcing.**
With zero loss on reasoning tokens, there is no gradient signal
that teaches the model *which* reasoning tokens to generate — the
answer loss back-propagates through reasoning tokens only as
context, never as targets. At inference the model must generate
reasoning tokens it was never trained to produce (except via
pretraining). The cheapest solution is empty/minimal reasoning,
which is exactly the collapse Twist et al. document. R4-1's
distinct prediction is therefore a prediction of its own failure
mode, and the kill threshold requires that failure as a pass
condition — an experiment that cannot distinguish "the mechanism
works" from "the mechanism collapses the capability it claims to
free".

**(iii) The field is moving the other way.** MR-RLVR (2025) and the
process-reward literature add process-level signals to outcome-only
RL because outcome-only is too sparse a constraint on the
reasoning trajectory ("terminally verifiable rewards primarily
constrain the final answer … RLVR removes the need for step-level
labels but provides only weak constraints on the intermediate
reasoning trajectory"). R4-1 removes the process signal from SFT
as well, i.e. it takes the sparsest objective in the field and
makes it sparser, in the form (SFT) where the sparsity bites
hardest, because SFT has no exploration to discover good reasoning
on its own. RL can discover reasoning by trial and error; SFT
with zero reasoning loss cannot discover anything — it can only
forget.

## 5. Scoring rationale

- **(1) Mechanism novelty — 7/20.** The exact SFT split (loss on
  answer tokens only, zero on reasoning tokens) has no exact
  published match, which earns partial credit above R2-9's 4 and
  R2-8's 4 — both killed by exact hits. But the quantity is RLVR's,
  the operation is standard SFT masking with the boundary moved
  one step, and the field's direction is the opposite. Same band
  as R2-4 (7) and R2-3 (7).
- **(2) No prior art — 6/20.** No single paper states the exact
  split — the honest finding of every search so far. But RLVR is
  the same objective at scale, Tulu 3 / Olmo 3 make it the dominant
  paradigm, and Twist et al. document the consequence of the split.
  The gap is the exact (SFT, mask, reasoning-vs-answer) triple,
  which is not a novelty gap. Above R2-9 (2) and R2-8 (2), below
  any candidate with a genuinely unoptimised quantity (none found
  in this round).
- **(3) Cannot be done by a trivial baseline — 5/20.** RLVR/GRPO
  already optimises this quantity and generates its own reasoning;
  direct-answer SFT reaches R4-1's expected endpoint without the
  reasoning pretence; standard SFT already teaches reasoning
  generation. Same as R2-2 (5) and R2-5 (5).
- **(4) Testable on public data — 18/20.** GSM8K, MATH-500, MMLU,
  Qwen2.5-7B-Instruct — all public and well specified, the
  noisy-trace slice is the right slice, and the RLVR baseline is
  the right control. Loses 2 points because the kill threshold's
  condition (3) requires a capability loss (reasoning collapse)
  as a pass condition, so a "pass" would be ambiguous between
  mechanism success and mechanism failure.
- **(5) Falsifiable — 16/20.** The noisy-vs-clean slice crossover
  and the validity dissociation are real and measurable. Loses 4
  points because passing them would not distinguish R4-1 from
  RLVR (same crossover, same dissociation) or from direct-answer
  SFT (same collapse).

**Total: 52/100 — KILL.** Best round-4 score; below C3 (58), R2-2
(54), and R3-1 (50) is the only round best it beats, by 2 points.
Do not build, do not reword, do not re-propose answer-only loss in
another optimiser: the quantity is RLVR's, the operation is standard
masking, and the closest paper documents the split's consequence as
a collapse, not a capability.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct greedy as the control; **standard SFT on the
same traces** (loss on all response tokens); **RLVR/GRPO
outcome-only RL** from the same checkpoint (DeepSeek-R1-style, the
same objective in RL form); and **direct-answer SFT** (no reasoning
in the data) as the trivial endpoint baseline. All comparisons on
GSM8K test (1,319) + MATH-500, with MMLU and reasoning-validity
(Twist et al. structural parsing) reported alongside accuracy.

Pre-registered conjunctive kill threshold — all four, or KILL (as in
the implementation plan):

1. **≥ +2.0 pp** exact-match over the best baseline overall;
2. **≥ +4.0 pp** over the best baseline on the noisy-trace slice,
   AND ≤ +0.5 pp on the clean-trace slice;
3. **Reasoning validity falls as predicted** (valid-trace rate
   drops ≥ 10 points vs standard SFT);
4. **No drop on MMLU** (≤ 1.0 point).

On the published evidence this threshold was unreachable in principle
for the accuracy bars against RLVR: RLVR already optimises this
quantity with exploration, while answer-only SFT cannot discover
reasoning it was never graded on producing — so a win over RLVR
would have required the weaker optimiser to beat the stronger one
on the stronger one's own objective.

## 7. Next candidate to review

Per the task order, the next review is R4-3 Answer-Information-Gain
Loss (`reviewer-agent/top-idea-round4-review-r2.md`). Its quantity
(per-step conditional entropy reduction over the answer) is published
as a measurement (Guo 2025) and as an RL reward (InfoDensity), so
the review must weigh whether loss-weighting (SFT) vs reward (RL)
is a new mechanism or a locus change, and whether the weight
collapses into surprise-weighting (round-1 D8). If R4-3 is also
killed, the remaining candidate is R4-4 Marginal-Path Likelihood,
bracketed by "Variational Reasoning for Language Models" (ICLR 2026)
and JEPO/LaTRO.

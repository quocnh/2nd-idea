# Adversarial review — round 2 candidate: Backward Credit Diffusion (R2-8)

Date: 2026-11-29
Agent: reviewer-agent (round 2)
Scope: R2-8 ONLY. Source reviewed:
`discovery-agent/candidates-round2.md`, section R2-8.
Prior-art search: web/arXiv, 2026-11-29, eight queries — attention-based
credit assignment in RL for LLMs, RUDDER / return decomposition, process
vs outcome reward models, token-level GRPO advantage, attention-weighted
reward distribution, PRIME implicit process rewards, reward redistribution
for LLM reasoning, and credit-assignment surveys. This is a real
literature search, not a re-read of the discovery agent's quick check —
which, to its credit, explicitly flagged R2-8 as "NOT searched in depth."

## Verdict: KILL — 40 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 4 |
| 2 | No prior art | 2 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 17 |
| 5 | Falsifiable | 14 |
| **Total** | | **40 / 100** |

Pass requires ≥ 80. This is not close. It scores below round-2 R2-2
(54, KILL) and below every round-1 candidate, and for a worse reason
than theirs: R2-2's principle was published but its exact assembly was
not; R2-8's exact mechanism was published, on the same model family,
twenty-four days before this brainstorm, under a different name.

## What R2-8 actually is

When a reasoning chain reaches a final answer with a verifiable reward,
that reward is diffused backwards along the chain in proportion to the
attention each earlier step received from later steps, as an auxiliary
per-step loss — so an early step is credited exactly to the extent later
steps actually used it. No learned value function, no step labels; the
credit weights are the model's own attention. Test: MATH-500 + GSM8K,
long vs short chains, Qwen2.5-7B-Instruct, RLVR with diffused credit vs
outcome-only RLVR, with a process-reward model used as the
step-importance check.

## 1. It is a combination, not a single fundamental mechanism

The discovery file presents the mechanism as one sentence, but that
sentence assembles four published ingredients:

1. **Attention weights as a step-importance signal** — Li et al.
   (2025), ATTNPO (2026), FlowTracer (2026) (below).
2. **Backward propagation of a terminal reward along the chain** —
   RUDDER's reward redistribution (2019), ported to CoT as RREDCoT
   (2026) (below).
3. **A per-step auxiliary loss / per-token advantage reweighting inside
   RLVR** — the standard GRPO modification point, used by ATTNPO,
   FlowTracer, PRIME, OPPO and BoT-GRPO (below).
4. **Step segmentation of a chain into creditable units** — the
   segmentation step every process-supervision method performs
   (RREDCoT's keyword–entropy segmentation; ATTNPO's step split).

The round-2 brief is explicit: "A combination claim (A+B+C) does not
count even if that exact triple is unpublished." Here even that defence
fails, because the exact combination — backward attention tracing to
allocate a terminal outcome reward to earlier steps, with no reward
model and no extra rollouts — is itself the published contribution of
AttnSR (§2a). What remains that is arguably new is a *port*: AttnSR's
mechanism moved from agentic RL (ALFWorld, ScienceWorld, PPO) to math
reasoning (MATH-500, GSM8K, GRPO) and from intermediate rewards added
before advantage estimation to an "auxiliary per-step loss." That is a
change of domain and of loss bookkeeping, not a new mechanism — the
same kind of locus change the round-2 candidates list itself treats as
insufficient elsewhere (R2-4's "port to attention geometry", R2-6's
"single-slot Coconut").

## 2. Closest prior art (full citations)

### (a) The exact mechanism — AttnSR (Wu et al., 2026)

Wu, Mengsong, Tianchen Zhou, Zhaochen Su, Zhenhua Liu, Zhe Cui, and
Aimin Zhou. "AttnSR: Attention Step Reward for Long-Horizon Agentic
RL." arXiv:2611.07932, submitted 5 Nov 2026. Code:
github.com/fairyshine/AttnSR.

The abstract is R2-8's definition with the nouns changed: "a step-level
reward augmentation method that derives reward allocations from policy
attention extracted during training replay, without a separately trained
reward model or additional rollouts. AttnSR traces backward through the
policy model attention graph to estimate the relevance of earlier steps
to the final response. The terminal step, measured relative to a running
baseline, determines whether these rewards reinforce or penalize the
selected steps." Method detail from the paper's summary: relevance is
initialised at the terminal step and propagated backward through the
attention graph with hop decay ρ = 0.85, corrected for terminal
proximity, normalised, fused across layers, and turned into signed
intermediate rewards added at assistant-step endpoints before PPO
advantage estimation, while the terminal reward is retained. In a
controlled study on **Qwen2.5-7B-Instruct** — the exact model R2-8
names — AttnSR raises ALFWorld held-out success from 91.2% to 97.1%
(+5.9 points, paired p = 0.002), improves ScienceWorld at every
checkpoint while cutting environment interactions by 29.9%, and beats a
linear-step control (92.34%), showing the gain depends on *how*
intermediate rewards are assigned, not on merely accumulating them.

Differences from R2-8: (i) agentic trajectories (assistant messages +
environment observations) rather than math CoT steps; (ii) PPO rather
than GRPO; (iii) intermediate rewards fed into advantage estimation
rather than a separately named "auxiliary per-step loss." None of these
is a mechanism difference: a math reasoning step is an assistant
message with no observation, PPO and GRPO differ in the baseline not in
the per-step reward, and an auxiliary per-step loss and a per-step
reward shaping term are the same gradient signal written two ways.
AttnSR was submitted 24 days before this brainstorm. This is a direct
hit, and it alone decides criteria 1–3.

AttnSR's own authors state the limitation R2-8 inherits and does not
answer: "attention indicates relevance rather than causal contribution."
R2-8's central claim — "an early step is credited *exactly to the
extent later steps actually used it*" — is therefore false as stated.
Attention is a relevance heuristic, not a measure of use, and the
paper R2-8 would be replicating says so explicitly.

### (b) Attention-guided step-level credit assignment, twice more — ATTNPO and Li et al.

Nie, Shuaiyi, Siyu Ding, Wenyuan Zhang, Linhao Yu, Tianmeng Yang, Yao
Chen, Tingwen Liu, Weichong Yin, Yu Sun, and Hua Wu. "ATTNPO:
Attention-Guided Process Supervision for Efficient Reasoning."
arXiv:2602.09953 (10 Feb 2026); *Proceedings of ACL 2026*, pages
39728–39748 (ACL Anthology: 2026.acl-long.1845).

ATTNPO identifies Key-Focus Heads that "naturally focus on essential
steps while suppressing redundant ones" during final-answer generation,
and "scales the outcome-level advantage in a stepwise manner" using
those heads' attention scores: it attenuates the positive advantage on
redundant steps and attenuates the negative advantage on essential
steps. That is the final outcome reward, diffused to steps in
proportion to attention, with no value function and no step labels —
R2-8's mechanism, with the head subset selected rather than all heads
averaged, and applied to length/overthinking rather than to long-chain
accuracy. It improves performance across 9 benchmarks. The "no learned
value function, no step labels" selling point of R2-8 is ATTNPO's
stated contribution, published nine months earlier and peer-reviewed
at ACL.

Li, Yang, Zhichen Dong, Yuhan Sun, Weixun Wang, Shaopan Xiong, Yijia
Luo, Jiashun Liu, Han Lu, Jiamang Wang, Wenbo Su, Bo Zheng, and Junchi
Yan. "Attention Illuminates LLM Reasoning: The Preplan-and-Anchor
Rhythm Enables Fine-Grained Policy Optimization." arXiv:2510.13554
(15 Oct 2025); *Proceedings of ICML 2026*, PMLR 306.

Li et al. define Future Attention Influence: "a token's global
importance as the average attention it receives from subsequent
tokens" — literally R2-8's credit weight, as a named metric — and
introduce "three novel RL strategies that dynamically perform targeted
credit assignment to critical nodes (preplan tokens, anchor tokens, and
their temporal coupling)" with "consistent performance gains across
various reasoning tasks." The diagnosis is also identical: "RL
typically assigns uniform credit across an entire generation, blurring
the distinction between pivotal and routine steps." R2-8 differs only
in that it weights *every* step by attention instead of weighting only
the detected critical nodes — a coarser version of the same idea,
published a year earlier and accepted at ICML.

### (c) The same idea with the naive formula fixed — FlowTracer

Dong, Zhichen, Yang Li, Yuhan Sun, Weixun Wang, Yijia Luo, Zinian Peng,
Taiheng Ye, Chao Yang, Wenbo Su, Yu Cheng, Bo Zheng, and Junchi Yan.
"How Does Reasoning Flow? Tracing Attention-Induced Information Flow
for Targeted RL in LLMs." arXiv:2606.10646 (10 Jun 2026).

FlowTracer builds "an attention-induced directed acyclic graph in which
nodes correspond to tokens and edge capacities come from aggregated
attention weights and derives token credit from this global structure,"
then uses the derived importances "to shape token-level rewards" in
RLVR. This is R2-8 with a graph-theoretic correction — and the
correction is a direct rebuttal of R2-8's core formula. FlowTracer
argues explicitly that "a direct use of raw attention is insufficient":
"naive propagation on such graphs causes influence to be diluted along
long paths or absorbed by irrelevant subtrees. As a result, early but
decisive premises can be systematically under-credited, while
late-stage tokens near the answer may receive disproportionate weight
simply due to proximity." R2-8 *is* that naive propagation: reward
diffused backwards in proportion to raw attention received. The most
recent paper in this line does not merely anticipate R2-8; it explains
why R2-8's weighting is the wrong one, and replaces it with
answer-conditioned flow conservation. A proposal whose central formula
is the baseline a newer paper improves upon is not a new idea.

### (d) Return decomposition, already ported to CoT — RUDDER and RREDCoT

Arjona-Medina, Jose A., Michael Gillhofer, Michael Widrich, Thomas
Unterthiner, Johannes Brandstetter, and Sepp Hochreiter. "RUDDER:
Return Decomposition for Delayed Rewards." *NeurIPS 2019*,
arXiv:1806.07857. Reward redistribution that transforms a delayed
reward into immediate per-step rewards via return decomposition, so
that "the regression task identifies which state-action pairs
contribute to the return prediction and, therefore, receive a
redistributed reward." The general principle of diffusing a terminal
reward backwards to steps is seven years old.

Ielanskyi, Mykyta, Kajetan Schweighofer, Lukas Aichberger, and Sepp
Hochreiter. "RREDCoT: Segment-Level Reward Redistribution for
Reasoning Models." arXiv:2606.06475 (Jun 2026). RREDCoT "adapts the
RUDDER framework to the CoT generation MDP," assigning credit to
reasoning segments "by calculating the difference in expected future
utility between consecutive segments," using "the model itself to
approximate the optimal reward redistribution without additional
generation," and improves over standard GRPO on long-context reasoning
(Numina-CoT, 25k-token generations). The return-decomposition half of
R2-8, already ported to exactly the CoT/GRPO setting R2-8 proposes,
five months before the brainstorm. R2-8's only addition to RREDCoT is
using attention instead of the model's predictive distribution as the
credit weight — and that substitution is AttnSR (§2a).

### (e) No value function and no step labels are already solved — PRIME and OPPO

Cui, Ganqu, Lifan Yuan, Zefan Wang, et al. "Process Reinforcement
through Implicit Rewards (PRIME)." arXiv:2502.01456 (Feb 2025).
Dense token-level rewards derived from outcome labels alone via
implicit process rewards; "enables online PRM updates using only
policy rollouts and outcome labels," forgoing "the dedicated reward
model training phase." From Qwen2.5-Math-7B-Base, +15.1% average
across reasoning benchmarks. The "no step labels" half of R2-8's
claim, with a stronger result on math reasoning, published 21 months
earlier.

Li, Yu, Rui Miao, Tian Lan, and Zhengling Qi. "OPPO: Bayesian Value
Recursion for Token-Level Credit Assignment in LLM Reasoning."
arXiv:2605.21851 (May 2026). "A token-level advantage that requires
no learned value network and no additional rollouts," improving over
GRPO, DAPO and SDPO by up to +6.0 points on AMC'23 and +5.2 on
AIME'24, "with gains that widen monotonically with response length."
The "no learned value function" half of R2-8's claim, with the exact
long-chain signature R2-8 predicts (gains growing with length),
published six months earlier.

The premise that outcome-only GRPO gives early steps "the same (zero)
direct signal" is true and is the one honest observation in R2-8 —
GRPO does broadcast a single trajectory-level advantage to every token
(Shao et al., DeepSeekMath, arXiv:2402.03300, 2024). But that premise
is the shared motivation of ATTNPO, Li et al., FlowTracer, PRIME,
OPPO, RREDCoT and BoT-GRPO (arXiv:2610.09804, COLM 2026 workshop),
all of which fix it without a value function. A survey of the area
counts the scale of the crowd: "From Reasoning to Agentic: Credit
Assignment in Reinforcement Learning for Large Language Models,"
arXiv:2604.09459 (2026), synthesises 69 papers (56 core credit-
assignment methods) from January 2024 to July 2026. R2-8 would be
method 57, in the most crowded subfield of LLM RL.

### (f) The process-reward baseline — Lightman et al.

Lightman, Hunter, Vineet Kosaraju, Yura Burda, et al. "Let's Verify
Step by Step." arXiv:2305.20050 (2023). Process supervision beats
outcome supervision on MATH (78.2% vs 72.4% under best-of-N); PRM800K
supplies step labels. Math-Shepherd (Wang et al., arXiv:2312.08935,
2023) automates step labels by Monte-Carlo rollout. R2-8's own test
plan uses a PRM as the step-importance check — which concedes the
point: if a PRM can rate step importance well enough to *validate*
R2-8's credits, it can rate step importance well enough to *supply*
them, which is the existing method. And a 2026 controlled comparison
on the exact R2-8 setup (Qwen2.5, GRPO, GSM8K) found process-only
supervision at 63.73% vs outcome-only at 53.75% ("Reward Granularity
in RLVR," arXiv:2607.02869) — the dense-signal gain R2-8 hopes for
is already demonstrated by the baseline it is defined against.

## 3. A trivial / established baseline can do the same

Four separate established routes cover R2-8's claimed effects, any one
of which is the correct baseline and all of which are cheaper to run
than building R2-8:

1. **AttnSR itself (Wu et al., Nov 2026)** — the identical mechanism,
   same model (Qwen2.5-7B-Instruct), open code. Porting it from
   ALFWorld to MATH-500 is a dataset swap, not a research contribution.
   Any result R2-8 could show on math, AttnSR's code shows first.
2. **ATTNPO (Nie et al., ACL 2026)** — outcome advantage scaled
   stepwise by attention scores, no value function, no labels, 9
   benchmarks improved. This is R2-8 with head selection; it is the
   drop-in GRPO/RLVR baseline.
3. **PRIME (Cui et al., 2025) / OPPO (Li et al., 2026)** — dense
   per-token credit from outcome labels only, no value network, no
   step labels, +15.1% average (PRIME) and up to +6.0 points on
   AMC'23 (OPPO), with OPPO's gains widening with response length —
   the exact signature R2-8 predicts as its distinctive evidence.
4. **A trained PRM (Lightman et al. 2023; Math-Shepherd 2023)** —
   per-step rewards from a model trained on step labels. It costs a
   reward model, which R2-8 avoids, but it is the established dense
   baseline and the method R2-8's own evaluation uses as ground truth
   for step importance.

The one signature no baseline can trivially fake — per-step credit
correlating with PRM-rated importance — is also not actually delivered
by the mechanism. Attention correlates with PRM importance only
insofar as later steps attend to important earlier steps; attention
also tracks recency, repetition, formatting tokens and positional
bias, which is precisely why FlowTracer conditions on the answer and
enforces flow conservation instead of using raw attention. R2-8's
"credited exactly to the extent later steps actually used it" is
rhetoric about a heuristic its own nearest neighbour disclaims as
non-causal (§2a). The correlation prediction is an empirical hope,
not a consequence of the construction — and if it held, it would
validate AttnSR, not R2-8.

## 4. What is genuinely good (and why it still fails)

The diagnosis is correct and well-stated: outcome-only GRPO really
does broadcast one advantage to every token, and long-horizon credit
assignment really is the bottleneck for multi-step reasoning. The test
plan is also sound: public datasets (MATH-500, GSM8K), an open model
(Qwen2.5-7B-Instruct), a named baseline (outcome-only RLVR), a
long-vs-short chain split that gives a falsifiable crossover, and a
PRM-based step-importance check. Credit where due: this is a
well-posed experiment, and the discovery agent was honest in flagging
it as not searched in depth rather than claiming novelty it had not
checked.

It fails because the experiment has already been run, three times over,
in the last year — by AttnSR (the exact mechanism, same model,
November 2026), by ATTNPO (the same mechanism peer-reviewed at ACL
2026), and by Li et al. (the same credit weight as a named metric,
ICML 2026) — and because the field's most recent word on the
mechanism (FlowTracer, June 2026) is that R2-8's naive raw-attention
formula is the biased baseline to improve upon, not the fix. A
well-posed test of a published principle is replication, not a
fundamental idea. Nothing here should be built: the correct next step
for the credit-assignment problem, on this evidence, is the FlowTracer
direction (how to correct attention's biases rather than trust it
raw) or the RREDCoT direction (return decomposition with the model's
own value estimates), not a fourth re-implementation of
attention-proportional credit.

## 5. Scoring rationale

- **(1) Mechanism novelty — 4/20.** The single-sentence mechanism
  reads as one idea, but it is attention weights + backward reward
  propagation + per-step loss + step segmentation, each published
  (§1), and the assembled mechanism is AttnSR (§2a). The only
  residue is the domain port (agents → math) and the loss-form
  relabelling (intermediate reward → auxiliary loss). Minimal
  partial credit for the clean statement of the idea.
- **(2) No prior art — 2/20.** AttnSR is an exact hit on the same
  model, published 24 days before the brainstorm; ATTNPO, Li et al.
  and FlowTracer are independent near-exact hits in 2025–2026;
  RREDCoT covers the return-decomposition half in the CoT/GRPO
  setting. The only gap is the exact (domain, optimiser) pair,
  which is not a novelty gap.
- **(3) Cannot be done by a trivial baseline — 3/20.** AttnSR's open
  code, ATTNPO, PRIME and OPPO each deliver per-step credit with no
  value function and no step labels, and a trained PRM delivers it
  with labels. Every claimed effect is already available off the
  shelf; the "exactly to the extent used" claim is disclaimed as
  non-causal by AttnSR itself.
- **(4) Testable on public data — 17/20.** MATH-500, GSM8K,
  Qwen2.5-7B-Instruct, outcome-only RLVR baseline — all public,
  fully specified, cheap to run. Loses 3 points because the
  distinctive prediction (credit correlates with PRM importance) is
  confounded: the PRM is simultaneously the evaluation check and
  the existing baseline that produces the same ranking, so a
  positive result would not distinguish R2-8 from its own
  baselines.
- **(5) Falsifiable — 14/20.** The long-chain gain / short-chain
  no-gain crossover is a real, testable prediction. Loses 6 points
  because (i) "no gain on short chains" is a weak prediction any
  per-step method satisfies, (ii) the credit–PRM correlation is
  ambiguous evidence (§3), and (iii) falsifying R2-8's predictions
  would not distinguish it from AttnSR, which makes the same
  predictions — so the test cannot kill the idea, only replicate a
  published one.

**Total: 40/100 — KILL.** The lowest score of the round-2 reviews so
far, and the clearest kill: the idea was published before it was
proposed. Do not build, do not reword, do not re-propose the
attention-diffusion variant in another domain. The credit-assignment
failure is real; this mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be:
outcome-only GRPO (Shao et al. 2024) as the control; AttnSR's
published code (Wu et al., arXiv:2611.07932) run on MATH-500/GSM8K
as the identical-mechanism baseline; ATTNPO (Nie et al., ACL 2026)
as the attention-scaled-advantage baseline; and PRIME (Cui et al.
2025) as the dense-reward baseline. Pre-registered conjunctive kill
threshold: R2-8 must beat outcome-only GRPO by ≥ 3 points on the
8+-step MATH-500 slice, beat AttnSR-on-math by ≥ 2 points on the
same slice, and show no gain on the 1–2-step slice — all three, or
KILL. On the published evidence AttnSR already clears the first
two bars in its own domain, so the threshold was unreachable in
principle: the experiment could only have shown that a published
method also works on math.

## 7. Next most reviewable candidate (one paragraph, unscored)

Of the remaining round-2 candidates, R2-1 CountCell still looks most
reviewable next — the previous review reached the same conclusion:
its failure is documented quantitatively (abrupt counting collapse at
a median of 50 items, no gain from scale or data), no explicit counter
register was found in the quick check, and its flat-accuracy-as-length-
grows prediction is sharp — but the review must weigh Garcia
(arXiv:2605.03258, 2026), which shows counts are already linearly
decodable at R² > 0.99 from intermediate layers and frames the failure
as a readout bottleneck fixable by LoRA, against the register claim,
and must test whether scratchpad enumeration — the text version of the
same idea — already achieves the flat curve.

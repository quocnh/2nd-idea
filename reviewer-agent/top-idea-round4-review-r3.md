# Adversarial review — round 4 candidate: Marginal-Path Likelihood (R4-4)

Date: 2026-12-01
Agent: reviewer-agent (round 4), coordinator acting sequentially.
Scope: R4-4 ONLY (third review in round 4; R4-1 scored 52/100 and
R4-3 scored 46/100, both below the 80 bar, so reviewing continues
per the task order — and stops here, since the top three are now all
reviewed and none passed). Sources reviewed:
`discovery-agent/candidates-round4.md`, section R4-4;
`implementation-agent/top-idea-round4.md`, §3 (build/eval plan);
`reviewer-agent/top-idea-round4-review.md` (R4-1) and
`top-idea-round4-review-r2.md` (R4-3, for the standard applied).
Prior-art search: web/arXiv, 2026-12-01, six queries — marginal
likelihood over reasoning paths / latent chain-of-thought / ELBO /
IWAE; Variational Reasoning for Language Models; JEPO / LaTRO;
self-consistency marginalisation. This is a real literature search,
not a re-read of the discovery agent's quick check — which named
the ICLR 2026 paper, JEPO, and LaTRO honestly and claimed no score.

## Verdict: KILL — 43 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 17 |
| 5 | Falsifiable | 14 |
| **Total** | | **43 / 100** |

Pass requires ≥ 80. This is not close, and it is the lowest of the
round-4 top three (R4-1 52, R4-3 46). R4-4 is killed by a direct hit:
the objective it states is the objective of a published ICLR 2026
paper, with the variational machinery included — and the plain
marginal statement, without that machinery, is not even trainable
as stated.

## What R4-4 actually is

Instead of CE on one gold reasoning chain, train to maximise the
marginal likelihood of the correct final answer,
log Σ_z p(answer | question, z) · p(z | question), summed over the
model's own sampled reasoning paths z that reach the correct answer
— no single gold path is ever imitated. Test: Qwen2.5-7B-Instruct,
LoRA r=16; GSM8K + MATH-500; baselines single-path SFT, GRPO
outcome-only RL, self-consistency majority vote at test time.

The claim rests entirely on the objective: the *quantity* (the
marginal probability of the correct answer over latent reasoning
paths) is the paper's whole content. There is no architecture, no
decoding change, and no new data — only the loss. This review judges
that quantity to be published, in the same form, with the same
derivation, and with stronger results than R4-4's plan could claim.

## 1. It is the published objective, not a new one

1. **"Variational Reasoning for Language Models" (ICLR 2026).**
   "This paper treats the 'Chain-of-Thought' (CoT) as a latent
   variable and 'correct answer' as an observation, deriving a
   training objective from ELBO using variational inference. It
   introduces a variational posterior with an 'answer hint' to
   sample CoT trajectories more likely to be correct. The model is
   updated using the IWAE multi-trajectory tight bound with
   accuracy-based weights, while the posterior is updated using
   forward-KL to prevent collapse. The authors further prove that
   RFT and GRPO are [special cases]." And: "The true objective
   should be maximizing the probability of being correct after
   marginalizing over all possible reasoning paths:
   P_θ(Y_x|x) = Σ_z π_θ(y∈Y_x|x,z)π_θ(z|x). … The log-likelihood
   of the probability of being correct, log P_θ(Y_x|x), is the
   final objective." That is R4-4's objective, written in the same
   notation, with the same latent variable (z = reasoning path),
   the same observation (correct answer), and the same training
   recipe (sample K trajectories, IWAE bound, accuracy weights).
   "The method consistently outperforms strong baselines across
   multiple scales of Qwen2.5/Qwen3" — on R4-4's own model family.
   R4-4's only move is to state the objective *without* the
   variational posterior — i.e. to state the intractable version
   and leave the tractable version to the published paper.
2. **JEPO and LaTRO — the same family, the same year.** "Tang et
   al. introduced JEPO (Jensen's Evidence lower bound for Policy
   Optimization), which leverages this exact latent variable
   formulation to train language models on long-form mathematical
   proofs where intermediate steps cannot be automatically
   verified. Similarly, Chen et al. developed LaTent Reasoning
   Optimization (LaTRO)" (variational-optimisation survey, 2026).
   Three independent papers in the same family, all treating CoT
   as a latent variable and optimising the marginal likelihood of
   the correct answer, all before this brainstorm. The objective
   is not unexploited; it is a subfield.
3. **Self-consistency already marginalises — at test time, for
   free.** Wang et al. (2022), "Self-Consistency Improves Chain of
   Thought Reasoning in Language Models" (arXiv:2203.11171):
   "sample a diverse set of reasoning paths … and return the
   majority-vote final answer (marginalize out the reasoning
   paths)" — GSM8K +17.9%, SVAMP +11.0%, AQuA +12.2%. The
   marginalisation R4-4 proposes as a *training* objective is the
   procedure self-consistency already performs as a *decoding*
   procedure, with no training at all. R4-4 must beat it (kill
   threshold 4 in the implementation plan) to justify training
   what decoding already does.

The reply that "the plain marginal statement is simpler than the
published ELBO version" does not save it — it inverts the burden.
The ELBO/IWAE machinery exists precisely because the plain marginal
Σ_z is intractable ("Evaluating this sum directly is computationally
intractable because the space of all possible text sequences z is
exponentially large"). A proposal that states the intractable
objective and omits the machinery that makes it trainable has not
proposed a simpler mechanism; it has proposed an untrainable one.
The trainable version is the published one. There is no version of
R4-4 that is both trainable and unpublished.

## 2. Closest prior art (full citations)

### (a) The objective, with the derivation — Variational Reasoning (ICLR 2026)

"Variational Reasoning for Language Models" (ICLR 2026). "To enable
Large Language Models (LLMs) to learn reasoning, two mainstream paths
exist: Supervised Fine-Tuning (SFT) directly mimicking long CoTs
curated by humans/teachers, and Reinforcement Learning (RL, e.g.,
GRPO) using verifiable rewards (correctness) to optimize the policy…
The true objective should be maximizing the probability of being
correct after marginalizing over all possible reasoning paths…
By introducing a variational posterior to approximate the true
posterior of 'how to think given a correct answer,' the intractable
marginalization is replaced with a computable lower bound." The paper
further "prove[s] that RFT and GRPO are [special cases]" of the
framework — which means R4-4's two named baselines (single-path SFT
is RFT's base; GRPO) are already inside the published framework, and
a win over them would be a win *within* that framework, not over it.

### (b) The same formulation, twice more — JEPO and LaTRO

JEPO (Tang et al., Jensen's ELBO for Policy Optimization): the latent-
variable formulation applied to long-form mathematical proofs where
intermediate steps cannot be verified. LaTRO (Chen et al., Latent
Reasoning Optimization): the same formulation, "showing that models
achieve hi[gher performance]" (variational-optimisation survey, 2026).
Both are cited in the same survey that unifies the family ("By
optimizing the ELBO, the system balances two forces: the
reconstruction term … [and] the regularization term (KL)"), which
treats the marginal-likelihood objective as the shared starting
point of the family, not as an open problem.

### (c) The marginalisation, at test time — self-consistency (Wang et al., 2022)

Wang et al., "Self-Consistency Improves Chain of Thought Reasoning
in Language Models" (arXiv:2203.11171, 2022). "Replace greedy
chain-of-thought decoding with sample-many-paths-then-majority-vote;
large, training-free reasoning gains." The tutorial summary is
explicit: "Self-consistency replaces the greedy path with a
'sample-and-marginalize' procedure: sample several reasoning paths,
then take the majority vote … marginalizing over the (latent)
reasoning paths." Four years before this brainstorm, on R4-4's own
dataset (GSM8K), the marginalisation was published — as decoding.

## 3. A trivial / established baseline can do the same

1. **Self-consistency (K=8) at test time** — the proposal's own named
   baseline (c), training-free, on the same datasets, with +17.9
   points on GSM8K in the original paper. R4-4's kill threshold (4)
   requires beating it by ≥ +1.0 pp; the published variational
   method is the one that would have to do the beating, and it is
   already published.
2. **GRPO outcome-only RL** — the proposal's own named baseline (b),
   and, per the ICLR 2026 paper's proof, a special case of the
   marginal-likelihood framework. A win over GRPO is a win inside
   the published framework.
3. **RFT / STaR** — the proposal's own named baseline family (a),
   and, per the same proof, also a special case. Single-path SFT
   on gold traces is the base case the framework generalises.
4. **The published variational method itself** — the strongest
   baseline, and the one the implementation plan names as the
   comparison that would kill R4-4 if it fails ("If (1) fails
   against the published variational-reasoning method specifically,
   the plain marginal version adds nothing"). There is no baseline
   set on which R4-4 can win that the published method does not
   already occupy.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct: imitating one gold path bets everything on
that path, and the answer's total probability over all paths is the
right quantity to maximise. The test plan is sound (the multi-path
vs unique-path split is the right split, the self-consistency
baseline is the right control, and the discovery agent named the
ICLR 2026 paper, JEPO, and LaTRO honestly). Credit where due: the
discovery agent ranked this third *only* for its simplicity and
flagged the direct hit in the discovery file itself, rather than
burying it.

It still fails, for three mechanism problems:

**(i) The objective is published, with the derivation and the
results.** §1: the ICLR 2026 paper states R4-4's objective in the
same notation, derives it from the ELBO, and reports wins on
Qwen2.5/Qwen3. JEPO and LaTRO are the same formulation twice more.

**(ii) The plain version is intractable; the trainable version is
the published version.** The sum over all reasoning paths z is
exponential; the ELBO/IWAE + variational posterior is what makes
it trainable. R4-4's "simplicity" is the omission of the machinery
that makes the idea work — and that machinery is a second trained
network (the posterior), which makes the proposal a two-network
combination, which the brief excludes. There is no trainable,
single-mechanism, unpublished version of this objective.

**(iii) The baselines are special cases of the published framework.**
The ICLR 2026 paper proves RFT and GRPO are special cases of the
marginal-likelihood framework. R4-4's baselines are therefore not
independent controls against which a new mechanism can win; they
are points inside the published framework's space. A win over them
would be a hyperparameter win inside that framework, not a new
mechanism.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** The plain marginal statement
  has no *simpler* published match, which earns partial credit
  above R2-9's 4 and R2-8's 4. But the objective, the notation,
  the derivation, and the results are the ICLR 2026 paper's, and
  the trainable version requires the published machinery. Below
  R4-3 (6) and R4-1 (7).
- **(2) No prior art — 4/20.** The ICLR 2026 paper is a direct hit
  on the objective, in the same notation, on the same model
  family, with JEPO and LaTRO as independent corroboration. The
  gap is the omission of the variational posterior — which is
  what makes the objective trainable. Below R4-3 (5).
- **(3) Cannot be done by a trivial baseline — 3/20.** Self-
  consistency marginalises at test time for free (+17.9 on GSM8K,
  2022); GRPO and RFT are proved special cases of the published
  framework; the published variational method occupies every
  baseline set. Below R4-3 (4).
- **(4) Testable on public data — 17/20.** GSM8K, MATH-500, MMLU,
  Qwen2.5-7B-Instruct — all public, the multi-path split is the
  right split, and the self-consistency baseline is the right
  control. Loses 3 points because the plan's trainable version
  requires a second LoRA (the variational posterior) whose
  parameter count and training are not costed, and because the
  "plain marginal" version in the discovery file is intractable
  as stated.
- **(5) Falsifiable — 14/20.** The multi-path vs unique-path
  crossover and the path-diversity signature are real and
  measurable. Loses 6 points because passing them would not
  distinguish R4-4 from the published variational method (same
  crossover, same diversity gain) or from self-consistency (same
  marginalisation), and because the baselines are special cases of
  the published framework.

**Total: 43/100 — KILL.** Lowest of the round-4 top three (R4-1 52,
R4-3 46). Do not build, do not reword, do not re-propose marginal-
path likelihood without the variational machinery — and with the
machinery it is the ICLR 2026 paper.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct greedy as the control; **single-path SFT on
gold traces**; **GRPO outcome-only RL**; **self-consistency
majority vote at test time (K=8)**; and **the published variational-
reasoning method itself** (ICLR 2026, ELBO/IWAE + variational
posterior) as the same-objective baseline. All comparisons on GSM8K
test (1,319) + MATH-500, with MMLU and path diversity reported
alongside.

Pre-registered conjunctive kill threshold — all five, or KILL (as in
the implementation plan):

1. **≥ +2.0 pp** exact-match over the best baseline overall;
2. **≥ +4.0 pp** over the best baseline on the multi-path slice,
   AND ≤ +0.5 pp on the unique-path slice;
3. **Path diversity rises** (mean distinct correct paths per
   question ≥ 1.5× single-path SFT) without accuracy loss;
4. **Beats test-time self-consistency (K=8) by ≥ +1.0 pp**;
5. **No drop on MMLU** (≤ 1.0 point).

On the published evidence this threshold was unreachable in principle
for the accuracy bars against the published variational method: that
method already optimises this objective, with the machinery that
makes it trainable, on the same model family, and reports wins over
the same baselines — so a plain-marginal variant would have to beat
the published method on the published method's own objective, without
the published method's machinery.

## 7. Round 4 reviewing stops here

Per the task instruction, reviewing stopped at the top three: no
candidate scored ≥ 80, so there was no winner to stop at, and the
remaining seven survivors were not reviewed. The next step is the
verification-agent review list for round 4.

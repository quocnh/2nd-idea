# Adversarial review — round 3 candidate: Koopman Rollout Planning (R3-1)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-1 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-1;
`discovery-agent/top-idea-round3.md` (R3-1 detail);
`implementation-agent/top-idea-round3.md`, §1 (build/eval plan);
`verification-agent/review-list.md` and `verification-agent/review-list-round2.md`
(scoring rubric and prior reviews — same 5×20=100 rubric, bar ≥ 80).
Prior-art search: web/arXiv, 2026-12-01, nine queries — Koopman operator
transformer hidden-state dynamics; Koopman autoregressive next-token
temporal rollout; latent-space planning / world-model LLM lookahead;
Koopman world models; composition operators linearising LLM semantics;
latent-dimension scaling in Koopman autoencoders; DeepKoopFormer;
spectral world models; RAP / JEPA / SALT latent planning. This is a real
literature search, not a re-read of the discovery agent's quick check —
which, to its credit, named the probe paper and the video world model
honestly and claimed no score.

## Verdict: KILL — 50 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 7 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 5 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 15 |
| **Total** | | **50 / 100** |

Pass requires ≥ 80. This is not close. It ties R2-3 (50) as the best
round-3 score so far and sits below R2-2 (54), R2-5 (52) and R2-1 (51) —
the same 50–54 band every round's best candidate has landed in. Where
R2-3 was killed because its "causal use, not mere decodability"
distinction had already been crossed, R3-1 is killed a new way, and it
is the failure mode the discovery file itself predicted for the round:
the construction is published in another domain (video world models),
the function is published for LLMs (latent planning), and the one thing
left — the axis (token-time instead of layer-depth) and the domain
(text instead of video) — is a port, not a new mechanism.

## What R3-1 actually is

Learn an observable map φ and a linear operator K on the frozen LLM's
top-layer hidden states such that φ(h_{t+1}) = K φ(h_t) across decoding
steps, then score candidate continuations by rolling K forward k steps
in closed form (matrix powers) and reading the predicted hidden states
through the LM head — planning k tokens ahead with one matrix power
instead of k autoregressive forward passes. Test: Qwen2.5-7B-Instruct,
frozen; GSM8K + MATH-500 + Blocksworld; baselines greedy, beam-4, MCTS
at matched FLOPs.

The claim rests entirely on two words: *linear* and *closed-form*.
The planning function is admitted to be published (beam search, MCTS,
RAP); the linear-dynamics idea is admitted to be Koopman theory's
standard construction. What is claimed as new is the conjunction:
a Koopman lift of an LLM's temporal hidden-state dynamics, used for
decoding-time planning. This review judges that conjunction to be a
port of a published construction to a new domain and a new axis — for
the same reason the R2-9 review judged a narrative narrowing to be a
port and the R2-6 review judged a single-slot Coconut to be a parameter
choice. The difference here is that the port is from a *different
field's* construction (video world models) onto an LLM function
(latent planning) that is itself already published.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **A learned Koopman lift + linear operator for multi-step rollout**
   — the Koopman World Model (§2a): lift observations into a Koopman
   embedding, advance with (unitary) linear transition matrices, roll
   out in closed form, with the linear-error-accumulation guarantee
   proved as a theorem. KOROL (§2b) does the same for manipulation.
   DeepKoopFormer (2026) and Forootani & Iervolino (2026) put
   learnable Koopman operators inside transformers.
2. **Latent-space planning for LLM reasoning** — RAP (Hao et al. 2023,
   §2c): the LLM repurposed as a world model, MCTS planning over
   reasoning steps; JEPA / LAGO / SALT (§2d): learned latent dynamics
   (including *state-affine* transitions, i.e. linear in the state)
   rolled out recursively for planning.
3. **Koopman analysis of LLM hidden states** — Kayal & Dashti (2026,
   §2e): a linear Koopman operator fit to LLM hidden-state dynamics,
   plus the "composition operators" paper (Aug 2026) linearising LLM
   semantic transformations.

What remains that is arguably new is the conjunction: ingredient 1's
operator, applied to ingredient 2's task, on ingredient 3's object,
along the token-time axis rather than the layer-depth axis. The brief
is explicit: "A combination claim (A+B+C) does not count even if that
exact triple is unpublished." And here the triple is barely unpublished
in substance: KWM is ingredients 1+2 in video; RAP is ingredient 2
with a nonlinear dynamics model; Kayal & Dashti is ingredient 3 as
analysis. The "token-time" axis is the only element no cited paper
states for an LLM — and §4(i) shows it is not a mechanism difference
but a change of index: the Koopman operator is agnostic to what the
discrete index is (depth, time, or action step), and fitting it along
tokens instead of layers is the same estimation procedure on a
different slice of the same trajectory data.

There is a further dilemma, parallel to the ones the R2-4 review found
(inference-time vs trained) and the R2-7 review found (gate vs filter).
As specified, the planner scores candidates by a value head v(z)
trained to predict "this rollout reaches a correct final answer" —
because the rolled-out distributions alone do not say which candidate
is correct. There are only two ways that value head does work:
(i) it is a learned value function over latent states, in which case
the system is a Dreamer-style model-based RL planner (learned
dynamics + learned value), and the only novelty is that the dynamics
model is linear rather than nonlinear — a restriction of a published
family, not a new primitive; or (ii) the rolled-out LM-head
distributions themselves are the score, in which case the planner is
scoring candidates by the model's own one-step distribution k steps
out, which is what beam search already computes by actually running
the model — and the linear rollout is an *approximation* to beam
search, strictly weaker than the thing it replaces, because K^k φ(h)
is an approximation to the true h_{t+k} while beam search computes
the true h_{t+k}. Either way the mechanism collapses into an existing
category: a restricted model-based planner, or an approximate beam
search. It cannot have it both ways.

## 2. Closest prior art (full citations)

### (a) The construction, for planning, with the theorem — Koopman World Model

"Spectral World Models: Provably Consistent Long-Horizon Video
Generation via Koopman Operator Decomposition" (OpenReview, 2026).
"Leveraging Koopman operator theory, we show that every
action-conditioned nonlinear dynamical system admits an equivalent
linear representation in a lifted function space, in which errors
accumulate only linearly with the prediction horizon. We formalise
this insight into the Koopman World Model (KWM), an end-to-end video
generation architecture comprising a ViT-based encoder that lifts
pixel observations into a Koopman embedding, a set of unitary
action-conditioned transition matrices parameterised via the matrix
exponential, and a video decoder. We prove rigorously that (i) the
T-step prediction error of KWM is O(T) versus the O(L^T) of nonlinear
baselines; (ii) the effective memory horizon of KWM grows
proportionally to the budget δ/ε, versus logarithmically for prior
art; (iii) long-horizon rollouts can be computed in O(log T) parallel
time via the prefix-product algorithm."

This is R3-1's construction — lift, linear operator, closed-form
rollout, linear error accumulation, O(log T) parallel rollout — with
the theorem R3-1's proposal cites as its guarantee, already proved,
and used for planning (the model is a *world model* for manipulation
and navigation tasks). The differences are the domain (video pixels
vs text hidden states) and the action conditioning (action-conditioned
matrices vs a single K, since decoding has no external action — the
candidate token *is* the action, which R3-1 handles by branching over
top-8 tokens, i.e. by exactly the action-conditioning KWM already
has). A change of observation space is a change of encoder, not of
mechanism. Note also that KWM's unitary constraint is the stability
guarantee R3-1 re-derives via its orthogonal parameterisation — the
same construction, down to the parameterisation family.

### (b) The same construction, for control — KOROL and DeepKoopFormer

Chen et al., "KOROL: Learning Visualizable Object Feature with
Koopman Operator Rollout for Manipulation" (arXiv:2407.00548, CoRL
2024). "We construct a Koopman operator using object features
predicted by a feature extractor and utilize it to auto-regressively
advance system states" — Koopman rollout for planning/control, with
the features learned jointly with the operator, as R3-1 proposes for
φ. Forootani, Khosravi & Barati, "DeepKoopFormer" (npj Artif. Intell.
2026): a Koopman-enhanced transformer in which "a carefully designed
middle layer … advances the internal state using a simple linear
transformation in a hidden space", with Lyapunov regularisation for
stability — a Koopman operator *inside* a transformer, trained
jointly. Forootani & Iervolino (arXiv:2602.02592, 2026) generalise
this to four learnable Koopman parameterisations for transformers.
The Koopman-inside-a-transformer construction is published in general
form; R3-1's version is that construction with the operator placed on
the *temporal* (decoding) axis rather than inside the layer stack.

### (c) The function, for LLMs — RAP and the latent-planning family

Hao et al., "Reasoning with Language Model is Planning with World
Model" (arXiv:2305.14992, 2023). RAP "repurposes the LLM as both a
world model and a reasoning agent, and incorporates a principled
planning algorithm (based on Monte Carlo Tree Search) for strategic
exploration in the vast reasoning space", applied to plan generation,
math reasoning (GSM8K — R3-1's own dataset), and logical inference,
surpassing CoT baselines. This is R3-1's function — deliberate
planning over reasoning steps by simulating futures — on R3-1's
dataset, published three years ago. The difference is the dynamics
model: RAP's world model is the LLM itself (nonlinear, expensive);
R3-1's is a linear operator (cheap). But "cheaper dynamics model" is
an efficiency claim, not a mechanism claim — and the cheapness is
bought by approximation (§1(ii)): the linear rollout approximates the
true future hidden state, while RAP computes it.

The same function with a *linear* dynamics model is also published:
Zhang et al., "Beyond One-Step Accuracy: State-Affine Latent
Transition for Reliable Visual Planning" (arXiv:2609.33595, Sep 2026).
SALT is "an action-conditioned state-affine dynamics model in which
the action modulates both the state transformation and the additive
update" — a transition that is *affine (linear) in the latent state*,
trained with "recursive multi-step rollout supervision", improving
closed-loop planning success by 10 points on average. A state-affine
transition is a Koopman operator with an action-dependent term and a
bias; SALT is the linear-latent-dynamics planner, in the same
planning literature, two months before this brainstorm. JEPA (LeCun
2022) and LAGO (arXiv:2606.20627) complete the family: plan in latent
space by imagining outcomes of candidate actions with a learned
predictor. R3-1's planner is a JEPA/SALT planner whose predictor is
constrained to be linear and whose latent space is a Koopman lift —
a restriction of a published family, not a new primitive.

### (d) Koopman on LLMs, and the finding that undermines the premise — Kayal & Dashti

Kayal & Dashti, "Decoding Transformer Dynamics via Koopman Subspaces"
(arXiv:2611.29113, 2026). "We apply Koopman operator theory and
Dynamic Mode Decomposition (DMD) to characterise how large language
models (LLMs) process different input topics. Treating the
layer-to-layer evolution of hidden states as a dynamical system, we
fit a linear Koopman operator… the depth map is near-linear: a single
linear operator predicts each next-layer state to within approx. 18%
relative error (interior variance explained approx. 0.99)… consistent
across seven base models (Qwen2.5 0.5–7B, Llama-3 1–8B)."

Two things in this paper cut against R3-1. First, Koopman operators
on LLM hidden states are published — the operator, the DMD fit, and
the spectral fingerprint are all in this paper; R3-1's only move is
from description to use, and from the depth axis to the time axis.
Second, and more damaging, the headline finding is that the LLM's
dynamics are *already* near-linear in the raw hidden state
(R² ≈ 0.99 per layer step). If the map h → h' is already linear to
within 18%, then a learned lift φ whose purpose is to *make* the
dynamics linear has almost nothing to do: K ≈ the identity-plus-small
correction in the raw coordinates, and the "Koopman" part of R3-1 is
a relabelling of a linear map the model already implements. The
discovery file itself flags this risk, honestly. The depth-vs-time
reply does not save it: the paper's result is about the map between
successive representations in a sequence the model computes
sequentially, and the token-time map is the same kind of object
(a learned transformation applied repeatedly); nothing in the paper
suggests the time axis is *more* nonlinear than the depth axis — and
the "composition operators" paper (Aug 2026, "Using Composition
Operators to Linearize LLM Semantic Transformations") applies the
same linearisation idea to LLM input→output transformations, i.e. to
the semantic map itself, which is closer to R3-1's time axis than to
Kayal & Dashti's depth axis.

### (e) The dynamics-model family, generally — Dreamer and Koopman autoencoders

Hafner et al., DreamerV3 (2023) and Hansen et al., TD-MPC2 (2024):
learned latent dynamics models + value functions for planning by
imagined rollouts — the general family R3-1 belongs to, with a
nonlinear dynamics model. "Understanding Latent-Dimension Scaling in
Dynamical-System Learning through Spectral Reliability"
(arXiv:2610.11866, 2026) trains Koopman autoencoders with
autoregressive rollout (latent-prediction and spectral-residual
losses) and studies rollout-error scaling — the training recipe
R3-1 proposes (multi-step latent prediction loss), published for
Koopman autoencoders on chaotic systems. R3-1's training loss is
that recipe applied to LLM hidden states.

## 3. A trivial / established baseline can do the same

Four separate established routes cover R3-1's claimed effects, on its
own named datasets:

1. **Beam search width 4** — the proposal's own named baseline, and
   the one that computes the *true* future hidden states rather than
   a linear approximation to them. Any planning gain R3-1 could show
   over greedy, beam search shows first, exactly, at the cost of more
   forward passes — and R3-1's cost claim (O(log k) matrix powers)
   ignores the value head v(z), the top-8 branching (8 forward steps
   per token), and the φ/K/ψ training, so the matched-FLOPs
   comparison in the implementation plan is the comparison that
   matters, and beam search is the favourite in it.
2. **MCTS / RAP (Hao et al., 2023)** — deliberate planning over
   reasoning steps with the LLM as world model, on GSM8K, published.
   The "gain grows with horizon k" prediction is RAP's behaviour,
   not a new signature.
3. **SALT / JEPA latent planning** — a learned latent dynamics model
   (state-affine, i.e. linear in the state) rolled out recursively
   for planning, with multi-step rollout supervision. This is R3-1's
   planner with the linearity made explicit and the lift left out —
   and SALT's result (higher one-step error, better closed-loop
   planning) is the result R3-1 predicts.
4. **The linear map itself (Kayal & Dashti)** — if the dynamics are
   already near-linear (R² ≈ 0.99), then a *linear* rollout in the raw
   hidden state, with no learned lift at all, is the trivial baseline
   that ties R3-1: fit a linear map h_{t+1} ≈ A h_t by least squares
   on rollout data and roll it out. The proposal's own §4(i) risk is
   that φ adds nothing; the honest reading is that the no-φ baseline
   is the first thing to test, and it is free.

The one signature no baseline can trivially fake — error growing
linearly in k with the slope set by ‖K‖ — is also KWM's published
theorem (O(T) vs O(L^T)), not a new prediction: passing it would show
the implementation is a Koopman model, not that the Koopman model is
new. And the spectral signature (eigenvalues inside the unit disc)
is the stability condition KWM, DeepKoopFormer, and every Koopman
paper impose by construction — true by parameterisation, not by
discovery.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: autoregressive generation
cannot look ahead without paying for forward passes, and a linear
dynamics model would make lookahead cheap — the Koopman guarantee
(linear error accumulation) is the right guarantee to want, and the
test plan is sound in its choice of datasets, model, and matched-FLOPs
baselines. Credit where due: the discovery agent named the probe
paper and the video world model honestly, claimed no score, and
flagged the near-linearity risk itself instead of hiding it. That
honesty is why R3-1 was worth the full review.

It still fails, for three mechanism problems — two are in the proposal
itself, one is in its premise:

**(i) The axis change is not a mechanism difference.** The Koopman
operator is defined for any discrete-time dynamical system; whether
the index is a layer, a token, or an action step changes the data
the operator is fit to, not the operator, the estimation procedure,
or the rollout. Kayal & Dashti fit it along depth; KWM fits it along
time (video frames); R3-1 fits it along tokens. Fitting the same
operator to a different slice of the same kind of trajectory data is
a change of application, and the R2-9 review's standard applies:
a narrowing judged a port. The proposal's own framing concedes this
— it describes K as "a linear operator", φ as "a small MLP", and the
rollout as "matrix powers", all of which are KWM's objects with
different nouns attached.

**(ii) The planner needs a value head, and the value head is the
mechanism doing the work.** The rolled-out distributions do not
themselves say which candidate is correct; the proposal therefore
trains v(z) to predict "this rollout reaches a correct final answer".
But v(z) is a learned value function over latent states — the
Dreamer/TD-MPC2 object — and once it exists, the dynamics model only
needs to be *good enough* for the value function to rank candidates.
A nonlinear dynamics model (RAP's LLM, JEPA's predictor) ranks at
least as well and is published; a linear one ranks worse in
proportion to its approximation error. The Koopman part is therefore
not load-bearing for the planning gain: any gain over greedy comes
from having a value function and a search, both published, and any
loss relative to beam search comes from the linear approximation.
The experiment as designed cannot attribute a win to Koopman
specifically, because the value head is a confound the plan does not
control for (there is no "same value head, nonlinear dynamics"
ablation in the kill threshold).

**(iii) The premise is contradicted by the closest paper's headline
finding.** Kayal & Dashti show the LLM's layer-to-layer map is
already near-linear (R² ≈ 0.99, ~18% relative error). The Koopman
lift exists to linearise a nonlinear map; if the map is already
linear, the lift is a solution in search of a problem. The proposal
replies that the probe is about depth, not time — but it offers no
evidence that the token-time map is *more* nonlinear than the depth
map, and the burden is on the proposal: the lift is the mechanism,
and the only evidence about LLM dynamics' linearity points the wrong
way. If the time map is also near-linear, then R3-1 reduces to
"fit a linear map to hidden-state transitions and roll it out" — the
trivial baseline of §3 route 4, which is free and needs no φ, no K,
and no training.

## 5. Scoring rationale

- **(1) Mechanism novelty — 7/20.** The conjunction (Koopman lift of
  LLM token-time dynamics + decoding-time planning) has no exact
  published match, which earns partial credit above R2-9's 4 and
  R2-8's 4 — both killed by exact hits. But each element is published
  (KWM's lift+rollout+theorem; RAP/JEPA/SALT's latent planning for
  LLMs; Kayal & Dashti's Koopman operator on LLM hidden states), and
  the axis change (depth → time) is a change of index, not of
  mechanism (§4(i)). Same band as R2-4 (7) and R2-3 (7), whose
  pairings also had no exact match; below R2-2 (8).
- **(2) No prior art — 5/20.** No single paper states "Koopman lift
  of an LLM's temporal hidden-state dynamics, used for decoding-time
  planning" — the honest finding of every search so far. But KWM is
  the same construction with the same theorem in video, SALT is a
  linear-latent-dynamics planner, RAP is latent planning for LLMs on
  GSM8K, and Kayal & Dashti apply Koopman to LLM hidden states. The
  gap is the exact (text, token-time, decoding) triple, which is not
  a novelty gap. Below R2-4 (6) and R2-2 (6), above R2-9 (2) and
  R2-8 (2).
- **(3) Cannot be done by a trivial baseline — 5/20.** Beam search
  computes the true future states R3-1 approximates; RAP/MCTS already
  plan on GSM8K; SALT/JEPA already plan with linear/affine latent
  dynamics; a least-squares linear map on raw hidden states (no lift)
  is the free baseline the near-linearity finding suggests. The only
  claimed advantage over beam search is cost, and the value head +
  top-8 branching undermine the cost claim. Same as R2-2 (5) and
  R2-5 (5), below R2-3 (6).
- **(4) Testable on public data — 18/20.** GSM8K, MATH-500,
  Blocksworld, Qwen2.5-7B-Instruct — all public and well specified,
  and the matched-FLOPs baselines are the right controls. Loses 2
  points because the "consequence distance" split is defined by an
  oracle (beam-8 vs greedy disagreement) rather than by a property of
  the problem, and because the value head's training is the
  load-bearing component (§4(ii)) yet is not isolated by any ablation
  in the kill threshold.
- **(5) Falsifiable — 15/20.** The horizon-crossover prediction and
  the linear-error signature are real and measurable, and the spectral
  signature is a genuine check on the construction. Loses 5 points
  because passing them would not distinguish R3-1 from RAP/MCTS
  (same crossover) or from KWM (same theorem), and because the
  spectral signature is true by parameterisation (eigenvalues are
  constrained inside the unit disc), not by discovery.

**Total: 50/100 — KILL.** Ties R2-3 (50) as the best round-3 score;
below R2-2 (54), R2-5 (52) and R2-1 (51); above R2-4 (47). Do not
build, do not reword, do not re-propose the Koopman-lift planner in
another domain: the construction is published for video world models
with the same theorem, latent planning for LLMs is published, the
operator on LLM hidden states is published, and the closest paper's
headline finding (the dynamics are already near-linear) points
against the premise. The lookahead failure is real; this mechanism
is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct greedy as the control; **beam search width 4**
as the exact-planning baseline; **MCTS / RAP-style planning** (Hao et
al., arXiv:2305.14992) as the latent-planning baseline; **SALT /
JEPA-style latent planning** (arXiv:2609.33595) as the
linear-dynamics baseline; and **a least-squares linear map on raw
hidden states (no lift φ)** as the no-Koopman reference. All
comparisons must use the *same* value head v(z) (or no value head)
for the Koopman and nonlinear-dynamics variants, so a win cannot be
attributed to the value function rather than to the linear operator,
and must be run at matched FLOPs per token including the top-8
branching cost.

Pre-registered conjunctive kill threshold — all four, or KILL (as in
the implementation plan):

1. **≥ +2.0 pp** exact-match over the best baseline overall on
   GSM8K + MATH-500;
2. **≥ +4.0 pp** over the best baseline on the long-consequence
   slice, AND ≤ +0.5 pp on the short (k = 1) slice;
3. **Koopman residual grows at most linearly in k**, not
   exponentially;
4. **No drop on MMLU** (≤ 1.0 point).

On the published evidence this threshold was unreachable in principle
for the accuracy bars: RAP already plans on GSM8K with the LLM as
world model, SALT already plans with linear latent dynamics, and beam
search already computes the true future states the linear rollout
only approximates — so a Koopman variant would have to beat methods
that already exploit the same planning information, with a strictly
weaker dynamics model. The experiment could only have shown that a
published construction also works when its operator is fit along the
token axis of a language model.

## 7. Next candidate to review

Per the task order, the next review is R3-2 Sparse-Coding Bottleneck
Layer (`reviewer-agent/top-idea-round3-review-r2.md`). Its
distinction — a jointly-trained sparse dictionary as the model's own
layer, rather than a post-hoc SAE probe — is real on paper, but the
review must weigh the Sparse Transformer (TopK-sparse MLP layers
trained from scratch), e2e-SAE (SAE features optimised for output
behaviour), and transcoders (sparse modules replacing MLPs), and
whether the bottleneck differs enough from R2-6's single-slot
register (killed at 40/100). If R3-2 is also killed, the remaining
candidate is R3-3 Shapley-Value KV Eviction, bracketed by CoKV
(Shapley over heads) and C5's killed leave-one-out KL eviction.

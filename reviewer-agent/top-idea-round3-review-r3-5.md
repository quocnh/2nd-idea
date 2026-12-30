# Adversarial review — round 3 candidate: Kelly Rollout Allocation (R3-5)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-5 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-5;
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10);
`discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
Channel 43/100 KILL);
`reviewer-agent/top-idea-round3-review.md` (R3-1, 50/100 KILL),
`reviewer-agent/top-idea-round3-review-r2.md` (R3-2, 43/100 KILL) and
`reviewer-agent/top-idea-round3-review-r3.md` (R3-3, 42/100 KILL —
same rubric, same standard);
`verification-agent/review-list.md` and
`verification-agent/review-list-round2.md` (rubric and prior reviews).
Prior-art search: web/arXiv, 2026-12-01, ten queries — Kelly criterion
+ LLM / rollout / search budget; TRACE unified rollout-budget
allocation; uncertainty-aware allocation / sibling dispersion;
Kelly criterion + multi-armed bandit / Thompson sampling; best-of-N
allocation / adaptive sampling by difficulty; MCTS-UCB rollout
budget allocation; "Kelly criterion" + reinforcement learning /
exploration; adaptive test-time compute allocation; Snell
compute-optimal test-time scaling; "log-optimal" / Kelly allocation
in sequential search / bandits. This is a real literature search, not
a re-read of the discovery agent's quick check — which, to its credit,
named TRACE, UAA and MCTS-UCB honestly, claimed no score, ranked
R3-5 fifth of eight, and stated the likely verdict itself: "a formula
swap is the likely verdict". This review confirms that verdict, and
finds it is worse than a formula swap: the formula optimises the
wrong objective for the task, and as specified it is not even Kelly.

## Verdict: KILL — 38 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 14 |
| 5 | Falsifiable | 11 |
| **Total** | | **38 / 100** |

Pass requires ≥ 80. This is not close. It sits below R2-10 (39),
R2-8 (40), R3-3 (42) and R3-2 (43) — the bottom band of the whole
brainstorm — and below every round's best (C3 58, R2-2 54, R3-1 50).
Where R3-1 was killed by a cross-domain port and R3-3 by being
bracketed from both sides, R3-5 is killed by the failure mode the
discovery file predicted for the whole round in its purest form: the
field's math, once written down for tokens, turns out to be something
LLMs already do — here, a monotone function of an estimated success
probability — and the optimality theorem the formula carries does not
survive the translation, because the objective it optimises
(long-run log-wealth growth over repeated multiplicative bets) is
not the objective of a one-shot search (maximise the probability
that at least one rollout finds a correct answer).

## What R3-5 actually is

In tree search / best-of-N reasoning, the rollout budget is
allocated across candidate prefixes by the Kelly fraction
f* = (bp − q)/b (Kelly, Bell Syst. Tech. J. 1956), computed from
each prefix's estimated probability p of leading to a correct answer
and the payoff odds b of exploring it — bet in proportion to edge
over odds, bet nothing with no edge, never bet the whole bankroll.
Test: MATH-500 + GSM8K, best-of-N / tree search with
Qwen2.5-7B-Instruct, frozen; baselines uniform allocation and
MCTS-UCB at matched total rollouts.

The claim rests entirely on one object: the formula f*. The search
problem is admitted to be the best-of-N / MCTS family; the success
probability p is admitted to be an estimate (by a process reward
model or equivalent — the proposal does not say which); the budget
is admitted to be a fixed total number of rollouts. What is claimed
as new is the allocation rule: Kelly fractions instead of uniform,
UCB, or uncertainty-driven shares. This review judges that rule to
be a re-parameterisation of the allocation family, for the same
reason the R3-4 quick check judged rational inattention to collapse
into softmax and the R3-3 review judged leave-one-out to be the
single-coalition special case of Shapley — with one difference that
makes R3-5 worse than either: the Kelly formula, unlike softmax or
Shapley, comes with an optimality theorem whose premises fail in
this setting, so the proposal is not only unoriginal, it is
misapplied. The three mechanism problems in §4 are, in order: the
objective is wrong (§4(i)), the formula as specified is not Kelly
(§4(ii)), and Kelly is a strictly less complete bandit rule than the
baseline it claims to replace (§4(iii)).

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **The Kelly criterion** — Kelly (1956): f* = (bp − q)/b, the
   fraction maximising long-run log-wealth growth. A 1956 formula,
   imported verbatim; nothing about it is modified for tokens.
2. **An estimated per-prefix success probability p** — the process
   reward model (Lightman et al., arXiv:2305.20050) and the
   conditional-success predictor TRACE itself trains (§2a): a
   learned estimate of whether a prefix leads to a correct answer.
   The proposal's p is this object, unnamed.
3. **Best-of-N / tree search with a fixed rollout budget** — Snell
   et al. (§2e), RAP (Hao et al., arXiv:2305.14992), MCTS/PUCT
   generally: sample or expand candidates under a budget and select
   by a verifier.

What remains that is arguably new is the conjunction: ingredient 1's
formula, fed ingredient 2's estimate, inside ingredient 3's search.
The brief is explicit: "A combination claim (A+B+C) does not count
even if that exact triple is unpublished." And here the triple is
barely unpublished in substance: TRACE (§2a) is ingredients 2+3
with a contrast objective instead of a log-wealth objective; UAA
(§2b) and UAB (§2c) are ingredients 2+3 with an uncertainty
objective; Snell et al. (§2e) is ingredient 3 with a
difficulty-adaptive allocation rule. The only element no cited paper
states for LLMs is the Kelly formula itself — and §4 shows the
formula, once its inputs are specified, is a monotone reweighting
of p, and its optimality claim does not transfer. The same standard
the R3-3 review applied (a change of player granularity is a change
of application) applies here with more force: a change of allocation
formula, with the same input and the same decision, is a change of
weighting, not of mechanism. The round-3 DROPPED list already
applied this standard inside the same family: D10 (prediction-market
/ LMSR aggregation of sampled chains) was dropped as a rewording of
weighted self-consistency, because "the price carries no information
the vote weights do not". Kelly is D10's sibling — a finance formula
as an allocation weight — and the same sentence kills it: the Kelly
fraction carries no information the estimated p does not.

## 2. Closest prior art (full citations)

### (a) The same decision, the same input, a published rule — TRACE

"TRACE: A Unified Rollout Budget Allocation Framework for Efficient
Agentic Reinforcement Learning" (Zou et al., arXiv:2606.11119,
submitted 9 Jun 2026, v2 23 Aug 2026). "We introduce Tree Rollout
Allocation for Contrastive Exploration (TRACE), a unified rollout
allocation framework that enhances reward contrast within a fixed
sampling budget. Technically, TRACE allocates rollout budget to both
prompt roots and intermediate prefixes that are most likely to yield
mixed terminal rewards. A shared generalizable predictor estimates
conditional success probability at these anchors from prefix
histories to guide this allocation." "Together, they can be unified
as scoring a candidate set and assigning rollout budget toward
prompts likely to produce contrastive outcome variation: a prompt
assigned zero rollouts is skipped, whereas a selected prompt assigned
a larger positive budget receives more independent root rollouts."
Empirically, +2.8 points on Qwen3-14B Multi-Hop QA over competitive
baselines at equal sampling cost.

This is R3-5's paper with a different objective: same decision
(how many rollouts does each prefix get, under a fixed total
budget), same input (an estimated conditional success probability
for each prefix), same tree-structured rollout setting, same
zero-budget-for-unpromising-anchors behaviour ("a prompt assigned
zero rollouts is skipped" is Kelly's "bet nothing with no edge",
stated in TRACE's own words). The differences are the objective
(mixed-reward contrast, for RLVR training signal, vs log-wealth
growth) and the formula. But the objective is the load-bearing
part of any allocation rule: an allocation rule *is* its objective
plus its estimator. TRACE's predictor is R3-5's p-estimator,
published; TRACE's allocation is a published allocation driven by
that estimate. R3-5's move is to keep the input and the decision
and swap the objective — and §4(i) shows the swapped-in objective
is the wrong one for the task.

### (b) The same decision, by uncertainty, twice over — UAA and UAB

"Uncertainty-Aware Budget Allocation for Efficient LLM Tree Search"
(Huang et al., arXiv:2610.22858, 16 Oct 2026). "We accordingly
propose Uncertainty-Aware Allocation (UAA), a training-free
framework that decouples value from uncertainty: values determine
which candidates are promising, while uncertainty, estimated from
sibling dispersion at no additional model cost, determines how many
merit expansion, via uncertainty-aware pruning and uncertainty-aware
budgeting. Across mathematical reasoning, logical reasoning, and
planning benchmarks, UAA reduces token usage by up to 90% and
latency by up to 9× at comparable accuracy, generalizing across
four tree search algorithms and both open- and closed-source LLMs."
The information-theoretic motivation treats "the per-step budget as
the Monte Carlo sample size for estimating a step's residual answer
entropy" and derives "a sufficient budget that shrinks with sibling
dispersion".

"Uncertainty-Aware Budget Allocation for Adaptive Test-Time
Reasoning" (Nguyen et al., arXiv:2605.26849, 2026). "We propose
Uncertainty-Aware Budget Allocation (UAB), a concave integer
optimization framework that reallocates a fixed sampling budget
using uncertainty estimated from the initial samples themselves.
In Phase-1, every question receives a small fixed number of
generations. Their answer disagreement, measured by vote entropy,
provides a difficulty signal… In Phase-2, the remaining budget is
allocated by a marginal-greedy algorithm that optimally solves a
concave coverage-maximization surrogate, concentrating samples on
questions whose initial answers disagree… UAB improves average
accuracy by +2.3% over uniform allocation, and achieves gains of up
to +5.5% on individual benchmarks."

Two different papers, near-identical names, same family: budget
allocation in tree search / test-time sampling, driven by an
uncertainty or value signal, with a derived sufficient-budget rule
(UAA) or an exactly-solved concave surrogate (UAB). Note what UAB
does that R3-5 does not: it *derives* its allocation from the
objective it actually cares about (coverage maximisation under a
fixed budget) and solves that optimisation exactly by marginal
greedy. R3-5 does the opposite: it imports an optimisation (Kelly)
derived for a different objective and never derives anything for
its own. The family is occupied at both levels — tree-search
budgeting (UAA) and cross-question sampling budgeting (UAB) — and
both publish the accuracy gains over uniform allocation that R3-5
predicts as its signature.

### (c) The allocation problem, stated generally — Snell et al.

"Scaling LLM Test-Time Compute Optimally can be More Effective than
Scaling Model Parameters" (Snell et al., arXiv:2408.03314, Aug
2024). The paper studies "if an LLM is allowed to use a fixed but
non-trivial amount of inference-time compute, how much can it
improve its performance on a challenging prompt?", analyses search
against process reward models (best-of-N, beam search, lookahead)
and sequential revisions, and finds "the effectiveness of different
approaches to scaling test-time compute critically varies depending
on the difficulty of the prompt", motivating "a 'compute-optimal'
scaling strategy, which acts to most effectively allocate test-time
compute adaptively per prompt", improving "the efficiency of
test-time compute scaling by more than 4× compared to a best-of-N
baseline". This is the general allocation problem R3-5 belongs to,
stated and solved (by per-difficulty strategy selection) two years
ago, on MATH — R3-5's own dataset family. R3-5's "distinct
prediction" (beat uniform/UCB where edge is skewed, tie where it
is uniform) is Snell's difficulty-dependence, restated: allocation
helps exactly where prompts/prefixes differ in difficulty, and
cannot help where they do not. A prediction shared with the 2024
canonical paper is not a new signature.

### (d) The bandit baseline Kelly claims to replace — MCTS/UCB, PUCT, Thompson sampling

MCTS for LLM reasoning (RAP, Hao et al., arXiv:2305.14992, 2023)
selects nodes by UCB/PUCT: Q(s,a) + c·P(s,a)·√(ΣN)/(1+N(s,a)),
where the second term is an exploration bonus that grows with
total visits and shrinks with visits to that child. Thompson
sampling (Thompson 1933) and UCB1 (Auer et al. 2002) are the
standard bandit rules for exactly this problem — allocate pulls
across arms with unknown success probabilities — and both exist
precisely because p is *unknown* and must be learned from pulls.
Kelly assumes p is *known*. §4(iii) shows this is not a detail:
it makes Kelly a strictly less complete rule than the baseline.
Relatedly, "Multi-Armed Sequential Hypothesis Testing by Betting"
(Sandoval, Waudby-Smith & Jordan, arXiv:2603.17925, Jun 2026)
generalises "log-optimality… in the sense of Kelly [1956]" to the
multi-arm setting — and the device it actually uses to choose arms
is "a modified upper-confidence-bound-like algorithm", not Kelly
fractions. Even in the literature where Kelly optimality is the
stated desideratum, the arm-selection rule is UCB-like. Kelly is
the optimality *criterion* for wealth growth; UCB is the
*algorithm* for unknown arms. R3-5 confuses the two.

### (e) Adaptive sampling by agreement — Best-of-Infinity

"Best-of-Infinity: Asymptotic Performance of Test-Time LLM
Ensembling" (Komiyama et al., ICLR 2026): an adaptive generation
scheme that "selects N based on answer agreement, thereby
efficiently allocating inference-time computation", by Bayesian
modelling with a Dirichlet process prior, plus optimal ensemble
weighting by mixed-integer linear programming. One more published
allocation rule in the same family, with a Bayesian (not Kelly)
derivation — relevant because it shows the allocation family has
already been explored with the *correct* formalism for unknown
success probabilities (posterior over answers), which is what
Kelly's point-estimate formula lacks.

### (f) What was NOT found — and why it does not save R3-5

Ten queries found no paper applying the Kelly criterion to LLM
rollout allocation, and no paper with "Kelly" and "language model"
in the reasoning-search sense at all. The Kelly hits that did
appear are all in finance / portfolio RL, where Kelly is the
objective itself: "Model-Agnostic Solutions for Deep Reinforcement
Learning in Non-Ergodic Contexts" (arXiv:2601.08726) uses a
portfolio problem "governed by the Kelly criterion" as a benchmark
for non-ergodic RL, and Lleo & Runggaldier (arXiv:2606.20903,
arXiv:2603.00738, 2026) interpret risk-sensitive portfolio
policies through "fractional Kelly strategies". That absence is
real and is credited in the scores (criterion 2 is 5, not 0). But
it is the same kind of absence that R3-4 has (no paper applies
rational inattention to attention) and R3-6 has (no paper applies
MDL to chain selection): an absence of the *name*, not of the
*computation*. The computation — allocate a fixed sampling budget
across candidates in proportion to a monotone function of estimated
success probability — is TRACE, UAA, UAB, Snell, and MCTS-UCB.
A formula nobody has bothered to try is not a mechanism nobody has
built, when every neighbouring formula has been tried and the
formula's own theorem does not apply.

## 3. A trivial / established baseline can do the same

Six separate established routes cover R3-5's claimed effects, on
its own named datasets:

1. **Proportional-to-p allocation (n_i ∝ p̂_i)** — the one-line
   rule. Same input (estimated p), same monotone behaviour:
   concentrates where p is high, spreads where p is flat. It
   reproduces R3-5's entire "distinct prediction" (§4(iv)) with
   no 1956 formula, no odds, and no normalisation problem.
2. **Greedy top-1 (all N rollouts on argmax p̂_i)** — not only a
   baseline, but the *optimum* for the objective R3-5 actually
   cares about (§4(i)): maximising P(at least one correct answer)
   under a fixed budget is a linear programme whose solution is a
   corner. Kelly does not implement this optimum; greedy does,
   trivially.
3. **MCTS-UCB / PUCT (RAP)** — the proposal's own named baseline,
   and the strictly more complete bandit rule (§4(iii)): value
   plus an exploration bonus for uncertainty in p̂, which Kelly
   lacks. Any prefix Kelly would starve because p̂ is low, UCB
   revisits because its count is low.
4. **TRACE (arXiv:2606.11119)** — rollout allocation by estimated
   conditional success probability, published, +2.8 points at
   equal sampling cost. Same input, same decision, same
   zero-for-unpromising behaviour.
5. **UAA (arXiv:2610.22858) / UAB (arXiv:2605.26849)** — budget
   allocation by uncertainty / vote entropy, published, up to 90%
   token reduction (UAA) and +2.3% over uniform (UAB). The
   "concentrate where it matters" gain is their published result.
6. **Snell's compute-optimal allocation (arXiv:2408.03314)** —
   difficulty-adaptive allocation, >4× more compute-efficient
   than best-of-N. The crossover prediction (gain where difficulty
   varies, none where it does not) is its 2024 result.

The one signature no baseline can trivially fake would be a win
that separates Kelly from *all* of routes 1–6 simultaneously — in
particular from proportional-to-p and greedy, which are monotone
in the same p̂. The proposal names no such signature: its
crossover (win when edge is skewed, tie when uniform) is predicted
by every monotone rule, and its log-wealth language ("the budget
compounds toward the best edge-to-odds ratio") describes no
measurable quantity in a one-shot search, where there is no wealth
to compound and no second round for winnings to fund (§4(i)).

## 4. What is genuinely good — and four mechanism problems that sink it

The diagnosis is correct and well-stated: uniform best-of-N wastes
rollouts on prefixes that cannot succeed, and a fixed budget should
follow estimated success probability rather than be spread evenly —
Snell et al., TRACE, UAA and UAB all agree, with published gains.
The test plan is also sound in its choice of datasets, model, and
matched-total-rollout baselines. Credit where due: the discovery
agent named TRACE, UAA and MCTS-UCB honestly, claimed no score,
and ranked R3-5 fifth only because the formula swap was already
visible. That honesty is why R3-5 was worth the full review.

It still fails, for four mechanism problems — the first two are in
the proposal's own math:

**(i) The Kelly objective is the wrong objective for one-shot
search — and the true optimum is a trivial baseline.** Kelly's
f* maximises the long-run growth rate of log-wealth,
g(f) = p·log(1+fb) + q·log(1−f), over *repeated* bets in which
wealth multiplies: winnings fund future bets, losses shrink the
bankroll, and ruin (f = 1, one loss) ends the game. None of that
holds for a fixed rollout budget on one problem. Rollouts do not
compound: a successful rollout does not create more rollout budget,
a failed rollout costs exactly 1/N of the budget regardless of
which prefix it was spent on, and there is no "ruin" — spending the
whole budget is mandatory, since unspent rollouts are wasted,
which directly contradicts Kelly's "never bet the whole bankroll".
The objective the search actually cares about is
P(at least one correct answer) = 1 − Π_i (1−p_i)^{n_i}.
Maximising it is equivalent to minimising Σ_i n_i·log(1−p_i)
subject to Σ_i n_i = N — a *linear* function of the allocation.
A linear programme over a simplex is optimised at a corner: put
all N rollouts on the prefix with the largest p_i. That is greedy
top-1, route 2 of §3 — a trivial baseline, and the optimum Kelly
does not implement. (Diversification re-enters only if p_i are
*uncertain* — but then the correct formalism is a bandit posterior
(Thompson) or a confidence bonus (UCB), not a point-estimate Kelly
fraction; see (iii).) The proposal therefore imports the formula
without the objective it optimises, and the objective it actually
has is optimised by the simplest rule in the family. This is the
round-3 collapse in its purest form: the field's math, carried
over literally, does not fit the object it is applied to — the
same failure the R3-3 review found in the Shapley axioms (whose
efficiency axiom is vacuous when U(full set) = 0) and the R3-1
review found in the Koopman lift (whose premise the dynamics are
already near-linear contradicts).

**(ii) As specified, the rule is not even Kelly — the odds b and
the normalisation are undefined.** The Kelly formula needs two
inputs per bet: p and the net odds b. In reasoning search there
are no odds: every prefix pays the same (one correct answer), so
b is not a property of the problem but a free parameter the
proposal never defines. If b is the same for all prefixes — the
only reading consistent with the proposal — then with b = 1,
f* = 2p − 1, i.e. the allocation is proportional to max(0, 2p−1):
a linear thresholded function of p. The "Kelly" content has
collapsed to "allocate in proportion to p, dropping prefixes with
p ≤ 0.5" — and on MATH-500, where most prefixes have p ≪ 0.5,
that means dropping nearly everything and concentrating on the
single best prefix, i.e. greedy with a threshold, not a
diversified portfolio. Worse, independent per-prefix Kelly
fractions do not sum to the budget N: Kelly fractions are fractions
of *current wealth* for *single* bets, and the multi-bet Kelly
optimum (the log-optimal portfolio) is a *joint* optimisation over
all fractions simultaneously, not per-prefix f* renormalised ad
hoc. The proposal never states the joint optimisation or the
renormalisation, so as specified the rule is per-prefix fractions
divided by their sum — a heuristic normalisation, not the optimum
of anything. A rule that is neither the single-bet Kelly optimum
(because there is no repeated betting) nor the multi-bet Kelly
optimum (because the joint problem is never solved) cannot claim
Kelly's optimality theorem at all. The theorem is doing purely
rhetorical work.

**(iii) Kelly is a strictly less complete bandit rule than the
baseline it claims to replace.** Kelly assumes p is known exactly.
In R3-5, p is *estimated* — by a PRM or predictor with error, on
prefixes the model has never completed. Kelly is notoriously
fragile to p misestimation: overestimating p causes overbetting,
which destroys log-growth faster than underbetting (the standard
remedy in the finance literature is fractional Kelly — half- or
quarter-Kelly — which is just a temperature knob on the same
formula). UCB and Thompson sampling exist precisely for this
regime: UCB adds c·√(ln t / N_i), an exploration bonus that
revisits a prefix *because* it has been tried rarely, whatever its
estimated p; Thompson samples from a posterior over p, so an
uncertain prefix occasionally wins the draw. Kelly has no count
term, no uncertainty term, and no posterior — a prefix whose p̂ is
underestimated is starved forever, with no mechanism to correct
the estimate. So relative to MCTS-UCB, Kelly is not a rival
principle: it is UCB minus the exploration bonus, i.e. greedy
exploitation with a threshold. The proposal's own framing concedes
this direction: it describes Kelly as betting "in proportion to
edge", while UCB bets in proportion to edge *plus* uncertainty —
and uncertainty is the entire problem in tree search, where p̂ is
the thing being learned. A rule that assumes away the unknown it
is meant to manage cannot beat the rule built for it.

**(iv) The distinct prediction does not discriminate Kelly from
anything.** "Kelly should beat uniform and UCB specifically on
problems with a few high-edge prefixes among many no-edge ones,
while tying them when all prefixes have similar edge." Every
p-monotone allocation predicts exactly this: proportional-to-p,
softmax(p/T), p²-weighting, greedy top-1, TRACE's contrast
allocation, and UCB (whose Q-term is monotone in p̂) all
concentrate where p̂ is skewed and spread where it is flat. The
prediction is a property of *using p̂ at all*, not of using Kelly's
functional form. To discriminate Kelly, the proposal would need a
prediction of the form "Kelly beats proportional-to-p by X on
distribution Y" — e.g. a regime where Kelly's threshold at
p = 1/(b+1) helps and proportional allocation's smooth weighting
hurts, or vice versa — and it names none. The log-growth
language cannot supply one either: there is no measurable
log-wealth in a one-shot search, so "the budget compounds toward
the best edge-to-odds ratio" is a metaphor, not a prediction.
An experiment that can only show "using p̂ beats not using p̂" is
an experiment TRACE, UAA, UAB and Snell have already run, with
published wins.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** The conjunction (Kelly
  fractions, over LLM prefixes, driven by estimated success
  probability, inside best-of-N / tree search) has no exact
  published match, which earns partial credit above R2-9's 4 and
  R2-8's 4 — both killed by exact hits. But the formula is Kelly
  1956 imported verbatim, the estimator is a PRM / TRACE-style
  predictor, and the search is best-of-N / MCTS; and §4(ii) shows
  that with common odds the formula reduces to a linear thresholded
  function of p, i.e. one monotone reweighting among many. Same as
  R3-3 (5) and R3-1's band, below R2-2 (8).
- **(2) No prior art — 5/20.** No paper found in ten queries applies
  the Kelly criterion to LLM rollout allocation — the honest
  finding, credited here. But TRACE is the same decision driven by
  the same estimated success probability (same zero-for-unpromising
  behaviour), UAA and UAB are the same decision driven by
  uncertainty with derived/solved allocation rules, Snell states
  the allocation problem generally, and MCTS-UCB / Thompson are the
  bandit rules for unknown p. The gap is the exact formula, which
  is not a novelty gap. Same as R3-1 (5), above R3-3 (4) only
  because no same-name paper exists at all.
- **(3) Cannot be done by a trivial baseline — 3/20.** The lowest
  non-zero band in this review series, and the decisive score:
  proportional-to-p reproduces the whole signature with one line;
  greedy top-1 is the *optimum* for the stated objective (§4(i));
  UCB is the strictly more complete bandit rule (§4(iii)); TRACE,
  UAA, UAB and Snell already post the predicted gains. Below R3-3
  (4) and R3-2 (4), because here even the proposal's own objective
  is optimised by a trivial baseline Kelly does not match.
- **(4) Testable on public data — 14/20.** MATH-500 + GSM8K,
  Qwen2.5-7B-Instruct frozen, matched-total-rollout baselines —
  all public and well specified. Loses 6 points, more than R3-1
  (18) or R3-3 (16), because the experiment cannot be run as
  specified: the odds b are undefined (§4(ii)), the p estimator
  is unnamed (PRM? self-consistency? TRACE-style predictor?),
  and the normalisation of per-prefix fractions to the budget N
  is unstated — three quantities the formula needs, all left to
  the implementer to invent, each of which changes the result.
- **(5) Falsifiable — 11/20.** The crossover prediction (win when
  edge is skewed, tie when uniform) is real and measurable, and
  the matched-budget design is a genuine constraint. Loses 9
  points because the prediction is shared by every monotone
  allocation (§4(iv)) — passing it would not distinguish Kelly
  from proportional-to-p, greedy, TRACE, or UCB — and because
  the log-wealth claim is untestable in one-shot search (no
  compounding, no wealth), so the mechanism's own optimality
  language has no falsifiable content. Below R3-3 (13) and R3-1
  (15).

**Total: 38/100 — KILL.** Below R2-10 (39), R2-8 (40), R3-3 (42),
R3-2 (43) and R3-1 (50); above R2-9 (36). Do not build, do not
reword, do not re-propose Kelly allocation in another search
setting: rollout-budget allocation by estimated success probability
is TRACE's, budget allocation by uncertainty is UAA's and UAB's,
difficulty-adaptive test-time allocation is Snell's, and the
bandit rule for unknown success probabilities is UCB/Thompson —
and the Kelly formula optimises long-run log-wealth over repeated
multiplicative bets, an objective a one-shot search does not have,
whose true optimum is the trivial greedy corner. The uniform
best-of-N waste is real; this formula is not new, and its own math
does not fit the task.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct with uniform best-of-N as the control;
**MCTS-UCB / PUCT (RAP, arXiv:2305.14992)** as the bandit
baseline; **proportional-to-p̂ allocation (n_i ∝ p̂_i)** and
**greedy top-1 (all N rollouts on argmax p̂_i)** as the trivial
monotone rivals — these two, not uniform, are the bars Kelly must
clear, since they share its input and its signature;
**TRACE-style contrast allocation (arXiv:2606.11119)** and
**UAA (arXiv:2610.22858)** as the published allocation rules; and
**half-Kelly (fractional Kelly)** as the ablation that tests
whether any win is a temperature effect rather than a formula
effect. All methods must use the *same* p̂ estimator (pre-
registered: a named PRM or a named self-consistency estimator,
with its calibration reported), the *same* total rollout budget
N (e.g. N = 32 and N = 64), and the *same* odds b and
normalisation rule for Kelly, stated in advance — since b and the
normalisation are free parameters (§4(ii)), any result without
them pre-registered is uninterpretable. The p̂ estimator's cost
must be counted in the budget.

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **≥ +2.0 pp** exact-match over the best baseline overall on
   MATH-500 + GSM8K at matched total rollouts;
2. **≥ +2.0 pp over proportional-to-p̂** and **≥ +1.0 pp over
   greedy top-1** specifically (not merely over uniform/UCB) —
   the two rivals that share Kelly's input and signature;
3. **≥ +3.0 pp over the best baseline on the high-edge-skew
   slice** (top-decile p̂ concentration), AND **≤ +0.5 pp on the
   uniform-edge slice** — the proposal's own crossover, with the
   slices defined by measured p̂ dispersion, not by problem
   difficulty;
4. **No drop on the low-p̂ slice** (all prefixes p̂ < 0.5, the
   regime where Kelly with b = 1 allocates zero almost everywhere)
   — Kelly must not collapse where its threshold bites.

On the published evidence this threshold was unreachable in
principle for bars 1–2: for the stated objective the optimum is
the greedy corner (§4(i)), so Kelly — a monotone reweighting
lying between proportional and greedy — cannot beat both
simultaneously unless the p̂ estimates are systematically
miscalibrated in exactly the way Kelly's threshold corrects, which
would be a fact about the estimator, not the formula; and TRACE,
UAA, UAB and Snell already exploit the same p̂ / uncertainty
information with derived or solved allocation rules. The
experiment could only have shown that a 1956 gambling formula
also works as one more monotone weighting of an estimated success
probability.

## 7. What would change the verdict

Three things, all of which would have to hold together — any one
alone does not save it:

1. **A setting with genuine compounding.** Show a search setting
   where success *creates* further budget (e.g. a found partial
   result funds deeper search, or RLVR training where rollouts
   generate the training signal for the next round), derive the
   Kelly optimum *for that setting's* objective from scratch
   (not by quoting the single-bet formula), and show the derived
   rule differs from proportional-to-p and greedy in a stated,
   measurable way. One-shot best-of-N cannot be that setting.
2. **A specified, non-trivial b.** Give the odds a distinct source
   in the problem — e.g. asymmetric payoffs from a verifier with
   different costs for false positives vs false negatives — such
   that b varies across prefixes and the Kelly fraction is not
   reducible to max(0, 2p−1). If b is common to all prefixes,
   there is no Kelly content beyond a thresholded linear function
   of p.
3. **A discriminating prediction.** Pre-register a regime where
   Kelly beats *both* proportional-to-p and greedy by a stated
   margin, with the p̂-distribution that produces it characterised
   in advance — plus a fractional-Kelly dose-response (full Kelly
   overbets where p̂ is overestimated, half-Kelly does not) as a
   signature no monotone rival produces. Without (1) and (2),
   (3) would still be a fact about the estimator, not the formula.

Absent all three, the honest conclusion stands: Kelly Rollout
Allocation is a formula swap inside the allocation family — the
verdict the discovery agent itself predicted — and the formula
swapped in optimises an objective the task does not have.

## 8. Where round 3 stands

Four round-3 candidates are now adversarially reviewed, all KILL:
R3-1 (50), R3-2 (43), R3-3 (42), R3-5 (38). No candidate scored
≥ 80. The remaining unreviewed survivors are R3-4
Rational-Inattention Attention (softmax IS the rational-inattention
solution), R3-6 MDL Chain Selection (the shortest-chain baseline
likely ties it), R3-7 Schmitt-Trigger Commitment (the latch is a
decoding constraint; "answer family" underspecified) and R3-8 BCM
Adapter Training (local rules lose to backprop on capability) —
each already flagged with a named near-kill in the discovery file.
Best honest score across all three rounds remains C3 Lookback Repair
at 58/100 (round 1); round 3's best is R3-1 at 50/100, and R3-5 at
38 is the lowest round-3 score so far. The case for stopping the
brainstorm is now complete on the evidence of three rounds plus the
synthesis: the cross-field angle produced well-posed experiments,
but its translations collapse in the way the discovery file
predicted — the field's math, once written down for tokens, turns
out to be something LLMs already do (softmax, linear dynamics,
sparse codes, Shapley scores, monotone functions of estimated
success probability), or something already published in another
domain.

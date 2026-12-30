# Adversarial review — round 3 candidate: Shapley-Value KV Eviction (R3-3)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-3 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-3;
`implementation-agent/top-idea-round3.md`, §3 (build/eval plan);
`reviewer-agent/top-idea-round3-review.md` (R3-1, 50/100 KILL) and
`reviewer-agent/top-idea-round3-review-r2.md` (R3-2, 43/100 KILL —
same rubric, same standard);
`verification-agent/review-list.md` and `verification-agent/review-list-round2.md`
(rubric and prior reviews);
`verification-agent/c4-c9-quick-triage.md` (C5's kill: Behavior-Preserving
KV Cache Compression, arXiv:2610.06479).
Prior-art search: web/arXiv, 2026-12-01, seven queries — Shapley value
KV cache eviction token importance; "Shapley" token importance KV cache
marginal contribution; CoKV cooperative game KV cache; TokenShapley
token-level Shapley attribution; TokenSHAP Monte Carlo Shapley; KV cache
eviction KL-guided / behaviour-preserving; leave-one-out influence KV
cache. This is a real literature search, not a re-read of the discovery
agent's quick check — which, to its credit, named CoKV and C5's killer
honestly, claimed no score, and ranked R3-3 third only because the
pair-evidence prediction is sharp.

## Verdict: KILL — 42 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 13 |
| **Total** | | **42 / 100** |

Pass requires ≥ 80. This is not close. It sits between R2-10 (39) /
R2-6 (40) and R3-2 (43) — below R3-1 (50), R2-3 (50), R2-1 (51),
R2-5 (52) and R2-2 (54). Where R3-1 was killed by a cross-domain port
and R3-2 by a jointly-trained sparse model that already exists, R3-3
is killed by being bracketed from both sides at once: Shapley applied
to KV cache is published (CoKV, over heads), token-level Shapley is
published (TokenShapley, TokenSHAP, for attribution), and the
leave-one-out criterion it generalises was already killed in round 1
by a published KL eviction method. And the pair-evidence prediction
the proposal rests on is backwards: leave-one-out already credits
each member of a complementary pair, and Shapley's advantage over
leave-one-out arises for *substitutes*, where it undervalues both —
the opposite of what eviction wants.

## What R3-3 actually is

At eviction time, each cached token's value is its Shapley value —
its average marginal contribution to the next-token distribution (KL
to the full-cache distribution) over random coalitions of other cached
tokens, estimated by Monte Carlo permutation sampling (32
permutations, block-level, once per 128 generated tokens) — and the
lowest-Shapley tokens are evicted, so a token is kept for what it
contributes *in combination with others*, not for its attention mass
or its leave-one-out effect. Test: Qwen2.5-7B-Instruct, frozen;
LongBench multi-evidence slices + a synthetic two-token-evidence task
+ GSM8K control; baselines H2O, leave-one-out KL, CoKV.

The claim rests entirely on one word: *coalitions*. The Shapley
value is admitted to be a 1953 game-theoretic formula; the KV-cache
eviction problem is admitted to be the H2O/SnapKV family; the KL
utility is admitted to be C5's criterion. What is claimed as new is
the averaging over coalitions: a token's value is its marginal
contribution averaged over all subsets, not measured alone (H2O),
not measured against the full set only (LOO). This review judges
that averaging to be a generalisation of a killed criterion, applied
to a resource whose Shapley treatment is already published — for the
same reason the R2-5 review judged a hard mask to be the α = 0
endpoint of a published soft steering, and the R3-1 review judged an
axis change to be a port. The difference here is that the
generalisation is *smaller* than the one that was killed: LOO is
Shapley with a single coalition (the full set), so R3-3 is LOO with
more coalitions sampled — a difference of estimator, not of
principle.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **Shapley values for KV cache** — CoKV (§2a): the Shapley value
   applied to KV-cache allocation, with a Sliced Shapley Value
   estimator for tractability. The formula, the marginal-contribution
   definition U(S∪{i}) − U(S), and the #P-hardness caveat in R3-3's
   proposal are CoKV's, quoted nearly verbatim.
2. **Token-level Shapley values for LLMs** — TokenShapley (§2b) and
   TokenSHAP (§2c): Shapley values computed per input token, by
   Monte Carlo permutation sampling in TokenSHAP's case — the exact
   estimator R3-3 proposes.
3. **KL-to-full-cache eviction scoring** — Behavior-Preserving KV
   Cache Compression (§2d): evictions scored by KL between the
   compressed-cache and full-cache next-token distributions; and
   DistillCache: KL-guided adaptive eviction with an RL policy. The
   utility U(S) = −KL(p_full ‖ p_S) in R3-3's proposal is this
   criterion, used as the coalition value instead of the eviction
   score.

What remains that is arguably new is the conjunction: ingredient 1's
game, with ingredient 2's players (tokens instead of heads), scored
by ingredient 3's utility, used for eviction. The brief is explicit:
"A combination claim (A+B+C) does not count even if that exact triple
is unpublished." And here the triple is barely unpublished in
substance: CoKV is ingredients 1+3 with heads as players;
TokenShapley/TokenSHAP are ingredients 1+2 with attribution (not
eviction) as the use; C5's killer is ingredient 3 as the eviction
rule. The "tokens, not heads" change is a change of player
granularity, and the "eviction, not attribution" change is a change
of use — the two changes of kind the R2-10 review already judged
insufficient (metric → loss, there; attribution → eviction, here),
because the underlying computation is the same in both uses.

There is a further dilemma, parallel to the one the R3-1 review found
(value head vs dynamics model) and the R2-4 review found (negative
dot product does not suppress). As specified, the Shapley estimate
runs at *block* level (blocks of 16 tokens), 32 permutations, once
per 128 generated tokens, "then refined within kept blocks by
attention mass". There are only two ways that implementation does
work: (i) the block-level Shapley values decide which blocks survive
and attention mass decides within blocks, in which case the
implemented criterion is "block Shapley + attention", a hybrid
heuristic — and the pair signature (§4(ii)) is decided by attention
mass inside blocks, not by Shapley; or (ii) the Shapley values are
computed per token, in which case the cost is 32 extra forwards per
eviction event over hundreds of tokens, which the plan's own bar 4
(≤ 2× H2O latency) already concedes is at risk — and a 32-permutation
Monte Carlo estimate of a Shapley value over hundreds of players has
variance that likely swamps the pair effect it is meant to detect.
Either way the mechanism as specified is not the mechanism as
claimed: as approximated it is a hybrid, as exact it is unaffordable
and noisy.

## 2. Closest prior art (full citations)

### (a) Shapley for KV cache — CoKV

"CoKV: Optimizing KV Cache Allocation via Cooperative Game"
(arXiv:2502.17501). "We propose CoKV, a novel method that models the
cooperation between heads in model inference as a cooperative game.
By evaluating the contribution of each head within the cooperative
game, CoKV can allocate the cache budget more effectively." "CoKV is
inspired by the Shapley value (Shapley, 1953) from cooperative game
theory. The Shapley value of a player p_i measures the expected
marginal contribution that p_i provides to a coalition of players…
Marginal contribution is defined as U(S ∪ {p_i}) − U(S) where S is a
coalition of players excluding i and U is the utility function."
Because exact Shapley is #P-hard, CoKV develops a "Sliced Shapley
Value (SSV)" estimator over a subset of coalition sizes, precomputes
head importance, and "dynamically allocat[es] cache space based on
these importance scores", achieving "up to 97.29% of the performance
of full KV caches". This is R3-3's paper with a different player:
heads instead of tokens, budget allocation instead of eviction. The
differences are the granularity of the player and the direction of
the decision (allocate budget to heads vs evict tokens) — but the
game, the value, the estimator family, the resource, and the
objective (preserve performance under a cache budget) are identical.
A change of player granularity is a change of application, and the
R2-9 review's standard applies: a narrowing judged a port. Note also
that CoKV's choice of heads as players is *motivated*: heads are few
(~32–64), so Shapley estimation is tractable; tokens are many
(thousands), so R3-3's Monte Carlo over tokens is the intractable
version of a tractable published method — the proposal moves the
method to the regime where its own cited paper says it is #P-hard,
and then approximates away the difference.

### (b) Token-level Shapley — TokenShapley and TokenSHAP

"TokenShapley: Token Level Context Attribution with Shapley Value"
(arXiv:2507.05261). "We propose a token-level attribution algorithm
TokenShapley, allowing accurate, efficient and fine-grained
attribution", combining "Shapley value-based data attribution with
KNN-based retrieval techniques"; "computing Shapley values to quantify
token importance", it "outperforms state-of-the-art baselines in
token-level attribution, achieving a 11–23% improvement in accuracy"
and "perfect score on KV Retrieval". "TokenSHAP: Interpreting Large
Language Models with Monte Carlo Shapley Value Estimation"
(arXiv:2407.10114): "adapts Shapley values from cooperative game
theory to natural language processing… TokenSHAP leverages Monte Carlo
sampling for computational efficiency", treating "input tokens as
players, assessing their contribution to model outputs". Token-level
Shapley values, computed by Monte Carlo permutation sampling, are
published — twice. R3-3's only move is the use: eviction instead of
attribution. But the computation is the same (a Shapley value per
token), and the eviction use is the *obvious* use once a per-token
importance score exists: every KV-cache eviction method is a
per-token importance score plus a threshold, and TokenSHAP's score
plugged into an eviction rule is a one-line change, not a new
mechanism. The same standard the R2-10 review applied (metric → loss
does not survive, because the loss already exists) applies here:
attribution → eviction does not survive, because the score already
exists and eviction is thresholding a score.

### (c) The utility, as an eviction rule — C5's killer

"Behavior-Preserving KV Cache Compression" (arXiv:2610.06479, EMNLP
2026, KAIST), per the round-1 triage: "It scores candidate evictions
by estimating the compressed-cache logits induced by removal and
evaluating KL to the full-cache next-token distribution, using
pre-eviction forward statistics to avoid separate masked forwards.
That is C5's mechanism, published." DistillCache (Aug 2026): "KL-guided
adaptive KV-cache eviction, RL policy trained with a per-step KL
reward to preserve the full-cache output distribution." R3-3's utility
U(S) = −KL(p_full ‖ p_S) is this criterion. The only difference from
C5 is that C5 evaluates the KL for S = full set minus {i} (one
coalition) while R3-3 averages over sampled coalitions. LOO is the
single-coalition special case of Shapley — so R3-3 is, literally, C5
with more coalitions. C5 was killed at discovery by a published paper
doing the same KL scoring; adding coalition-averaging to a killed
criterion does not revive it, any more than adding more beam width
revives a killed decoding rule. And the rest of the eviction family
brackets it: H2O (attention mass), SnapKV (pooled attention),
StreamingLLM (recency), KVP (Apple, 2026 — RL agents learning
future-utility ranking), and a probabilistic-eviction paper proving
optimal subset selection NP-complete. The family is exhausted; a new
scoring rule inside it is a new heuristic, not a new mechanism.

### (d) The estimator — Monte Carlo Shapley is the standard approximation

TokenSHAP (§2b) already uses Monte Carlo sampling for Shapley
estimation on variable-length LLM inputs; CoKV (§2a) already uses a
sliced estimator for tractability. R3-3's 32-permutation Monte Carlo
is the standard approximation, not a new estimator — and it is the
approximation the proposal itself flags as the cost risk. There is no
new estimation idea here; the only idea is the application, and the
application is §2a+§2b.

## 3. A trivial / established baseline can do the same

Five separate established routes cover R3-3's claimed effects, on its
own named datasets:

1. **Leave-one-out KL eviction (C5's rule, as published by
   Behavior-Preserving KV Cache Compression)** — the single-coalition
   special case of Shapley, published, KL-guided, with the
   pre-eviction-statistics trick to avoid separate masked forwards.
   Any preservation gain R3-3 could show on LongBench, LOO-KL shows
   first, with one forward per candidate instead of 32 permutations.
2. **H2O (attention-mass eviction)** — the proposal's own named
   baseline, and the one that costs nothing. On single-decisive-token
   tasks R3-3's own plan predicts a tie with LOO — and H2O ties both
   there, since a decisive token has high attention mass.
3. **CoKV (Shapley over heads)** — the same game, the same resource,
   the same objective, at a tractable granularity, achieving 97.29%
   of full-cache performance. Where Shapley helps KV cache, CoKV
   already captures it; R3-3's token granularity adds cost (§4(ii))
   without a distinct prediction CoKV cannot produce (head budgets
   subsume token budgets in aggregate).
4. **TokenSHAP / TokenShapley scores plugged into eviction** — the
   per-token Shapley score already exists; thresholding it is a
   one-line eviction rule. This is R3-3 implemented honestly, with
   no new computation.
5. **KVP (Apple, 2026) / probabilistic eviction** — learned
   future-utility ranking and importance-weighted decode-time
   correction, both of which outperform H2O/SnapKV on LongBench and
   RULER. The "preserve accuracy at 25% budget" prediction is their
   published result, not a new signature.

The one signature no baseline can trivially fake — the pair
preservation on the synthetic two-token task — is also not actually
a signature of Shapley, for the reason in §4(i): leave-one-out
already preserves complementary pairs. Passing it would show the
implementation evicts sensibly, not that Shapley is the reason.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: attention mass is a proxy
for importance, not importance itself, and a token's value depends on
what it contributes *with* others — the cooperative-game framing is
the right framing for that observation, and the synthetic
two-token-evidence task is a well-designed discriminating test. The
test plan is also sound in its choice of baselines (H2O, LOO-KL,
CoKV) and its pre-registered tie prediction on single-token tasks.
Credit where due: the discovery agent named CoKV and C5's killer
honestly, claimed no score, and ranked R3-3 third only because the
pair prediction is sharp. That honesty is why R3-3 was worth the
full review.

It still fails, for three mechanism problems — two are in the proposal
itself, one is in its premise:

**(i) The pair prediction is backwards: LOO already credits
complementary pairs, and Shapley helps only for substitutes, where it
hurts eviction.** The proposal's central claim is that "a token that
is useless alone but decisive together with another token survives"
under Shapley but not under LOO, because "LOO credits neither". That
is wrong for the complementary case the synthetic task constructs.
If (name, referent) are jointly decisive, then removing the name
alone changes the next-token distribution substantially — the
referent becomes uninterpretable without its name — so LOO's marginal
effect for the name is large, and LOO keeps it; likewise the
referent. LOO credits each member of a complementary pair *because*
each is individually necessary. Shapley's advantage over LOO arises
for *substitutes* (redundant tokens): if either of two tokens alone
suffices, LOO credits neither (removing one leaves the other), while
Shapley splits the credit between them (each gets half the joint
value). But for eviction, that split is the *wrong* answer: you want
to keep one substitute and drop the other, and Shapley says both are
half-valuable — it gives no reason to prefer keeping one over the
other, and it ranks both *below* a complementary token of equal joint
value, even though keeping one substitute is free (the other covers
for it) while dropping a complementary token is costly. The
cooperative-game value is the right attribution for *credit*; it is
the wrong ranking for *eviction*, because eviction wants the
marginal value of the token *given the kept set*, which is exactly
what LOO (and greedy forward selection) measures. The proposal's
distinctive prediction is therefore not merely unproven — it is
derived from a misunderstanding of when Shapley differs from LOO,
and the difference points the wrong way for the task.

**(ii) The implementation destroys the signature it claims.**
The plan computes Shapley values at *block* level (blocks of 16
tokens), "then refined within kept blocks by attention mass". A
decisive (name, referent) pair inside one block is never separated
by the coalition sampling, so its Shapley value is a *block* value,
and the within-block decision — which token of the pair survives —
is made by attention mass, i.e. by H2O. The pair-preservation
signature in the kill threshold (bar 2) would therefore be produced
by the attention-mass refinement, not by Shapley — the same confound
the R3-1 review found in the value head and the R3-2 review found in
the bottleneck. And if the Shapley values were instead computed per
token, the cost is 32 permutations × hundreds of tokens of forward
passes per eviction event, against H2O's zero — the plan's own bar 4
(≤ 2× H2O latency) is, on the proposal's own numbers, unmeetable.
As approximated the mechanism is a hybrid whose signature comes from
the non-Shapley part; as exact it is unaffordable and noisy (a
32-permutation Monte Carlo estimate over hundreds of players has
variance that likely swamps the pair effect). Either way there is no
clean mechanism here.

**(iii) The game is the wrong game for the resource.** Shapley values
are defined for a cooperative game with a *fixed* set of players and
a *single* utility. In KV-cache eviction the player set changes at
every eviction event (tokens stream in), the utility (the next-token
distribution) changes at every decoding step, and the "coalitions"
are subsets of a cache whose members were never in a position to
cooperate — they are a sequence, not a coalition. CoKV avoids this
by choosing players (heads) that are fixed across the task and a
utility (task performance) that is stable. R3-3's game redefines the
players and the utility at every step, so the Shapley values it
computes are values of a different game at every step — they are not
comparable across steps, and the eviction decision (which compares
values computed under different utilities) has no game-theoretic
justification. The efficiency axiom (values sum to the total) is
also vacuous here: the "total" is the KL of the full cache, which is
zero by definition (U(full set) = −KL(p_full ‖ p_full) = 0), so the
Shapley values sum to zero and the ranking is a ranking of negative
numbers whose sum is fixed — the axiom contributes nothing. The
field's math, carried over literally, does not fit the object it is
applied to — the collapse the discovery file warned the whole round
about, in its purest form.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** The conjunction (Shapley, over
  tokens, scored by KL to full cache, used for eviction) has no exact
  published match, which earns partial credit above R2-9's 4 and
  R2-8's 4 — both killed by exact hits. But each element is published
  (CoKV's Shapley-for-KV-cache; TokenShapley/TokenSHAP's token-level
  Monte Carlo Shapley; C5's killer's KL eviction scoring), and LOO is
  the single-coalition special case of Shapley, so the mechanism is a
  generalisation of a killed criterion. Below R3-1 (7) and R3-2 (6).
- **(2) No prior art — 4/20.** No single paper does *all* of:
  Shapley over tokens + KL utility + eviction — the honest finding of
  every search so far. But CoKV is Shapley for KV cache (heads),
  TokenShapley/TokenSHAP are token-level Shapley (attribution), and
  C5's killer is KL eviction scoring. The gap is the exact (tokens,
  KL, eviction) triple, which is not a novelty gap. Same as R3-2 (4),
  below R3-1 (5).
- **(3) Cannot be done by a trivial baseline — 4/20.** LOO-KL
  already preserves complementary pairs (§4(i)) and is published;
  H2O ties on single-token tasks; CoKV already captures Shapley's KV
  benefit at head granularity (97.29% of full cache); TokenSHAP scores
  thresholded are R3-3 with no new computation; KVP/probabilistic
  eviction already post the LongBench preservation gains. Same as
  R3-2 (4) and R2-4 (4), below R3-1 (5).
- **(4) Testable on public data — 16/20.** LongBench, GSM8K,
  Qwen2.5-7B-Instruct — all public and well specified, and the
  synthetic two-token task is a well-designed discriminating test.
  Loses 4 points because the block-level approximation means the test
  as written tests a hybrid (block Shapley + attention refinement),
  not Shapley (§4(ii)), and because the synthetic task's construction
  (name+referent pairs from public templates) is unspecified in
  detail — how the pairs are generated, whether the pair members are
  in the same block, and whether the task is solvable by attention
  mass alone.
- **(5) Falsifiable — 13/20.** The pair-preservation prediction and
  the tie-on-single-token prediction are real and measurable, and the
  latency bar is a genuine constraint. Loses 7 points because the pair
  prediction is backwards (§4(i)) — passing it would not distinguish
  Shapley from LOO — because the block-level implementation cannot
  produce the signature it claims (§4(ii)), and because no kill
  threshold in discovery isolated Shapley from the attention-mass
  refinement.

**Total: 42/100 — KILL.** Below R3-2 (43), R3-1 (50), R2-3 (50),
R2-1 (51), R2-5 (52) and R2-2 (54); above R2-10 (39), R2-6 (40) and
R2-8 (40). Do not build, do not reword, do not re-propose Shapley
eviction in another granularity or another cache: Shapley for KV
cache is CoKV's, token-level Shapley is TokenShapley's and TokenSHAP's,
KL eviction scoring is C5's killer's, and the pair prediction the
proposal rests on is backwards — leave-one-out already credits
complementary pairs, and Shapley's advantage is for substitutes,
where it ranks both below what eviction wants. The attention-mass
proxy failure is real; this mechanism is not new, and its central
prediction does not follow from its own math.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct with full cache as the control; **H2O** as the
attention-mass baseline; **leave-one-out KL eviction** (Behavior-
Preserving KV Cache Compression, arXiv:2610.06479) as the
single-coalition reference; **CoKV** (arXiv:2502.17501) as the
Shapley-over-heads reference; and **TokenSHAP scores thresholded**
as the same-score, different-use reference. All comparisons must use
the *same* cache budget and the *same* eviction frequency, and the
Shapley variant must be run with its coalition sampling (permutation
count, block size, frequency) stated in advance — and, crucially,
with a per-token (not block-level) Shapley variant included, so the
pair signature cannot be produced by the attention-mass refinement.

Pre-registered conjunctive kill threshold — all four, or KILL (as in
the implementation plan):

1. **≥ +1.0 F1** over the best baseline on the LongBench
   multi-evidence slice at 25% budget;
2. **≥ +5.0 points pair-preservation** over LOO-KL on the synthetic
   two-token task;
3. **≤ 0.5 F1 below LOO-KL** on the single-decisive-token control
   slice;
4. **Eviction overhead ≤ 2×** the H2O baseline's per-token latency.

On the published evidence this threshold was unreachable in principle
for the accuracy bars: LOO-KL already preserves complementary pairs
(§4(i)), CoKV already captures Shapley's KV benefit at 97.29% of
full cache, and KVP/probabilistic eviction already post the LongBench
preservation gains — so a token-Shapley variant would have to beat
methods that already exploit the same importance information, with a
strictly more expensive estimator. The experiment could only have
shown that a published game also works when its players are tokens
instead of heads.

## 7. Where round 3 stands

All three reviewed round-3 candidates are now adversarially reviewed,
all KILL: R3-1 (50), R3-2 (43), R3-3 (42). No candidate scored ≥ 80,
so per the task instruction no further candidates were reviewed — the
review stops at the top three. The remaining unreviewed survivors are
R3-4 Rational-Inattention Attention, R3-5 Kelly Rollout Allocation,
R3-6 MDL Chain Selection, R3-7 Schmitt-Trigger Commitment and R3-8 BCM
Adapter Training, which the discovery file already ranked below the
top three and flagged with named near-kills of their own (softmax IS
the rational-inattention solution; TRACE/UAA occupy rollout-budget
allocation; the shortest-chain baseline likely ties MDL; the latch is
a decoding constraint; local rules lose to backprop). The case for
stopping the brainstorm is now complete on the evidence of three
rounds plus the synthesis: the cross-field angle produced well-posed
experiments, but its translations collapse in the way the discovery
file predicted — the field's math, once written down for tokens,
turns out to be something LLMs already do (softmax, linear dynamics,
sparse codes, Shapley scores), or something already published in
another domain (Koopman world models, Sparse Transformers, CoKV).
Best honest score across all three rounds remains C3 Lookback Repair
at 58/100 (round 1); round 3's best is R3-1 at 50/100.

# Adversarial review — round 3 candidate: Schmitt-Trigger Commitment (R3-7)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-7 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-7;
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10);
`discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
Channel 43/100 KILL);
`reviewer-agent/top-idea-round2-review-r2-7.md` (R2-7, 41/100 KILL —
the close cousin, read in full);
`reviewer-agent/top-idea-round3-review.md` (R3-1, 50/100 KILL —
same rubric, same standard).
Prior-art search: web/arXiv, 2026-12-01, eight queries — Zhang et al.
"When Does a Language Model Commit?"; hysteresis / two-threshold /
Schmitt-trigger decoding; commit–abstain circuits; answer oscillation
and flipping during chain-of-thought; decoding constraints / logit
bias / confidence-margin thresholds; early-exit at the commitment
boundary; hysteresis-threshold decoding (two thresholds, stability);
answer-preference log-odds / top-1 minus top-2 margin decoding.
This is a real literature search, not a re-read of the discovery
agent's quick check — which, to its credit, named Zhang et al. and
the commit–abstain literature honestly, claimed no score, flagged
the "answer family" problem itself, and ranked this 7th of 8. This
review agrees with that ranking, and finds the distinction thinner
than the quick check did: the two-threshold rule itself, and the
margin-gated logit-bias implementation of it, are both already
published for LLMs in 2026.

## Verdict: KILL — 38 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 4 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 15 |
| 5 | Falsifiable | 12 |
| **Total** | | **38 / 100** |

Pass requires ≥ 80. This is not close. It is the lowest round-3
score so far — below R3-1 (50), R3-2 (43) and R3-3 (42), below R2-7
(41), and above only R2-9 (36) and R2-8 (40) in the full reviewed
set. Where R2-9 was killed by an exact 2017 hit and R2-7 by the
source paper itself proposing the intervention use, R3-7 is killed
a fourth way: every leg of the construction is published, the
two-threshold rule is published as a decoding rule for LLMs, and
the one element that is not published — "answer family" — is not
a mechanism but an undefined term, without which the proposal
cannot be implemented at all on its own named datasets.

## What R3-7 actually is

During reasoning, the model's preference between the top two
candidate answers is tracked as a log-odds δ, and a Schmitt latch
engages once δ crosses an upper threshold (committed to that answer
family) and only releases if δ falls below a *lower* threshold —
while latched, decoding is biased against tokens that would flip
the answer, so mid-chain noise cannot flip the model between
hypotheses. Test: GSM8K + MATH-500 (oscillation measured as
answer-preference flips along the chain) + StrategyQA (binary
answers, clean δ); Qwen2.5-7B-Instruct, frozen; latch vs greedy
vs single-threshold commit.

The claim rests entirely on two words: *two thresholds*. The
signal δ is admitted to be published (Zhang et al.); the
commitment phenomenon is admitted to be measured (Zhang; Scalena
et al.); the biasing of decoding is admitted to be a decoding
constraint. What is claimed as new is applying a hysteresis latch
— engage above an upper threshold, release only below a lower
one — to the answer-preference signal during reasoning. This
review judges that to be a textbook control-theory rule applied
to a published signal through a published implementation route —
for the same reason the R3-1 review judged an axis change to be
a port and the R2-7 review judged a hard gate to be the
thresholded endpoint of a published soft intervention.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **The answer-preference log-odds δ** — the top-two answer
   log-odds, tracked along the chain. Published by Zhang et al.
   (§2a): in binary tasks the projection onto a finite answer set
   yields "an exact log-odds code, δ(ξ) = S_θ(yes|ξ) −
   S_θ(no|ξ)", with commitment time defined as the first
   pre-onset position where the induced winner matches the
   eventual answer "with sufficient margin and does not later"
   change. The δ that R3-7 tracks *is* Zhang's δ, down to the
   notation.
2. **The two-threshold hysteresis rule** — engage above an upper
   threshold, release only below a lower one, so fluctuations
   between thresholds change nothing. Published as control
   theory in 1934 (Schmitt), and published *for LLM decoding*
   in 2026, twice over (§2f): the Cognitive Fatigue paper's
   hysteresis alarm (activation θ = 0.50, deactivation
   θ_low = 0.40, "drawing from control system hysteresis"),
   and EntMTP's "hysteretic binary-τ rule with separate on/off
   thresholds to prevent per-step jitter". The rule is not
   merely old in electronics; it is already the stated
   anti-jitter rule in LLM decoding papers.
3. **Biasing decoding against flip tokens once a margin is
   crossed** — a margin-gated logit-bias correction. Published
   by Ravichandran (§2e, AACL 2026): "a single prefill-margin
   computation … gates a format-appropriate logit-bias
   correction", restoring 77.5% on MedQA conflicts at zero
   harm; and in general form by ITI (Li et al. 2023, §2g) and
   every margin-thresholded decoding intervention since.

What remains that is arguably new is the pairing: ingredient 2
applied to ingredient 1, enforced through ingredient 3, during
reasoning rather than at the answer token. The round-3 brief is
explicit: "A combination claim (A+B+C) does not count even if
that exact triple is unpublished." And here the triple is barely
unpublished in substance: Zhang defines the signal and the
margin-stability notion; Cognitive Fatigue / EntMTP define the
two-threshold rule for LLM decoding signals; Ravichandran
defines the margin-gated logit bias. The only element no cited
paper states is "the latch is applied to the *answer* preference
*during reasoning*" — and §4 shows that element cannot be
stated precisely enough to implement, because "answer family"
has no definition on R3-7's own datasets.

There is a further dilemma, parallel to the one the R2-7 review
found (gate vs filter) and the R3-1 review found (value head vs
dynamics model). As specified, the latch "biases decoding
against tokens that would flip the answer". There are only two
ways to implement that bias: (i) as a logit bias on the tokens
that *verbalise* the rival answer — in which case it is a
decoding constraint / output filter, i.e. constrained decoding,
and the brief excludes wrapper tricks, and the R2-7 standard
applies (a thresholded constraint on a published signal is the
thresholded endpoint of a published intervention, not a new
principle); or (ii) as a bias on *reasoning* tokens that would
lead to the rival answer — in which case the implementer needs
a classifier mapping every reasoning token to the answer family
it favours, which is itself a probe / value model whose
construction is the whole problem, and which the proposal does
not specify. Either implementation collapses into an existing
category, or into an unspecified sub-problem. The proposal
cannot have it both ways: it cannot be a new *mechanism* and
also be implementable by reading a published δ and constraining
decoding.

## 2. Closest prior art (full citations)

### (a) The signal, the notation, and the stability definition — Zhang et al.

Zhang, Long, Wei-neng Chen, Feng-feng Wei, and Zi-bo Qin. "When
Does a Language Model Commit? A Finite-Answer Theory of
Pre-Verbalization Commitment." arXiv:2605.06723 (7 May 2026).
"We study this question through a narrow computable object:
*finite-answer preference stabilization*. For a model state and
specified answer verbalizers, we project the model's own
continuation probabilities onto a finite answer set; in binary
tasks this yields an exact log-odds code, δ(ξ) =
S_θ(yes|ξ) − S_θ(no|ξ). … In controlled delayed-verdict tasks
with Qwen3-4B-Instruct, the contextual finite-answer projection
stabilizes before the answer is parseable, with 17–31 token
mean lead. … exact steering shows local sensitivity of δ but
not reliable generation control."

Two things in this paper cut against R3-7. First, δ is Zhang's
object, not R3-7's: the proposal tracks "the model's preference
between the top two candidate answers … as a log-odds δ", which
is Zhang's definition verbatim for the binary case, and Zhang
already defines commitment as the winner matching the eventual
answer "with sufficient margin" and not later changing — i.e.
the single-threshold stability notion R3-7 claims to go
beyond. Second, Zhang's own diagnostic separates measurement
from control: steering δ shows "local sensitivity … but not
reliable generation control". The paper that publishes the
signal reports that moving it does not reliably move
generation — which is exactly what R3-7's latch needs to do.

### (b) The commitment boundary, measured causally, and used for early exit — Scalena et al.

Scalena, Daniel, Sara Candussio, Luca Bortolussi, Elisabetta
Fersini, Malvina Nissim, and Gabriele Sarti. "Beyond the
Commitment Boundary: Probing Epiphenomenal Chain-of-Thought in
Large Reasoning Models." arXiv:2606.13603 (2026). "We use answer
logits at the end of each reasoning step to estimate each step's
causal importance to the final answer … we find that reasoning
typically crosses a commitment boundary, a sharp transition from
transient intermediate guesses to a stable, high-confidence
answer. This transition often happens in a single step, well
before the model's reasoning block ends, and is followed by
epiphenomenal CoT steps that leave the final answer probability
unaltered. … We leverage this property for early-exiting
reasoning blocks at the commitment boundary location, reducing
the length of CoTs up to 55% with negligible impact on model
performance."

This is the commitment phenomenon R3-7 targets, measured with
the same answer-logit signal, with the same single-step
transition structure — and, crucially, with the finding that
cuts against the latch's premise: commitment is typically a
*sharp single-step transition*, not a noisy oscillation around
a threshold. If the answer preference crosses once, sharply,
and then stays put, there is nothing for hysteresis to smooth:
a single threshold and a Schmitt latch make the same decision
at the same step, and the latch's band is dead weight. The
oscillation R3-7 is built to suppress is, on Scalena's
evidence, not the typical regime — it is the transient before
the boundary, where the model has not yet committed and the
latch must not yet have engaged.

### (c) Overcommitment is the disease, not the cure — the Commit-Abstain Circuit

Nguyen, Vy, et al. "The Commit-Abstain Circuit: Why Language
Models Hallucinate Instead of Abstaining." arXiv:2609.32964
(Sep 2026), NeurIPS 2026. "Framing hallucination as unsupported
commitment: the model commits despite exhibiting signals of
unanswerability. Using causal gating, we identify a
Commit-Abstain Circuit (CAC), a sparse, causally localised
subset of attention heads and MLP sublayers underlying this
decision. Across ten LMs (3B–14B) … the CAC exhibits a
recurring accumulate-yet-undercorrect pattern: commitment-
promoting components build up commitment in earlier layers,
while abstention-promoting components act later as corrective
signals that are often insufficient to overturn the accumulated
commitment."

R3-7 prescribes *more* commitment, earlier and harder to
reverse, for a failure mode the 2026 literature identifies as
*excess* commitment that corrective signals cannot overturn.
The CAC paper's "intrinsic commit-abstain margin" is the same
kind of object as R3-7's δ, and its finding is that the margin
already accumulates too easily. A latch that makes commitment
stickier makes the accumulate-yet-undercorrect pattern worse
by construction: once latched to a wrong answer family, the
model needs δ to fall below the *lower* threshold — a larger
contrary-evidence burden than the single-threshold rule
imposes — before it can correct itself. The proposal's own
distinct prediction (gain grows with oscillation rate) has the
sign backwards for the documented failure: the Feynman Trap
(§2d) shows models committing to *incorrect* answers in the
first half of the chain (median 64–145 tokens) — early
commitment to a wrong answer is the failure, and a latch
engaged at that point locks it in.

### (d) Flips are often corrections, not noise — the Feynman Trap and Decide Early

"The Feynman Trap: When Chain-of-Thought Reasoning Undermines
Correct Intuitions in Language Models" (OpenReview, 2026).
"LLMs which answer correctly under zero-shot conditions
frequently produce wrong answers when prompted to reason
step-by-step. … Across four 7B-class models on GSM8K, 9.5–
88% of zero-shot-correct answers are flipped to incorrect by
CoT … Temporal analysis showing models commit to incorrect
answers in the first half of the reasoning chain (median
64–145 tokens). … Self-consistency (SC@5) rescues 9–67% of
flips."

Datta, Ayan, et al. "Large Language Models Decide Early and
Explain Later." arXiv:2604.22266 (2026). "We study the
evolution of predicted answers over reasoning steps using
forced answer completion … we find that predicted answers
change in only 32% of queries. Moreover, once the final answer
switch occurs, the model generates an average of 760 additional
reasoning tokens per query. … simple heuristics, including
probe-based stopping, can reduce reasoning token usage by 500
tokens per query while incurring only a 2% drop in accuracy."

Together these bound the headroom for a latch from both
sides. The Feynman Trap shows the flips R3-7 would suppress
include correct→incorrect flips that a latch engaged early
would *preserve* (the model commits to the wrong answer
mid-chain and the latch stops it flipping back), and
self-consistency — the proposal's un-named competitor —
already rescues 9–67% of them. Datta shows answers change in
only 32% of queries at all, and that the cheap exploit of the
same stability signal is to *stop* (early exit, −500 tokens,
−2% accuracy), not to bias decoding. The latch's claimed
mechanism (bias decoding against flips) is the expensive,
risky version of an intervention whose cheap version
(stop when stable) is published and whose benefit is
already measured.

### (e) The margin-gated logit-bias implementation, published — Ravichandran

Ravichandran, Sridurgesh. "Mechanistic Evidence Routing in
Transformers: Margin-Gated Intervention for Retrieval-Conflict
Hallucination." AACL 2026 (ACL Anthology 2026.aacl-long.100).
"When a language model ignores retrieved evidence and answers
from memory instead, this is not a knowledge failure … It is
a routing failure: the model commits to its parametric answer
despite the evidence signal. … A single prefill-margin
computation detects routing failures (AUC ≥ 0.93 across six
model-dataset pairs) and gates a format-appropriate logit-bias
correction. On MedQA multi-option conflicts, this achieves
77.5% restoration at zero harm, exceeding the strongest
prompting baseline by 67.5 pp and matching domain-matched ITI
without training data."

This is R3-7's implementation, published: a margin computation
gates a logit-bias correction that stops the model committing
to the wrong answer. The differences are the signal's source
(prefill margin vs chain-time δ) and the direction (bias
*toward* the evidence answer vs bias *against* the rival
answer) — a change of input and sign, not of mechanism. Note
also that Ravichandran localises "the causal commitment locus
(a five-head cluster, joint flip rate 88.6%)" — the commitment
decision already has a published causal locus, and R3-7's
latch does not engage with it: it reads δ off the output
distribution, not off the circuit that produces commitment.

### (f) The two-threshold rule itself, for LLM decoding — Cognitive Fatigue and EntMTP

"Cognitive Fatigue in Autoregressive Transformers:
Formalization and Measurement." arXiv:2605.30981 (ICML 2026).
"We introduce the Fatigue Index (FI) … To make these signals
actionable, we introduce … a hysteresis-based alerting scheme
with fewer false triggers. … the FI must continuously exceed
the activation threshold to trigger an alarm and must fall
below the deactivation threshold to clear it" (θ = 0.50,
θ_low = 0.40). "Drawing from control system hysteresis, this
paper sets two thresholds — an activation threshold θ = 0.50
and a deactivation threshold θ_low = 0.40."

"EntMTP: Accelerating LLM Inference with Entropy Guided Multi
Token Prediction." arXiv:2606.27550 (2026). "ENTMTP^τ, a
hysteretic binary-τ rule with separate on/off thresholds to
prevent per-step jitter" in switching speculative-decoding
tree topologies by a running entropy estimate.

Neither paper latches an *answer* preference — that is the
honest gap. But the claim "a two-threshold hysteresis rule
applied to a decoding-time signal" is published for LLMs in
2026, twice, with the same stated purpose R3-7 gives:
preventing per-step jitter / false triggers from a noisy
signal. The remaining move — change the signal from a fatigue
index or an entropy estimate to δ — is a change of input to a
published rule, of exactly the kind the R2-7 review judged
insufficient when the gate primitive was published and only
the input signal was swapped (Hintsanen's gate fed by
Pandey's signal). R3-7 is the same move with a different rule:
a published hysteresis rule fed by a published δ.

### (g) The commitment rule, the confidence signal, and the trivial baselines — Credal, CoT-decoding, TASR, Settle

Manchingal, Shireen Kudukkil, Sofiia Nikolenko, and Fabio
Cuzzolin. "Credal Large Language Models for Semantic Commitment
under Uncertainty." arXiv:2608.23244 (Aug 2026). "We derive a
single commitment rule: the model commits to an answer only
when its lower probability exceeds the upper probability of
every alternative, and otherwise returns the set of answers
that no plausible predictor rules out. … Credal Token
Commitment (CTC) applies it to answer tokens … Credal Semantic
Commitment (CSC) applies the rule to their meaning clusters."
Evaluated on Gemma-2-9B, Llama-3.1-8B, Qwen2.5-7B.

Wang et al. "Chain-of-Thought Reasoning without Prompting"
(CoT-decoding). arXiv:2402.10200 (2024). Branches on top
first tokens, continues each greedily, and selects the branch
whose final answer is decoded with the highest confidence —
"answer confidence (Δ): for an answer, the average margin
between the highest- and second-highest token probabilities
at each answer token position". The top-1 minus top-2 margin
as an answer-selection signal is published since 2024, on
GSM8K and commonsense tasks — R3-7's own datasets.

"TASR: Training-Free Adaptive Stopping for Iterative
Retrieval." arXiv:2606.13814 (2026). "A one-line predicate
that fires when the model repeats its previous-round
normalized answer *and* the isotonically calibrated logit
margin exceeds 0.25. … the logit margin achieves 40× better
class-conditional separation" than verbalised confidence.
A single-threshold logit-margin rule, training-free, with the
threshold fixed across 32 configurations — R3-7's
single-threshold baseline, published as a method in its own
right.

"Settle: Learning When to Stop Reasoning." arXiv:2609.38997
(2026). "Settle learns when to stop from answer stability in
completed traces. … On MATH-500 with Qwen3-4B, Settle reduces
token count by 40% with a 0.5-percentage-point decrease in
accuracy." And "Early Stopping Chain-of-thoughts in Large
Language Models" (ES-CoT, arXiv:2509.14004): "stop thinking
when the answer stabilizes", run-length of identical step
answers, −16.08% tokens at comparable accuracy. And "The
Detection–Extraction Gap" (arXiv:2604.06613): early exit at
the commitment boundary "prevent[s] post-commitment
overwriting, yielding gains of up to 5.8 pp" on thinking
models. The commitment-stability signal's established use is
*stopping*, and stopping already delivers R3-7's headline
benefit (accuracy preserved or improved by not letting later
tokens overwrite a settled answer) without biasing any token.

## 3. A trivial / established baseline can do the same

Six separate established routes cover R3-7's claimed effects,
on its own named datasets:

1. **Single-threshold commit (hysteresis width 0)** — the
   proposal's own named baseline, and the nested model: set
   the lower threshold equal to the upper and the latch is a
   single-threshold commit. Any gain the latch shows over
   greedy must be shown over this rule, and the rule uses
   the identical δ. The latch's entire claimed advantage is
   the band width — a parameter, not a mechanism.
2. **Early exit / stop at commitment** — Scalena et al. (§2b,
   −55% CoT length, negligible accuracy loss), Settle (§2g,
   −40% tokens on MATH-500, −0.5 pp), ES-CoT (§2g, −16%
   tokens), Datta et al. (§2d, −500 tokens, −2% accuracy),
   and the Detection–Extraction Gap's baee (§2g, +1–5 pp by
   preventing post-commitment overwriting). All exploit the
   same stability signal; stopping is strictly simpler than
   biasing decoding, and baee already posts an accuracy *gain*
   from the same phenomenon.
3. **Self-consistency majority vote** (Wang et al.,
   arXiv:2203.11171, 2023) — the Feynman Trap's own
   mitigation: SC@5 rescues 9–67% of flips (§2d). Majority
   vote over sampled chains is the established answer to
   "mid-chain noise flips the answer", and it needs no δ, no
   thresholds, and no definition of "answer family".
4. **CoT-decoding confidence selection** (Wang et al.,
   arXiv:2402.10200, §2g) — branch on top first tokens and
   pick the branch with the highest top-1 minus top-2 answer
   margin, on GSM8K. Same margin, same datasets, published
   2024.
5. **Margin-gated logit bias** (Ravichandran, §2e) — the
   latch implemented honestly: a margin computation gates a
   logit-bias correction. This is route 1's implementation,
   published, with 77.5% restoration at zero harm on its
   task.
6. **A prompt-classifier / answer-stability filter** — read δ
   off the chain at each step (Zhang's projection) and, once
   stable, force the final answer to the stable candidate
   (constrained decoding to the committed verbaliser set).
   This is the latch with the bias made explicit as a final-
   answer constraint, and it needs no latch state at all.

The one signature no baseline can trivially fake — "widening
the hysteresis band monotonically reduces flip rate while
first hurting accuracy only past a threshold" — is true by
construction of any two-threshold rule: a wider band is a
stronger prior toward the first-crossing answer, so flip rate
falls monotonically as the band widens, and accuracy falls
once the band is wide enough to lock in wrong first crossings.
Passing it would show the implementation is a Schmitt trigger,
not that a Schmitt trigger is new — the same "true by
parameterisation" flaw the R3-1 review found in the spectral
signature there.

## 4. What is genuinely good — and five mechanism problems that sink it

The diagnosis is worth stating: models do flip between
answers mid-chain, the flips are measurable (Zhang's δ,
Scalena's boundary, Datta's 32% change rate), and the test
plan is sound in its choice of datasets and model — GSM8K,
MATH-500, StrategyQA, Qwen2.5-7B-Instruct are all public, and
the single-threshold baseline is the right control for the
locus claim. Credit where due: the discovery agent named
Zhang et al. and the commit–abstain literature honestly,
claimed no score, flagged the "answer family" problem itself,
and ranked this 7th of 8 instead of claiming novelty. That
honesty is why it was worth the full review.

It still fails, for five mechanism problems — three are in the
proposal itself, two are in its premise:

**(i) "Answer family" is undefined, and on R3-7's own datasets
it cannot be defined without collapsing the proposal.** For
StrategyQA the answer set is {yes, no} and δ is Zhang's exact
log-odds — but that is exactly the case Zhang already solved,
and the latch adds nothing to a binary δ that Zhang already
defines stability for. For GSM8K and MATH-500 the answers are
open numbers ("42", "42.0", "$42", "forty-two", "42 apples"):
there is no finite answer set, no canonical pair of "top two
candidate answers", and no specified verbaliser set, so δ
between "the top two candidate answers" is not a computable
object. The implementer must choose: parse the chain's current
numeric guess at each step (a parser, with extraction errors
— the Feynman Trap's own corrected flip rates exist because
extraction is unreliable), or define δ over answer *tokens*
at the final-answer position (in which case there is no
mid-chain δ to latch on, because the answer token has not
been reached). Either choice is a different mechanism from the
one proposed, and the proposal chooses neither. A test whose
central variable is undefined on two of its three datasets
cannot falsify the idea; it can only test one arbitrary
implementation of it — the same flaw the R2-7 review found
in the gate's unspecified fallback and the R2-4 review found
in the rejection signal.

**(ii) The latch's bias is a decoding constraint — the R2-7
dilemma, in the answer domain.** §1's dilemma applies
verbatim: biasing decoding against flip tokens is either a
logit bias on answer verbaliser tokens (constrained decoding,
Ravichandran's published margin-gated correction, §2e) or a
bias on reasoning tokens that requires a token→answer-family
classifier the proposal does not specify (§1(ii)). The
discovery file itself names this: "the latch's bias is a
decoding constraint — the same implementation dilemma that
killed R2-7". The R2-7 review's standard applies: a hard
thresholded version of a published soft intervention is the
endpoint of that intervention, not a new principle. Here the
soft intervention is ITI / margin-gated steering, and the
hard version is the latch.

**(iii) The two-threshold rule is published for LLM decoding
signals.** §2f: Cognitive Fatigue's hysteresis alarm
(θ = 0.50 / θ_low = 0.40) and EntMTP's hysteretic binary-τ
rule are two-threshold rules on decoding-time signals, with
the same stated purpose (prevent per-step jitter / false
triggers). R3-7 changes the signal to δ. Swapping the signal
that feeds a published rule is a change of input, not a new
rule — the R2-7 standard again, applied to the rule rather
than the gate.

**(iv) The premise is backwards: flips are often corrections,
and commitment is often the failure.** Scalena (§2b) finds
commitment is a sharp single-step transition, after which
the answer is stable — leaving no oscillation for hysteresis
to smooth in the typical case. The Feynman Trap (§2d) finds
models committing to *incorrect* answers in the first half
of the chain — early commitment is the failure, and a latch
engaged there locks it in. The CAC (§2c) finds commitment
accumulates too easily and corrective signals are too weak
to overturn it — a latch raises the contrary-evidence burden
for correction (δ must fall below the *lower* threshold,
not merely below the upper one). And Zhang (§2a) finds δ
"tracks the model's eventual output rather than truth" —
latching to δ amplifies a signal that is already known to
track output, not correctness. The proposal's mechanism
fights the direction the 2026 evidence points: the
literature's answer to a settled answer is to *stop*
(Scalena, Settle, ES-CoT, baee), not to bias decoding
against changing it.

**(v) There is no headroom on the headline claim, and the
oscillation it needs is rare.** Datta (§2d): answers change
in only 32% of queries. The latch can only help on the
subset of those where the flip is noise rather than a
correction, and where the flip happens *after* the latch
engages but *before* the answer stabilises on its own —
a narrow window, given Scalena's single-step boundary.
Meanwhile early exit (baee) already posts +1–5 pp from the
same stability phenomenon, and self-consistency already
rescues 9–67% of flips, both without a latch. The proposal's
crossover prediction (gain grows with oscillation rate) is
also confounded: high-oscillation problems are the ones
where the model is genuinely uncertain, i.e. where its first
crossing is most likely wrong — so the latch's gain on that
slice is offset by its lock-in losses on the same slice, and
the proposal pre-registers no split that separates
noise-flips from correction-flips.

## 5. Scoring rationale

- **(1) Mechanism novelty — 4/20.** The pairing (Schmitt
  latch × Zhang's δ, during reasoning) has no exact published
  match, which earns partial credit above R2-9's 4 only in
  the sense of tying it — both killed by the density of the
  neighbourhood, but R2-9 had an exact 2017 hit and R3-7
  does not. But δ is Zhang's object down to the notation,
  the two-threshold rule is published for LLM decoding
  (Cognitive Fatigue, EntMTP), and the bias is a published
  margin-gated logit correction (Ravichandran, ITI). The
  hard/soft and one-/two-threshold distinctions are decision
  rules, not mechanisms, and the brief excludes combinations
  even when the exact pairing is unpublished. Below R2-7
  (5), whose pairing at least had no published rule for the
  same signal, and below R3-1 (7).
- **(2) No prior art — 4/20.** No single paper latches an
  answer preference with a Schmitt trigger during reasoning
  — the honest finding of every search so far. But Zhang
  defines δ and margin-stability, Scalena measures the
  commitment boundary with the same answer logits and uses
  it for early exit, the CAC paper defines the same margin
  and finds overcommitment, Credal publishes a commitment
  rule on the same models, and Cognitive Fatigue / EntMTP
  publish the two-threshold rule for LLM decoding. The gap
  is the exact (δ, hysteresis, reasoning) triple, which is
  not a novelty gap. Same as R2-7 (4), below R3-1 (5).
- **(3) Cannot be done by a trivial baseline — 3/20.**
  Single-threshold commit is the nested model (band width
  0) using the identical δ; early exit at the commitment
  boundary (Scalena, Settle, ES-CoT, baee) exploits the same
  stability signal more cheaply and already posts +1–5 pp;
  self-consistency rescues 9–67% of flips; CoT-decoding
  selects by the same top-1 minus top-2 margin since 2024;
  margin-gated logit bias is the latch implemented honestly.
  The only claimed advantage over the single-threshold rule
  is the band width, a parameter. Same as R2-7 (3) and R2-9
  (3), below R3-1 (5).
- **(4) Testable on public data — 15/20.** GSM8K, MATH-500,
  StrategyQA, Qwen2.5-7B-Instruct — all public and well
  specified, and the single-threshold baseline is the right
  control. Loses 5 points because "answer family" and hence
  δ are undefined on GSM8K and MATH-500 (§4(i)), so the
  test as written tests one arbitrary implementation, and
  because the oscillation-rate split is defined by the
  model's own δ trajectory rather than by a property of the
  problem, so the crossover slice is constructed by the
  treatment.
- **(5) Falsifiable — 12/20.** The crossover prediction
  (gain grows with oscillation rate, zero where there is
  none) is real, sharp, and measurable. Loses 8 points
  because passing it would not distinguish the latch from
  single-threshold commit (same crossover, same δ), from
  early exit (same stability signal, same crossover), or
  from self-consistency (same flip-rescue pattern); because
  the hysteresis-band signature is true by construction
  (§3); and because no kill threshold was pre-registered
  in discovery, and no split separates noise-flips from
  correction-flips (§4(v)).

**Total: 38/100 — KILL.** Lowest in round 3 so far (R3-1 50,
R3-2 43, R3-3 42); below R2-7 (41), R2-4 (47), R2-2 (54);
above only R2-9 (36) and R2-8 (40) in the full reviewed set.
Do not build, do not reword, do not re-propose the
hysteresis-latch variant in another domain: the signal is
published with its stability definition, the commitment
phenomenon is published with early exit as its exploit, the
two-threshold rule is published for LLM decoding, the
margin-gated logit-bias implementation is published, and the
one undefined term — "answer family" — cannot be defined on
the proposal's own math datasets without collapsing into a
parser or a final-answer constraint. The oscillation failure
is real; this mechanism is not new, and its premise points
the wrong way: the 2026 literature says models overcommit,
not undercommit.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be:
plain Qwen2.5-7B-Instruct greedy as the control;
**single-threshold commit** (upper = lower threshold, same δ,
same verbaliser set) as the nested-model baseline;
**early exit at the commitment boundary** (Scalena et al.,
arXiv:2606.13603; Settle, arXiv:2609.38997) as the
same-signal, stop-instead-of-bias baseline;
**self-consistency @5** (Wang et al., arXiv:2203.11171) as
the flip-rescue baseline; **CoT-decoding confidence
selection** (arXiv:2402.10200) as the same-margin baseline;
and **a margin-gated logit-bias correction** (Ravichandran,
AACL 2026) as the latch-implemented-honestly reference. All
comparisons must use the *same* δ definition and the *same*
verbaliser/parser set for the latch, the single-threshold
rule, and the logit-bias reference, so the only difference is
the hysteresis band, and must be run on StrategyQA (where δ
is exact) separately from GSM8K/MATH-500 (where the answer
family must be defined by a pre-registered parser, with
extraction errors reported).

Pre-registered conjunctive kill threshold — all five, or KILL:

1. **≥ +2.0 pp** exact-match over the best baseline overall
   on GSM8K + MATH-500 + StrategyQA;
2. **≥ +3.0 pp over single-threshold commit** on the same
   sets — the latch must beat its nested model, not just
   greedy;
3. **≥ +2.0 pp over early exit at the commitment boundary**
   on the same sets — the latch must beat stopping on its
   own signal, not just the training-free baseline;
4. **≥ +2.0 pp over self-consistency @5 at matched compute**
   on the high-oscillation slice, AND ≤ +0.5 pp on the
   no-oscillation slice (the crossover);
5. **Flip-rate reduction attributable to the band, not the
   threshold**: at matched flip rate, the latch must beat
   the single-threshold rule by ≥ +1.0 pp — i.e. the band
   must add accuracy beyond what any threshold that
   achieves the same flip rate achieves, or the band is
   just a stricter threshold.

On the published evidence this threshold was unreachable in
principle for the accuracy bars: early exit already posts
+1–5 pp from the same stability phenomenon, self-consistency
already rescues 9–67% of flips, Scalena shows commitment is
typically a sharp single-step transition with nothing for
hysteresis to smooth, and bar 5 requires beating a threshold
that achieves the same flip rate — which differs from the
latch only in where the decision is enforced. The experiment
could only have shown that a published signal also works when
carried by a published two-threshold rule.

## 7. Where round 3 stands

Four of the eight round-3 candidates are now adversarially
reviewed, all KILL: R3-1 (50), R3-2 (43), R3-3 (42), R3-7
(38). R3-7 is the lowest round-3 score so far, and the
pattern across the round is now the one the discovery file
itself predicted: the failures are not same-name papers but
translations that collapse — the field's math, once written
down for tokens, turns out to be something LLMs already do
(R3-4's softmax, flagged in discovery), a published rule fed
a new signal (R3-7), or a published construction ported to a
new axis or domain (R3-1). The remaining unreviewed
survivors are R3-4, R3-5, R3-6 and R3-8, each with a named
collapse risk in the discovery file. Nothing in round 3 has
come within 30 points of the 80 bar.

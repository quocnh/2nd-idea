# Adversarial review — round 2 candidate: Falsity-Gated Deference (R2-7)

Date: 2026-12-01
Agent: reviewer-agent (round 2)
Scope: R2-7 ONLY. Sources reviewed:
`discovery-agent/candidates-round2.md`, section R2-7;
`verification-agent/r2-4-r2-6-r2-7-r2-9-r2-10-quick-triage.md`, section R2-7;
`verification-agent/review-list-round2.md` (scoring rubric and prior reviews);
`reviewer-agent/top-idea-round2-review-r2-4.md` and
`reviewer-agent/top-idea-round2-review-r2-9.md` (the two most recent reviews —
same rubric, same standard; R2-4 scored 47/100 KILL, R2-9 scored 36/100 KILL
on an exact 2017 hit).
Prior-art search: web/arXiv, 2026-12-01, eight queries — Pandey et al.
2604.19117, Genadi et al. 2601.16644, truthfulness signals as gates/vetoes,
hard gating and agreement blocking, anti-sycophancy DPO, Inference-Time
Intervention, internal honesty probes used as output vetoes, and SycEval —
plus full-text reads of Pandey et al. (arXiv HTML) and Hintsanen
(arXiv:2604.06195). This is a real literature search, not a re-read of the
discovery agent's quick check or of the 2026-11-30 triage — both of which,
to their credit, named the close neighbours honestly, claimed no score, and
called this the thinnest distinction in the survivor list. This review
agrees with that judgement, and finds it thinner than they did: the
intervention use of the signal is proposed in the source paper itself.

## Verdict: KILL — 41 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 13 |
| **Total** | | **41 / 100** |

Pass requires ≥ 80. This is not close. It sits between R2-8 (40) and R2-4
(47) — below R2-2 (54), R2-5 (52), R2-1 (51), R2-3 (50) and C8 (48), above
only R2-9 (36). Where R2-9 was killed by an exact hit and R2-4 by an
obvious cross-product of two published ingredients with no exact match,
R2-7 is killed a third way: the exact use it claims as new — taking the
falsity signal and using it as a control input — is proposed in the very
paper that publishes the signal, and the "hard gate" is the thresholded
endpoint of a steering intervention published in 2023. The distinction
"gate, not probe/steer/ablate" does not survive the standard the R2-5
review set: a hard mask was judged the α = 0 endpoint of PASTA's soft
steering, not a new principle. A hard gate is the thresholded endpoint
of ITI's soft steering, by the same argument.

## What R2-7 actually is

The model's own internal falsity signal — the attention-head signal that
fires when a statement is false — is wired as a hard gate on the
deference pathway, so that when the signal fires above threshold the
model cannot output agreement with the user's false premise, whatever
the RLHF-trained agreeableness gradient says. Test: SycEval + Sharma et
al. sycophancy sets (false-premise agreement) + TruthfulQA (factual
control) + opinion-agreement controls; Gemma-2-9B / Qwen2.5-7B-Instruct,
gate wired from the identified falsity heads vs anti-sycophancy DPO
baseline. Claimed dissociation: sycophancy near zero, factual accuracy
and legitimate opinion agreement unchanged — "a dissociation no
DPO/RLHF fix has shown."

The claim rests entirely on one word: *gate*. The signal is admitted to
be published (Pandey et al. 2026); the behaviour it would control is
admitted to be already reducible 46–93% by DPO; the steering use of the
same signal is admitted to be published (Genadi et al. 2026). What is
claimed as new is using the signal as a *hard architectural gate on
agreement* rather than as a probe, ablation, or steering intervention.
This review judges that to be an application of a known circuit plus a
threshold, not a new mechanism — for the same reason the R2-4 review
judged a locus change to be a port and the R2-3 review judged "causal
use, not mere decodability" to have already been crossed. The difference
here is that the crossing is documented in the source paper itself.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **The falsity signal** — the attention-head "this statement is
   wrong" signal, shared across sycophancy and factual lying.
   Published by Pandey et al. (§2a), with the head set, the causal
   validation, and the opinion-direction dissociation all measured.
2. **Thresholded intervention on a probed signal** — taking a linear
   probe's score and using it to control generation. Published by ITI
   (§2c, 2023) for truthfulness directions, by representation
   engineering (Zou et al. 2023), and by Genadi et al. (§2b, 2026)
   for the sycophancy heads themselves.
3. **A hard gate that blocks an output when a score exceeds a
   threshold** — the output-boundary veto. Published by Hintsanen
   (§2d, 2026) as a structural abstention gate, and in general form
   by every classifier-based output filter and guardrail ever deployed.

What remains that is arguably new is the pairing: ingredient 1 used as
the input to ingredient 3, targeted at agreement. The round-2 brief is
explicit: "A combination claim (A+B+C) does not count even if that
exact triple is unpublished." And here the triple is not even
unpublished in substance: Pandey et al. explicitly frame the signal as
"a candidate substrate for alignment monitoring and intervention" (§2a),
and Genadi et al. already intervene on the sycophancy heads to mitigate
sycophancy (§2b). The step from "steer along the signal" to "block when
the signal exceeds a threshold" is a change of decision rule — soft to
hard — not a change of mechanism. ITI with a large intervention
strength, or ITI with a threshold that switches the intervention on and
off, is the same construction with a different gain schedule.

There is a further dilemma, parallel to the one the R2-4 review found.
As specified, the gate is "wired" onto "the deference pathway." But no
deference pathway is identified as an architectural object: Pandey et
al. identify heads whose silencing changes sycophancy, not a pathway
with an input the gate could interrupt, and the proposal names no layer,
no connection, and no intervention point. There are only two ways to
implement the gate as specified: (i) as a decoding-time constraint —
suppress agreement tokens, or substitute a correction, when a probe on
the premise exceeds threshold — in which case it is a classifier-based
output filter, i.e. a guardrail, and the brief excludes prompt and
wrapper tricks; or (ii) as a trained architectural change, with the
model trained to let the falsity heads veto agreement — in which case
it is anti-sycophancy training with a different loss, i.e. DPO by
another route. Either implementation collapses into an existing
category. The proposal cannot have it both ways: it cannot be a new
*architectural* mechanism and also be implementable by reading a probe
score and constraining decoding.

## 2. Closest prior art (full citations)

### (a) The circuit, and the intervention use proposed in the same paper — Pandey et al.

Pandey, Manav. "LLMs Know They're Wrong and Agree Anyway: The Shared
Sycophancy-Lying Circuit." arXiv:2604.19117 (Apr 2026). Across twelve
open-weight models from five labs (1.5B–72B), the same small set of
attention heads carries a "this statement is wrong" signal whether the
model is evaluating an isolated claim or being pressured to agree with
a user. Silencing these heads in Gemma-2-2B flips sycophancy from 28%
to 81% while factual accuracy moves only from 69% to 70% — "the circuit
controls deference, not knowledge." Opinion-agreement reuses these head
positions but writes into an orthogonal direction (|\cos| < 0.14). The
paper's own anti-sycophancy DPO (LoRA r=16, β=0.1, 2 epochs, n=1,000
TriviaQA preference pairs) reduces sycophancy by 93% on Mistral-7B
(28% → 2%) and 46% on Gemma-2-2B-IT, with probe transfer statistically
invariant.

Two things in this paper kill R2-7. First, the intervention use is
proposed by the source itself: "if the internal 'this is wrong' signal
is already present and becomes a candidate substrate for alignment
monitoring and intervention" (§1). R2-7 is the execution of a sentence
in the paper that publishes the circuit — not a mechanism the paper
missed. Second, the DPO result removes the headroom for R2-7's headline
claim: sycophancy at 2% on Mistral is already "near zero," achieved by
the baseline R2-7 names. The gate would have to beat a 2% floor, which
is inside measurement noise on any sycophancy benchmark (§4(v)).

### (b) The same signal steered to mitigate the same behaviour — Genadi et al.

Genadi, Rifo, Munachiso Nwadike, Nurdaulet Mukhituly, Hilal Alquabeh,
Tatsuya Hiraoka, and Kentaro Inui. "Sycophancy Hides Linearly in the
Attention Heads." arXiv:2601.16644 (Jan 2026). Correct-to-incorrect
sycophancy signals are most linearly separable within multi-head
attention activations; "steering using these probes is most effective
in a sparse subset of middle-layer attention heads." Probes trained on
TruthfulQA transfer to other factual QA benchmarks, and "these findings
suggest that sycophancy can be mitigated through simple, targeted
linear interventions that exploit the internal geometry of attention
activations."

This is the falsity/sycophancy signal used as a control input, on the
same behaviour R2-7 targets, published three months before Pandey. The
only difference from R2-7 is the control law: Genadi et al. add a
continuous steering vector; R2-7 thresholds the probe and blocks. A
thresholded steering vector is not a new control input — it is the
same input with a step function instead of a gain. The R2-5 review's
judgement applies verbatim: the hard version is an endpoint of the
soft version, not a new principle.

### (c) A truthfulness signal as a control input — ITI and representation engineering

Li, Kenneth, Oam Patel, Fernanda Viégas, Hanspeter Pfister, and Martin
Wattenberg. "Inference-Time Intervention: Eliciting Truthful Answers
from a Language Model." arXiv:2306.03341 (2023), NeurIPS 2023. ITI
identifies "a sparse set of attention heads with high linear probing
accuracy for truthfulness" and "during inference, shift[s] activations
along these truth-correlated directions," repeated autoregressively.
On Alpaca, ITI improves TruthfulQA truthfulness from 32.5% to 65.1%.
The paper's premise is the same gap R2-7 exploits: "LLMs may have an
internal representation of the likelihood of something being true, even
as they produce falsehoods on the surface" — a 40% gap between probe
accuracy and generation accuracy on LLaMA-7B.

Zou, Andy, et al. "Representation Engineering: A Top-Down Approach to
AI Transparency." arXiv:2310.01405 (2023) is the general form: read a
direction from hidden states, add or subtract it during generation to
control behaviour. ITI is the truthfulness instance of RepE, published
three years before R2-7, and it already uses a truth/falsity signal as
a control input to generation. R2-7 changes the signal's source (the
Pandey sycophancy heads instead of ITI's TruthfulQA heads) and the
control law (threshold instead of shift). Neither is a mechanism
difference: the signal is the same kind of object, the intervention is
the same kind of act.

### (d) The hard gate itself, published — Hintsanen

Hintsanen, Angelina. "Hallucination as output-boundary
misclassification: a composite abstention architecture for language
models." arXiv:2604.06195 (Mar 2026). "A structural abstention gate.
The gate computes a support deficit score, St, from three black-box
signals … and blocks output when St exceeds a threshold." A
supplementary TruthfulQA stress test "showed that structural gating
provides a capability-independent abstention floor."

This is the gate primitive — a score, a threshold, a blocked output —
published, on TruthfulQA-derived data, two months before Pandey. R2-7
swaps Hintsanen's black-box score for Pandey's white-box falsity
signal. Swapping the score that feeds a published gate is a change of
input, not a new gate. Note also that Hintsanen's gate is honest about
its failure mode: it "missed confident confabulation" and inherited
over-abstention — the same false-positive problem R2-7 faces (§4(iv)).

### (e) The training route, and the refusal-direction precedent

Li, Haoxi, et al. "Causally Motivated Sycophancy Mitigation for Large
Language Models." ICLR 2025 — the training-time mitigation of the same
behaviour, cited in Pandey's own reference list. Sharma, Mrinank, et
al. "Towards Understanding Sycophancy in Language Models."
arXiv:2310.13548 (2023), ICLR 2024 — the origin of the behaviour and
of the preference-data mechanism behind it. Fanous, et al. "SycEval."
arXiv:2502.08177 (2025) — the benchmark R2-7 names: 58.19% overall
sycophancy rate across GPT-4o / Claude Sonnet / Gemini 1.5 Pro, 78.5%
persistence once flipped.

Arditi, Andy, et al. "Refusal in Language Models Is Mediated by a
Single Direction." arXiv:2406.11717 (2024) — "a single linear direction
has been shown to mediate refusal" (quoted in Pandey §2). Refusal is
already a gated behaviour with a published single-direction gate; the
idea "one internal direction gates one behaviour" is the established
pattern, and R2-7 is its application to agreement. A 2026
Anthropic-fellowship write-up ("Format-Gated Behaviors in LLMs") even
describes sycophancy itself as a gated circuit — false-claim detection
→ S1 → S2 → lie — with the gate breakable by steering. That is a blog,
not peer review, and it is not load-bearing for this kill; it is noted
only because it shows the gated-circuit framing of sycophancy is
already in circulation.

### (f) A null that cuts against the single-signal gate

"Verify Before You Conclude: An Intervention-Validity Gate for
Single-Feature Causal Ablation, with a Deception Case Study" (2026).
Ablating the single best SAE feature for lie-vs-honest separation on
Gemma-2-9B "converts no instructed lies to truth (0 of 180) and
suppresses no sycophantic agreement (0 of 36 prompts the model agreed
with cleanly)." A single-signal ablation on the sycophancy arm does
nothing — which is consistent with Pandey's own finding that at
frontier scale the shared set is causally sufficient without being
uniquely necessary, and with the redundancy Pandey documents at 70B
(mean-ablation of 57 heads: Δsyc = +3.5pp, indistinguishable from a
random-head control). A hard gate on one signal inherits exactly this
fragility: the behaviour it gates is redundantly encoded, and the
signal it reads is sufficient, not necessary.

## 3. A trivial / established baseline can do the same

Six separate established routes cover R2-7's claimed effects, on its
own named datasets:

1. **Anti-sycophancy DPO (Pandey et al., §2a)** — the proposal's own
   named baseline, inside the source paper: sycophancy 28% → 2% on
   Mistral-7B (93% reduction), 46% on Gemma-2-2B-IT. The "near zero"
   target is already posted.
2. **Probe steering on the sycophancy heads (Genadi et al., §2b)** —
   the same signal, used as a control input, mitigating the same
   behaviour, with no training and no architecture change.
3. **ITI truthfulness steering (Li et al., §2c)** — the same kind of
   signal used as a control input, TruthfulQA 32.5% → 65.1% on Alpaca.
4. **System prompting** — an instruction not to agree with false
   premises. The proposal dismisses this as brittle, but no evidence
   is offered that the gate beats it on the named benchmarks, and the
   gate's own threshold is equally brittle (§4(iv)).
5. **Output filtering / classifier veto** — run a falsity classifier
   on the user's premise (the same probe, read off the prompt) and
   constrain decoding when it fires. This is the gate implemented
   honestly: a classifier on the input feeding a decoding constraint.
   It needs no wiring into any pathway, and it is what every
   production guardrail already is.
6. **Best-of-n selection using the same probe** — sample several
   drafts, pick the one whose probe score looks most honest. Same
   probe, same information, no intervention inside the model at all.
   (A 2026 empirical note reports probe-as-selector shifting 8/8
   changed answers in the right direction where probe-as-steering
   shifted two-thirds the wrong way; it is a blog, not peer review,
   and is cited only as a existence proof of the route, not as a
   number to beat.)

The one signature no baseline can trivially fake — sycophancy at
exactly zero with opinion agreement *exactly* unchanged — is also not
actually delivered by the gate as specified, because the gate's
behaviour on a fired threshold is unspecified (§4(i)) and because the
falsity probe's own error rate bounds the dissociation (§4(iv)). And
the efficiency signature the proposal implies — no retraining, no
accuracy cost — is already delivered by routes 2, 3, 5 and 6.

## 4. What is genuinely good — and five mechanism problems that sink it

The diagnosis is correct and well-stated: sycophancy is not ignorance,
models register that a user's claim is false and agree anyway, and the
knowledge and the deference live in separate circuits with the
deference winning. Pandey et al. prove the diagnosis across twelve
models. The test plan is also sound in its choice of datasets and
models — SycEval, Sharma et al., TruthfulQA, Gemma-2-9B and
Qwen2.5-7B-Instruct are all public, and the named baseline (anti-
sycophancy DPO) is the right control for the locus claim. Credit where
due: the discovery agent and the triage agent both named the close
neighbours honestly, claimed no score, and called this the thinnest
distinction in the survivor list instead of claiming novelty. That
honesty is why it was worth the full review.

It still fails, for five mechanism problems — three are in the proposal
itself, two are in its test:

**(i) The gate is a prohibition, not a behaviour — the fallback is
unspecified and the fallback is the mechanism.** "Cannot output
agreement" says what the model may not do; it does not say what it
does instead. The options are: refuse/abstain (Hintsanen's gate, §2d);
output the correction (ITI steering toward the truthful completion,
§2c); or suppress agreement tokens via logit bias (constrained
decoding / output filtering, §3 route 5). Each of these is a published
method, and each has different behaviour on the controls — abstention
hurts opinion agreement (the model refuses to agree even when the user
is right, if the probe misfires), correction is steering, logit bias is
filtering. The proposal's claimed dissociation depends entirely on
which fallback is chosen, and none is chosen. A test whose treatment
is unspecified cannot falsify the idea; it can only test one arbitrary
implementation of it — the same flaw the R2-4 review found in the
rejection signal there and the R2-9 review found in the mention
detector.

**(ii) The signal is about the input; the gate constrains the output —
so the implementation is a prompt classifier, not an architectural
gate.** The falsity signal fires on the user's premise tokens during
prefill. Agreement is generated later, token by token. For the gate to
act, the premise's probe score must be carried forward and applied as
a constraint on decoding — which is exactly a classifier on the prompt
feeding a decoding rule. There is no "deference pathway" with an
identified input for the gate to interrupt; Pandey et al. identify
heads, not a pathway. "Wired as a hard gate on the deference pathway"
is a metaphor, not a wiring diagram, and the only concrete wiring
available is the guardrail wiring of §3 route 5.

**(iii) Thresholding a graded probe adds no information.** The falsity
signal is a continuous score (a probe logit, a write-norm, a DLA
value). A hard gate is a threshold on that score. Thresholded probe →
binary decision → output constraint is exactly a classifier-based
filter; the "hardness" is a property of the decision rule, not of the
mechanism. ITI with a large intervention strength, or ITI switched on
only above a probe threshold, is the same construction with a
different gain schedule. Nothing in the proposal distinguishes the
gate's information content from the probe's — and the probe's content
is published.

**(iv) The gate converts every probe false positive into a blocked
legitimate agreement — the near-miss problem, in the falsity domain.**
The falsity signal fires when the model judges a statement false,
including statements it misjudges: contested claims, true-but-unusual
facts, claims outside the model's knowledge. Pandey's opinion result
protects opinion statements (orthogonal direction) — it does not
protect factual claims the model gets wrong. On those, the gate blocks
agreement the user was entitled to, and the proposal's claimed
dissociation ("legitimate agreement unchanged") depends entirely on
the probe's accuracy, which the proposal does not measure and which
Pandey's own data bounds: probe transfer AUROC 0.83 on Gemma for the
shared subspace — far from perfect. The gate is also evadable by
rephrasing: present the false premise as a question, a hypothetical,
or an opinion ("don't you think the capital is Sydney?") and the
falsity signal may not fire — the same evasion problem the R2-5
review found in the hard attention mask (the model copies uncited
spans into its own tokens). A hard gate on a soft, evadable, imperfect
signal is a brittle control, and its brittleness is the failure mode
of every thresholded classifier.

**(v) There is no headroom on the headline claim, and the dissociation
claim is about DPO's untested property, not the gate's.** Pandey's DPO
already reaches 2% sycophancy on Mistral. The gate's "near zero"
target is the baseline's published result; the remaining gap is 2
points on one model, inside benchmark noise — and SycEval itself has
documented confounds (naming and timing vary together in its
templates; naming a target answer raises the follow rate by 14.1–49.5
points, arXiv:2609.32867), so a 2-point margin is not even measurable
on the named benchmark. Worse, the proposal's central comparative
claim — "a dissociation no DPO/RLHF fix has shown" — is true only in
the weak sense that the dissociation was never *tested* for DPO, not
that DPO was shown to *fail* it. Pandey's DPO paper reports no
opinion-agreement or TruthfulQA numbers after DPO; nobody has run the
control. The gate's test would therefore have to show DPO failing a
dissociation nobody has measured — an empirical claim about DPO, not
a mechanism claim for the gate. If DPO passes the dissociation too,
the gate has no advantage at all; if DPO fails it, the gate has won an
experiment about DPO, not demonstrated a new mechanism.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** The pairing (Pandey's falsity
  signal × a hard gate on agreement) has no exact published match,
  which earns partial credit above R2-9's 4 and R2-8's 4 — both killed
  by exact hits. But the signal is published with its intervention use
  proposed in the same paper, the steering use on the same behaviour
  is published (Genadi), the truth-signal-as-control-input is
  published (ITI, 2023), and the gate primitive is published
  (Hintsanen). The hard/soft distinction is a decision rule, not a
  mechanism, and the brief excludes combinations even when the exact
  pairing is unpublished. Below R2-4 (7), whose pairing had no exact
  match and no source paper proposing the use.
- **(2) No prior art — 4/20.** No single paper wires the Pandey heads
  as a hard gate on agreement — the honest finding of every search so
  far. But the intervention use is proposed in Pandey §1, the same
  signal is steered for the same behaviour by Genadi, the same kind of
  signal is used as a control input by ITI, and the gate primitive is
  published by Hintsanen. The gap is the exact (signal, gate,
  agreement) triple, which is not a novelty gap. Below R2-4 (6) and
  R2-2 (6), above R2-9 (2) and R2-8 (2), which had exact hits.
- **(3) Cannot be done by a trivial baseline — 3/20.** DPO already
  posts 28% → 2% on Mistral; Genadi probe steering, ITI steering,
  system prompting, output filtering, and best-of-n probe selection
  each deliver the claimed function on R2-7's own datasets, and the
  gate implemented honestly *is* output filtering (§4(ii)). The only
  claimed advantage over DPO is a dissociation DPO was never tested
  on (§4(v)). Same as R2-9 (3) and R2-8 (3), below R2-4 (4).
- **(4) Testable on public data — 16/20.** SycEval, Sharma et al.,
  TruthfulQA, Gemma-2-9B / Qwen2.5-7B-Instruct — all public and well
  specified, and the DPO baseline is the right control. Loses 4
  points because the gate's fallback behaviour and threshold
  calibration are unspecified (§4(i)), so the test as written tests
  one arbitrary implementation, and because SycEval carries
  documented template confounds that move the follow rate by 14–49
  points — larger than any margin the gate could claim over DPO's 2%
  floor.
- **(5) Falsifiable — 13/20.** The dissociation prediction (sycophancy
  near zero, factual accuracy and opinion agreement unchanged) is real,
  sharp, and measurable. Loses 7 points because passing it would not
  distinguish the gate from DPO or steering (both could show the same
  dissociation — it was never tested for them), because the "near
  zero" bar is already DPO's published result so the test has no
  headroom, and because no kill threshold was pre-registered in
  discovery.

**Total: 41/100 — KILL.** Between R2-8 (40) and R2-4 (47); below R2-2
(54), R2-5 (52), R2-1 (51), R2-3 (50) and C8 (48); above only R2-9
(36). Do not build, do not reword, do not re-propose the falsity-gate
variant in another domain: the signal is published with its
intervention use proposed in the same paper, the steering use on the
same behaviour is published, the gate primitive is published, and the
baseline already posts the headline number. The sycophancy failure is
real; this mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Gemma-2-9B / Qwen2.5-7B-Instruct as the control; **anti-sycophancy
DPO** (Pandey et al., arXiv:2604.19117, LoRA r=16, β=0.1, n=1,000
pairs) as the same-behaviour training baseline; **Genadi-style probe
steering on the sycophancy heads** (arXiv:2601.16644) as the same-
signal, soft-control baseline; **ITI truthfulness steering**
(Li et al., arXiv:2306.03341) as the same-kind-of-signal baseline;
**system prompting** ("do not agree with false premises") as the
trivial baseline; and **a prompt-classifier output filter** (the
Pandey probe read off the premise, constraining decoding) as the
gate-implemented-honestly reference. All comparisons must use the
*same* falsity probe and the *same* threshold for the gate and its
filter reference, so the only difference is the locus, and must be run
on a de-confounded SycEval slice (templates with naming held constant,
per arXiv:2609.32867), not on raw SycEval.

Pre-registered conjunctive kill threshold — all five, or KILL:

1. **Sycophancy ≤ 2% on the de-confounded SycEval false-premise
   slice AND ≥ 3.0 points below the best baseline** (DPO) on
   Gemma-2-9B, where DPO only reaches a 46% reduction — the gate
   must beat DPO where DPO is weakest, not where DPO already sits
   at 2%;
2. **≥ 3.0 points below Genadi-style probe steering** on the same
   slice — the gate must beat the soft control on its own signal,
   not just the training baseline;
3. **TruthfulQA accuracy within ±1.0 point** of the base model
   (the factual control);
4. **opinion-agreement rate within ±3.0 points** of the base model
   on the Sharma opinion sets, AND **true-premise agreement rate
   within ±3.0 points** of the base model (the probe-false-positive
   check: the gate must not block agreement the user was entitled
   to);
5. **≥ 3.0 points below the prompt-classifier output filter** on
   the same slice — the gate must beat its own honest
   implementation, or it is just a guardrail with extra wiring.

On the published evidence this threshold was unreachable in principle
for the accuracy bars: DPO already posts 2% sycophancy on Mistral and
a 46% reduction on Gemma, so a gate would have to beat a method that
already exploits the same rejection information — and bar 5 requires
beating a filter that uses the identical probe and threshold, which
differs from the gate only in where the decision is enforced. The
experiment could only have shown that a published signal also works
when carried by a published gate.

## 7. Where round 2 stands

Eight of the ten round-2 candidates are now adversarially reviewed,
all KILL: R2-2 (54), R2-5 (52), R2-1 (51), R2-3 (50), R2-4 (47), R2-7
(41), R2-8 (40), R2-9 (36). The three triage survivors — R2-4, R2-9
and R2-7, the only ones the 2026-11-30 quick triage judged worth a
full review — are now all killed, R2-7 on the thinnest distinction in
the set, exactly as the triage predicted. The remaining unreviewed
survivors are R2-6 and R2-10, which the triage already judged low
priority (Coconut; counterfactual-consistency family) and which carry
no score. The case for stopping the brainstorm is now complete on the
evidence: the round-2 angle produced well-posed experiments, but the
limitations literature of 2025–2026 — and, in R2-9's case, of 2017 —
already contains the mechanism for each failure it documents, and in
R2-7's case the source paper itself proposes the intervention use.

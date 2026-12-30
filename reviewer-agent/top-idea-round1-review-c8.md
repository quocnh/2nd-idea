# Adversarial review — round 1 candidate: Self-Perturbation Preference (C8)

Date: 2026-11-30
Agent: reviewer-agent (round 1, C8)
Scope: C8 ONLY. Sources reviewed: `discovery-agent/candidates.md`
(section C8), `verification-agent/c4-c9-quick-triage.md` (§ C8),
`verification-agent/synthesis-review-list.md` (C8 hemmed in by DetailDPO).
Prior-art search: web/arXiv, 2026-11-30, ten queries — DetailDPO
minimal-perturbation pairs, corrupted/perturbed DPO negatives,
self-perturbation preference, DetailDPO exact paper, SPIN self-play
DPO, token-substitution DPO negatives, Ambiguity Awareness
Optimization, synthetic DPO with no human labels, CW-DPO
uncertainty-weighted negatives, SceneAlign perturbation negatives.
This is a real literature search, not a re-read of the discovery
agent's quick check.

## Verdict: KILL — 48 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 8 |
| 2 | No prior art | 6 |
| 3 | Cannot be done by a trivial baseline | 5 |
| 4 | Testable on public data | 15 |
| 5 | Falsifiable | 14 |
| **Total** | | **48 / 100** |

Pass requires ≥ 80. This is not close. It scores below round-1 C1
(54, KILL) and round-2 R2-2 (54, KILL), and below every reviewed
round-2 candidate except R2-8 (40, killed by an exact match
published 24 days earlier). The failure is worse than a missing
exact match: C8 is a combination of two published ideas, and it
removes the one ingredient that makes each of them work — the
ground truth that validates the preference label.

## What C8 actually is

Create a preference pair by taking the model's own response and
perturbing *one token* in it, then train the model (DPO) to prefer
its unperturbed response over the perturbed one — no human pairs,
no judge model, no second model. Test: UltraFeedback (prompts
only; pairs are self-generated) + TruthfulQA (held-out).
Model: Qwen2.5-7B-Instruct, DPO on self-perturbation pairs vs DPO
on human pairs (baseline). Distinct prediction: it should improve
output coherence / factual stability on held-out prompts without
any human labels, and the gain should scale with perturbation
*minimality* (one-token perturbations teach more than random
corruptions, which just teach "prefer fluent text").

## 1. It is a combination, not a single fundamental mechanism

C8 is three published ingredients assembled, with the validating
ingredient of each removed:

1. **Minimal-perturbation DPO pairs** — DetailDPO (below) constructs
   contrastive pairs differing in exactly one detail dimension,
   proves minimal-perturbation pairs concentrate DPO gradient on
   detail-bearing tokens, and reduces detail error rate 42–61%.
   C8's "one token perturbed" is DetailDPO's pair construction
   with the perturbation made *arbitrary* instead of
   *known-wrong*.
2. **Self-generated DPO with no human labels** — SPIN (below)
   fine-tunes by DPO-style self-play, the model discerning its own
   generations from human-annotated data, with no annotator.
   C8's "no human pairs, no judge, no second model" is SPIN's
   self-generation with the human chosen response — the anchor
   that makes the label true — also removed.
3. **Token-level preference signal** — TDPO, AAO, TI-DPO and
   Se-DPO (below) all decompose DPO into per-token contributions
   and weight or re-weight tokens by importance. C8's claim that
   the signal lives at one token is the token-level DPO
   literature's claim, not a new locus.

The round-1 brief is explicit, as the round-2 brief repeated: a
combination claim (A+B+C) does not count even if that exact triple
is unpublished. No search found the exact assembly (self-generated
chosen + random one-token perturbed rejected + text-only DPO,
no ground truth) published as one paper. That is the only thing
that is new, and under the brief's own rule it does not count.

The one element with no direct published counterpart is the
*arbitrariness* of the perturbation: DetailDPO perturbs a
known detail, SceneAlign perturbs a reasoning-critical scene-graph
node, TARS perturbs visual-agnostic prompt tokens under a
semantic constraint. C8 perturbs one token with no stated
selection rule — random, in the candidate as written. But
arbitrariness is not a mechanism; it is the absence of the
selection rule that makes the neighbours work, and it is also
C8's fatal flaw (see §3): a random one-token change has no
guarantee of making the response worse, so the preference label
is assumed, not established.

## 2. Closest prior art (full citations)

### (a) The minimal-perturbation pair, with theory — DetailDPO

Liu et al. "Reducing Detail Hallucinations in Long-Context
Regulatory Understanding via Targeted Preference Optimization."
arXiv:2604.23113 (DetailDPO).

DetailDPO constructs contrastive pairs "differing in exactly one
detail dimension, concentrating DPO gradient signal on
detail-bearing tokens", and "provide[s] theoretical analysis
showing why *minimal detail perturbation* pairs yield gradient
concentration under mild assumptions". Experiments on the
Qwen2.5 family (7B, 14B, 72B) and Llama-3.1-8B reduce the Detail
Error Rate by 42–61% relative to baselines. The rejected response
differs from the chosen in one of five detail types — threshold
value, unit, scope, obligation level, condition — each a
*known* error against human-annotated ground truth (13,000
preference pairs, DetailBench).

This is the single most damaging item. C8's distinct prediction
— "the gain should scale with perturbation *minimality*" — is
DetailDPO's proven theorem and measured result, not a new
prediction. The honest difference is only the source of the
pair: DetailDPO's rejected is a known-wrong detail, C8's is a
randomly perturbed token. That difference cuts against C8, not
for it: DetailDPO's label is true by construction, C8's is
true by assumption. A paper that proves minimality helps *when
the perturbation is a real error* does not leave room for a
paper whose contribution is minimality *without* the error
being real.

### (b) Self-generated DPO with no human labels — SPIN

Chen et al. "Self-Play Fine-Tuning Converts Weak Language Models
to Strong Language Models." arXiv:2401.01335 (2024).

SPIN starts from a supervised fine-tuned model and refines it by
self-play: "the LLM generates its own training data from its
previous iterations, refining its policy by discerning these
self-generated responses from those obtained from
human-annotated data", with an objective equivalent to DPO loss
under logistic loss. It "unlock[s] the full potential of
human-annotated demonstration data" without acquiring additional
human-annotated data, and outperforms DPO supplemented with extra
GPT-4 preference data on several benchmarks.

C8's "no human pairs" half is SPIN's premise, published two
years earlier. The difference — SPIN's chosen is human data,
C8's chosen is the model's own output — again cuts against C8:
SPIN's label is anchored by a human response the model has not
yet matched; C8's chosen is whatever the model already produced,
including its errors. If the model's own response is wrong and
the perturbed token happens to fix it, C8 trains the model to
prefer the wrong answer. SPIN cannot make that mistake by
construction, because its chosen is never the model's own
generation.

### (c) Token-level perturbation as a negative is already the standard move — SceneAlign, TARS, LocalDPO

SceneAlign (ACL 2026, arXiv:2601.05600): "Such methods generate
positive and negative rationale pairs by editing tokens or final
answers (Zhang et al., 2024a; Tan et al., 2025; Zheng et al.,
2024; Zhou et al., 2024)" — token-level perturbation to make a
DPO negative is cited as the *existing* approach SceneAlign
improves on, e.g. "replacing 'skateboard' with 'dog'". Its own
contribution is perturbing reasoning-critical scene-graph nodes
so the negative is "grounded in inaccurate visual facts".
TARS (arXiv:2507.21584): "selectively perturbs visual-agnostic
tokens to induce worst-case distributional shifts" inside a
min-max DPO objective, reducing hallucination rate 26.4% to
13.2% on 4.8k samples with no expert feedback. LocalDPO
(arXiv:2601.04068): treats high-quality real videos as positives
and "generate[s] corresponding negatives by locally corrupting
them", with a region-aware DPO loss — the same
corrupt-the-chosen-to-make-the-rejected pattern in video.

None of these is text-only self-perturbation, and none needs to
be: the pattern "take the good item, perturb it minimally,
prefer the original" is the shared mechanism across modalities,
and every instance that works pairs the perturbation with a
*grounding* constraint (a known detail, a scene-graph node, a
visual-agnostic token, a masked region). C8 is the one instance
that drops the constraint.

### (d) The token-level DPO literature already owns the one-token locus — AAO, TDPO family, Se-DPO

Li et al. "Ambiguity Awareness Optimization." arXiv:2511.23391
(EMNLP 2025): DPO "primarily emphasizes sequence-level
preferences, overlooking the varying importance of individual
tokens"; AAO re-weights tokens by semantic similarity between
the pair, +8.9 points on AlpacaEval 2, +15.0 on Arena-Hard.
Se-DPO (arXiv:2608.09568): "a factual error in a single token
can flip a preference label", and token credit must be derived
from the model's own evolving signals. TI-DPO, TwDPO /
AttentionPO, TDPO (Zeng et al. 2024) all decompose DPO into
per-token contributions. The discovery brief already noted
VisualDeltas / TEMPLE as close in spirit (input perturbation,
other modalities). C8's "one token" is not a new locus — it is
the locus the token-level DPO literature has been working at
since 2024, with the weighting and selection machinery C8
omits.

### (e) The label-noise flaw, measured — SD-DPO and CW-DPO

"Style-Debiased DPO" (arXiv:2609.16532): taking "the model's
own erroneous response as rejected and the gold answer as
chosen" works only while the rejected is actually wrong; "when
the target knowledge is *partially known* … most of these
rejected responses are factually correct. Using DPO then pushes
down rejected responses that contain correct knowledge and
differ from the chosen answer only in style". That is C8's
operating regime by design: the chosen is self-generated (so
often partially known / partially wrong) and the perturbation
is random (so often style-only). SD-DPO's fix — score whether
the rejected is factually correct, invert the preference when
it is — is exactly the ground-truth check C8 has no way to
perform, because it uses prompts only and no labels.

CW-DPO / "Dynamics-Aware Preference Optimization"
(arXiv:2510.11978, CVPR 2026): "trivially wrong negatives
inject uninformative gradients that destabilize training" and
"degrade calibration"; the fix is a cooling weight that
suppresses "easy or off-distribution" negatives. A random
one-token perturbation is the canonical easy negative: either
it breaks fluency (trivially detectable, uninformative
gradient) or it does not change the meaning (label noise).
Either way the gradient is the kind CW-DPO is built to
suppress.

## 3. A trivial / established baseline can do the same

Four established routes cover C8's claimed effects without any
new mechanism, and each avoids C8's label-noise flaw:

1. **DetailDPO-style minimal pairs (ground-truth detail).**
   Same one-detail difference, same gradient-concentration
   theory, same Qwen2.5 family — but the rejected is known-wrong.
   This is C8 with the label fixed, and it already exists.
2. **SPIN self-play DPO.** Same no-human-labels property, same
   DPO objective on self-generated data — but the chosen is human
   data, so the label is anchored. This is C8 with the chosen
   fixed, and it already exists.
3. **Token-weighted DPO (AAO / TDPO / Se-DPO) on human pairs.**
   Same one-token locus, same coherence/factual-stability goal,
   with the token importance measured rather than assumed by a
   random perturbation.
4. **Random-corruption DPO as a control.** The discovery brief
   itself flags this: random corruptions "just teach 'prefer
   fluent text'". That control is not a straw man — it is the
   most likely outcome of C8 as specified, and the candidate
   offers no selection rule (lowest-confidence token? detail-
   bearing token? factual token?) that would separate it from
   that control. Any such rule, once specified, is DetailDPO's
   detail selection, TARS's visual-agnostic selection, or
   SceneAlign's critical-node selection.

The one signature no baseline can trivially fake — "gain scales
with minimality *for self-generated pairs with no ground
truth*" — is also not actually unique to the mechanism. DetailDPO
already shows gain scaling with minimality for ground-truth
pairs; the self-generated, no-ground-truth half adds only label
noise, and SD-DPO shows that noise actively hurts. A "pass"
on TruthfulQA would not distinguish "the model learned factual
stability from self-perturbation" from "the model learned to
prefer its own fluent output over a corrupted copy" — the
fluency confound the candidate itself names.

## 4. What is genuinely good (and why it still fails)

The question is real and well posed: preference learning's
dependence on human pairs is a genuine bottleneck, SPIN shows
self-generation can help, and DetailDPO shows minimal pairs
concentrate the gradient where it matters. The test plan is
concrete (UltraFeedback prompts only, TruthfulQA held-out,
Qwen2.5-7B-Instruct, a named human-pair DPO baseline), and the
minimality-scaling prediction is sharper than most round-1
candidates manage. Credit where due: as an experiment design
it is well posed. But the experiment's hypothesis — that a
random one-token perturbation of the model's own output is a
valid preference signal with no ground truth anywhere in the
loop — is what the literature has already answered, and the
answer came from the minimal-pair literature, the self-play
literature, and the label-noise literature independently. A
well-posed test of a published principle minus its validating
ingredient is replication of the failure mode, not a
fundamental idea. Nothing here should be built: the correct
next step for the label-free preference problem, on this
evidence, is SPIN's direction (anchor the chosen in human
data) or DetailDPO's direction (anchor the rejected in a
known error), not a pair anchored in nothing.

## 5. Scoring rationale

- **(1) Mechanism novelty — 8/20.** The exact assembly
  (self-generated chosen + random one-token perturbed rejected
  + text-only DPO, no ground truth) is unpublished, and the
  text-only, output-token locus differs from TARS / SceneAlign /
  LocalDPO (input, multimodal, video). But every ingredient is
  published, the brief excludes combinations, and the only
  element with no counterpart — the arbitrariness of the
  perturbation — is the absence of a selection rule, not a
  mechanism. Slightly above R2-3 (7) only because the
  text-only self-perturbation assembly itself was not found.
- **(2) No prior art — 6/20.** DetailDPO is a near-direct hit
  on the pair construction and the minimality theory; SPIN is a
  direct hit on label-free self-generated DPO; SceneAlign
  cites token-edit negatives as the existing approach; AAO /
  Se-DPO own the one-token locus. The only gap is the exact
  assembly plus the random (unselected) perturbation.
- **(3) Cannot be done by a trivial baseline — 5/20.**
  DetailDPO pairs, SPIN, token-weighted DPO, and a
  random-corruption DPO control each cover the claimed effects,
  and the first three avoid the label-noise flaw. SD-DPO and
  CW-DPO additionally show the failure mode C8's design
  invites: pushing down factually-correct rejected responses,
  and uninformative gradients from trivially-wrong negatives.
- **(4) Testable on public data — 15/20.** UltraFeedback
  prompts, TruthfulQA, Qwen2.5-7B-Instruct, a named human-pair
  baseline — all public and named. Loses 5 points because
  "one token perturbed" is underspecified (which token? by
  what rule?) and because there is no ground-truth label for
  whether the perturbed version is actually worse, so the test
  cannot distinguish a factual-stability gain from a fluency
  gain — the confound the candidate itself names.
- **(5) Falsifiable — 14/20.** The minimality-scaling
  prediction is sharp, and a human-pair DPO baseline is named.
  Loses 6 points because DetailDPO already confirms
  minimality-scaling for ground-truth pairs, so a "pass" would
  not distinguish C8 from DetailDPO; and because a failure
  would be ambiguous between "the mechanism is wrong" and
  "the perturbation rule was the wrong one" — a rule the
  candidate never specifies.

**Total: 48/100 — KILL.** Below round-1 C1 (54) and round-2
R2-2 (54). Do not build, do not reword, do not re-propose the
self-perturbation variant. The label-free preference problem
is real; this pair construction is not new, and its label is
not valid.

## 6. Exact baseline + kill threshold (for the record, if ever revisited)

Baselines, all on Qwen2.5-7B-Instruct, all on UltraFeedback
prompts with TruthfulQA held-out:
- **B1 — DetailDPO-style minimal pairs:** chosen = gold /
  ground-truth response, rejected = same response with one
  known detail altered (DetailDPO taxonomy).
- **B2 — SPIN:** chosen = human SFT response, rejected =
  self-generated response, DPO-equivalent self-play objective.
- **B3 — Random-corruption DPO control:** chosen = own
  response, rejected = same response with one token replaced
  at random — i.e. C8 as specified, with no selection rule.
  (B3 *is* C8; it is listed as a baseline to force the
  selection-rule question.)
- **B4 — AAO token-weighted DPO on human pairs.**

Kill threshold (conjunctive — all must hold, else KILL):
1. C8 beats the best of B1, B2 and B4 by ≥ 3 percentage
   points on TruthfulQA (MC1) **and** ≥ 2 points on
   held-out UltraFeedback win-rate vs the human-pair DPO
   baseline; **and**
2. C8 beats B3 by ≥ 2 points on TruthfulQA — i.e. the
   *selection rule*, once specified, must beat random
   perturbation, or the idea is just B3; **and**
3. on a manual audit of 200 pairs, ≥ 90% of rejected
   responses are actually worse than their chosen (not
   equally correct, not merely less fluent) — the label-
   validity check SD-DPO shows is necessary; **and**
4. no degradation > 1 point on MMLU vs the base model.

If any condition fails, the idea is dead: conditions 1–2 test
whether self-perturbation beats existing uses of the same
signal, condition 3 tests whether the preference label is
valid at all, and condition 4 tests inertness. Note that
condition 3 is the hard one, and nothing in C8 as specified
can pass it — a random token change is equally likely to
leave the meaning intact as to break it.

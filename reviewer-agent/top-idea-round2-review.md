# Adversarial review — round 2 top idea: Negation Scope Register (R2-2)

Date: 2026-11-29
Agent: reviewer-agent (round 2)
Scope: R2-2 ONLY. Sources reviewed: `discovery-agent/top-idea-round2.md`,
`discovery-agent/candidates-round2.md`, `implementation-agent/top-idea-round2.md`.
Prior-art search: web/arXiv, 2026-11-29, ten queries — negation scope in
transformers, polarity subspace / sign flip, negation in LLMs, scope
detection, compositional and nested negation, unlikelihood training,
post-hoc polarity correction, activation steering, and in-model negation
gates. This is a real literature search, not a re-read of the discovery
agent's quick check.

## Verdict: KILL — 54 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 8 |
| 2 | No prior art | 6 |
| 3 | Cannot be done by a trivial baseline | 5 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 17 |
| **Total** | | **54 / 100** |

Pass requires ≥ 80. This is not close. It scores at the level of round-1
C1 (54, KILL), and for the same structural reason: a real failure, a
well-specified test plan, and a mechanism whose principle is already
published, assembled from known parts.

## What R2-2 actually is

One binary scope bit carried across positions; a learned gate flips it on
a negation cue; a learned boundary gate clears it at a clause end; while
the bit is on, a fixed 32-dim polarity subspace of the layer-14 residual
stream is sign-flipped once; a polarity probe loss and a scope-consistency
loss (cosine ≈ −1 for negated pairs, ≈ +1 for doubly negated pairs) train
it, on top of LoRA SFT on minimal pairs + SNLI/MNLI + CondaQA.

## 1. It is a combination, not a single fundamental mechanism

The discovery file insists it is "not a combination: one operator … with
one bit of state. The gate and the boundary rule are parts of that single
operator." That is a labelling choice, not a fact. The proposal is five
published ingredients assembled:

1. **A polarity-inversion operator on embeddings** — Kletz et al. (below).
2. **Polarity as a linear direction/subspace in the residual stream,
   manipulable by vector arithmetic** — the linear-representation /
   activation-steering literature (below).
3. **Negation-scope detection (cue → scope span)** — a published task
   with transformer SOTA (below); the "gate + boundary gate" is a
   scope detector with its output wired to a flip instead of a label.
4. **Minimal-pair contrastive / unlikelihood training on negated
   statements** — Hosseini et al. (below).
5. **Negation as a linear operator on representations** — Andreas &
   Klein (2017, below).

The round-2 brief is explicit: "A combination claim (A+B+C) does not
count even if that exact triple is unpublished." No search found the
exact assembly (learned scope bit + in-model sign-flip at one layer +
scope-consistency loss) published as one paper. That is the only thing
that is new, and under the brief's own rule it does not count. The
novelty that remains is a *locus* change — moving Kletz's external
operator inside the model and carrying a bit through generation — the
same kind of locus change the round-2 candidates list itself treats as
insufficient elsewhere (R2-4's "port to attention geometry", R2-6's
"single-slot Coconut", R2-7's "application of a known circuit").

## 2. Closest prior art (full citations)

### (a) The operator itself — Kletz, Amsili & Candito (2025)

Kletz, David, Pascal Amsili, and Marie Candito. "Polarity inversion
operators in PLM." *Proceedings of the 29th Conference on Computational
Natural Language Learning (CoNLL 2025)*, pages 312–322. ACL, 2025.
(ACL Anthology: 2025.conll-1.20.)

Two external MLPs — a Negator and an Affirmator — trained to transform a
frozen BERT-large's contextual verb embeddings to the opposite polarity
while preserving other information. The paper's stated goal is exactly
R2-2's: "to identify a transformation (a function) that acts as a
'negation operator' on embeddings." It generalises to unseen verb lemmas
and improves Negated LAMA slightly. Its reported failure — applying the
operators recursively does *not* recover the original polarity, i.e.
negation is not fully compositional in PLM embeddings — is the entire
justification for R2-2's existence. R2-2 does not refute that finding;
it *assumes it away* by imposing a sign flip by fiat on a random
32-dim subspace. A sign flip is an involution by definition, so
"double flip = identity" is arithmetic, not a discovery about negation.
The empirical content of Kletz — that a learned polarity inversion does
not compose — is evidence *against* the claim that polarity is a
sign-flippable subspace, and R2-2's design sidesteps it by construction
rather than answering it.

Related from the same group: Kletz, Amsili & Candito, "Probing structural
constraints of negation in Pretrained Language Models," *NoDaLiDa 2023*,
arXiv:2408.03070 — probes show tokens inside the negation scope already
encode scope and polarity better than tokens outside it, i.e. the
information the scope bit is meant to carry is already in the
representations. And Kletz et al., "The Self-Contained Negation Test
Set," arXiv:2408.11469 (BlackboxNLP 2024) — minimal-pair negation
evaluation, the same evaluation shape R2-2 proposes.

### (b) Negation is already a linear, steerable direction — activation steering

Turner, Alexander Matt, Lisa Thiergart, Gavin Leech, David Udell,
Juan J. Vazquez, Ulisse Mini, and Monte MacDiarmid. "Steering Language
Models With Activation Engineering." arXiv:2308.10248 (2023, rev. 2024).
ActAdd computes a steering vector from contrast pairs (e.g. "I talk
about weddings constantly" vs "I do not talk about weddings
constantly") and adds it to the residual stream at inference time —
negation as vector arithmetic, no training, no architecture change.

Rimsky, Nina, et al. "Steering Llama 2 via Contrastive Activation
Addition." *ACL 2024* (arXiv:2312.06681). CAA averages the same
contrast over many pairs; the method is the direct ancestor of R2-2's
minimal-pair machinery.

Most on point: "Not is Not Lost in Translation: A Causal Analysis of
Negation Representations in Multilingual LLMs," arXiv:2610.32281 (2026)
— contrastive negation directions added to / removed from the residual
stream flip translation polarity, with within-language flip rates up to
98%, while random directions flip ~0%. That is R2-2's flip, demonstrated
at inference time, with no scope bit, no gate, and no fine-tuning. If a
contrastive direction already flips polarity 98% of the time, the
register's claimed contribution reduces to *when* to apply it — i.e. to
scope detection.

### (c) The "no operator" premise is false — the operator already exists inside models

Zhou, Zhejian, Tianyi Zhou, Robin Jia, and Jonathan May. "How Language
Models Process Negation." *ICML 2026*, PMLR 306:166474–166494,
arXiv:2605.03052. On Mistral-7B and Llama-3.1-8B: models "possess
internal components that process negation correctly" and their poor
accuracy "is due to late-layer attention behavior that promotes simple
shortcuts; ablating those attention modules greatly improves accuracy
on negation-related questions." The paper identifies both a suppressive
and a constructive mechanism for negation already implemented by the
models. R2-2's root-cause claim — "the transformer has no operator, so
negation is learned as a statistical regularity" — is directly
contradicted by this paper. The failure is a shortcut-override problem
in late layers, not a missing architectural primitive, and it is fixed
by ablation, a zero-training intervention (see §3).

Doan, Nhi Hoai, Tatsuya Hiraoka, Munachiso Samuel Nwadike, and Kentaro
Inui. "Polarity Composition Hypothesis: Causal Evidence from Negation
in NLI." arXiv:2611.23185 (17 Nov 2026). Proposes a causal model in
which frozen LLMs solve negated NLI by event matching gated with
relative polarity (ρ = p_i · p_c, a product of polarities — i.e. a
sign-flip composition), and identifies *causally effective subspaces*
for those variables by Distributed Alignment Search on Qwen3-8B and
Phi-4, with 99.6–99.9% reversal under intervention and transfer across
negation forms. A gated polarity-composition circuit with a causally
effective subspace is, in substance, R2-2's mechanism — already present
in frozen models, found rather than built. This paper postdates the
discovery agent's quick check by less than two weeks and is the single
most damaging item: it shows the principle (gated polarity subspace,
sign composition, causal efficacy) is not a proposal but a measured
property of existing models.

Andreas, Jacob, and Dan Klein. "Analogs of Linguistic Structure in Deep
Representations." *EMNLP 2017*, arXiv:1707.08139. Shows neural
representations spontaneously develop linear transformations
corresponding to negation (among other logical operations). The
"negation is a linear operator on a representation subspace" idea is
nine years old.

Also relevant, as evidence the interpretability community has already
isolated negation as a manipulable feature: "Decoding Logical Negation
in Large Language Models: From Statistical Heuristics to Causal
Semantic Circuits," ICLR 2026 under review (OpenReview 090uAxA30b) —
SAE features at Layer 10 in Gemma-2-27B act as "generalized semantic
operators" across negators ("no", "never", "fail", "un-") and causally
inverting them inverts the model's logical state; and "Interpreting
Negation in GPT-2," arXiv:2603.12423 — a localised negation circuit in
mid-layer attention heads, causally verified by ablation/rescue.

### (d) Scope detection — the gate is a published task

Britto, Benita Kathleen, and Aditya Khandelwal. "Resolving the Scope of
Speculation and Negation using Transformer-Based Architectures."
arXiv:2001.02885 (2020). BERT/XLNet/RoBERTa for cue detection and scope
resolution on BioScope and SFU Review Corpus, SOTA at the time.

Sharma et al. / related: "Neural Token Representations and Negation and
Speculation Scope Detection in Biomedical and General Domain Text,"
*EMNLP-IJCNLP 2019* (ACL Anthology D19-6221) — SOTA on BioScope and
NegPar. Negation-scope detection with learned models is a 2019–2020
solved-shape task. R2-2's negation gate and boundary gate are this task
with the output relabelled as a bit; the hard part of R2-2 (where scope
opens and closes) is exactly the hard part of this literature, and
nothing in R2-2 advances it — it inherits it, supervised by gold
gate/boundary labels on synthetic data (§4 of the implementation file).

### (e) The training fix already works — unlikelihood

Hosseini, Arian, Siva Reddy, Dzmitry Bahdanau, R. Devon Hjelm,
Alessandro Sordoni, and Aaron Courville. "Understanding by Understanding
Not: Modeling Negation in Language Models." *NAACL 2021*,
arXiv:2105.03519. Augments LM training with an unlikelihood objective
on syntactically negated generic sentences; reduces mean top-1 error
rate to **4% on Negated LAMA** for BERT. The implementation file itself
names this as baseline 3 and concedes the register must beat it. A
training objective from 2021 already reduces the primary benchmark's
error to 4% — there is little headroom left for an architectural
register to demonstrate a ≥3-point win on the same benchmark, and any
win would be within the noise of a benchmark that is already nearly
solved by the baseline.

Kassner, Nora, and Hinrich Schütze. "Negated and Misprimed Probes for
Pretrained Language Models: Birds Can Talk, But Cannot Fly."
*ACL 2020*, arXiv:1911.03343 — the Negated LAMA benchmark itself.
Ravichander, Abhilasha, Matt Gardner, and Ana Marasović. "CONDAQA: A
Contrastive Reading Comprehension Dataset for Reasoning about Negation."
*EMNLP 2022*, arXiv:2211.00295 — 14,182 QA pairs, best model 42%
consistency vs 81% human. These benchmarks are real and the failure is
real; they are not the problem. The problem is that the proposed fix's
principle is already published and its headroom is already taken.

## 3. A trivial / established baseline can do the same

Three separate established routes cover R2-2's claimed effects without
any new architecture:

1. **Unlikelihood SFT (Hosseini et al. 2021)** — 4% top-1 error on
   Negated LAMA. This is the implementation file's own kill baseline,
   and it is a training objective, not an architecture. If the register
   cannot beat it, the idea adds nothing; if it can, the margin
   available is small and the win would be attributable to the
   minimal-pair data and losses (which the baseline also gets) as much
   as to the flip.
2. **Contrastive activation steering (ActAdd/CAA; arXiv:2610.32281)**
   — a negation direction flips polarity at up to 98% at inference
   time, no training, no new parameters. The register's flip is this
   operation with a learned on/off switch. The switch is scope
   detection (§2d), which is itself a published, separately solvable
   task — so the register decomposes into two solved problems.
3. **Ablation of shortcut attention heads (Zhou et al., ICML 2026)**
   — "greatly improves accuracy on negation-related questions" with no
   training at all, by removing the late-layer mechanism that overrides
   the model's own correct negation processing. This undercuts the
   diagnosis itself: the model does not lack a negation operator; a
   downstream shortcut suppresses it.

The one signature no baseline can trivially fake — exact double-negation
identity — is also not actually delivered by the mechanism. The flip is
exact only for the 32-dim projection *at layer 14*. Fourteen further
layers of nonlinear attention and MLP processing sit between the flip
and the LM head, and they are free to re-entangle, attenuate, or
override the flipped subspace (which is precisely what Zhou et al.
show late layers do). So "nested negation is identity by construction"
is true of a projection, not of the model's answer. Falsifiable
prediction 1 (double-negation accuracy ≈ affirmative accuracy) is an
empirical hope, not a consequence of the construction — and it is the
same hope LoRA SFT on doubly-negated minimal pairs would be tested
against. The "by construction" rhetoric overclaims at the exact point
where the idea claims its edge.

Two further honest bounds, both conceded in the candidate itself:
polarity is not always a sign flip ("not good" ≠ "bad"; "not all X" ≠
"no X"), so the operator is semantically wrong for scalar and
quantified negation, the cases where CondaQA's scope-change clusters
live; and the gate is supervised with gold cue/boundary labels on
synthetic data, so the mechanism's hardest component is trained on
annotations the discovery process generated, not learned from the
negation signal itself.

## 4. What is genuinely good (and why it still fails)

The test plan is excellent and is the reason criteria 4 and 5 score
high: public datasets (Negated LAMA, CondaQA, SNLI/MNLI), an open
model (Qwen2.5-7B-Instruct), a matched LoRA-SFT baseline, a named
unlikelihood baseline, pre-registered conjunctive kill thresholds, an
MMLU inertness control, and three sharp falsifiable predictions
(nested-negation identity, gain growing with scope length, one-bit
causal intervention). The implementation file is equally careful: fixed
(rather than learned) subspace basis, a single flip point, pinned-down
loss weights, and explicit collapse flags (post-hoc flip = Kletz;
losses-only = unlikelihood SFT; hard-coded cue list = scope-detection
pipeline). Credit where due: this is a well-posed experiment. It is
simply an experiment whose hypothesis — that negation-as-sign-flip-on-a-
gated-polarity-subspace is a new mechanism — the literature has already
answered. A well-posed test of a published principle is replication,
not a fundamental idea. Nothing here should be built: the correct next
step for the negation problem, on this evidence, is the Zhou et al.
direction (why do late layers override correct negation processing?)
or the Doan et al. direction (the polarity-composition circuit already
exists — what suppresses it?), not a new register.

## 5. Scoring rationale

- **(1) Mechanism novelty — 8/20.** The exact assembly is unpublished,
  and the in-model, trained, generation-carried locus is a real
  engineering difference from Kletz's post-hoc MLPs. But the principle
  (polarity inversion on a linear subspace, gated by scope, composing
  by sign multiplication) is published in Kletz (2025), Andreas &
  Klein (2017), ActAdd/CAA (2023–24), and Doan et al. (2026), and the
  brief excludes combinations. Partial credit only.
- **(2) No prior art — 6/20.** Kletz is a direct hit on the operator;
  scope detection is a direct hit on the gate; Doan et al. is a direct
  hit on the gated polarity-subspace composition, with causal evidence
  in frozen models. The only gap is the exact assembly.
- **(3) Cannot be done by a trivial baseline — 5/20.** Unlikelihood
  training (4% error on Negated LAMA, 2021), contrastive steering
  (up to 98% polarity flip, no training), and head ablation (Zhou et
  al. 2026, no training) each cover the claimed effects. The one
  unique signature is not entailed by the mechanism (§3).
- **(4) Testable on public data — 18/20.** Negated LAMA, CondaQA,
  SNLI/MNLI, Qwen2.5-7B-Instruct, ~6–9 GPU-hours, fully specified.
  Loses 2 points because the primary benchmark is already near-solved
  by the named baseline (4% error), leaving little measurable headroom
  for the pre-registered ≥3-point win.
- **(5) Falsifiable — 17/20.** Three sharp predictions plus a
  conjunctive kill threshold and an inertness control. Loses 3 points
  because prediction 1 (double-negation identity) is presented as
  following "by construction" when it does not follow for the model's
  output (§3), so a failure there would be ambiguous between "the
  operator is wrong" and "late layers overrode it."

**Total: 54/100 — KILL.** Same band as round-1 C1 (54). Do not build,
do not reword, do not re-propose the scope-bit variant. The negation
failure is real; this mechanism is not new.

## 6. Next most reviewable candidate (one paragraph, unscored)

Of the two candidates the task names, R2-1 CountCell looks most
reviewable next: its failure is documented quantitatively (abrupt
counting collapse at a median of 50 items, no gain from scale or data),
no explicit counter register was found in the quick check, and its
flat-accuracy-as-length-grows prediction is sharp — but the review
must weigh Garcia (arXiv:2605.03258, 2026), which shows counts are
already linearly decodable at R² > 0.99 from intermediate layers and
frames the failure as a readout bottleneck fixable by LoRA, against
the register claim, and must test whether scratchpad enumeration —
the text version of the same idea — already achieves the flat curve.
R2-5 Citation-Gated Attention, by contrast, already carries closer
named neighbours (MFAI prompt steering, attention-masking and
span-restriction literature), so its novelty margin looks thinner on
the face of the file.

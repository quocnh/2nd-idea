# Adversarial review — round 3 candidate: Sparse-Coding Bottleneck Layer (R3-2)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-2 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-2;
`implementation-agent/top-idea-round3.md`, §2 (build/eval plan);
`reviewer-agent/top-idea-round3-review.md` (R3-1, 50/100 KILL — same
rubric, same standard);
`verification-agent/review-list.md` and `verification-agent/review-list-round2.md`
(rubric and prior reviews).
Prior-art search: web/arXiv, 2026-12-01, six queries — sparse coding /
Olshausen–Field hidden representations in language models; sparse
autoencoder dictionary bottleneck layer trained jointly inside a
transformer; end-to-end SAE trained with language-model loss; transcoder
sparse MLP replacement trained jointly; Sparse Transformer TopK-sparse
MLP; e2e-SAE and sparse-to-sparse feature learning. This is a real
literature search, not a re-read of the discovery agent's quick check —
which, to its credit, named SAEs and transcoders honestly, claimed no
score, and flagged the R2-6 register neighbour.

## Verdict: KILL — 43 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 6 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 13 |
| **Total** | | **43 / 100** |

Pass requires ≥ 80. This is not close. It sits between R2-10 (39) /
R2-6 (40) and R2-4 (47) — below R3-1 (50), R2-3 (50), R2-1 (51),
R2-5 (52) and R2-2 (54). Where R3-1 was killed because its
construction was published in another domain and its function for
LLMs, R3-2 is killed more directly: the jointly-trained sparse model
it proposes has been built, twice over in 2024–2026 — once as a
TopK-sparse transformer trained from scratch, and once as an SAE
trained end-to-end against the model's output behaviour. The remaining
distinction — an overcomplete dictionary encoder/decoder at one
mid-layer, trained jointly with next-token loss on a generative LM —
is a change of where the sparsity lives and what loss trains it, not
a new mechanism.

## What R3-2 actually is

At one mid-layer of the transformer, the hidden state is re-coded as
a sparse combination of k ≈ 16 atoms from a learned overcomplete
dictionary (m ≫ d atoms), trained jointly with the next-token loss,
and downstream layers read only the sparse code — the model's own
representation, not a probe, is a sparse dictionary code. Test:
Qwen2.5-1.5B trained from scratch with the dictionary layer vs dense
baseline at matched parameters; WiC + SuperGLUE + GSM8K + metaphor
controls.

The claim rests entirely on three words: *jointly*, *in-model*, and
*dictionary*. The sparse code itself is admitted to be the SAE's
object; the monosemanticity motivation is admitted to be the
superposition literature's. What is claimed as new is the locus and
the training: the dictionary is inside the model and trained with the
task loss, rather than fitted post-hoc to a frozen model. This review
judges that locus change to be a port, not a new mechanism — for the
same reason the R2-3 review judged "causal use, not mere
decodability" to have already been crossed, and the R3-1 review judged
an axis change to be a port. The difference here is worse: the
crossing is documented in papers that build the in-model,
jointly-trained sparse object itself.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **A sparse dictionary code over an overcomplete basis** — sparse
   autoencoders (§2a): Bricken et al. (2023), Templeton et al.
   (2024), Gao et al. (2024, 16M-latent TopK SAE on GPT-4).
   The encoder/decoder, the TopK sparsity, the unit-norm atoms, and
   the dead-atom resampling in R3-2's build plan are the SAE recipe
   verbatim.
2. **Sparsity as an in-model inductive bias, trained jointly with the
   task loss** — the Sparse Transformer (§2b): TopK-sparse MLP layers
   trained from scratch with next-token loss, forcing neuron
   specialisation.
3. **Sparse features optimised for the model's output behaviour, not
   just reconstruction** — e2e-SAE (Braun et al. 2024, §2c): SAE
   features trained with a KL term on the model's output
   distribution; and transcoders (§2d): sparse modules that replace
   an MLP inside the model.

What remains that is arguably new is the conjunction: ingredient 1's
overcomplete dictionary, at one mid-layer, trained with ingredient
2's joint next-token loss, on a generative LM (rather than an
encoder-only retrieval model, where a jointly-trained SAE bottleneck
already exists as a public project, §2e). The brief is explicit:
"A combination claim (A+B+C) does not count even if that exact triple
is unpublished." And here the triple is barely unpublished in
substance: the Sparse Transformer is ingredients 1+2 (sparsity
in-model, jointly trained) without the overcomplete dictionary;
e2e-SAE is ingredients 1+3 (dictionary optimised for output); the
retrieval SAE-bottleneck project is ingredients 1+2 on an encoder.
The "overcomplete dictionary at one mid-layer of a generative LM" is
the one cell of the cross-product nobody has filled — and the
cross-product is the obvious one once the three ingredients exist.
The "dictionary" vs "wide MLP" difference is also thinner than it
looks (§4(i)): a TopK-gated wide MLP *is* a sparse dictionary code,
with the dictionary being the MLP's value vectors.

There is a further dilemma, parallel to the one the R3-1 review found
(value head vs dynamics model). As specified, the dictionary layer
sits at layer 12 of 28 and downstream layers read only the sparse
code D(a). There are only two ways that helps on WiC: (i) the sparse
code carries the sense distinction in a few atoms, in which case the
mechanism is "the model represents senses sparsely" — which is what
a dense model with an SAE probe already demonstrates (the features
exist; the probe finds them), and the gain, if any, comes from the
*information bottleneck* (forcing the representation through k
atoms), i.e. a bottleneck, which is Kobayashi & Schug's published
principle and R2-6's killed register family; or (ii) the sparse code
carries no sense distinction and the gain comes from the extra
parameters / the reconstruction auxiliary loss acting as a
regulariser, in which case it is a training regulariser, not a
representation mechanism. Either way the "dictionary" part is not
load-bearing for the claimed effect: the bottleneck is (i), or the
regularisation is (ii).

## 2. Closest prior art (full citations)

### (a) The dictionary code — SAEs, at scale

Bricken et al., "Towards Monosemanticity: Decomposing Language Models
with Dictionary Learning" (Anthropic, 2023). A one-layer transformer
(128-d residual, 512-neuron ReLU MLP) trained on 100B Pile tokens;
an overcomplete sparse autoencoder trained on 8B MLP activations
decomposes the 512 polysemantic neurons into 4,096–131,072 dictionary
directions; "79% to 94.5% of MLP loss recovered" by substituting SAE
reconstructions, with fewer than 20 active features per token; median
interpretability 0 → 12 on a blinded rubric; clamping a feature
forces the output (Arabic script, base64). Templeton et al. (2024)
scale this to 34M monosemantic features on Claude 3 Sonnet; Gao et
al. (2024) train a 16M-latent TopK SAE on GPT-4 with 7% dead latents.
This is R3-2's object — overcomplete dictionary, sparse code,
unit-norm atoms, causal clamping — at scales far beyond R3-2's plan,
with the clamping signature R3-2 claims as its own causal test
already demonstrated. The only difference is the training locus:
post-hoc on a frozen model vs jointly with the model. That is the
distinction the whole claim rests on, and §2b–§2c show it has been
crossed.

### (b) The jointly-trained sparse model — Sparse Transformer

Korznikov, Dontsov & Tutubalina, "Sparse Transformer: a Controlled
Testbed for Mechanistic Interpretability" (arXiv:2610.19907, 2026).
"We address this with a Sparse Transformer (ST): a 5-layer language
model trained on TinyStories whose wide, TopK-sparse MLP forces
neuron specialization." Concretely: "a decoder-only transformer whose
MLP layers apply a TopK gate after the ReLU nonlinearity: at each
forward pass, only K out of N = M · d_model neurons activate (M is
the width multiplier). When M is large and K is small, each neuron
must specialise, with sparsity acting as an inductive bias towards
monosemanticity." Results: ST neurons score 0.866 on AutoInterp vs
0.605 for a loss-matched dense transformer (+43%), and "circuits of a
median of 12 neurons suffice to reproduce individual model
predictions."

This is R3-2's mechanism in its essential form: sparsity inside the
model, trained jointly with next-token loss from scratch, producing
monosemantic units that downstream computation reads — published
weeks before this brainstorm, as a *language model*, not a probe.
The differences from R3-2 are: (i) the sparse units are the MLP's own
neurons (TopK-gated) rather than a separate dictionary encoder/
decoder — but a TopK-gated wide MLP *is* a sparse dictionary code:
the output is a sum of K value vectors from a known active set (the
paper says so itself: "the MLP output is a sum of K known value
vectors from a known active set, matching the sparse decomposition
that SAEs and Transcoders are designed to recover"), so the
dictionary is the MLP's weight matrix and the atoms are its value
vectors; R3-2's separate encoder/decoder is a re-parameterisation of
the same sparse sum; (ii) ST applies sparsity at every MLP layer
rather than one mid-layer — a difference of *where*, not of what;
(iii) ST is evaluated as an interpretability testbed on TinyStories
rather than on WiC/SuperGLUE — a difference of benchmark, not of
mechanism. None of these is a mechanism difference. The paper even
supplies the control R3-2's plan needs (loss-matched dense
transformer) and the result R3-2 predicts (monosemanticity gain),
already measured.

### (c) The output-optimised dictionary — e2e-SAE

Braun et al., "e2e-SAE" (2024), as cited in "Sparse-to-Sparse Feature
Learning" (arXiv:2611.33640, 2026): e2e-SAE "additionally optimizes
features for output behavior" — the SAE is trained not only to
reconstruct activations but with a term on the model's output
distribution, so the dictionary is optimised for what the model
*does*, not just for what it *reconstructs*. That is the training
signal R3-2 claims as its distinction ("trained jointly with the
next-token loss") in its weak form: the dictionary is trained against
the task loss rather than a reconstruction loss alone. The strong
form — the dictionary's gradients flow through the whole model and
the model's weights co-adapt — is the Sparse Transformer's (§2b),
where the sparse units *are* the model's weights. Between e2e-SAE
(dictionary trained for output) and ST (sparse units trained as the
model), R3-2's "jointly trained dictionary layer" is bracketed from
both sides: the output-optimised dictionary exists, and the
jointly-trained sparse model exists. The remaining gap is the
conjunction of the two training signals in one layer, which is the
cross-product, not a new primitive.

### (d) The sparse module inside the model — transcoders

Dunefsky et al. (2024), "Transcoders": a sparse module that
approximates a model component's output y = F(h) from its input,
trained so that "a dense MLP can be replaced by a wider sparse module
whose active features and connections are easier to trace"; "we can
then entirely replace the original FFN with its transcoder
approximation, thereby partially rewriting the model in terms of more
interpretable primitives." Paulo et al. (2025) find transcoders and
skip transcoders beat matched SAEs on automated interpretability.
"Transcoder Adapters for Reasoning-Model Diffing" (arXiv:2602.20904,
NeurIPS 2026) place "a sparse transcoder adapter in parallel with the
frozen base MLP at each layer", trained with "Next-token KL
divergence + decoder-weighted L1" — a sparse dictionary module
*inside* the model, trained with next-token KL, faithful on long
rollouts. That is R3-2's "dictionary inside the model, trained with
the task loss" in adapter form: the sparse module participates in the
forward pass and is trained against the output distribution. The
difference from R3-2 is that the transcoder adapter is parallel to a
frozen MLP rather than replacing the residual stream at one layer —
again a difference of *where*, not of what.

### (e) The jointly-trained SAE bottleneck, in an encoder — and the general principle

"SAE Encoder Embeddings: End-to-End Sparse Autoencoder Bottleneck
for Retrieval" (Hugging Face project, 2026): "the first encoder-only
embedding model where the representation layer IS a Sparse
Autoencoder, trained end-to-end with contrastive loss" — "All prior
SAE-for-retrieval work either freezes the backbone or freezes the
SAE. We train both jointly." That is R3-2's exact sentence ("the
representation layer IS a sparse autoencoder, trained end-to-end")
for an encoder with contrastive loss; R3-2's version is the same
sentence for a decoder with next-token loss. A change of loss and of
encoder-vs-decoder is a change of application, and the project's own
table shows the design space is already mapped.

Finally, the general principle behind R3-2's predicted gain — a
bottleneck that forces compositional structure — is Kobayashi &
Schug (2024, "When can transformers compositionally generalize
in-context?"): "compositional generalization becomes possible only
when introducing a bottleneck that enforces an explicit separation."
R3-2's k-atom bottleneck is a bottleneck; its predicted gain on
feature separation is the bottleneck principle's prediction, and
R2-6 (killed at 40/100) already tried a bottleneck (a single-slot
register) for the same kind of gain. R3-2's bottleneck is wider and
sparser, but the principle is the same.

## 3. A trivial / established baseline can do the same

Four separate established routes cover R3-2's claimed effects, on its
own named datasets:

1. **A dense model + post-hoc SAE probe (Bricken et al. 2023;
   Templeton et al. 2024; Gao et al. 2024)** — the features exist in
   the dense model and the probe finds them; clamping a feature
   changes behaviour (Arabic/base64 forcing). The monosemanticity
   and causal-clamp signatures R3-2 claims are the SAE literature's
   published results, not predictions that distinguish an in-model
   dictionary from a probe.
2. **The Sparse Transformer itself (Korznikov et al. 2026)** — the
   jointly-trained sparse language model, with +43% AutoInterp over
   a loss-matched dense transformer and 12-neuron circuits
   reproducing predictions. Any monosemanticity gain R3-2 could show
   on WiC, ST shows first, in a language model trained from scratch
   with next-token loss.
3. **e2e-SAE (Braun et al. 2024) / transcoder adapters
   (arXiv:2602.20904)** — a dictionary optimised for output behaviour
   / a sparse module inside the model trained with next-token KL.
   The "trained with the task loss" distinction is covered from both
   sides.
4. **A bottleneck without a dictionary (Kobayashi & Schug 2024;
   R2-6)** — if the gain comes from the bottleneck rather than the
   dictionary (§1), then any bottleneck (a low-rank projection, a
   single-slot register) produces it, and the dictionary is
   decorative. The implementation plan's own control (c), TopK = d
   (no sparsity), tests the bottleneck — but the plan has no control
   that isolates the *dictionary* from the *bottleneck*, so a win
   cannot be attributed to sparse coding specifically.

The one signature no baseline can trivially fake — the sparse code
being the model's *own* representation with downstream layers reading
only it — is also not actually delivered as specified: the plan
inserts the dictionary at *one* mid-layer (layer 12 of 28), so layers
1–11 and 13–28 remain dense; the model's representation is sparse at
one layer and dense everywhere else. The claim "the model's own
representation is a sparse dictionary code" is true of one layer, and
the Sparse Transformer's claim (sparsity at every MLP layer) is
stronger on the same axis. And the blending cost R3-2 predicts
(losing on metaphor/analogy) is a *cost* of the mechanism, not a
discriminating gain — a dense baseline that ties R3-2 on WiC and beats
it on metaphor would kill it under the plan's own bar 4.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: superposition packs many
features into few neurons, polysemy is the sharpest instance of it,
and a sparse code over learned atoms is the right representation to
want — Olshausen & Field's principle is the right principle, and the
test plan is sound in its choice of WiC as the feature-separation
test and metaphor as the blending control. Credit where due: the
discovery agent named SAEs and transcoders honestly, claimed no
score, and flagged the R2-6 bottleneck neighbour instead of hiding
it. That honesty is why R3-2 was worth the full review.

It still fails, for three mechanism problems — two are in the proposal
itself, one is in its premise:

**(i) A TopK-gated wide MLP already is a sparse dictionary code.**
The Sparse Transformer paper states this explicitly: with TopK
gating, "the MLP output is a sum of K known value vectors from a
known active set, matching the sparse decomposition that SAEs and
Transcoders are designed to recover." R3-2's encoder (select k atoms)
+ decoder (sum their value vectors) is that sum with the selection
done by a separate encoder matrix rather than by the MLP's own
activations. The separate encoder/decoder is a re-parameterisation
of the sparse sum, not a new object — the same flaw the synthesis
found in the Persistent Confidence Channel (discrete confidence
tokens vs continuous channel: a re-parameterisation, not a new
primitive). The proposal's "dictionary" is the MLP's weight matrix
with a different name.

**(ii) The bottleneck, not the dictionary, would do any work — and the
plan cannot tell them apart.** If the sparse code helps on WiC, it
helps because information is forced through k atoms (a bottleneck),
or because the reconstruction loss regularises training. The plan's
controls test the bottleneck (TopK = d ablation) but include no
control that keeps the bottleneck and removes the dictionary (e.g. a
dense low-rank projection with the same bottleneck width), so a win
cannot be attributed to sparse coding. A test whose independent
variable is confounded cannot falsify the idea; it can only test one
arbitrary implementation of it — the same flaw the R2-4 review found
in the rejection signal and the R3-1 review found in the value head.

**(iii) The premise — that the dense model lacks clean features — is
contradicted by the SAE literature itself.** Bricken et al. recover
79–94.5% of a layer's log-likelihood contribution from fewer than 20
active SAE features per token, and clamping a feature forces the
output. The features *exist* in the dense model; the probe finds
them. R3-2's premise is that making them the model's own
representation will improve feature separation on WiC — but no
mechanism is offered for why a feature that exists (and is usable,
as the clamping results show) would work *better* when it is the
only representation rather than one of several overlapping ones.
The predicted WiC gain has no derivation from the principle: sparse
coding predicts the *existence* of monosemantic atoms, which the SAE
literature already demonstrates, not an accuracy gain on a downstream
task from forcing them. And the cost is real: the metaphor control
concedes the mechanism *hurts* where features must blend — so the
proposal's own prediction is a trade, not a win, and the kill
threshold's bar 4 (≤ 2-point drop on metaphor) is a bet that the
trade is favourable, with no evidence offered.

## 5. Scoring rationale

- **(1) Mechanism novelty — 6/20.** The conjunction (overcomplete
  dictionary encoder/decoder at one mid-layer, trained jointly with
  next-token loss on a generative LM) has no exact published match,
  which earns partial credit above R2-9's 4 and R2-8's 4. But each
  element is published (SAE dictionary; ST's jointly-trained sparse
  model; e2e-SAE's output-optimised dictionary; transcoder adapters'
  in-model sparse module trained with next-token KL), and §4(i) shows
  the dictionary is a re-parameterisation of a TopK-gated wide MLP.
  Below R3-1 (7), whose pairing at least crossed a domain boundary;
  same band as R2-2's neighbours.
- **(2) No prior art — 4/20.** No single paper states "overcomplete
  dictionary at one mid-layer, jointly trained with next-token loss,
  generative LM" — the honest finding of every search so far. But
  the Sparse Transformer is the jointly-trained sparse language model
  (TopK-gated MLP, from scratch, next-token loss), e2e-SAE is the
  output-optimised dictionary, transcoder adapters are the in-model
  sparse module trained with next-token KL, and an end-to-end SAE
  bottleneck exists for encoders. The gap is the exact (dictionary,
  one-layer, generative) triple, which is not a novelty gap. Below
  R3-1 (5), above R2-9 (2) and R2-8 (2).
- **(3) Cannot be done by a trivial baseline — 4/20.** A dense model
  + SAE probe already demonstrates the features and the clamping
  signature; the Sparse Transformer already posts the monosemanticity
  gain in a jointly-trained sparse LM; e2e-SAE/transcoder adapters
  already train dictionaries against output loss; a bottleneck without
  a dictionary (Kobayashi & Schug; R2-6) would produce the same
  bottleneck gain. Same as R2-4 (4), below R3-1 (5).
- **(4) Testable on public data — 16/20.** WiC, SuperGLUE, GSM8K,
  Qwen2.5-1.5B — all public and well specified, and the loss-matched
  dense baseline is the right control. Loses 4 points because the
  plan cannot isolate the dictionary from the bottleneck (§4(ii)),
  so the test as written tests one arbitrary implementation, and
  because the from-scratch training cost (~2 days on 8×A100) makes
  the control set (dense + SAE probe + no-sparsity ablation) expensive
  to run at matched scale.
- **(5) Falsifiable — 13/20.** The monosemanticity and causal-clamp
  predictions are real and measurable, and the metaphor control is a
  genuine crossover. Loses 7 points because both signatures are
  already SAE literature results (passing them would not distinguish
  R3-2 from a probe), because the WiC gain has no derivation from
  the principle (§4(iii)), and because no kill threshold in discovery
  isolated the dictionary from the bottleneck.

**Total: 43/100 — KILL.** Below R3-1 (50), R2-3 (50), R2-1 (51),
R2-5 (52) and R2-2 (54); above R2-10 (39), R2-6 (40) and R2-8 (40).
Do not build, do not reword, do not re-propose the in-model sparse
dictionary in another layer or another model size: the dictionary is
the SAE's object, the jointly-trained sparse language model is the
Sparse Transformer's, the output-optimised dictionary is e2e-SAE's,
the in-model sparse module trained with next-token KL is the
transcoder adapters', and the bottleneck principle is Kobayashi &
Schug's. The superposition failure is real; this mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-1.5B dense as the control; **a dense model + post-hoc SAE
probe** (Bricken et al. recipe) as the same-features, probe-locus
baseline; **the Sparse Transformer** (Korznikov et al.,
arXiv:2610.19907, TopK-gated wide MLP trained from scratch) as the
same-mechanism reference; **e2e-SAE** (Braun et al. 2024) as the
output-optimised dictionary reference; **a dense low-rank bottleneck
of the same width** (no dictionary) as the bottleneck-without-
dictionary control — the control the implementation plan lacks, and
the one that decides whether sparse coding or bottlenecking does the
work. All comparisons must use the *same* training data and the
*same* parameter count, and the dictionary variant must be run with
its sparsity k and layer stated in advance.

Pre-registered conjunctive kill threshold — all four, or KILL (as in
the implementation plan):

1. **≥ +3.0 points** over the dense baseline on WiC;
2. **Monosemanticity ≥ 70%** of sampled atoms single-sense, vs
   ≤ 40% for the dense baseline's SAE probe;
3. **Causal locality:** clamping one atom changes its tied task's
   accuracy ≥ 10 points while changing other tasks ≤ 1 point;
4. **≤ 2.0-point drop** vs dense baseline on the metaphor/analogy
   control.

On the published evidence this threshold was unreachable in principle
for the accuracy bars: the Sparse Transformer already posts +43%
AutoInterp over a loss-matched dense transformer in a jointly-trained
sparse LM, and the SAE literature already demonstrates the features
and the clamping signature on dense models — so a dictionary layer
would have to beat methods that already exploit the same sparse
structure, with the same supervision, on the same kind of task. The
experiment could only have shown that a published dictionary also
works when it is trained jointly at one layer of a generative model.

## 7. Next candidate to review

Per the task order, the next review is R3-3 Shapley-Value KV
Eviction (`reviewer-agent/top-idea-round3-review-r3.md`). Its
distinction — Shapley over *tokens* rather than heads — is bracketed
by CoKV (Shapley over heads for KV cache allocation) and by C5's
killed leave-one-out KL eviction, and the review must check whether
the pair-evidence prediction survives the observation that
leave-one-out already credits each member of a complementary pair.
If R3-3 is also killed, round 3 closes with no candidate above 50/100,
and the case for stopping the brainstorm is complete on the evidence
of three rounds plus the synthesis.

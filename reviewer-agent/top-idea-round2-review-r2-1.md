# Adversarial review — round 2 candidate: CountCell (R2-1)

Date: 2026-11-29
Agent: reviewer-agent (round 2)
Scope: R2-1 ONLY. Sources reviewed: `discovery-agent/candidates-round2.md`
(R2-1 definition, ranking, quick-check notes), `implementation-agent/top-idea-round2.md`
(R2-1 build/evaluation plan). Prior-art search: web/arXiv, 2026-11-29, fourteen
queries — counting in transformers, counting collapse / counting capacity,
scalar counters and registers, learned counters, LSTM counting, readout
bottleneck, scratchpad / sequential enumeration, CoT counting, explicit
counter mechanisms, in-transformer deterministic units, latent reasoning.
This is a real literature search, not a re-read of the discovery agent's
quick check, and it does not reuse the R2-2 review's scores.

## Verdict: KILL — 51 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 7 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 17 |
| **Total** | | **51 / 100** |

Pass requires ≥ 80. This is not close. It scores in the same band as round-1
C1 (54, KILL) and R2-2 (54, KILL), and for the same structural reason: a real
failure, a well-specified test plan, and a mechanism whose principle is
already published, assembled from known parts — with, in this case, the
diagnosis itself directly refuted by the closest paper.

## What R2-1 actually is

Four scalar counters `c ∈ ℝ⁴`, carried outside the hidden state across
positions and initialised to 0; a gate MLP reading the layer-14 hidden state
plus a pooled question representation, outputting `g_t ∈ [0,1]⁴`, hard-rounded
to {0,1} at inference (straight-through estimator in training), updating
`c ← c + round(g_t)`; the gate trained with binary cross-entropy against
gold per-position increment labels known by construction on synthetic data;
and a readout head, linear `c →` logits over integers 0…200, which alone
produces the count token — the hidden state is forbidden by construction
from contributing to that token's logits. On top sits LoRA SFT (r=16, q/v_proj)
on synthetic counting lists (≤100 items in training, test to 200) + a DROP
counting subset. The category-to-counter assignment is given by the question
(counter `k` counts the `k`-th category named, in order).

## 1. It is a combination, not a single fundamental mechanism

The discovery file insists counting "stops being pattern-matching over
tokens and becomes state maintenance: one scalar per counted category,
updated by a discrete increment gate". That is a labelling choice, not a
fact. The proposal is four published ingredients assembled:

1. **A gated scalar recurrent state that increments/decrements by 0/1**
   — the LSTM cell state (Hochreiter & Schmidhuber 1997; Weiss et al.
   2018, below). A scalar carried across positions, incremented by a
   learned gate, read out at the end, *is* an LSTM counter cell.
2. **A deterministic / exact computation installed inside a transformer,
   with a learned interface in and a learned readout out** — Wilson
   (2026, below). The discovery file itself killed the sibling idea D1
   (carry register) on exactly this ground: a learned scalar register is
   a variant of Wilson's frozen cell, not a distinct mechanism.
3. **A dedicated output/readout head that repairs the count-to-digit
   mapping** — Garcia (2026, below). CountCell's readout head is a
   201-way linear classifier over the accumulated scalar; Garcia's
   digit-row repair and LoRA repair are the same move in the LM head.
4. **Per-position supervision of where to increment, plus LoRA SFT on
   counting data** — supervised enumeration in latent form. The gate
   is told, by gold labels, exactly which positions are instances of
   the counted category. The hard part of counting (recognising an
   instance) is thereby reduced to a per-position classifier, and the
   "counting" itself to summing its outputs.

The round-2 brief is explicit: "A combination claim (A+B+C) does not
count even if that exact triple is unpublished." No search found the
exact assembly (4 hard-rounded counters at layer 14 of Qwen2.5-7B +
201-way readout head + per-position gate supervision) published as one
paper. That is the only thing that is new, and under the brief's own
rule it does not count. The novelty that remains is a *locus* change —
moving the LSTM-style counter out of the hidden state into a side
register, and moving the readout out of the LM head into a dedicated
head — the same kind of locus change the round-2 list itself treats as
insufficient elsewhere (R2-4's "port to attention geometry", R2-6's
"single-slot Coconut", R2-7's "application of a known circuit", and
D1's kill).

Stripped of the packaging, the mechanism is a textbook accumulator:
a per-position classifier plus a running sum plus a linear head.
`c` is the sum of the gate's rounded outputs; if the gate is perfect,
the readout is the identity map and the whole idea is "classify each
token, then add". Nothing about that sum is a discovery about counting.

## 2. Closest prior art (full citations)

### (a) The diagnosis is refuted, and the fix is already published — Garcia (2026)

Garcia, Gabriel. "The Right Answer, the Wrong Direction: Why Transformers
Fail at Counting and How to Fix It." arXiv:2605.03258 (v2, 15 May 2026).

Across Pythia, Qwen3 and Mistral (0.4B–14B): linear probes recover the
correct count from intermediate layers with R² > 0.99, but the
count-encoding directions are nearly orthogonal to digit-token output-head
rows (|cos| ≤ 0.032). Updating only the digit rows (36,864 parameters)
improves constrained digit prediction to 60.7–100% but gives 0% in
unconstrained generation; a small LoRA intervention on attention Q/V
(7.67M parameters) "improves upstream routing and achieves 83.1% ± 7.2%
in true greedy autoregressive generation". The paper's conclusion is
explicit: counting failure is "a geometric readout bottleneck rather
than a failure of internal representation: the model knows the count
but the output pathway is geometrically misaligned".

This is the single most damaging item, for three reasons. First, it
refutes R2-1's root-cause claim ("a count must be reconstructed from
scratch at answer time from a representation never designed to preserve
quantity"): the count *is* preserved, near-perfectly decodably, in the
intermediate layers. Second, it already publishes the fix CountCell's
implementation file names as its kill baseline (LoRA SFT, baseline 3) —
and that fix's 83.1% greedy-generation accuracy already exceeds
CountCell's own pre-registered absolute bar of 60% on the extrapolation
slice. A CountCell run that passes its own kill threshold could still
be *worse* than a published baseline on counting in general. (Caveat,
stated honestly: Garcia's 83.1% is on its own counting tasks, not on
CountCell's exact 101–200-item heterogeneous extrapolation slice, so
it is not a head-to-head number — but it is the burden CountCell must
clear, and nothing in the proposal gives a reason to expect a
hard-rounded accumulator to beat a LoRA that already repairs the
routing.) Third, CountCell's readout head is, in substance, Garcia's
readout repair with the LM head replaced by a 201-way head: the same
move, one step further from the standard head.

### (b) The model already has an internal counter — Hasani et al. (2025/2026)

Hasani, Hosein, et al. "Understanding Counting Mechanisms in Large
Language and Vision-Language Models." arXiv:2511.17699 (v2, 20 Apr 2026),
CVPR 2026. "We identify an internal counter mechanism that updates with
each item, stored mainly in the final token or region and transferable
between contexts", with "a progressive emergence of numerical
representations, with lower layers encoding small counts and higher
layers representing larger ones".

Hasani, Hosein, et al. "Mechanistic Interpretability of Large-Scale
Counting in LLMs through a System-2 Strategy." arXiv:2601.02989 (2026).
"Latent counts are computed and stored in the final item representations
of each part, transferred to intermediate steps via dedicated attention
heads, and aggregated in the final stage to produce the total count."
System-1 counting "collapses beyond approximately 30 items", while the
System-2 decomposition "maintains high accuracy across the entire range"
(Figure 1: ~0.95 for Llama-3-8B, ~0.85 for Qwen2.5-7B).

Together these say the counter R2-1 proposes to *install* already
exists inside the model, in the hidden state, updating per item — and
that the failure at scale is saturation of a layerwise accumulation
process, not absence of a counter. CountCell externalises that counter
and caps it at 4 scalars; it does not explain why an externalised copy
would saturate less than the internal one, except by the gate's
supervision — which is a training difference, not an architectural
principle. The implementation file's own §8 concedes the point in
advance: the most likely failure is that "the gate does not generalise
to the positions that matter at long lengths", gate accuracy falls with
length, and "one missed increment is one wrong answer, with no recovery".
That is the same collapse, moved from the hidden state into the gate.

### (c) The gated scalar counter itself — LSTM counting (1997/2018)

Hochreiter, Sepp, and Jürgen Schmidhuber. "Long Short-Term Memory."
*Neural Computation* 9(8):1735–1780, 1997. The memory cell with input /
forget / output gates is a scalar state carried across time steps,
incremented, decremented or held by learned gates — the CountCell
update rule, with the gates learned rather than hard-rounded.

Weiss, Gail, Yoav Goldberg, and Eran Yahav. "On the Practical
Computational Power of Finite Precision RNNs for Language Recognition."
*ACL 2018*. Finite-precision LSTMs "learn to utilize an explicit counting
mechanism", "designating specific dimensions of their memory cell as
counters", with input and forget gates controlling incrementing /
decrementing, and generalise "well beyond training data" on aⁿbⁿ and
aⁿbⁿcⁿ. Chang & Bisk ("Language Models Need Inductive Biases to Count
Inductively", arXiv:2405.20131) add the complementary result: "traditional
RNNs trivially achieve inductive counting" while transformers "have to
rely on positional embeddings to count out-of-domain".

CountCell is therefore, in the most literal sense, grafting an RNN
counter cell onto a transformer and calling the graft a new transformer
mechanism. The recurrent counter is textbook; the only new claim is
that bolting it onto a frozen 7B transformer, with a LoRA around it,
is a fundamental LLM idea. It is a port, and the brief excludes ports
dressed as principles. Behrens et al. ("Understanding Counting in Small
Transformers", arXiv:2407.11542) reinforce the point from the other side:
even small transformers trained on the histogram task already implement
two distinct counting mechanisms (relation- and inventory-based) —
counting circuitry is what transformers learn, not what they lack.

### (d) The in-transformer deterministic unit — Wilson (2026); the D1 precedent

Wilson, Josiah. "A Frozen Deterministic Arithmetic Unit Inside the
Transformer Stack of a Pretrained Language Model." Independent report,
26 July 2026. A frozen zero-parameter decimal ripple-carry cell inserted
inside Qwen2.5-0.5B-Instruct, with a learned router and a learned
symbol-to-residual decoder, answers 450/450 on 5–12 digit extrapolation
while a parameter-matched learned control scores 0/450; disabling the
unit drops accuracy from 450/450 to 0/450.

This is the closest *architectural* neighbour: an exact computation
installed inside the transformer stack, causally controlling ordinary
autoregressive output. CountCell differs in two ways, both against it:
its cell is *learned* rather than exact (so it can drift, miss and
double-count, with no error correction), and its operation is counting
rather than addition. The discovery file itself dropped D1, the carry
register, because "a learned scalar carry register is a variant of that
cell, not a distinct mechanism" — and then kept R2-1, a learned scalar
*count* register, as a survivor, on the stated ground that it is "a
different register for a different failure". A change of arithmetic
operation (carry → count) is not a change of mechanism. By the file's
own D1 reasoning, R2-1 should have been dropped with it.

### (e) The representation is present but does not reach the output — Dai & Fan; Venkatesh (2026)

Dai, Tianxiang, and Jonathan Fan. "Counting as a minimal probe of
language model reliability" / "A minimal probe of task modeling in
language models." arXiv:2605.02028 (May 2026). Counting capacity — the
length up to which a model returns the exact count more often than not —
measured for 205 models: "every resolved measurement loses count abruptly,
at a median of 50 items and at most 627"; "in six open-weight models the
count stays readable in early layers past the boundary but does not reach
the output, and an activation edit that carries the count forward also
carries the state of an object-tracking task".

Venkatesh, Sohan. "Repeated-Token Counting Reveals a Dissociation Between
Representations and Outputs." arXiv:2605.09239 (v2, 26 Jul 2026). Linear
probes "decode the correct count with near-perfect accuracy at every
post-embedding layer", even "at the exact layers where the wrong answer
crystallizes in the output"; instead "a multi-layer perceptron (MLP) block
at roughly 85–93% network depth overwrites the correctly-encoded count
with a fixed wrong answer", and "ablating this block changes the wrong
output and establishes it as causally responsible".

Both papers converge with Garcia: the failure is routing/readout, not
representation, and in Venkatesh's case a specific late MLP actively
overwrites the correct count. A register that accumulates a count in a
side channel and then hands it to a readout head does not remove that
late MLP — the readout head's output still has to survive the model's
own generation, and on non-counting-adjacent behaviour the overwriting
circuit is untouched. The correct next step on this evidence is the
Garcia/Venkatesh direction (why does the count not reach the output, and
what overwrites it?), not a second counter alongside the one that
already exists.

## 3. A trivial / established baseline can do the same

Three separate established routes cover R2-1's claimed effects without
any new architecture:

1. **LoRA SFT / readout repair (Garcia 2026)** — 83.1% ± 7.2% in true
   greedy autoregressive generation, 7.67M parameters, no architecture
   change. This is the implementation file's own kill baseline 3, and
   it already clears CountCell's 60% absolute bar. If CountCell cannot
   beat it by 15 points on the extrapolation slice, the idea adds
   nothing; if it can, the margin would have to come from the gate's
   gold increment labels — extra supervision the baseline does not get
   — rather than from the register.
2. **Scratchpad / sequential enumeration (Nye et al. 2021; Hou et al.
   2025; Shan et al. 2026)** — Nye et al., "Show Your Work: Scratchpads
   for Intermediate Computation with Language Models", arXiv:2112.00114:
   emitting intermediate computation steps into a scratchpad
   "dramatically improve[s] the ability of language models to perform
   multi-step computations" and improves out-of-distribution
   generalisation. Hou et al., "Sequential Enumeration in Large Language
   Models", arXiv:2512.04727: LLMs "are indeed capable of deploying
   counting procedures when explicitly prompted to do so". Shan et al.,
   "Targeted Retrieval, Compact Representations: How CoT Reasoning
   Improves Long-Context Counting", arXiv:2609.38958: thinking improves
   exact counting accuracy by **28–63 percentage points** across twelve
   model groups; thinking models enumerate records one at a time, "use
   the CoT trace to maintain and update an internal counter as needles
   are successively retrieved, even without explicit numbering". That
   last sentence is CountCell's mechanism, already operating in text:
   enumerate, maintain a counter, update it per item. CountCell's
   claimed advantage over enumeration is only that the counter is
   latent rather than written down — a locus change, and one that
   *removes* the error-correction that writing it down provides (a
   written running index can be re-read; a scalar cannot be audited).
   Xue et al., "Counting on Thinking", arXiv:2609.32932, make the same
   point: thinking "constructs the accumulated count that direct
   responses lack rather than reading out one already formed".
3. **System-2 decomposition (Hasani et al., arXiv:2601.02989)** — split
   the list into small subproblems the model can solve, count each,
   aggregate: ~0.85–0.95 accuracy where System-1 collapses beyond ~30
   items. This already produces the flat-accuracy-as-length-grows curve
   CountCell predicts, with no training and no architecture change.

The one signature no baseline can trivially fake — accuracy staying
flat from 5 to 200 items while the baseline collapses past ~50 — is
also not actually delivered by the mechanism as specified. The flatness
depends entirely on the gate classifying every item correctly at
lengths 101–200, after training only to 100; the implementation file
concedes this is the most likely failure, with error compounding
linearly and no recovery. "Flat by construction" is true of the
*register* (a sum does not saturate) but not of the *system*, whose
accuracy is the gate's accuracy — and the gate is a standard classifier
on drifting hidden states. The falsifiable prediction is an empirical
hope about gate generalisation, not a consequence of the construction.

Two further honest bounds, both visible in the candidate itself: the
gate is supervised with gold increment labels the discovery process
generated, so the mechanism's hardest component is trained on
annotations, not learned from the counting signal; and the
category-to-counter assignment is *given* by the question, so the model
is told what to count and which counter to use — the remaining task is
per-position classification plus addition. A 201-way readout head
trained directly on gold counts is a classifier over a sum, not a
counting mechanism.

## 4. What is genuinely good (and why it still fails)

The test plan is excellent and is the reason criteria 4 and 5 score
high: public/synthetic datasets (heterogeneous lists to 200 items with
disjoint vocabularies, DROP counting subset, GSM8K/MMLU inertness
controls), an open model (Qwen2.5-7B-Instruct), a matched LoRA-SFT
baseline, a named scratchpad-enumeration baseline, pre-registered
conjunctive kill thresholds (≥60% extrapolation, ≥15 points over the
best baseline, flatness gap ≤10 points), gate-accuracy and counter-
decodability diagnostics, and explicit collapse flags (readout via LM
head = LoRA SFT; enumeration + register = combination; continuous gate
= counter embedding; counter token = attention mass). Credit where due:
this is a well-posed experiment, and the flatness prediction is sharp.
It is simply an experiment whose hypothesis — that counting needs a new
explicit register because the model lacks a counter and cannot read out
the one it has — the literature has already answered in the negative on
both counts. A well-posed test of a published principle is replication,
not a fundamental idea. Nothing here should be built: the correct next
step for the counting problem, on this evidence, is the Garcia /
Venkatesh direction (repair the readout / find what overwrites the
count), not a second counter.

## 5. Scoring rationale

- **(1) Mechanism novelty — 7/20.** The exact assembly is unpublished,
  and externalising the counter with a hard-rounded gate and a
  readout-only head is a coherent engineering design. But the principle
  (gated scalar counter carried across positions) is the LSTM cell
  (1997/2018), the in-transformer installed computation is Wilson
  (2026), and the readout repair is Garcia (2026); the brief excludes
  combinations. Partial credit only.
- **(2) No prior art — 5/20.** Garcia is a direct hit on the diagnosis
  and the fix; Hasani et al. (CountScope) is a direct hit on the
  internal counter's existence; Weiss et al. is a direct hit on the
  gated scalar counter; Wilson is a direct hit on the installed-unit
  locus — and the discovery file's own D1 kill applies by analogy.
  The only gap is the exact assembly.
- **(3) Cannot be done by a trivial baseline — 4/20.** Garcia's LoRA
  (83.1% greedy, already above CountCell's 60% bar), CoT/thinking
  enumeration (+28–63 points, with an internal counter maintained per
  item), and System-2 decomposition (~0.85–0.95 where System-1
  collapses) each cover the claimed effects. The one unique signature
  (flat to 200) is not entailed by the mechanism (§3) and depends on
  gate generalisation the proposal itself flags as the likely failure.
- **(4) Testable on public data — 18/20.** Synthetic lists to 200 items,
  DROP, GSM8K/MMLU controls, Qwen2.5-7B-Instruct, ~8–12 GPU-hours,
  fully specified. Loses 2 points because the primary absolute bar
  (60%) sits below an already-published baseline result (Garcia's
  83.1%), so passing it would prove nothing new, and because the DROP
  transfer test has no gold increment labels, so the gate — the
  mechanism's core — is untestable there.
- **(5) Falsifiable — 17/20.** Three sharp conjunctive conditions plus
  gate-accuracy and counter-decodability diagnostics and an inertness
  control. Loses 3 points because flatness is presented as following
  from the register when it in fact depends on gate generalisation
  (§3), and because the gate gets gold increment labels the baselines
  do not, so a win would be ambiguous between "the register works"
  and "extra supervision helped".

**Total: 51/100 — KILL.** Same band as round-1 C1 (54) and R2-2 (54).
Do not build, do not reword, do not re-propose the counter-register
variant. The counting failure is real; this mechanism is not new, and
its diagnosis is wrong: the model already counts internally and already
has the count — it cannot read it out, and a LoRA already repairs that.

## 6. Next most reviewable candidate (one paragraph, unscored)

Of the remaining candidates, R2-5 Citation-Gated Attention looks most
reviewable next: no architectural attention mask gated by a cited span
was found in the quick check, its failure is documented quantitatively
(up to a 45% relative F1 drop under plausible distractors, and the
weakest-link law for multi-hop evidence), and its falsifiable crossover
prediction — gain growing with hop count and zero on single-hop
questions — is sharp; the review must weigh the attention-masking and
span-restriction literature and MFAI-style prompt steering carefully,
since a hard mask is a small step from steering attention to selected
spans, and must judge whether "cite to earn attention" is a new
mechanism or a decoding rule wrapped around retrieval.

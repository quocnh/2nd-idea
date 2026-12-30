# Adversarial review — round 3 candidate: BCM Adapter Training (R3-8)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-8 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-8 (and its DROPPED list,
notably D7 and D11);
`discovery-agent/candidates.md` (C1–C9), `discovery-agent/candidates-round2.md`
(R2-1–R2-10), `discovery-agent/synthesis-from-discovery.md` (Persistent
Confidence Channel 43/100 KILL, plus four further killed attempts);
`reviewer-agent/top-idea-round3-review.md` (R3-1, 50/100 KILL),
`reviewer-agent/top-idea-round3-review-r2.md` (R3-2, 43/100 KILL) and
`reviewer-agent/top-idea-round3-review-r3.md` (R3-3, 42/100 KILL) — same
rubric, same standard;
`reviewer-agent/top-idea-round2-review-r2-4.md` (R2-4, 47/100 KILL) and
`reviewer-agent/top-idea-round2-review-r2-8.md` (R2-8, 40/100 KILL).
Prior-art search: web/arXiv, 2026-12-01, eleven queries — BCM rule /
Bienenstock–Cooper–Munro + sliding threshold; BCM rule + LLM adapter /
local plasticity; Hebbian adapter / backprop-free LLM training; local
learning rules / Krotov & Hopfield / Oja; catastrophic forgetting in LLM
adapters / continual LoRA; EWC / Fisher for LLM continual fine-tuning;
backprop-free / forward-only local learning; metaplasticity / sliding
threshold in deep learning; "BCM" + supervised deep learning; SoftHebb /
Hebbian deep networks; LoRA continual learning / replay / EWC baselines.
This is a real literature search, not a re-read of the discovery agent's
quick check — which, to its credit, named the local-learning neighbours
and EWC honestly, claimed no score, and ranked R3-8 last (8th of 8) for
the reason this review confirms.

## Verdict: KILL — 38 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 4 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 2 |
| 4 | Testable on public data | 15 |
| 5 | Falsifiable | 12 |
| **Total** | | **38 / 100** |

Pass requires ≥ 80. This is not close. It is the lowest round-3 score so
far — below R3-3 (42), R3-2 (43) and R3-1 (50), below R2-8 (40) and R2-10
(39), above only R2-9 (36) — and for a different reason than any of
theirs. R2-9 was killed by an exact hit (EntNet, ICLR 2017); R2-8 by an
exact hit (AttnSR). R3-8 has no exact hit: no paper was found applying
the BCM rule to an LLM adapter. It is killed because the mechanism as
specified cannot do the job it is tested on — BCM is an unsupervised
rule with no supervision signal, so "sequential SFT by BCM" is not a
training method until supervision is smuggled in somewhere — and
because the win it promises (less forgetting than Adam) is already
delivered perfectly, and with full capability, by the trivial baseline
of one adapter per task. The discovery file ranked it last for the
comparative-payoff reason; this review finds the problem is worse than
comparative: the distinctive prediction's sign is at best unproven and
at worst backwards, and the published evidence on local rules under
sequential training points the other way.

## What R3-8 actually is

A small adapter on a frozen Qwen2.5-1.5B is trained *without backprop*
by the BCM rule (Bienenstock, Cooper & Munro, J. Neurosci. 1982):
Δw ∝ φ(y, θ)·x, φ(y, θ) = y(y − θ), with a per-neuron sliding threshold
θ = E[y²] over recent batches — a neuron that has been over-active
depresses its inputs, a quiet neuron potentiates them. Test: GSM8K then
MATH-500 sequential SFT + MMLU retention control; BCM vs Adam LoRA at
matched parameters. Distinct prediction: on continual fine-tuning the
BCM adapter forgets task A less than an Adam adapter of the same size,
because the sliding threshold "depresses over-active (task-B-dominated)
pathways and protects quiet (task-A) ones" — while on single-task
training it should tie or lose to Adam, a falsifiable crossover. And
causally: freezing θ (fixed threshold) should reintroduce catastrophic
forgetting, isolating the sliding threshold as the active ingredient.

The claim rests entirely on one word: *BCM*. The rule is admitted to
be a 1982 neuroscience rule, quoted verbatim; the adapter is admitted
to be a standard PEFT object; the continual-learning problem is
admitted to be the standard one, whose gradient-based answer (EWC) is
named in the proposal itself. What is claimed as new is the locus:
that rule, on that object, for that problem. This review judges that
locus change to be a port, not a new mechanism — for the same reason
the R2-4 review judged negative-memory-in-negative-attention to be a
port, the R2-9 review judged explicit-state-tracking-in-narratives to
be a port, and the R3-1 review judged a Koopman lift of LLM dynamics
to be a port. The difference here is that the port is from a *more*
distant field into a *harder* task than the rule was ever designed for:
BCM was derived to explain orientation selectivity in visual cortex
from unlabelled sensory input. Sequential SFT on GSM8K/MATH-500 is
supervised learning of exact input–output mappings. Nothing in the
proposal bridges that gap.

## 1. It is a combination — and an underspecified one

The one-sentence mechanism assembles three published ingredients:

1. **The BCM rule** — Bienenstock, Cooper & Munro (1982) (§2a): the
   sliding-threshold Hebbian rule, textbook neuroscience for 44 years.
   Its BCM-like form is also the core of Krotov & Hopfield's local
   rule (§2b), and BCM itself has been used in deep networks (§2c).
2. **The adapter / LoRA** — Hu et al. (2022): a small trainable module
   on a frozen backbone, the standard PEFT object. The proposal says
   "small adapter" without saying whether it is a bottleneck MLP
   adapter (weights with well-defined pre/post neurons, where BCM can
   at least be written down) or LoRA (where the trainable parameters
   are the factors A and B of a product BA, and "the pre- and
   post-synaptic activity" of a factor is undefined). As specified,
   the rule does not map onto the parameters it is supposed to update.
3. **Sequential fine-tuning as the continual-learning test** — GSM8K
   then MATH-500, the standard continual-SFT setup, with EWC (§2e) as
   the named gradient-based answer to the same forgetting problem.

What remains that is arguably new is the conjunction: ingredient 1
applied to ingredient 2 under protocol 3. The brief is explicit: "A
combination claim (A+B+C) does not count even if that exact triple is
unpublished." And here the triple is barely unpublished in substance:
§2c is BCM in a deep network (CNN, 2025), §2d is backprop-free Hebbian
learning *for continual learning under sequential tasks* (Jan 2026),
and §2b is a BCM-like local rule training feature detectors that are
then used for supervised classification. The move from those to R3-8
is "the same rule, on a transformer adapter, for SFT" — a change of
architecture and a change of task, of exactly the kind prior reviews
judged insufficient.

There is a further problem no prior review had to face, because no
prior candidate had it: the conjunction is not just unoriginal, it is
incomplete. BCM has no supervision signal (§4(i)), so "BCM does SFT"
is not a specification. Any implementation must add a supervised
element — a supervised head trained by gradient descent (as every
published local-learning pipeline does, §2b), a correctness-gated
three-factor modulation, or BCM applied only to activations that
already contain the answer tokens — and whichever element is added
becomes the actual mechanism that learns the task, while BCM becomes
an unsupervised pre-processing step on top of it. The proposal cannot
have it both ways: it cannot be "trained WITHOUT backprop by the BCM
rule" and also be supervised fine-tuning. As specified, the experiment
cannot be run; as repaired, it is a combination whose supervised leg
does the learning.

Note also that the round-3 discovery file itself already dropped this
family once. Dropped item D7 — "Hebbian / fast-weight test-time
update" — was dropped on the grounds that "a Hebbian update is [the
delta rule family's] ancestor, not a new mechanism", and D11 dropped
EWC/synaptic consolidation as already published. R3-8 is D7 with the
rule name changed from Hebb/delta to BCM, applied at training time
rather than test time, plus the D11 problem (synaptic consolidation)
as its motivation. The discovery agent's own dropped list covers it in
spirit; the ranking (last of 8) is the honest consequence.

## 2. Closest prior art (full citations)

### (a) The rule itself — Bienenstock, Cooper & Munro (1982)

Bienenstock, E. L., Cooper, L. N., & Munro, P. W., "Theory for the
development of neuron selectivity: orientation specificity and binocular
interaction in visual cortex", J. Neurosci. 2(1), 1982. Δw ∝ φ(y, θ)·x,
φ(y, θ) = y(y − θ), θ a superlinear function of the time-average of y²
— "the sliding threshold provides a mechanism for incoming patterns,
as opposed to converging afferents, to compete" (Scholarpedia, "BCM
theory"). The rule is a stabilised Hebbian rule: plain Hebb
(Δw ∝ x·y, Hebb 1949) diverges, Oja (1982) normalises it to online
PCA, BCM stabilises it with a history-dependent threshold. Every
element of R3-8's update equation is in the 1982 paper, including the
θ = E[y²] form the proposal quotes. There is no new mathematics here;
the proposal imports the equation whole. The only question is whether
importing it into a new locus is a new mechanism, and §2b–§2d answer
that the import has already happened, three times, in neighbouring
loci.

### (b) A BCM-like local rule training deep feature detectors — Krotov & Hopfield (2019), SoftHebb (ICLR 2023)

Krotov, D. & Hopfield, J. J., "Unsupervised learning by competing
hidden units", PNAS 2019. A purely local, unsupervised Hebbian/
anti-Hebbian rule with global inhibition, trained on one fully
connected hidden layer, "matched end-to-end backpropagation on MNIST
and stayed close on CIFAR-10". The rule's learning activation function
"g(h) implements a form of BCM-like plasticity, where strongly
activated units undergo Hebbian strengthening while moderately
activated units experience anti-Hebbian weakening" — i.e. the
threshold-dependent sign flip that *is* the BCM idea, as the
activation function of a deep-learning rule. Crucially, Krotov &
Hopfield's pipeline is two-phase: unsupervised local feature learning,
*then a traditional supervised layer trained on top*. The supervision
enters through a gradient-trained head; the local rule never sees a
label.

Journé, A., Garcia Rodriguez, H., Guo, Q. & Moraitis, T., "Hebbian
Deep Learning Without Feedback" (SoftHebb), arXiv:2209.11883, ICLR
2023. Multilayer SoftHebb "trains deep neural networks, without any
feedback, target, or error signals", up to five hidden layers, with
accuracies on MNIST, CIFAR-10, STL-10 and ImageNet of 99.4%, 80.3%,
76.2% and 27.3% — against end-to-end backprop's 83.97% on the same
three-layer CIFAR-10 network (SoftHebb 80.31%). Two facts matter.
First, the local-rule programme has already been scaled to five-layer
deep networks and to ImageNet; "local rule on a deep net" is a
published programme, not a new idea. Second, SoftHebb's protocol is
again unsupervised feature learning *followed by a supervised linear
classifier trained with cross-entropy and labels* — and even so it
loses to backprop on capability (80.3% vs 84.0% on CIFAR-10; 27.3% on
ImageNet). R3-8 proposes to drop the supervised head — the part that
actually connects the features to the task — and apply the
unsupervised rule directly to SFT, where the *entire* task is the
input–output mapping. No published local rule has ever demonstrated
SFT-scale supervised learning without that head.

### (c) BCM itself in a deep network — Hebbian CNNs (2025)

"Advancing the Biological Plausibility and Efficacy of Hebbian
Convolutional Neural Networks", arXiv:2501.17266v2, 28 Mar 2025.
"Hebbian learning operates on local unsupervised neural information
to form feature representations, providing an alternative to …
backpropagation" — and the paper's optimal architecture integrates
"hard Winner-Takes-All competition, Gaussian lateral inhibition
mechanisms and [the] Bienenstock–Cooper–Munro (BCM) learning rule in
a single model", matching "its end-to-end backpropagation variant
with 75.2% each" on CIFAR-10, and reaching 98% on MNIST and 69.5% on
STL-10. This is BCM — not a BCM-like rule, the BCM rule — in a deep
network, published in 2025. The remaining gap to R3-8 is the
architecture (CNN vs transformer adapter) and the task (image
classification with a supervised head vs SFT). But the paper's own
framing concedes the structure R3-8 omits: "combining purely Hebbian
learning for unsupervised feature extraction in convolutional layers,
with supervised classification training on these frozen features."
BCM does feature extraction; supervision is a separate, gradient-based
stage. R3-8's proposal deletes that stage and keeps the name.

See also Squadrani et al., "Effectiveness of Biologically Inspired
Neural Network Models in Learning and Patterns Memorization",
Entropy 24(5):682, 2022 — a BCM implementation combined "with the
optimization tools of modern deep learning" for "feature extraction …
useful for patterns clustering and classification" — again, BCM as a
feature extractor, not as a supervised learner. And Halvagal &
Zenke's latent predictive learning (Nat. Neurosci. 2023,
doi:10.1038/s41593-023-01460-y) derives a local rule that "extends
the classic BCM learning rule" for deep sensory networks — the
BCM-in-deep-nets family is active in 2022–2025, not a gap.

### (d) Backprop-free Hebbian learning *for continual learning*, sequential A→B — Li (Jan 2026)

Li, J., "A Backpropagation-Free Feedback–Hebbian Network for
Continual Learning Dynamics", arXiv:2601.06758, Jan 2026. "We ask
whether a minimal, backpropagation-free feedback–Hebbian system can
already express interpretable continual-learning–relevant behaviors
under controlled training schedules." "All synapses are updated by a
unified local rule combining centered Hebbian covariance, Oja-style
stabilization, and a local supervised drive where targets are
available, requiring no weight transport or global error
backpropagation." "Under sequential A→B training, forward output
connectivity exhibits a long-term depression (LTD)-like suppression
of the earlier association while feedback connectivity preserves an
A-related trace."

This is the closest prior art in *problem* space, and it cuts against
R3-8 twice. First, the ingredients R3-8 claims as its conjunction —
backprop-free local plasticity + sequential-task continual learning +
retention measured across a task switch — are published together, in
January 2026, eleven months before this review. The remaining gap is
scale and locus (a compact two-layer network on a toy association task,
not a 1.5B LLM adapter on GSM8K/MATH-500). Second, what that paper
actually *observes* under sequential A→B local learning is LTD-like
suppression of the earlier association — the local rule *forgets* A in
the forward pathway. That is the opposite sign to R3-8's distinctive
prediction, from the only published experiment that runs the
combination R3-8 proposes. A reviewer cannot treat the prediction's
sign as established when the nearest experiment finds the reverse.

Note also what Li's rule concedes: it includes "a local supervised
drive where targets are available". Even the minimal backprop-free
continual-learning system needs a supervised drive term — a third
factor beyond pre/post activity — to learn associations at all. R3-8's
rule as specified has no such term.

### (e) The gradient-based answer to the same forgetting problem — EWC (2017), and the LoRA-continual family (2024–2026)

Kirkpatrick, J. et al., "Overcoming catastrophic forgetting in neural
networks", PNAS 114(13), 2017 (EWC). Adds (λ/2)·Σᵢ Fᵢ(θᵢ − θ*_{A,i})²
to the task-B loss, F the diagonal Fisher on task A — "parameters
important for the old task move little and others move freely". The
discovery file names EWC honestly as "the gradient-based answer to
the same forgetting problem", and the round-3 dropped list (D11)
already records it as published. The structural contrast with BCM is
the point: EWC *stores* task A — its solution θ*_A and its importance
F — permanently, as data the task-B update consults. BCM stores
nothing about A. Its only memory is θ, a running average over recent
batches (§4(ii)).

The LoRA-continual family has since made EWC look like the weak
option. "Stacked LoRA: Isolated Low-Rank Adaptation for Lifelong
Knowledge Management", IJCNLP-AACL 2025 Student Research Workshop,
pp. 36–46: task-specific frozen low-rank adapters composed additively
"almost completely eliminated catastrophic forgetting, achieving a
final average accuracy of 92.75% on Llama-3.2-1B while perfectly
preserving prior task performance". "Continual Fine-Tuning of LLMs
via Program Memory" (ProCL), arXiv:2605.13162: continual LoRA with
structured program-memory slots, "improved retention and reduced
catastrophic forgetting over other continual LoRA strategies".
SECURA (arXiv:2502.18168) reports state-of-the-art retention in 16
continual-learning tests against experience replay, sequential
learning, EWC, I-LoRA and CUR-LoRA. The forgetting problem on LLM
adapters is not an open wound awaiting a new optimiser; it is a
crowded, solved-to-first-order problem whose trivial solution (don't
share the adapter) is perfect by construction (§3).

### (f) The backprop-free family generally — Forward-Forward, FFzero

Hinton's Forward-Forward algorithm (2022) trains deep nets with only
forward passes, comparing positive and negative data; Guo et al.,
"Local learning for stable backpropagation-free neural network
training", arXiv:2603.24790 (FFzero, Mar–Apr 2026), combine "layer-wise
local learning, prototype-based representations, and
directional-derivative-based optimization through forward evaluations
only". The backprop-free programme is large, active through 2026, and
uniformly pays for locality with capability — the pattern §3
quantifies. R3-8 is one more member of this family, distinguished only
by which 1982 rule it imports.

## 3. A trivial / established baseline can do the same — on both axes at once

R3-8's promised win is comparative and two-dimensional: retain A
better than Adam, at matched parameters. It loses on both dimensions
to baselines that already exist, on its own named datasets:

1. **One LoRA adapter per task (SLoRA, §2e)** — freeze the task-A
   adapter, train a fresh adapter for task B. Forgetting of A is zero
   *by construction* (A's weights are never touched), and B is learned
   by Adam at full capability. This dominates BCM's promised outcome
   (better retention, worse capability) on both axes simultaneously.
   Any retention BCM could show, per-task adapters show perfectly;
   any capability BCM could show on B, Adam shows better. There is no
   point on the retention–capability frontier where BCM is not
   dominated. The proposal's own design creates the forgetting it then
   tries to mitigate: a *single shared* adapter trained sequentially.
   The forgetting is an artefact of that design choice, not a property
   of the problem that needs a new optimiser.
2. **Replay** — mix a slice of GSM8K into MATH-500 training. The
   standard, cheapest retention method in continual learning; it
   retains A by training on A, with Adam capability on both tasks.
   R3-8's test names no replay baseline, but any retention claim must
   beat replay, not just naive sequential Adam.
3. **EWC on the LoRA adapter (§2e)** — the named gradient-based answer:
   a Fisher-weighted penalty protecting task-A-important weights,
   with full Adam capability on B. In 2026 machine-translation
   fine-tuning of Llama 3.1 8B, EWC held the general-benchmark drop to
   1.7 points against 11.0 for plain SFT (secondary synthesis; treat
   the number cautiously, but the direction is the published EWC
   result). BCM's sliding threshold is, at best, a noisy, unstored
   approximation to what EWC does explicitly — and EWC stores A while
   BCM does not (§4(ii)).
4. **Orthogonal-subspace / rank methods** — O-LoRA, InfLoRA, CL-Rank:
   steer task-B updates into subspaces orthogonal to task A's, or
   expand rank where subspaces overlap. Same retention idea as BCM's
   "protect quiet pathways", implemented in gradient space where the
   interference is actually measurable, with Adam capability intact.
5. **Lower learning rate / fewer epochs on task B** — the zero-effort
   retention dial: move the shared weights less, forget less, learn B
   less. This is the honest form of BCM's promised trade, and it is a
   dial, not a mechanism. If BCM's entire effect is "updates the
   shared adapter less aggressively", it ties this baseline — and the
   proposal's own concession ("on single-task training it should tie
   or lose to Adam") is consistent with exactly that reading: BCM wins
   retention by learning less.

The one signature no baseline above can trivially fake — *retention
produced by the sliding threshold itself*, isolated by the fixed-θ
ablation — is also not delivered by the mechanism as specified, for
the reason in §4(iii): freezing θ in a Hebbian rule does not isolate
a retention ingredient, it removes the stabiliser and collapses
learning altogether.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct: sequential SFT on a shared adapter does
forget, the stability–plasticity dilemma is real, and a homeostatic
rule that depresses over-active pathways is a principled *candidate*
for a stabiliser — BCM is the canonical such rule, and the proposal
states its math correctly (φ(y, θ) = y(y − θ), θ = E[y²]). The test
choice is also sound in its datasets and model — GSM8K, MATH-500,
MMLU and Qwen2.5-1.5B are all public, and Adam LoRA at matched
parameters is the right capability control. Credit where due: the
discovery agent named the local-learning neighbours and EWC honestly,
claimed no score, and ranked the candidate last rather than dressing
up the comparative payoff. That honesty is why R3-8 was worth the full
review rather than a triage kill.

It still fails, for three mechanism problems — the first two are in
the proposal itself, and no search was needed to find them:

**(i) BCM has no supervision signal, so "sequential SFT by BCM" is not
a training method.** The update Δw = η·x·y·(y − θ) depends only on
pre-synaptic activity x, post-synaptic activity y, and the history of
y. There is no target, no error, no loss, no notion of a correct
answer anywhere in it. SFT on GSM8K/MATH-500 is entirely about
learning to prefer correct completions over incorrect ones. A purely
local unsupervised rule can learn *representations* of the training
distribution — which inputs co-occur, which neurons respond to which
patterns — but it cannot learn that one continuation is right and
another is wrong, because the rule never sees which is which. This is
not a philosophical point about biological plausibility; it is visible
in the published pipeline of every local rule cited in §2: Krotov &
Hopfield, SoftHebb, and the Hebbian CNNs all learn features locally
and then train a *supervised* head by gradient descent, because the
local rule cannot do the supervised part. R3-8 deletes that head and
keeps the name "SFT". As specified, the experiment cannot be run: the
implementer must smuggle supervision in — through a supervised head,
a correctness-gated three-factor term, or BCM applied to activations
that already contain the answer tokens as inputs — and whichever
smuggled element they choose becomes the mechanism that actually
learns GSM8K, while BCM becomes unsupervised feature learning on top
of it. The expected single-task outcome is therefore not "tie or lose
slightly to Adam", as the proposal concedes; it is "lose by a large
margin", because BCM never receives the supervision Adam receives.
And if the repair is a supervised head trained by backprop, the
headline claim — "trained WITHOUT backprop by the BCM rule" — is
false of the implemented system.

There is a second, smaller specification gap in the same place. BCM's
y is a firing *rate*: non-negative, with y = 0 meaning silence. A
transformer adapter's hidden activations are signed, dense vectors.
Mapping them to rates requires a choice the proposal never makes
(ReLU? softplus? a rate code over tokens?), and the sign of φ — the
entire LTP/LTD distinction — depends on that choice. The rule as
quoted is not implementable on the object as named without inventing
that mapping, and the mapping is part of the mechanism.

**(ii) The retention story has no substrate, and its sign is
backwards.** The proposal's causal story is: θ tracks recent activity;
task-B training makes task-B pathways over-active; the sliding
threshold depresses them; quiet task-A pathways are protected. Each
step fails on inspection:

- *θ has no memory of A.* θ = E[y²] "over recent batches". On
  switching from GSM8K to MATH-500, θ re-estimates on MATH-500
  batches within a few batches. Any information about task A that was
  encoded in θ is washed out almost immediately — θ is a running
  average over the *current* task by definition. EWC stores θ*_A and
  F_A permanently (§2e); BCM stores nothing about A. A retention
  mechanism whose memory is shorter than the task sequence cannot
  retain across a task sequence.
- *The "protection" of quiet neurons is trivial and irrelevant.*
  A neuron with y ≈ 0 on task B gets Δw ≈ 0 under BCM — but that is
  true of any local rule, and it does not address interference, which
  lives in *shared* representations: neurons active on both tasks.
  Forgetting in sequential SFT is interference in shared pathways,
  not overwriting of dormant ones.
- *LTD hits exactly the shared pathways.* A neuron active on both A
  and B is over-active during B training, so its threshold rises and
  its inputs are depressed — including the inputs that carried A.
  The rule depresses the pathways A needs *because* B uses them.
  That is a mechanism for forgetting A, not for protecting it. The
  only published experiment that runs this combination (§2d, Li,
  arXiv:2601.06758) observes precisely that: under sequential A→B
  local learning, forward connectivity shows "LTD-like suppression
  of the earlier association". The nearest evidence points the other
  way from the proposal's prediction.
- *Depressing B's pathways also fights learning B.* If the threshold
  depresses over-active task-B pathways, it resists exactly the
  potentiation B learning requires — which is consistent with the
  proposal's own concession that BCM ties or loses on single-task
  training, and suggests the retention "win", if any, is bought by
  learning B worse (§3, baseline 5).

The story confuses neuron-level activity with weight-level
protection. BCM's sliding threshold is a *homeostatic stabiliser for
selectivity* — it makes neurons selective to different patterns. That
is a real function, demonstrated in visual cortex and in the feature
extractors of §2b–§2c. It is not a task-protection mechanism, and
nothing in the proposal converts selectivity into retention.

**(iii) The fixed-θ ablation cannot isolate the sliding threshold.**
Freezing θ removes the stabiliser from a Hebbian rule. Unstabilised
Hebbian learning diverges (runaway potentiation) or saturates (global
depression) — that instability is the reason BCM's sliding threshold
exists at all. So the ablation as specified confounds two effects:
removing the putative retention ingredient, and removing the
stabiliser that makes learning work. If fixed-θ BCM forgets more, it
may be because learning collapsed entirely, not because θ was the
retention mechanism; if it forgets the same, it may be because both
variants failed to learn B. The ablation has no interpretable outcome
either way. A cleaner ablation — θ frozen at its *task-A* value while
training B — would at least test whether A-information in θ does the
work, but that variant smuggles task-A information in as a constant,
which is itself a stored-A method closer to EWC than to BCM, and the
proposal does not specify it.

## 5. Scoring rationale

- **(1) Mechanism novelty — 4/20.** The update equation is Bienenstock,
  Cooper & Munro (1982), quoted verbatim; BCM in a deep network is
  published (§2c, 2025) and a BCM-like rule is the core of Krotov &
  Hopfield (§2b). The only new element is the locus (transformer
  adapter, SFT). Below R3-1 (7) and R2-4 (7), whose pairings at least
  combined two live ingredients; here one ingredient is a 44-year-old
  textbook rule and the other is a standard adapter. Same band as
  R2-9 (4) and R2-8 (4), both killed by exact hits — R3-8 earns its 4
  only because no single paper does BCM on a transformer.
- **(2) No prior art — 5/20.** No exact BCM-on-LLM-adapter paper was
  found in eleven queries — the honest finding, and the reason this
  criterion is not lower. But BCM in deep nets is published (§2c),
  BCM-like local rules training deep feature detectors are published
  (§2b), a backprop-free Hebbian continual-learning system under
  sequential A→B is published (§2d, Jan 2026), and EWC is the
  published gradient-based answer to the same problem (§2e). The gap
  is the exact (BCM, LLM adapter, SFT) triple, which is not a novelty
  gap. Above R3-3 (4) and R3-2 (4), below R2-4 (6).
- **(3) Cannot be done by a trivial baseline — 2/20.** The lowest
  score in this review series except by construction: per-task LoRA
  (SLoRA) eliminates forgetting *perfectly by construction* with full
  Adam capability (§3.1); replay and EWC-on-LoRA deliver retention
  with full capability (§3.2–3.3); orthogonal-subspace methods do the
  same in gradient space (§3.4); and lowering the learning rate is
  the honest form of BCM's own trade (§3.5). BCM's promised outcome
  is dominated on both axes at once. Below R2-8 (3) and R3-3 (4).
- **(4) Testable on public data — 15/20.** GSM8K, MATH-500, MMLU,
  Qwen2.5-1.5B — all public and well specified, and Adam LoRA at
  matched parameters is the right capability control. Loses 5 points
  because the test as specified cannot be run: BCM has no supervision
  signal (§4(i)), the adapter type is unspecified (bottleneck MLP vs
  LoRA, where the rule does not map onto the parameters), and the
  rate mapping for signed hidden activations is unspecified — so the
  test as written tests one arbitrary repair of the proposal, not the
  proposal.
- **(5) Falsifiable — 12/20.** The crossover prediction (tie/lose
  single-task, win retention) and the fixed-θ ablation are real and
  measurable, and the MMLU retention control is a clean check. Loses
  8 points because the ablation is confounded (§4(iii)), because the
  retention prediction's sign is unproven and contradicted by the
  nearest published experiment (§4(ii), §2d), and because no
  exchange rate is pre-registered: how much task-B loss is acceptable
  per point of task-A retention? Without that, any outcome — worse
  at B, slightly better at A — can be spun as the predicted trade
  rather than as a failure.

**Total: 38/100 — KILL.** Below R2-10 (39), R2-8 (40), R3-3 (42),
R3-2 (43), R2-4 (47), R3-1 (50), R2-3 (50), R2-1 (51), R2-5 (52) and
R2-2 (54); above only R2-9 (36). Do not build, do not reword, do not
re-propose BCM — or any other local Hebbian rule — as an SFT optimiser
for LLM adapters: the rule is 1982, BCM in a deep net is 2025, a
backprop-free Hebbian continual-learning system is January 2026, the
rule has no supervision signal so it cannot do SFT as specified, its
sliding threshold has no memory of the earlier task, the nearest
published sequential experiment finds LTD-like suppression of the
earlier association rather than protection, and one adapter per task
already eliminates forgetting perfectly with full Adam capability.
The forgetting problem on LLM adapters is real; this mechanism is not
new, and as specified it cannot learn the task it is tested on.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-1.5B with sequential Adam LoRA on a *single shared* adapter
(GSM8K → MATH-500) as the naive control; **per-task Adam LoRA**
(SLoRA-style: freeze the GSM8K adapter, train a fresh MATH-500
adapter) as the zero-forgetting reference; **Adam LoRA + replay**
(10% GSM8K mixed into MATH-500 training) as the cheap retention
reference; **Adam LoRA + EWC** (Kirkpatrick et al., PNAS 2017) as the
gradient-based protection reference; and **BCM with θ frozen at its
task-A value** as the only ablation that could test whether
A-information in θ does any work, alongside the proposal's fixed-θ
ablation with B-learning collapse reported separately. All comparisons
must use the *same* adapter size and placement, the *same* task order
and the *same* evaluation (GSM8K test, MATH-500, MMLU), and the BCM
implementation must state in advance where the supervision signal
enters (supervised head, three-factor gate, or answer-as-input) — with
the supervised element ablated, so a win cannot be credited to BCM
when the supervised leg did the learning.

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **GSM8K retention within 2.0 points** of per-task Adam LoRA after
   MATH-500 training (the zero-forgetting reference);
2. **MATH-500 within 2.0 points** of sequential Adam LoRA on the
   shared adapter (the capability bar — BCM must learn B, not merely
   forget A slowly by learning nothing);
3. **GSM8K retention at least 3.0 points above Adam LoRA + EWC** at
   matched MATH-500 accuracy (BCM must beat the published
   gradient-based protection, not just naive Adam);
4. **Fixed-θ ablation shows forgetting returning *without* total
   collapse of MATH-500 learning** (MATH-500 within 5.0 points of the
   sliding-θ variant) — otherwise the ablation confounds
   stabilisation with retention (§4(iii)).

On the published evidence this threshold was unreachable in principle
for bars 1–3: per-task LoRA has zero forgetting by construction
(SLoRA, 92.75% final average on Llama-3.2-1B with prior-task
performance perfectly preserved), so bar 1 requires BCM to match
perfection; SoftHebb loses to backprop on capability (80.3% vs 84.0%
on CIFAR-10) and every published local rule needs a supervised head,
so bar 2 requires BCM to do supervised learning without a supervision
signal; and EWC stores task A explicitly while BCM's θ washes out on
the task switch, so bar 3 requires an unstored memory to beat a stored
one. The experiment could only have shown that a 1982 unsupervised
rule, repaired with a supervised element, learns worse than Adam and
forgets about as much — or, if the repair was per-task adapters, that
the adapters did the work.

## 7. What would change the verdict

Three things, in order of decisiveness — none of which is a rewording:

1. **A specified supervision channel that is itself local and novel.**
   If the proposal stated how a correct answer influences a BCM update
   without backprop and without a gradient-trained head — a genuinely
   local supervised drive that is not just a three-factor rule with
   the loss smuggled in as the third factor — that would be a new
   mechanism, and this review's decisive objection (§4(i)) would fall.
   As specified, there is no such channel; adding a supervised head
   concedes the mechanism.
2. **Beating the domination, not just naive Adam.** A retention win
   over sequential Adam is worthless when per-task LoRA has zero
   forgetting by construction. The verdict changes only if BCM beats
   per-task LoRA or EWC+replay on the retention–capability frontier —
   i.e. retains A *and* learns B at Adam capability with a *shared*
   adapter — which the proposal's own concession ("tie or lose on
   single-task") already rules out.
3. **Evidence that θ carries task-A information across the switch.**
   If θ frozen at its task-A value retained A while θ tracking B did
   not, that would show the sliding threshold is a retention substrate
   rather than a selectivity stabiliser. But that variant is a
   stored-A method, and it would need to beat EWC, which stores A
   properly.

Absent those, the honest conclusion is the discovery file's own: ranked
last of eight, comparative payoff, local rules lose to backprop on
capability. This review adds that the payoff is not merely comparative
— the mechanism cannot do SFT as specified, its retention story has no
substrate and the wrong sign, and the trivial baseline dominates it on
both axes.

## 8. Where round 3 stands

All four reviewed round-3 candidates are now adversarially reviewed,
all KILL: R3-1 (50), R3-2 (43), R3-3 (42), R3-8 (38). No candidate
scored ≥ 80. The remaining unreviewed survivors are R3-4
Rational-Inattention Attention, R3-5 Kelly Rollout Allocation, R3-6
MDL Chain Selection and R3-7 Schmitt-Trigger Commitment, which the
discovery file already ranked below the top three and flagged with
named near-kills of their own (softmax IS the rational-inattention
solution; TRACE/UAA occupy rollout-budget allocation; the
shortest-chain baseline likely ties MDL; the latch is a decoding
constraint). R3-8 was reviewed out of order at the parent's request
despite ranking last, and it confirms the ranking: it is the lowest
round-3 score, and the only one whose mechanism cannot perform its own
test as specified. Best honest score across all three rounds plus the
synthesis remains C3 Lookback Repair at 58/100 (round 1); round 3's
best is R3-1 at 50/100.

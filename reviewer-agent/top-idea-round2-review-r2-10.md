# Adversarial review — round 2 candidate: Intervention-Consistency Training (R2-10)

Date: 2026-12-01
Agent: reviewer-agent (round 2)
Scope: R2-10 ONLY. Sources reviewed:
`discovery-agent/candidates-round2.md`, section R2-10;
`verification-agent/r2-4-r2-6-r2-7-r2-9-r2-10-quick-triage.md`, section R2-10;
`verification-agent/review-list-round2.md` (scoring rubric and prior reviews);
`reviewer-agent/top-idea-round2-review-r2-4.md`,
`reviewer-agent/top-idea-round2-review-r2-9.md`,
`reviewer-agent/top-idea-round2-review-r2-7.md`,
`reviewer-agent/top-idea-round2-review-r2-6.md` (the four most recent reviews —
same rubric, same standard; R2-4 47/100, R2-9 36/100, R2-7 41/100, R2-6
40/100, all KILL).
Prior-art search: web/arXiv, 2026-12-01, eleven queries — counterfactual
feedback / causal-consistency DPO, epistemic regret / causal rung collapse,
counterfactual data augmentation and premise-flip consistency, do-operator /
intervention training losses, counterfactual consistency training, interchange
intervention training (IIT), Kaushik counterfactual augmentation, activation
patching / interchange interventions, interventional training for causal
bypass, programmable semantic interventions, and logic-driven consistency
losses — plus full-text reads of the Geiger et al. (IIT) and Hüyük et al.
(counterfactual feedback) arXiv abstracts. This is a real literature search,
not a re-read of the discovery agent's quick check or of the 2026-11-30
triage — both of which, to their credit, named the counterfactual-consistency
neighbours honestly, claimed no score, and judged R2-10 low priority. This
review agrees with that judgement, and finds the neighbourhood considerably
more crowded than they did: the training-loss counterpart of a published
metric is itself published, twice over, on R2-10's own task family — once
in 2021, once in 2024 — and the do-intervention loss in its exact algebraic
form was published again in October 2026.

## Verdict: KILL — 39 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 4 |
| 2 | No prior art | 3 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 13 |
| **Total** | | **39 / 100** |

Pass requires ≥ 80. This is not close. It sits between R2-9 (36) and R2-8
(40) / R2-6 (40) — below R2-7 (41), R2-4 (47), C8 (48), R2-3 (50), R2-1
(51), R2-5 (52) and R2-2 (54). Where R2-9 was killed by an exact hit
published nine years before the brainstorm and R2-8 by an exact hit
published 24 days before it, R2-10 is killed a fifth way: its two claimed
distinctions are each already published, in the two papers the triage
itself named, and the only element neither of those papers contains —
intervening on a premise *embedding* by replacing it with its "semantic
opposite" — is not a third distinction but a weaker, ill-defined version
of an intervention that a 2021 paper already defines rigorously and
applies to NLI. On the standard the R2-4, R2-5, R2-9, R2-7 and R2-6
reviews set — change-of-kind, narrowing and locus changes judged ports,
not new mechanisms, unless the evidence shows otherwise — the
metric-to-loss change of kind does not survive, because the loss already
exists.

## What R2-10 actually is

During training, the model is subjected to a causal intervention — a
premise embedding is replaced by its semantic opposite — and a loss
requires the model's answer to flip if and only if the intervened premise
is the one the answer should depend on, so causal dependence on the right
premise is trained directly, not hoped for from accuracy. Test: SNLI/MNLI
with single-premise interventions + GSM8K with perturbed numbers +
Negated LAMA; Qwen2.5-7B-Instruct, SFT + intervention-consistency loss
vs SFT alone.

The claim rests entirely on three words: *loss*, *do-intervention*, and
*embedding*. Round-1 C7 (Premise-Flip Sensitivity) was a *metric* — score
a model by the accuracy drop caused by swapping a single premise token
for its semantic opposite, with no retraining. R2-10 is, by its own
description, the training counterpart of C7. The triage already flagged
the question this review must answer: whether that change of kind is
enough. It is not, for a reason the triage did not check: the training
counterpart already exists, and so does the do-intervention loss, and so
does the embedding-level intervention. What remains is the conjunction
of three published things plus one undefined operation ("semantic
opposite" of an embedding), and a conjunction is excluded by the brief
even when the exact triple is unpublished.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles four published ingredients:

1. **Training on paired factual and counterfactual examples, with the
   pair — not the individual answer — as the unit of supervision** —
   counterfactual data augmentation (§2c) and counterfactual feedback
   (§2a). The "flip if and only if" rule is necessity and sufficiency
   in ordinary language: the answer flips when the determining premise
   flips (necessity) and does not flip when an irrelevant premise flips
   (sufficiency). Hüyük et al. (§2a) train exactly this, under exactly
   those names.
2. **A loss on behaviour under a causal intervention, rather than a
   loss on accuracy** — interchange intervention training (§2b). IIT
   aligns a variable in a causal model with a representation in the
   neural model and trains the model to match the causal model's
   counterfactual behaviour when the aligned representation is set to
   the value it would take for a source input. That is a loss on
   flip behaviour under intervention, on an NLI task, published in
   2021.
3. **A consistency loss over predictions across related examples,
   rather than cross-entropy on each example separately** — the
   logic-driven consistency framework (§2d, 2019), which compiles
   invariants over predictions into a differentiable loss. R2-10's
   iff rule is one such invariant, stated in causal rather than
   logical language.
4. **A training objective that penalises causal errors independently
   of task success** — epistemic regret minimisation (§2e, 2026),
   which formalises R2-10's own motivating sentence ("accuracy does
   not imply causal dependence"; "no gradient signal distinguishing
   P(Y|X) from P(Y|do(X))") and proposes a belief-revision objective
   penalising causal errors independently of task success.

What remains that is arguably new is the conjunction: ingredients 1–4,
with the intervention applied to a premise *embedding* replaced by its
"semantic opposite", in SFT on Qwen2.5-7B-Instruct. The round-2 brief is
explicit: "A combination claim (A+B+C) does not count even if that
exact triple is unpublished." And here the conjunction is barely
unpublished in substance: Hüyük et al. is ingredients 1 + 3 + 4 in a
DPO/SFT fine-tuning framework for LLMs; IIT is ingredients 2 + 3 on
NLI; Tang et al. (§2f) is ingredient 2 in its exact algebraic form —
a joint loss with an interventional term L_int over do(a = v) — for
LLMs in 2026. The "semantic opposite" is the only element no cited
paper contains, and §4(i) shows it is not a mechanism at all: it is an
undefined operation whose two possible definitions each collapse into
a published method.

There is a further dilemma, parallel to the ones the R2-4 review found
(inference-time vs trained) and the R2-7 review found (gate vs filter).
As specified, the intervention replaces "a premise embedding" with "its
semantic opposite". There are only two ways to implement that: (i) as a
text-level replacement — swap the premise token for its antonym and
feed the resulting text — in which case the "embedding intervention"
is counterfactual data augmentation with the augmentation done one
layer in, and the loss is SFT on flipped examples plus a consistency
term, i.e. Hüyük et al.'s SFT-F&CF plus Li et al.'s consistency loss;
or (ii) as an activation-level replacement — take the activation the
premise embedding would have under a source input and patch it in —
in which case it is interchange intervention training, i.e. Geiger et
al. 2021, with the source input chosen to be the semantic opposite.
Either implementation collapses into a published category. The
proposal cannot have it both ways: it cannot be a new *do-operator
loss on embeddings* and also be implementable by feeding flipped text
or by patching activations from another input.

## 2. Closest prior art (full citations)

### (a) The training counterpart of C7, with the iff rule, in LLMs — Hüyük et al.

Hüyük, Alihan, Xinnuo Xu, Jacqueline Maasch, Aditya V. Nori, and Javier
González. "Reasoning Elicitation in Language Models via Counterfactual
Feedback." arXiv:2410.03767 (Oct 2024, revised Mar 2025). "We first
derive novel metrics that balance accuracy in factual and counterfactual
questions, capturing a more complete view of the reasoning abilities of
language models than traditional factual-only based metrics. Second, we
propose several fine-tuning approaches that aim to elicit better
reasoning mechanisms, in the sense of the proposed metrics." The paper
"focus[es] on *causal reasoning* as it provides us with a clear
distinction between recall and reasoning: the former is limited to
inferring statistical correlations, whereas the latter involves working
with interventions and counterfactuals (Pearl, 2000)." Its methods:
"generating demonstrations on a question-by-question basis only improves
the correctness of individual answers. … identifying higher concepts
such as necessity and sufficiency requires coordination between how
factual and counterfactual questions are answered together. To target
these higher concepts directly, we propose generating preference-based
datasets over dialogues involving both factual and counterfactual
questions." Three methods are compared: Supervised Counterfactual
Feedback (SFT on factual + counterfactual questions with correct
answers), Preference-based Counterfactual Feedback (DPO per question),
and Preference-based Causal Consistency Feedback (DPO+CCF), which
"rewards the model when its joint answers across factual and
counterfactual prompts satisfy causal consistency" — DPO applied to
multi-turn dialogues, rewarding joint answers that satisfy necessity /
sufficiency. DPO+CCF "achieved the most substantial improvements across
all metrics, outperforming models trained only on isolated factual or
counterfactual data", and in the healthcare domain SFT-F&CF reduced
average error rate from 1.0 (base) to 0.42. The paper also evaluates on
a modified GSM8K framed as a causal system — one of R2-10's own named
datasets.

This is R2-10's mechanism, in a fine-tuning framework for LLMs, two
years before the brainstorm. The iff rule is necessity + sufficiency:
"answer flips exactly when the determining premise flips" is
necessity (without the cause, no effect); "never when an irrelevant
premise flips" is sufficiency (the cause, present, produces the
effect; its absence elsewhere changes nothing). The training signal is
a loss / preference over the *joint* factual-and-counterfactual
answers, not accuracy on either alone. The differences from R2-10 are
the intervention's locus (text-level counterfactual questions rather
than an embedding replacement) and the loss family (DPO over joint
answers rather than a bespoke consistency loss on logits). Neither is
a mechanism difference: a counterfactual question *is* the text
realisation of the do-intervention R2-10 describes, and a DPO
preference for jointly-consistent answers *is* a loss requiring the
answer to flip iff the determining premise flips. R2-10's loss, written
out, would be a differentiable form of the same joint-consistency
objective — the form Hüyük et al. chose not to use because DPO over
joint dialogues already expresses it. Note also the headroom point:
Hüyük et al. already post the improvement R2-10 predicts, on GSM8K
among other sets, so R2-10's test would have to beat a published
method on its own dataset (§3, §6).

### (b) The do-intervention loss on NLI, with a causal-abstraction guarantee — Geiger et al. (IIT)

Geiger, Atticus, Zhengxuan Wu, Hanson Lu, Josh Rozner, Elisa Kreiss,
Thomas Icard, Noah D. Goodman, and Christopher Potts. "Inducing Causal
Structure for Interpretable Neural Networks." arXiv:2112.00826 (Dec
2021, revised Jul 2022). "We present the new method of *interchange
intervention training* (IIT). In IIT, we (1) align variables in a causal
model (e.g., a deterministic program or Bayesian network) with
representations in a neural model and (2) train the neural model to
match the counterfactual behavior of the causal model on a base input
when aligned representations in both models are set to be the value
they would be for a source input. IIT is fully differentiable, flexibly
combines with other objectives, and guarantees that the target causal
model is a *causal abstraction* of the neural model when its loss is
zero. We evaluate IIT on a structural vision task (MNIST-PVR), a
navigational language task (ReaSCAN), and a natural language inference
task (MQNLI). We compare IIT against multi-task training objectives and
data augmentation. In all our experiments, IIT achieves the best results
and produces neural models that are more interpretable in the sense that
they more successfully realize the target causal model."

This is the strongest single hit against R2-10, and it is five years
old. It is a training loss on behaviour under intervention — not a
metric, not data augmentation (IIT is compared *against* data
augmentation and beats it) — applied to NLI, the task family R2-10
names first (SNLI/MNLI). The intervention is exactly R2-10's in
structure: a representation inside the model is set to the value it
would take under a different input, and the loss requires the output
to be the counterfactual output. The differences from R2-10 are that
IIT's intervened representation is taken from a *source input* (an
interchange) rather than constructed as a "semantic opposite", and
that IIT's target behaviour comes from a high-level causal model
rather than from a flip rule. The first difference favours IIT, not
R2-10: taking the representation from a real source input keeps the
intervened state on-manifold, while constructing a "semantic opposite"
embedding has no canonical definition (§4(i)). The second difference
is a difference of supervision source, not of mechanism: R2-10's flip
rule *is* a (trivial) causal model — "the answer is a function of the
determining premise, and of nothing else" — and IIT with that causal
model is R2-10 with its supervision written down. A later IIT
application strengthens the point: Wu et al., "Causal Distillation
for Language Models" (arXiv:2112.02505), add a "distillation
interchange intervention training objective (DIITO)" that "pushes the
student model to become a *causal abstraction* of the teacher model",
with improvements on GLUE (including NLI), SQuAD and CoNLL-2003 — IIT
as a loss on LLMs, on R2-10's task family, in the same year.

### (c) The data-level version, on R2-10's own datasets — Kaushik et al. and DISCO

Kaushik, Divyansh, Eduard Hovy, and Zachary C. Lipton. "Learning the
Difference that Makes a Difference with Counterfactually-Augmented
Data." arXiv:1909.12434 (2019), ICLR 2020. "Given documents and their
initial labels, we task humans with revising each document so that it
(i) accords with a counterfactual target label; (ii) retains internal
coherence; and (iii) avoids unnecessary changes. … on sentiment
analysis and natural language inference tasks, classifiers trained on
original data fail on their counterfactually-revised counterparts and
vice versa. Classifiers trained on combined datasets perform remarkably
well, just shy of those specialized to either domain." The NLI half
revises "either the premise or hypothesis in sentence pairs to align
with new, counterfactual labels" — premise flips, as training data,
on SNLI, in 2019. This is the baseline R2-10 must beat, and the
discovery file names it honestly as "the obvious neighbour".

Chen et al., "DISCO: Distilling Counterfactuals with Large Language
Models" (arXiv:2212.10534, 2022), automate the same construction for
NLI at scale: "Models trained with counterfactually augmented data
learn representations of the causal structure of tasks, enabling robust
generalization." DISCO-augmented models are "10% more consistent
between counterfactual pairs on three evaluation sets" and 6% more
robust on the NLI stress test — a measured consistency gain from
flipped-premise training, on NLI, four years before R2-10. A 2025
follow-up (Zhang et al., "Dually Self-Improved Counterfactual Data
Augmentation", ACL 2025) adds DPO refinement of the generated
counterfacts and a balanced loss over original + augmented data, and
a December 2025 NLI paper (Jaimes, arXiv:2512.18462) reports
consistency on a challenging NLI benchmark rising from 63.5% to
81.0% while holding 88.4% in-domain accuracy, "significantly
outperforming naive fine-tuning". The flip-consistency effect R2-10
predicts is therefore not only published — it is published with
numbers, on NLI, by the method R2-10 claims to go beyond.

### (d) The consistency loss on NLI, in general form — Li et al.

Li, Tao, Vivek Gupta, Maitrey Mehta, and Vivek Srikumar. "A
Logic-Driven Framework for Consistency of Neural Models." EMNLP-IJCNLP
2019. "We formalize such inconsistency as a generalization of
prediction error. We propose a learning framework for constraining
models using logic rules to regularize them away from inconsistency. …
We instantiate our framework on natural language inference, where
experiments show that enforcing invariants stated in logic can help
make the predictions of neural models both accurate and consistent."
Concretely: invariants over predictions are "compil[ed] … into a
differentiable loss function using t-norms", usable on labelled and
unlabelled examples, "directly compatible with off-the-shelf learning
schemes without model redesign". The motivating example is NLI: a BERT
model at ~90% F-score on SNLI violates a transitivity invariant in
"about 46% of unlabeled sentence triples" where it should hold.
R2-10's iff rule is one such invariant — "if the determining premise
is negated, the label flips; if a non-determining premise is negated,
it does not" — compiled into a loss. The difference is the invariant's
vocabulary (causal dependence rather than logical entailment
relations), not the construction: a differentiable loss over the
model's predictions on related inputs, enforcing that they cohere.
Minervini & Riedel (2018), "Adversarially Regularising Neural NLI
Models to Integrate Logical Background Knowledge", do the same for
first-order-logic constraints on NLI, with "up to a 79.6% relative
improvement" on adversarially-crafted NLI sets. A loss that penalises
incoherent predictions across related NLI inputs is a 2018–2019
construction; R2-10 supplies one more invariant for it.

### (e) The same failure, formalised, with the same class of objective — Chang (ERM)

Chang, Edward Y. "Right for the Wrong Reasons: Epistemic Regret
Minimization for Causal Rung Collapse in LLMs." arXiv:2602.11675
(Stanford, Feb 2026). "Machine learning systems that are 'right for the
wrong reasons' achieve high performance through shortcuts that collapse
under distributional shift. We show this pathology has a precise causal
origin: autoregressive training provides no gradient signal to
distinguish association P(Y|X) from intervention P(Y|do(X)), a failure
we formalize as *Rung Collapse*. … We propose Epistemic Regret
Minimization (ERM), a belief revision objective that penalizes errors
in causal reasoning independently of task success." ERM "penalizes the
divergence between predicted and observed interventional
distributions, preventing Aleatoric Entrenchment even when task loss is
zero", and "targeted ERM feedback recovers 53–59% of entrenched errors
where outcome-level feedback fails" on 1,360 causal trap scenarios
across six frontier LLMs.

Chang is not an exact hit on the *implementation* — ERM as published
is a belief-revision / critique objective operating on reasoning
traces, not an embedding-replacement loss — and this review does not
claim it is. It matters twice. First, it removes the novelty of the
*diagnosis and the objective class*: R2-10's opening sentence
("accuracy does not imply causal dependence … no gradient signal
distinguishing P(Y|X) from P(Y|do(X))") is Chang's formalisation,
word for word in substance, and R2-10's loss ("penalise causal error
independently of task success") is ERM's stated purpose. Second, it
shows the objective class already has a measured result: a 53–59%
recovery of entrenched errors where outcome feedback fails. R2-10
would have to beat that number on a causal-consistency measure, not
merely demonstrate that a causal loss helps — and its planned test
names no such comparison.

### (f) The do-intervention loss in its exact algebraic form, for LLMs — Tang et al.

Tang, Zilu, Jongin Kim, Kerem Şahin, David Atkinson, Aaron Mueller,
and Derry Wijaya. "Interventional Training Reduces Causal Bypass in
In-Context Introspection." arXiv:2610.38911 (Oct 2026). "We find that
straightforward SFT training leads to causal bypass, and propose
interventional training, an alternative where we train the model to
report on counterfactually perturbed values." The joint loss is
L_joint = w·L_end + (1−w)·L_int + β·L_KL, where "L_int: An
interventional loss that forces the model to report on a
counterfactually perturbed value v … L_int = E[ℓ(â_c(x | do(a_c = v)),
v)]. This breaks the correlation between the input x and the signal
value, forcing the model to read the internal activation." Interventional
training "significantly improves interventional faithfulness,
particularly for signals in middle layers and later token positions,
without sacrificing performance on endogenous reports", across eight
LMs (Llama-3.2, Gemma-2, …) with LoRA.

The domain differs — introspection of low-level signals, not NLI
premise dependence — and this review does not claim Tang et al. kill
R2-10 on their own. But the *loss form* is R2-10's loss form: SFT plus
an interventional term that supervises the model's output under a
do() perturbation of an internal activation, with a KL anchor. R2-10
is that loss with the perturbed activation being a premise embedding
and the supervised output being the flipped answer. The same standard
the R2-9 review applied (a narrowing judged a port) applies here: a
change of *which* activation is perturbed and *which* output is
supervised is a change of application, not of the loss. And Tang et
al. post-date the brainstorm by a month — the neighbourhood is still
moving in exactly R2-10's direction.

For completeness: Muratore & Mathis, "Programmable Semantic
Interventions" (arXiv:2611.21307, Nov 2026), learn "a low-rank
activation subspace … so that interchanging it changes the model's
answer as the program declares", with "the distance d to what the
intervened model reads [as] the training signal" — an intervention
loss on answer-flip behaviour under activation interchange, on
Gemma-2-2B and Llama-3.1-8B, reaching 94.8% of held-out requested
answers by donor-free steering. And Xun, "Evidence-Type Competition"
(arXiv:2607.29484, Jul 2026), shows the limit of the whole family:
"increasing the fraction of interventional samples in pretraining
does not improve causal direction" in Simpson's-paradox worlds — the
do()-response grows, "yet its sign is copied from the observational
context" — evidence against the premise that more interventional
training straightforwardly teaches causal dependence, on the very
quantity R2-10 trains.

## 3. A trivial / established baseline can do the same

Five separate established routes cover R2-10's claimed effects, on its
own named datasets:

1. **SFT on flipped examples — counterfactual data augmentation
   (Kaushik et al., ICLR 2020; DISCO, 2022).** Train on the original
   plus the premise-flipped SNLI/MNLI examples with their correct
   labels. DISCO posts +10% consistency between counterfactual pairs
   and +6% robustness on the NLI stress test; Jaimes (Dec 2025) posts
   consistency 63.5% → 81.0% on a challenging NLI benchmark. Any
   flip-rate gain R2-10 could show on SNLI/MNLI, CAD shows first,
   with no intervention machinery and no new loss.
2. **DPO with causal-consistency feedback (Hüyük et al.,
   arXiv:2410.03767).** DPO+CCF rewards joint factual-and-
   counterfactual answers that satisfy necessity/sufficiency — the
   iff rule, as a preference objective. It posts the largest gains
   across the paper's metrics and is evaluated on GSM8K, one of
   R2-10's named datasets. R2-10's loss would have to beat DPO+CCF
   on flip consistency, not merely beat SFT alone.
3. **Interchange intervention training (Geiger et al.,
   arXiv:2112.00826).** IIT trains the model to produce the
   counterfactual output under an interchange intervention, on NLI
   (MQNLI), and beats data augmentation head-to-head. This is
   R2-10's loss with the intervention taken from a source input
   instead of constructed as an opposite — the on-manifold version
   of the same idea.
4. **A consistency loss over related predictions (Li et al., EMNLP
   2019; Minervini & Riedel, 2018).** A differentiable loss enforcing
   invariants across related NLI predictions, with large measured
   reductions in violations (up to 79.6% relative improvement on
   adversarial NLI sets for Minervini & Riedel). The iff rule is one
   more invariant for this construction.
5. **Epistemic-regret / causal-critique feedback (Chang,
   arXiv:2602.11675).** An objective penalising causal errors
   independently of task success, recovering 53–59% of entrenched
   errors where outcome feedback fails. Where a gold causal graph is
   unavailable — which is R2-10's situation on SNLI/MNLI, where no
   determining-premise annotation exists — Chang's label-free
   critique is the route that actually operates; R2-10's loss needs
   the annotation Chang does without.

The one signature no baseline can trivially fake — near-perfect flip
behaviour *under an embedding intervention* (answer flips exactly when
the determining premise's embedding is replaced, never otherwise) — is
also not actually delivered by the mechanism as specified, because
the "semantic opposite" of an embedding is undefined (§4(i)): the
test would measure behaviour under whichever arbitrary construction
the implementer chose, and a text-level flip (route 1) produces the
same observable flip behaviour at the answer level. And the
efficiency signature the proposal implies — causal dependence trained
directly, not hoped for — is already delivered by routes 2 and 3,
both of which train on the intervention rather than on accuracy.

## 4. What is genuinely good — and four mechanism problems that sink it

The diagnosis is correct and well-stated: accuracy does not imply
causal dependence, a model can answer correctly for the wrong reason,
and it then fails when the premise changes — the failure behind
negation, counterfactual and premise-flip errors. The test plan is
also sound in its choice of datasets and model — SNLI/MNLI, GSM8K
with perturbed numbers, Negated LAMA, Qwen2.5-7B-Instruct are all
public, and SFT alone is the right control for the loss claim. Credit
where due: the discovery agent and the triage agent both named the
counterfactual neighbours honestly instead of claiming novelty, and
flagged R2-10 as not searched in depth — which is why it was worth
the full review. The full review finds the training counterpart
already published, which the quick check did not.

It still fails, for four mechanism problems — three are in the proposal
itself, one is in its test:

**(i) "Semantic opposite" of an embedding is undefined, and both
definitions collapse into a published method.** An embedding is a
point in R^d, not a proposition. There is no canonical opposite of
one. The candidates are: (a) the embedding of the antonym token
("hot" → "cold") — which is just the text-level flip, i.e. route 1,
with the intervention applied one layer in for no additional effect,
since the embedding layer is a lookup and replacing the embedding is
identical to replacing the token; (b) the negated vector −e — which
is in general off-manifold (no real token has embedding −e), so the
loss trains behaviour on inputs the model will never see at test
time, and "flipping" under an off-manifold intervention is not
evidence of causal dependence on any real premise; (c) the activation
the premise would have under a source input expressing the opposite —
which is interchange intervention, i.e. IIT (§2b). No other definition
is offered, and the proposal names no layer, no pooling, and no
construction. As literally specified, the operator does not denote a
well-defined intervention; as repaired, it is CAD or IIT. Either way
there is no new primitive here. This is the same flaw the R2-4 review
found in the negative dot product (the operator as specified does not
do what the sentence claims) and the R2-6 review found in "only" (the
constraint as specified is unenforceable without a bottleneck the
proposal does not supply).

**(ii) "The one the answer should depend on" presupposes the answer to
the causal question.** The iff rule requires knowing, for each
training example, which premise is determining and which is
irrelevant. On SNLI/MNLI there is one premise, not a set of premises
with a designated determining one — the "irrelevant premise" half of
the iff has no referent in the named data. To construct it, the
implementer must invent distractor premises, or split the premise
into spans and label which span determines the label — a causal
annotation that does not exist for SNLI/MNLI and that the proposal
does not describe how to obtain. Both R2-10 and its CAD baseline need
the same determining-premise information (to know which flip should
change the label), so the comparison the test plans is purely about
the loss — but the loss's supervision is the part left unspecified.
A test whose independent variable is unspecified cannot falsify the
idea; it can only test one arbitrary implementation of it — the same
flaw the R2-4 review found in the rejection signal, the R2-9 review
found in the mention detector, and the R2-7 review found in the
gate's fallback.

**(iii) Two of the three test slices do not test the mechanism.**
GSM8K with perturbed numbers: changing a number in a word problem is
not replacing a premise embedding by its semantic opposite — numbers
have no semantic opposite, and the perturbed problem is simply a new
problem with a different correct answer. SFT on perturbed problems
(route 1) is the entire intervention; there is no embedding to replace
and no iff to enforce, because every number in a GSM8K problem is
potentially determining. Negated LAMA: a single-token negation flip
is exactly the C7 metric's construction, and unlikelihood training
already reaches ~4% top-1 error on Negated LAMA (per the R2-2
review, Hosseini et al. 2021), leaving almost no headroom for a
pre-registered win on that slice. Only the SNLI/MNLI slice tests the
iff at all, and §4(ii) shows even that slice lacks the annotation the
iff needs.

**(iv) The flip signature is learnable by memorising flip patterns —
the risk C7 itself flagged.** C7's quick-check warned: "the metric may
be too easy to game by memorising flip patterns." The same warning
applies with more force to the training version: a model trained with
a flip-consistency loss on a fixed set of premise-flip constructions
can satisfy the loss by learning "when the premise contains an
antonym of the original, flip the label" as a surface rule, without
any change in which internal representation the answer causally
depends on. The loss constrains input–output behaviour on
intervened inputs; it does not constrain the internal causal path,
and IIT's causal-abstraction guarantee — which R2-10 does not have —
is precisely what would be needed to claim otherwise. A loss whose
satisfaction is compatible with a surface flip rule does not train
causal dependence; it trains flip compliance.

## 5. Scoring rationale

- **(1) Mechanism novelty — 4/20.** The conjunction (counterfactual
  pairs × intervention loss × consistency over joint answers ×
  causal-error objective, with the intervention on a premise
  embedding) has no exact published sentence, which earns partial
  credit above zero. But each element is published (Hüyük et al.'s
  joint causal-consistency training, IIT's intervention loss on NLI,
  Li et al.'s consistency loss on NLI, Chang's causal-error
  objective), the "semantic opposite" is undefined (§4(i)) and its
  two definitions collapse into CAD and IIT, and the brief excludes
  combinations even when the exact pairing is unpublished. Same band
  as R2-8 (4) and R2-9 (4), both killed by exact hits; below R2-4
  (7), whose pairing had no exact match.
- **(2) No prior art — 3/20.** No single paper does *all* of:
  SFT on Qwen2.5-7B-Instruct + an embedding-opposite intervention +
  an iff flip loss on SNLI/MNLI + GSM8K + Negated LAMA — the honest
  finding of every search so far. But IIT (2021) is the
  intervention loss on NLI and beats data augmentation; Hüyük et al.
  (2024) is the joint causal-consistency training for LLMs, on GSM8K
  among other sets; Tang et al. (Oct 2026) is the do-intervention
  loss in R2-10's exact algebraic form for LLMs; and CAD (2019–2025)
  posts the predicted consistency gains on NLI. The gap is the exact
  (embedding-opposite, iff-loss, named-test) triple, which is not a
  novelty gap. Above R2-9 (2) and R2-8 (2), which had single exact
  hits covering the whole mechanism; below R2-7 (4) and R2-6 (4).
- **(3) Cannot be done by a trivial baseline — 3/20.** CAD posts
  +10% counterfactual-pair consistency (DISCO) and 63.5% → 81.0%
  consistency (Jaimes, Dec 2025) on NLI; DPO+CCF posts the largest
  gains on causal-consistency metrics including GSM8K; IIT beats data
  augmentation on NLI; logic-driven consistency losses cut NLI
  violations by up to 79.6% relative; ERM recovers 53–59% of
  entrenched causal errors. The only claimed advantage over these is
  the embedding locus, which §4(i) shows is either identical to the
  text flip or off-manifold. Same as R2-9 (3), R2-8 (3) and R2-7 (3),
  below R2-4 (4).
- **(4) Testable on public data — 16/20.** SNLI/MNLI, GSM8K,
  Negated LAMA and Qwen2.5-7B-Instruct are all public and well
  specified, and SFT alone is the right control. Loses 4 points
  because the opposite-embedding construction and the
  determining-premise annotation are unspecified (§4(i)–(ii)), so
  the test as written tests one arbitrary implementation, and
  because the GSM8K slice has no semantic opposite to intervene on
  (§4(iii)).
- **(5) Falsifiable — 13/20.** The flip-rate predictions (answer
  flips exactly when the determining premise flips, never otherwise)
  are real and measurable, and the "two models with identical
  accuracy separate on intervened variants" prediction is sharp.
  Loses 7 points because passing them would not distinguish R2-10
  from CAD, DPO+CCF or IIT (all predict the same flip behaviour),
  because the Negated LAMA slice has almost no headroom
  (unlikelihood training already at ~4% top-1 error), because flip
  compliance is compatible with a memorised surface rule (§4(iv)),
  and because no kill threshold was pre-registered in discovery.

**Total: 39/100 — KILL.** Between R2-9 (36) and R2-8 (40) / R2-6
(40); below R2-7 (41), R2-4 (47), C8 (48), R2-3 (50), R2-1 (51),
R2-5 (52) and R2-2 (54). Do not build, do not reword, do not
re-propose the intervention-consistency variant in another domain:
the training counterpart of the C7 metric is published (Hüyük et
al. 2024), the do-intervention loss on NLI is published (IIT 2021),
the loss form is published for LLMs (Tang et al. Oct 2026), and the
baselines already post the predicted consistency gains on the named
datasets. The right-for-the-wrong-reasons failure is real; this
mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct SFT as the control; **counterfactual data
augmentation — SFT on original + premise-flipped SNLI/MNLI examples
with correct labels** (Kaushik et al., arXiv:1909.12434; DISCO,
arXiv:2212.10534) as the same-function, data-level baseline;
**DPO with causal-consistency feedback (DPO+CCF)** (Hüyük et al.,
arXiv:2410.03767) as the same-function, joint-answer baseline;
**interchange intervention training (IIT)** (Geiger et al.,
arXiv:2112.00826) as the same-loss, source-input-intervention
reference on NLI; **a logic-driven consistency loss** (Li et al.,
EMNLP 2019) as the invariant-loss reference; and **epistemic-regret
feedback** (Chang, arXiv:2602.11675) as the causal-error-objective
reference. All comparisons must use the *same* flipped-premise
pairs and the *same* determining-premise annotation for the
intervention and CAD variants, so a win cannot be attributed to
hidden annotation, and the opposite-embedding construction (layer,
pooling, antonym source or vector operation) must be stated in
advance. The test must be run on held-out flip constructions (new
premise templates and new antonym pairs, not the training flips),
so flip-pattern memorisation (§4(iv)) cannot pass as causal
dependence.

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **≥ +3.0 points** flip-consistency (fraction of pairs where the
   answer flips iff the determining premise flips) over the best
   baseline (not over plain SFT) on held-out SNLI/MNLI
   intervention pairs — the loss must beat CAD *and* DPO+CCF, not
   just SFT alone;
2. **≥ +3.0 points over IIT** on the same held-out pairs — the
   loss must beat the published intervention loss, not just the
   data-level and preference baselines;
3. **original-task accuracy within ±1.0 point** of the best baseline
   on un-intervened SNLI/MNLI and GSM8K (the no-regression check:
   the consistency loss must not buy flip behaviour by damaging
   ordinary accuracy);
4. **irrelevant-flip stability: the answer changes on ≤ 2% of
   irrelevant-premise interventions AND changes on ≥ 90% of
   determining-premise interventions** on held-out pairs — the iff
   signature, with both halves required, so a model that flips
   indiscriminately cannot pass.

On the published evidence this threshold was unreachable in principle
for the accuracy bars: DISCO already posts +10% counterfactual-pair
consistency from flipped-premise training, Jaimes (Dec 2025) already
posts 63.5% → 81.0% NLI consistency, DPO+CCF already posts the
largest causal-consistency gains including on GSM8K, and IIT already
beats data augmentation on NLI — so an embedding-opposite variant
would have to beat methods that already exploit the same flip
information, with the same supervision, on the same datasets. The
experiment could only have shown that a published loss also works
when its intervention is applied to an embedding rather than to text.

## 7. Where round 2 stands

All ten round-2 candidates are now adversarially reviewed, all KILL:
R2-2 (54), R2-5 (52), R2-1 (51), R2-3 (50), R2-4 (47), R2-7 (41),
R2-8 (40), R2-6 (40), R2-10 (39), R2-9 (36). R2-10 was the last
unreviewed survivor, and the triage's low-priority judgement is
confirmed: it is killed not by a missing exact match but by a
convergence of near-exact hits — IIT in 2021, causal-consistency
training in 2024, and the do-intervention loss form in October 2026.
The round-2 survivor list is now closed. The case for stopping the
brainstorm is complete on the evidence: the round-2 angle produced
well-posed experiments, but the limitations literature of 2025–2026
— and, in R2-10's case, of 2019–2021 (CAD, logic-driven consistency,
IIT) as well — already contains the mechanism for each failure it
documents, and in R2-10's case the source distinction the idea rests
on (metric vs training loss) had already been crossed before the
brainstorm began.

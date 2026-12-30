# Adversarial review — round 6 candidate: Minimal-Pair Bundling (R6-12)

Date: 2026-12-01
Agent: reviewer-agent (round 6)
Scope: R6-12 ONLY. Sources reviewed:
`discovery-agent/candidates-round6.md`, section R6-12;
`discovery-agent/candidates-round6-transformation.md`, section R6-T2;
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10, esp. R2-10);
`discovery-agent/candidates-round3.md`, `candidates-round4.md`,
`candidates-round5.md`;
`discovery-agent/synthesis-from-discovery.md`;
`reviewer-agent/top-idea-round2-review-r2-10.md` (R2-10, 39/100 — the
loss version of the same contrast, and the scoring calibration used here).
Prior-art search: web/arXiv, 2026-12-01, eleven distinct queries —
counterfactual data augmentation / minimal pairs on SNLI/MNLI;
minimal-pair contrastive pairs concatenated in one sequence;
REVTHINK forward–backward reasoning; contrastive learning with paired
examples in the same context window; Kaushik counterfactual augmentation;
DPO / paired contrastive loss; contrastive in-context learning with
positive/negative examples in one prompt; sequence packing and
concatenated examples in SFT; contrast sets; unlikelihood training /
negation / Negated LAMA; counterfactual paired examples concatenated
in one training sequence — plus a full-text read of Hosseini et al.
(2021), arXiv:2105.03519. This is a real literature search, not a
re-read of the discovery agent's quick check, which to its credit named
the counterfactual neighbours honestly, claimed no score, and flagged
exactly the question this review must answer: whether adjacency is a
new mechanism or a locus change of the kind earlier reviewers killed.
This review answers: it is a locus change — and the specific locus
change is already published.

## Verdict: KILL — 42 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 13 |
| **Total** | | **42 / 100** |

Pass requires ≥ 80. This is not close. It sits between R2-8 / R2-6
(40) and R2-4 (47) — above R2-10 (39), the loss version of the same
contrast, because the exact (plain-CE, decoder-SFT, bundled-NLI-pair)
triple is unpublished and the test is well specified with a hard
threshold; below every candidate that survived on a genuinely
unoccupied mechanism. Where R2-10 was killed by a convergence of
near-exact hits (IIT 2021, causal-consistency training 2024, the
do-intervention loss form Oct 2026), R6-12 is killed more narrowly
and more decisively: the one operation it rests on — concatenating a
minimal-pair twin with its original and feeding both as one input
sequence so the model can compare them — is stated verbatim, as the
method's central construction, in a 2021 paper on R6-12's own test
datasets (Negated LAMA, SNLI/MNLI). The remaining differences are a
loss swap (unlikelihood → plain cross-entropy), a model swap (BERT →
decoder LLM), and a task widening (negation cloze → NLI minimal
pairs) — each a change of the kind rounds 1–5 killed repeatedly.

## What R6-12 actually is

Each training example is concatenated with its minimal-pair twin —
one determining premise flipped, opposite answer — into ONE training
sequence, twin immediately following the original, separated by a
delimiter; the pair is never split across sequences or batches.
Standard cross-entropy, no contrastive loss, no DPO pair. The claimed
active ingredient is co-location in one sequence: both versions are
in the same context window at training time, "so attention can
compare them directly and the only difference — the flipped premise
— is the only thing that can explain the flipped answer." Test:
SNLI/MNLI minimal pairs + Negated LAMA + CondaQA; Qwen2.5-7B-Instruct
LoRA r=16 vs standard SFT vs shuffled counterfactual augmentation
(same twins, shuffled apart) vs DPO on the pairs. Kill unless flip
rate rises ≥ 15 pp over the shuffled-twin baseline with ≤ 1 pp drop
on original-item accuracy and no MMLU drop.

The claim rests entirely on two words: *co-location* and *plain CE*.
Everything else in the proposal — the twins, the flipped premise, the
opposite answer, the flip-rate observable, the datasets — is
counterfactual data augmentation (2019) and the C7/R2-10 flip
programme (rounds 1–2). The review therefore turns on one question,
which the discovery files state honestly themselves: is putting the
pair in one sequence a new mechanism, or is it the same contrast
moved from one locus to another (text → same-sequence)?

## 1. It is a locus change of a published contrast — and the locus change itself is published

Three candidates in this round are the same idea at three loci.
The round-6 merge file says so itself: "the three slice leaders in
the minimal-pair family (R6-1, R6-7, R6-12) converge on the same
contrast idea at three different loci (ordering, selection, layout)."
R6-1 puts the twin at the adjacent SGD step; R6-7 includes an example
only if its twin exists; R6-12 puts the twin in the same sequence.
The contrast — train on a minimal pair so the model learns the
difference that makes the difference — is Kaushik et al. (2019/2020)
in all three cases. Three loci cannot each be a new mechanism for one
contrast; at most one locus could be, and only if the locus itself
does new work. The synthesis established the standard this project
has applied since round 1 (§1, point 3): "A locus change alone is
not a mechanism" — probe → causal use (R2-3), text → attention
geometry (R2-4), external MLP → in-model state (R2-2), discrete tag
→ continuous vector (R2-3), soft steering → hard mask (R2-5), input
perturbation → output perturbation (C8) were all killed as ports.
R6-12 is the next entry in that list: shuffled-apart → same-sequence.

Worse for R6-12 than for its siblings, the specific locus change is
not merely analogous to a published move — it *is* a published move,
on its own datasets. Hosseini et al. (2021), §2 below, concatenate a
negated sentence with its original and feed both as one input, for
exactly the stated reason: the original serves as the reference
against which the twin is judged. The discovery quick-check listed
"contrastive pairs generally (a loss, not a layout)" and "REVTHINK
(forward+backward as multi-task objectives, not one concatenated
sequence)" as the closest neighbours and missed Hosseini — the paper
that does the layout with the pair, on negation and NLI. The
transformation-slice file's dropped list (D3) even records that
"counterfactual augmentation as independent examples (twins shuffled
apart)" is R2-10's neighbourhood and that "only the *bundled* form
survives … and only because adjacency is a different data property
from existence." That is true as a description of the difference and
false as a claim of novelty: adjacency as a data property for
minimal pairs was exercised in 2021.

It is also, strictly, a combination, which the brief excludes even
when the exact pairing is unpublished: ingredient 1, minimal-pair
twins with opposite labels (CAD, Kaushik et al. 2019); ingredient 2,
concatenating multiple training examples into one sequence
(sequence packing, standard SFT engineering — every major framework
does it, with block-diagonal masking precisely to *prevent* the
cross-example attention R6-12 wants). The conjunction's novelty
would have to come from the interaction — the cross-attention doing
contrast work — and §4 shows the proposal supplies no gradient
signal that forces that interaction to happen.

## 2. Closest prior art (full citations)

### (a) The exact layout, on the exact task family — Hosseini et al. 2021 (the decisive hit)

Hosseini, Arian, Siva Reddy, Dzmitry Bahdanau, R Devon Hjelm,
Alessandro Sordoni, and Aaron Courville. "Understanding by
Understanding Not: Modeling Negation in Language Models."
arXiv:2105.03519 (May 2021), NAACL 2021. "Negation is a core
construction in natural language. … we propose to augment the
language modeling objective with an unlikelihood objective that is
based on negated generic sentences from a raw text corpus. By
training BERT with the resulting combined objective we reduce the
mean top 1 error rate to 4% on the negated LAMA dataset. We also see
some improvements on the negated NLI benchmarks."

The construction, from Figure 1 and §4.1–4.2 (quoted verbatim, the
emphasis is the paper's): "A generic sentence is negated using our
data augmentation method and an unlikelihood token is chosen and
replaced with [MASK]. This new sentence is **concatenated with the
original sentence and fed into the model**." "Importantly, in order
to ensure that the negated sentence is *factually* false, we use the
positive sentence as context (i.e., as a reference) for the
unlikelihood prediction task. Concretely, we provide **the
concatenation of the positive and the masked negated sentence as
input** to the PLM." "where x_{1:T} is the whole input sequence
(**sentence A concatenated with sentence B which is the negated
version of sentence A** …)." "In this setup, each training example
is of the form <sentence A, sentence B> where sentence A is the
reference for sentence B, and provides the grounding or context for
it." The model is BERTNOT, trained with the unlikelihood objective
plus a KL knowledge-distillation objective, and fine-tuned on RTE,
SNLI and MNLI.

This is R6-12's mechanism with the loss changed and the model
changed: a minimal pair (affirmative + negated twin, one determining
element flipped, opposite truth value) co-located in one input
sequence so that the first half grounds the judgement of the second,
evaluated on Negated LAMA and on NLI. The differences from R6-12
are: (i) the loss on the twin is unlikelihood (penalise the token
that makes the twin contradictory with the reference) rather than
plain cross-entropy on both halves' answers; (ii) the model is BERT
(encoder, MLM) rather than a decoder LLM under LoRA SFT; (iii) the
twins are negated generic Wikipedia sentences and cloze items rather
than SNLI/MNLI premise-flip pairs with opposite labels, and CondaQA
is not used. None of these is a mechanism difference under the
standard this project has applied all along. (i) is a loss swap of
exactly the kind round 4 killed repeatedly (R4-1: RLVR's objective
expressed as an SFT loss mask; R4-2/R4-3: the same quantity as a
reward vs a loss weight; R4-4: marginal likelihood vs ELBO). Indeed
the loss swap cuts *against* R6-12: Hosseini's unlikelihood term is
the part of the construction that actually supervises the contrast
(penalise the wrong token *given the reference*), while plain CE on
both halves supervises each answer independently (§4(i)). (ii) is a
model port: encoder→decoder changes the attention direction (see
§4(ii)) but not the data-layout principle. (iii) is a task widening:
negation is the minimal-pair case R6-12 itself names first (Negated
LAMA is in its test set), and NLI fine-tuning is in Hosseini's
experiments. A paper that does the layout, the pair, the reference
rationale and the evaluation on the candidate's own datasets, five
years before the brainstorm, is a decisive hit on the claimed active
ingredient — not a neighbour. Note also the headroom point:
Hosseini already reaches 4% mean top-1 error on Negated LAMA (BERT,
2021). R6-12's Negated LAMA slice has almost nothing left to win;
the test's weight falls on SNLI/MNLI and CondaQA, where the layout
has no published result — but neither does it have a published
*reason* to expect the layout, rather than the twins, to do the work.

### (b) The contrast itself, as training data — Kaushik et al. 2019/2020, and its negative result

Kaushik, Divyansh, Eduard Hovy, and Zachary C. Lipton. "Learning the
Difference that Makes a Difference with Counterfactually-Augmented
Data." arXiv:1909.12434 (2019), ICLR 2020. Humans revise documents
so they "(i) accord with a counterfactual target label; (ii) retain
internal coherence; and (iii) avoid unnecessary changes"; the NLI
half revises "either the premise or hypothesis in sentence pairs to
align with new, counterfactual labels" — premise flips as training
data, on SNLI, in 2019. This is R6-12's shuffled-twin baseline, and
the discovery file names it honestly. Two follow-ups matter. First,
the direct replication: "Counterfactually-Augmented SNLI Training
Data Does Not Yield Better Generalization Than Unaugmented Data,"
arXiv:2010.04762 (2020) — models trained on counterfactually
augmented SNLI "do not generalize better than unaugmented datasets
of similar size and … counterfactual augmentation can hurt
performance, yielding models that are less robust to challenge
examples." The twin family R6-12 builds on has a published negative
result on its own dataset. Second, the contrastive upgrade: Yang et
al., "Relation-based Counterfactual Data Augmentation and
Contrastive Learning for Robustifying Natural Language Inference
Models," arXiv:2410.20710, generate counterfactual sentence pairs
for each class and "apply contrastive learning to help the model
learn the difference between sentence pairs of different classes
with similar contexts," pulling same-label pairs together and
pushing different-label pairs apart. The pair-as-unit-of-supervision
is published with a contrastive loss; R6-12's move is to delete the
loss and keep the pairing in the layout — a subtraction that removes
the supervision rather than adding a mechanism (§4(i)).

### (c) The joint factual-and-counterfactual answer, as LLM training — Hüyük et al. 2024

Hüyük, Alihan, Xinnuo Xu, Jacqueline Maasch, Aditya V. Nori, and
Javier González. "Reasoning Elicitation in Language Models via
Counterfactual Feedback." arXiv:2410.03767 (Oct 2024, revised Mar
2025). "identifying higher concepts such as necessity and
sufficiency requires coordination between how factual and
counterfactual questions are answered together. To target these
higher concepts directly, we propose generating preference-based
datasets over dialogues involving both factual and counterfactual
questions" — Supervised Counterfactual Feedback (SFT on factual +
counterfactual questions), Preference-based Counterfactual Feedback
(DPO), and Preference-based Causal Consistency Feedback (DPO+CCF),
which "rewards the model when its joint answers across factual and
counterfactual prompts satisfy causal consistency." DPO+CCF "achieved
the most substantial improvements across all metrics." This is the
iff rule — answer flips exactly when the determining premise flips —
as a training objective for LLMs, on GSM8K among other sets, two
years before the brainstorm. R6-12 differs by locus (one sequence
instead of a multi-turn dialogue / DPO pair) and by loss (plain CE
instead of a joint-consistency preference). The R2-10 review already
killed the loss version of this contrast on Hüyük et al.; R6-12 is
the same contrast moved once more, from a dialogue/DPO locus to a
sequence locus. A DPO pair *is* two sequences scored jointly; a
bundle *is* two sequences concatenated and scored independently.
The jointness in DPO is in the loss; the jointness in a bundle is
only in the context window, with no loss term that sees both answers
together (§4(i)).

### (d) The pair in one context, at inference — contrastive in-context learning

Gao, Xiang, and Kamalika Das. "Customizing Language Model Responses
with Contrastive In-Context Learning." arXiv:2401.17390 (Jan 2024),
AAAI 2024. Positive examples "illustrate the true intent, along
with negative examples that show what characteristics we want LLMs
to avoid," placed together in the prompt before generation, with the
model asked to analyse the contrast before answering; it "significantly
improves performance compared to standard few-shot prompting."
c-ICL (arXiv:2402.11254) and LC-ICL (arXiv:2606.29407) do the same
for information extraction: correct and incorrect samples together
as in-context demonstrations. The capability R6-12 claims bundling
teaches — compare two versions in one context window and let the
difference determine the answer — is demonstrated here as something
the *pretrained* model already does at inference, with no training
at all. That does not by itself kill a training proposal (training
could internalise the skill), but it removes the premise that the
skill is absent without bundling, and it supplies the trivial
baseline (§3): a contrastive pair in the prompt.

### (e) The pair in one context, as data augmentation — RevThink and Mix-and-Match

Chen et al. "Reverse Thinking Makes LLMs Stronger Reasoners
(RevThink)." arXiv:2411.19865 (Nov 2024), NAACL 2025. Forward and
backward reasoning collected as structured pairs and trained with
three multi-task objectives; +13.53% average over 12 datasets. The
discovery file names it honestly and correctly distinguishes it:
multi-task objectives over separate sequences, not one concatenated
sequence. It matters as the nearest demonstration that paired
opposite-direction data, trained jointly, improves reasoning — and
that the jointness there lives in the objective, not the layout.

"Mix and Match: Context Pairing for Scalable Topic-Controlled
Educational Summarisation" concatenates two distinct abstracts
A_i + A_j into a single context as a training example (TCS1X/TCS1XX),
paired with the topic and summary of one of them. Different task
(summarisation, not minimal pairs) and different pairing (unrelated
contexts, not twins), but it establishes that concatenating two
training inputs into one sequence is itself a published augmentation
operation, not a new data-layout primitive. R6-12's novelty would
have to live in *which* two inputs are concatenated (twins) — which
is Kaushik et al. — or in *what the loss does with the concatenation*
— which is nothing beyond plain CE (§4(i)).

### (f) The evaluation construction — Gardner et al. 2020

Gardner, Matt, et al. "Evaluating Models' Local Decision Boundaries
via Contrast Sets." arXiv:2004.02709 (Apr 2020). Perturb test
instances "in small but meaningful ways that (typically) change the
gold label, creating contrast sets" that "provide a local view of a
model's decision boundary." The minimal-pair test construction is
six years old; R6-12's test metric (flip rate on minimal pairs) is
the standard contrast-consistency observable, also used by DISCO
(arXiv:2212.10534, +10% consistency between counterfactual pairs)
and by the December 2025 NLI work reporting consistency 63.5% →
81.0% (arXiv:2512.18462). The predicted effect is therefore not
only published in kind — it is published with numbers, on NLI, by
methods R6-12 claims to go beyond.

## 3. A trivial / established baseline can do the same

Five established routes cover R6-12's claimed effects, on its own
named datasets:

1. **Shuffled counterfactual augmentation (Kaushik et al.,
   arXiv:1909.12434; DISCO, arXiv:2212.10534).** SFT on the original
   plus the premise-flipped SNLI/MNLI examples with correct labels.
   DISCO posts +10% consistency between counterfactual pairs; the
   Dec 2025 NLI work posts 63.5% → 81.0% consistency. Any flip-rate
   gain R6-12 could show, CAD shows first, with no layout machinery.
   This is R6-12's own designated baseline — and the 2020 negative
   result (arXiv:2010.04762) says even this baseline does not
   reliably beat unaugmented data on SNLI generalisation, which
   caps the headroom for a layout variant of it.
2. **Unlikelihood with reference (Hosseini et al.,
   arXiv:2105.03519).** The bundled layout with a loss that actually
   supervises the contrast: 4% top-1 error on Negated LAMA. R6-12
   would have to beat this on its own test set, with a strictly
   weaker loss (plain CE), to claim the layout adds anything over
   the published layout+loss.
3. **DPO with causal-consistency feedback (Hüyük et al.,
   arXiv:2410.03767).** DPO+CCF rewards joint factual-and-
   counterfactual answers satisfying necessity/sufficiency — the
   iff rule, as a preference objective, with the largest gains in
   the paper including on GSM8K. R6-12's loss would have to beat
   DPO+CCF on flip consistency, not merely beat shuffled SFT.
   The candidate's own test plan includes DPO as a baseline, which
   is honest — and fatal to the novelty claim if DPO ties, since
   the bundle would then be a more complicated way to express a
   published preference.
4. **Contrastive in-context learning at test time (Gao & Das,
   arXiv:2401.17390).** Put the minimal pair in the prompt; the
   pretrained model compares them in context with no training.
   The capability is already in the model. Bundled training can at
   best internalise a skill the model already exhibits on demand —
   and the candidate's test (singly presented items) cannot
   distinguish "learned the contrast" from "learned to behave as
   if prompted with a contrast."
5. **Naive sequence packing.** Standard packed SFT already
   concatenates unrelated examples into one row; without
   block-diagonal masking, later examples attend to earlier ones.
   Frameworks treat this as a correctness bug and mask it out —
   but the *exposure* R6-12 relies on (a twin's tokens attending
   to the original) already occurs by chance whenever twins land
   in the same packed row of ordinary SFT. The deliberate version
   differs from the accidental version only in guaranteeing the
   adjacency, which is a scheduling guarantee (cf. R6-1), not a
   new learning signal.

## 4. What is genuinely good — and four mechanism problems that sink it

The diagnosis is correct: models answer correctly for the wrong
reason and fail when the determining premise flips, and the flip
observable (answer flips iff the determining premise flips) is the
right signature for that failure. The test plan is the best part of
the proposal: public datasets, an open model, the decisive baseline
(shuffled twins — the same twins, layout as the only difference),
a hard pre-registered threshold (≥ 15 pp flip rate, ≤ 1 pp original
accuracy, no MMLU drop), and a swap-order control. Credit where due:
the discovery agents named the counterfactual neighbours honestly,
claimed no score, and flagged the locus question in advance — which
is why it was worth the full review. The full review finds the
layout already published, which the quick check missed.

It still fails, for four mechanism problems — three in the proposal
itself, one in its test:

**(i) No gradient signal forces the comparison — the contrast is hoped for, not trained.**
Under plain cross-entropy on the concatenated sequence, the loss on
the twin's answer tokens is −log p(answer_twin | original +
twin premise). The model can minimise this loss perfectly well by
attending *only* to the twin premise and ignoring the original
entirely: the twin is a complete example, and its answer is
predictable from its own premise alone. There is no term in the loss
that sees both answers together (unlike DPO, which scores the pair
jointly, or Hosseini's unlikelihood term, which penalises the twin's
token *given the reference*). If the model ignores the first half,
the bundled gradient is the shuffled gradient plus a longer context.
The claimed mechanism — "attention can compare them directly" —
describes an *opportunity*, not a supervision signal. The most
plausible outcome of the experiment under the standard model of what
CE does is a null result, and a null result would not distinguish
"the layout doesn't teach contrast" from "the model didn't happen
to attend across the boundary." A mechanism whose active ingredient
has no gradient behind it is not a mechanism; it is a hope about
attention. This is the mirror image of R2-10's flaw: R2-10 had a
loss and an undefined intervention; R6-12 has a defined layout and
no loss. Both fail to connect the supervision to the claimed
learning.

**(ii) Causal attention makes the comparison one-directional — the "direct comparison" is asymmetric.**
In a decoder LLM the twin follows the original, so the twin's tokens
can attend to the original but the original's tokens cannot attend
to the twin. Only the second half's answer tokens ever see both
versions; the first half's answer tokens are trained exactly as in
shuffled SFT. The proposal's sentence — "both versions are in the
same context window at training time, so attention can compare them
directly" — is true of half the sequence. The swap-order control
(swap twin order, effect preserved) does not repair this: it shows
the effect, if any, is not a position artefact, but each bundle
still teaches the contrast in one direction only, and the aggregate
across both orders is two one-directional comparisons, not a
symmetric one. (Hosseini's BERT is bidirectional, so both halves
see each other — another respect in which the published version of
the layout is *stronger* than R6-12's.) A bidirectional comparison
would need a different architecture or a loss on the joint answers;
with causal masking and plain CE, the layout cannot deliver what
its motivating sentence claims.

**(iii) The transfer the test requires is the transfer the proposal says shuffled training cannot do.**
At test time the minimal-pair items are presented singly (that is
what a flip-rate test means: present item, then present its flipped
twin, compare answers). So any in-context comparison skill learned
during bundled training must be transferred into weights to show up
at test. But the proposal's own rationale for bundling is that
shuffled training fails *because* the model "must learn the contrast
from weights alone, across training steps it cannot compare." Bundled
training must also, in the end, encode the contrast in weights —
the in-context comparison at training time only helps if it changes
the gradients in a way that encodes the contrast rather than, say,
delimiter artefacts, position effects, or the twin's surface form.
Nothing in the proposal guarantees that, and the swap-order control
rules out only position. The experiment as designed therefore cannot
distinguish "the model learned the contrast from co-location" from
"the model learned a format in which flipped premises cue flipped
answers" — the same flip-pattern memorisation risk C7 flagged for
its metric ("too easy to game by memorising flip patterns") and
R2-10 §4(iv) flagged for its loss, now in data-layout form.

**(iv) The loss masking and the delimiter are unspecified, and both change the task.**
"Standard cross-entropy" on a concatenated sequence is ambiguous:
loss on all tokens (in which case the model is also trained to
*predict the twin's premise tokens* given the original — i.e. to
generate the flipped premise, a different task that could itself
produce the flip behaviour by a copying route), or loss on answer
tokens only (in which case the twin premise is pure context, and
the proposal should say so, with the masking rule stated). The
delimiter is likewise unspecified: a learned separator token, a
fixed string, EOS? A model can satisfy the training objective by
keying on the delimiter ("after the separator, flip the answer")
without any comparison of premises. The test as written tests one
arbitrary implementation of the idea, not the idea — the same flaw
the R2-10 review found in the unspecified opposite-embedding
construction and determining-premise annotation.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** The exact (plain-CE, decoder
  SFT, bundled NLI minimal pairs with opposite answers) triple has
  no published sentence, which earns partial credit above zero, and
  the layout locus is genuinely distinct from the loss (R2-10),
  ordering (R6-1) and selection (R6-7) loci. But the operation the
  triple rests on — concatenate twin with original, feed as one
  input so the first grounds judgement of the second — is Hosseini
  et al. (2021), Figure 1 and §4, on the candidate's own datasets;
  the remaining differences are a loss swap, a model port and a
  task widening, each a killed change-kind; and §4(i)–(ii) show the
  layout as specified cannot compel the comparison it claims. Same
  band as R2-10 (4) and R2-8/R2-9 (4), slightly above because the
  loss/model/task triple is unpublished; far below R2-4 (7), whose
  pairing had no exact match at any locus.
- **(2) No prior art — 4/20.** No single paper does *all* of:
  decoder LLM + plain CE + bundled SNLI/MNLI minimal pairs +
  opposite answers + CondaQA. But Hosseini (2021) does the layout +
  the minimal pair + the reference rationale + the evaluation on
  Negated LAMA and NLI; Kaushik et al. (2019) does the twins;
  Hüyük et al. (2024) does the joint-answer training for LLMs;
  Gardner et al. (2020) does the test construction. The gap is the
  exact triple, which is not a novelty gap. Above R2-10 (3) and
  R2-9 (2), which had single exact hits covering the whole
  mechanism; below R2-7 (4) only in the sense of equal score with
  a closer hit.
- **(3) Cannot be done by a trivial baseline — 4/20.** CAD posts
  +10% counterfactual-pair consistency (DISCO) and 63.5% → 81.0%
  (Dec 2025 NLI work) on NLI; Hosseini posts 4% top-1 error on
  Negated LAMA with the bundled layout itself; DPO+CCF posts the
  largest causal-consistency gains including on GSM8K; contrastive
  in-context learning gets the paired comparison with no training.
  The only claimed advantage over these is co-location under plain
  CE, which §4(i) shows carries no contrast supervision. Same band
  as R2-4 (4); above R2-10/R2-9/R2-8 (3) only because the
  shuffled-twin baseline is at least the right control for the
  layout claim, even if the published baselines already cover the
  effect.
- **(4) Testable on public data — 16/20.** SNLI/MNLI, Negated
  LAMA, CondaQA and Qwen2.5-7B-Instruct are all public and well
  specified; the shuffled-twin baseline isolates the layout by
  construction; the kill threshold is pre-registered and hard
  (≥ 15 pp flip rate, ≤ 1 pp original accuracy, no MMLU drop).
  Loses 4 points because the loss masking and delimiter are
  unspecified (§4(iv)), so the test as written tests one arbitrary
  implementation, and because the CondaQA minimal-pair construction
  is not described.
- **(5) Falsifiable — 13/20.** The flip-rate predictions are real
  and measurable, the irrelevant-flip dissociation (flips on
  determining premises, not on irrelevant ones) is sharp, and the
  swap-order control rules out a position artefact. Loses 7 points
  because passing them would not distinguish R6-12 from Hosseini,
  DPO+CCF or CAD (all predict the same flip behaviour), because
  the Negated LAMA slice has almost no headroom (4% error already,
  2021), because flip compliance is compatible with a memorised
  surface rule (§4(iii)), and because the one-directional attention
  (§4(ii)) means the test cannot verify the symmetric comparison
  the mechanism claims.

**Total: 42/100 — KILL.** Between R2-8/R2-6 (40) and R2-4 (47);
above R2-10 (39), below C8 (48), R2-3 (50), R2-1 (51), R2-5 (52)
and R2-2 (54). Do not build, do not reword, do not re-propose
minimal-pair bundling, or its siblings R6-1 (ordering) and R6-7
(selection) as independent ideas: the contrast is Kaushik et al.
(2019), the joint-answer training is Hüyük et al. (2024), and the
bundled layout itself is Hosseini et al. (2021) — on the
candidate's own datasets, five years before the brainstorm. The
premise-flip failure is real; this layout is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct SFT as the control; **shuffled counterfactual
augmentation — SFT on the same twins as independent examples**
(Kaushik et al., arXiv:1909.12434) as the layout control (the
candidate's own baseline, correctly chosen); **Hosseini-style
reference training reimplemented for the decoder — bundled pairs
with an unlikelihood term on the twin's answer given the original
as reference** (Hosseini et al., arXiv:2105.03519) as the
same-layout, published-loss reference; **DPO on the pairs, and
DPO+CCF** (Hüyük et al., arXiv:2410.03767) as the same-function,
joint-answer baselines; and **contrastive in-context learning at
test time — the minimal pair in the prompt, no training** (Gao &
Das, arXiv:2401.17390) as the zero-training reference. All
comparisons must use the *same* twin pairs, the *same* delimiter,
and the *same* loss masking (stated in advance: answer-tokens-only
vs all-tokens), so a win cannot be attributed to hidden formatting;
and the test must use held-out flip constructions (new premise
templates and new flipped spans, not the training twins), so
flip-pattern memorisation (§4(iii)) cannot pass as contrast
learning.

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **≥ +15 pp flip rate over the shuffled-twin baseline** on
   held-out SNLI/MNLI minimal pairs (the candidate's own bar —
   kept, because it is the layout's claim);
2. **≥ +5 pp flip rate over the best of DPO+CCF and Hosseini-style
   reference training** on the same held-out pairs — the layout
   must beat the published methods that already exploit the same
   flip information, not just shuffled SFT;
3. **original-item accuracy within ±1 pp of the best baseline and
   no MMLU drop** (the candidate's no-regression check — kept);
4. **irrelevant-flip stability: the answer changes on ≤ 5% of
   irrelevant-premise interventions AND changes on ≥ 85% of
   determining-premise interventions** on held-out pairs — the iff
   signature, with both halves required, so a model that flips
   indiscriminately cannot pass; plus the swap-order control (effect
   preserved under twin-order swap) as a fifth, reporting-only
   check.

On the published evidence this threshold was unreachable in
principle for the comparative bars: Hosseini already posts 4%
top-1 error on Negated LAMA with the bundled layout, DISCO already
posts +10% counterfactual-pair consistency from flipped-premise
training, the Dec 2025 NLI work already posts 63.5% → 81.0%
consistency, and DPO+CCF already posts the largest
causal-consistency gains — so a plain-CE bundle would have to beat
methods that already exploit the same flip information, with a
strictly weaker loss, on the same datasets. The experiment could
only have shown that a published layout also works when its
unlikelihood term is deleted.

## 7. What would change the verdict

Two things, and only these. First, **empirical**: run the test
against the full baseline set in §6 (not just shuffled SFT) and
clear the conjunctive threshold — in particular beating
Hosseini-style reference training and DPO+CCF on held-out flip
constructions, with the loss masking and delimiter pre-registered.
A win over shuffled SFT alone would not change the verdict, because
that comparison cannot distinguish the layout from the twins. Second,
**mechanistic**: a specification that actually forces the comparison
— e.g. a loss term that scores the two answers jointly, or an
attention ablation showing the bundled model's flip behaviour at
test time causally depends on cross-half attention formed during
training in a way shuffled training does not produce. As specified,
neither exists: plain CE has no joint term (§4(i)) and causal
masking makes the comparison one-directional (§4(ii)). A rewording
that adds a joint loss term would be a different idea (and would
collide with DPO+CCF / Hosseini); a rewording that keeps plain CE
and renames the locus would be R6-1 or R6-7, the same contrast at
another locus. Neither route reaches 80 on the evidence available.

## 8. Where round 6 stands

R6-12 is the first round-6 candidate fully reviewed: KILL, 42/100.
Its siblings R6-1 (Minimal-Pair Adjacency Ordering) and R6-7
(Twin-Completeness Selection) are the same contrast at two other
loci and should not be reviewed as independent novel ideas without
confronting this review's §1: the contrast is CAD 2019, and the
only question left for either sibling is whether its locus does
work no published locus does — a question this review answers in
the negative for the layout locus, with a direct 2021 hit. The
round-6 angle (training-data pipeline) has not escaped the pattern
of rounds 1–5: the data-augmentation literature of 2019–2021
already contains the operation, and the 2024–2025 literature
already contains the joint-answer training of it.

## Search log (2026-12-01, 11 queries)

1. counterfactual data augmentation minimal pairs language model
   training SNLI MNLI
2. minimal pair contrastive pairs training examples concatenated one
   sequence LLM
3. REVTHINK forward backward reasoning multi-task arXiv 2025
4. contrastive learning paired examples same context window LLM
   fine-tuning
5. Kaushik counterfactually augmented data CAD 2020 learning
   difference that makes difference
6. DPO direct preference optimization paired examples contrastive
   loss language model
7. in-context learning contrastive examples positive negative same
   prompt few-shot training
8. packing concatenated examples single sequence SFT training data
   layout causal masking
9. contrast sets Gardner 2020 minimal perturbations NLI training
   counterfactual pairs
10. unlikelihood training negation Negated LAMA Hosseini 2021
    counterfactual
11. "counterfactual" paired examples concatenated training sequence
    language model attention compare

Full-text read: Hosseini et al. (2021), arXiv:2105.03519 (HTML v1),
Figure 1 and §§1, 4.1–4.2 — the concatenation construction quoted
in §2(a) above was verified against the paper text, not taken from
a search snippet.

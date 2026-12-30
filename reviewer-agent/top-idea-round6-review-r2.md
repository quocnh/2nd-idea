# Adversarial review — round 6 candidate: Twin-Completeness Selection (R6-7)

Date: 2026-12-01
Agent: reviewer-agent (round 6)
Scope: R6-7 ONLY. Sources read in full:
`discovery-agent/candidates-round6.md` (section R6-7, and the round-6
ranking note on the minimal-pair convergence);
`discovery-agent/candidates-round6-weighting.md` (section R6-W2, and the
whole-slice implementation note on sampling-vs-loss equivalence);
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10, in particular R2-10);
`discovery-agent/candidates-round3.md` (R3-1–R3-8);
`discovery-agent/candidates-round4.md` (R4-1–R4-10);
`discovery-agent/candidates-round5.md` (R5-1–R5-15, in particular R5-7);
`discovery-agent/synthesis-from-discovery.md` (kill patterns, in
particular §1 point 3: a locus change alone is not a mechanism).
Prior-art search: web/arXiv, 2026-12-01, twelve distinct queries —
Kaushik CAD; data selection by minimal-pair twin / HANS / MNLI;
counterfactual augmentation and paired-example / contrast-completeness
selection; spurious-correlation mitigation by data selection and
forgettable examples; Joshi & He (2022) on CAD's ineffectiveness;
minimal-pair / contrastive NLI training; paired-counterfactual data
pruning / twin-only selection; Yaghoobzadeh forgettable examples;
Teney et al. "Learning What Makes a Difference" (gradient supervision
on pre-existing counterfactual pairs); minority upweighting / Group DRO /
Just Train Twice on MNLI; Gardner contrast sets; importance-weighting /
sampling-vs-loss equivalence in SGD. This is a real literature search,
not a re-read of the discovery quick check — which, to its credit, named
CAD, CPA and R2-10 honestly, claimed no score, and flagged the locus-change
risk as the main risk. This review agrees with that flag, and finds the
neighbourhood considerably more crowded than the quick check did: the
"pre-existing twin" distinction the idea rests on was already crossed
in 2020, and the selection rule itself is, in expectation, a binary
loss weight of a kind already published several times over.

## Verdict: KILL — 44 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 6 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 17 |
| 5 | Falsifiable | 12 |
| **Total** | | **44 / 100** |

Pass requires ≥ 80. This is not close. It sits just above the synthesis
idea (43/100, killed by a direct hit) and above R2-10 (39/100), its own
loss-version ancestor — above it only because no paper was found that
states the *exact* binary include/exclude rule by twin presence with
plain cross-entropy and nothing else — and below R2-4 (47), C8 (48),
R2-3 (50), R2-1 (51), R2-5 (52), R2-2 (54) and C3 (58). The 5-point gap
over R2-10 is the literal form of the rule, not a new principle: the
contrast idea is the same, the supervision signal is the same, and the
only thing that changed is the locus at which the contrast is applied.
On the standard every round since round 1 has applied — locus changes,
change-of-kind moves and re-keyings judged ports, not new mechanisms,
unless the evidence shows otherwise — that does not survive.

## What R6-7 actually is

Example i is included with weight 1 iff the dataset also contains a
minimal-pair twin — an example differing from i in exactly one
decision-relevant span and carrying a different label — else weight
ε ≈ 0. Only contrast-complete examples teach; unpaired examples,
however high-quality, do not. No data is created, no content is
changed, no loss is touched; the weight is applied as a sampling
weight in the data loader. Test: SNLI/MNLI + HANS; Qwen2.5-7B-Instruct
LoRA vs uniform and quality-filtered sampling at matched examples
seen. Kill unless HANS improves ≥ +5 pp over the best baseline AND
MNLI matched accuracy drops ≤ 1 pp.

The claim rests on three words: *selection*, *pre-existing*, and
*relational*. Selection (not creation, not loss): CAD creates twins,
R2-10 trains a loss on the flip, R6-7 only selects. Pre-existing:
the twins are already in the data, so nothing is added. Relational:
twin presence is a property of the dataset, not of the example alone,
so — the claim goes — no per-example score can express it. Each of
the three words fails, for a different published reason (§2–§4).

## 1. It is a locus change of the contrast idea, not a new mechanism

The contrast idea — a pair of minimally-different examples with
different labels teaches the decision boundary, because everything
the pair shares cannot explain the label difference — is the single
most re-used idea in this whole brainstorm. It appears, by the
discovery files' own admission, at four loci before R6-7:

- as **data creation**: Kaushik et al., CAD (2019);
- as a **metric**: C7, premise-flip sensitivity (round 1);
- as a **loss**: R2-10, intervention-consistency training (round 2,
  killed 39/100);
- as **abstention**: R5-7, evidence-conditional contrastive
  abstention (round 5), which trains a contrastive pair loss on
  minimal pairs differing by deletion of the decisive sentence.

R6-7 adds a fifth locus, **selection**, and a sixth and seventh are
sitting in the same round: R6-1 Minimal-Pair Adjacency Ordering
(the same pairs, consecutive in the SGD stream) and R6-12
Minimal-Pair Bundling (the same pairs, concatenated into one
sequence). The round-6 merged file says this out loud: "the three
slice leaders in the minimal-pair family (R6-1, R6-7, R6-12)
converge on the same contrast idea at three different loci
(ordering, selection, layout)." That sentence is the kill, stated
by the discovery itself. If selection-by-twin-presence were a new
mechanism, then ordering-by-twin-adjacency and bundling-by-twin-
co-location would be two more new mechanisms, and the brainstorm
would have manufactured three fundamental ideas out of one contrast
by moving it around the pipeline. The synthesis file (§1 point 3)
records that every earlier reviewer killed exactly this move:
probe → causal use (R2-3), text → attention geometry (R2-4),
external MLP → in-model state (R2-2), discrete tag → continuous
vector (R2-3), soft steering → hard mask (R2-5), input perturbation
→ output perturbation (C8's distinction). Selection is the next
entry in that list, not an exception to it. A mechanism is a new
principle about what is learned or how learning works; "apply the
same contrast at the data-loader instead of in the loss" is a
change of address.

The "creates nothing" half of the claim does not help, because it
is a statement about what the idea *doesn't* do. Not creating data
is the default state of every selection rule ever published —
JTT, forgettable-subset training, Group DRO, data cartography,
quality filtering — none of them creates data either. "Creates
nothing" distinguishes R6-7 from CAD's *construction* step, but
it does not distinguish it from CAD's *training* step, which is
the part that matters: see §2(a).

## 2. Closest prior art (full citations)

### (a) The data-level version, on R6-7's own datasets — Kaushik et al., CAD

Kaushik, Divyansh, Eduard Hovy, and Zachary C. Lipton. "Learning
the Difference that Makes a Difference with Counterfactually-Augmented
Data." arXiv:1909.12434 (2019), ICLR 2020. Humans revise each document
so that it (i) accords with a counterfactual target label, (ii) retains
internal coherence, and (iii) avoids unnecessary changes. "Classifiers
trained on combined datasets perform remarkably well, just shy of those
specialized to either domain." The NLI half revises "either the premise
or hypothesis in sentence pairs to align with new, counterfactual
labels" — premise flips, as training data, on SNLI, in 2019.

The decisive point is structural, not analogical. A CAD dataset is,
by construction, a twin-complete dataset: every example in it has a
minimal-pair twin with a different label, because that is how it was
built. Training on original + revised CAD data with plain
cross-entropy — which is exactly what Kaushik et al. do — *is*
training with R6-7's rule applied to a pool in which the rule's
condition is satisfied for every example. R6-7's rule and CAD training
differ only in where the twins come from (found in the pool vs built
by humans), not in what the model sees or what gradient it receives
once the twins exist. On any pool that contains CAD pairs, R6-7
*is* CAD training restricted to those pairs. The discovery's own
test pool (SNLI/MNLI) is the pool Kaushik et al. built CAD for; the
honest baseline for R6-7 on that pool is therefore not "uniform
sampling" but "train on the CAD pairs" — a 2019 baseline that already
posts the predicted effect (robust-feature learning, better OOD
generalisation) on the named data.

Kaushik et al. (ICLR 2021, arXiv:2010.02114), "Explaining the
Efficacy of Counterfactually Augmented Data", add the causal analysis:
models trained on CAD "rely less on semantically irrelevant words
and generalize better out of domain", with the mechanism being
exactly R6-7's stated mechanism — the shared features cancel, the
differing feature is what the pair jointly teaches.

### (b) The pre-existing-twin version, with the twins found, not made — Teney et al.

Teney, Damien, Ehsan Abbasnedjad, and Anton van den Hengel.
"Learning What Makes a Difference from Counterfactual Examples and
Gradient Supervision." ECCV 2020, arXiv:2004.09034. This is the paper
the discovery quick check missed, and it removes the idea's central
distinction. Teney et al. "use pairs of minimally-different examples
with different labels, a.k.a counterfactual or contrasting examples,
which provide a signal indicative of the underlying causal structure
of the task. We show that such pairs can be identified in a number of
existing datasets in computer vision … and natural language processing
(sentiment analysis, natural language inference)." Their words, not
mine: the pairs are *identified in existing datasets* — pre-existing
twins, found, not created — on NLI among other tasks. "This
information is present in the form of groupings of training examples,
and it is often discarded by the shuffling of points occurring during
stochastic training." That sentence is R6-7's motivation, published
six years before the brainstorm, including the observation that
ordinary training discards the grouping information.

The difference from R6-7 is the use made of the identified pairs:
Teney et al. use them to supervise the orientation of the model's
gradient (gradient supervision, an auxiliary loss), while R6-7 uses
them as a selection rule (keep only paired examples, plain CE).
That is a locus change — loss vs selection — of exactly the kind
§1 describes, and §3 shows the two loci coincide in expectation
anyway. Teney et al. also demonstrate the benefit on "four tasks …
notoriously prone to poor generalization due to dataset biases",
including NLI. So the two halves of R6-7's claimed novelty split
across two prior papers: CAD has the twin-pair training on NLI,
Teney has the pre-existing-twin identification on NLI. What remains
unpublished is the conjunction (pre-existing twins + selection-only
use + plain CE), and the brief excludes combinations even when the
exact triple is unpublished.

### (c) The same contrast as evaluation, and the same pairs as a diagnostic — Gardner et al.

Gardner, Matt, et al. "Evaluating Models' Local Decision Boundaries
via Contrast Sets." Findings of EMNLP 2020, arXiv:2004.02709. Dataset
authors "manually perturb the test instances in small but meaningful
ways that (typically) change the gold label, creating contrast sets",
which "provide a local view of a model's decision boundary". Model
performance on contrast sets is "significantly lower than on the
original test sets — up to 25% in some cases". Gardner et al. are
evaluation, not training, so they do not kill R6-7 alone — but they
establish that minimal-pair label-flipping is the standard, named
construction for probing exactly the decision boundary R6-7 claims
to teach, since 2020, and they fix the vocabulary (contrast sets,
contrast consistency) R6-7 re-invents as "twin-completeness".

Later work closes the training loop on Gardner's construction:
Yang et al., "Relation-based Counterfactual Data Augmentation and
Contrastive Learning for Robustifying NLI Models"
(arXiv:2410.20710), generate counterfactual sentence pairs and apply
contrastive learning, "pulling the original pair and the generated
pair with the same label together while pushing the original pair and
other generated pairs away"; PairCFR (arXiv:2406.06633, Jun 2024),
"Pairwisely Counterfactual Learning with Contrastive Loss
Regularization", trains on original + counterfactual pairs with a
contrastive loss, and shows standard CE on counterfactual pairs
"encourage[s] models to assign disproportionate importance to the
revised features" — a mechanism-level observation about exactly the
training R6-7 proposes. The counterfactual-pair training family is
dense, at every locus except the bare binary filter.

### (d) The selection version, with a different minority criterion — Yaghoobzadeh, Tu, JTT

Yaghoobzadeh, Yadollah, et al. "Increasing Robustness to Spurious
Correlations using Forgettable Examples." arXiv:1911.03861 (2019),
EACL 2021. "Minority examples, i.e., examples that contradict the
spurious correlations present in the majority of data points, have
been shown to increase the out-of-distribution generalization of
pre-trained language models." Forgettable examples (learned then
forgotten, or never learned) are used "to find minority examples
without prior knowledge of the spurious correlations", and the
method is "fine-tuning our models twice, first on the full training
data and second on the minorities only", with "substantial
improvements in out-of-distribution generalization … on the MNLI,
QQP, and FEVER datasets", including on HANS. This is R6-7's
*procedure* — identify a small anti-spurious subset of the existing
training data by a dataset-relative criterion, then train (almost)
only on it — with a different subset criterion (forgettability
instead of twin presence) and the same test (MNLI/HANS) and the
same predicted effect. R6-7's rule is a new *key* for the same
subset-selection lock, not a new lock. The same holds for Tu et al.,
"An Empirical Study on Robustness to Spurious Correlations using
Pre-trained Language Models", TACL 2020 (arXiv:2007.06778): BERT's
robustness comes from "generalization from a small amount of
counterexamples where the spurious correlations do not hold", and
"removing these counterexamples from the training set significantly
hurts their performance on the challenging datasets" — the
counterexample-removal experiment is R6-7's "deleting one twin hurts
its held-out analogues" prediction, already run, with the predicted
result, in 2020.

Liu, Evan, et al. "Just Train Twice: Improving Group Robustness
without Training Group Information." ICML 2021, arXiv:2107.09044.
JTT "first trains a standard ERM model …, and then trains a second
model that upweights the training examples that the first model
misclassified", evaluated on MultiNLI among others, closing "75% of
the gap in worst-group accuracy between standard ERM and group DRO"
(Sagawa et al., 2020, group DRO, the oracle). JTT is upweighting by
a binary per-example indicator computed from the data/model — the
same *form* as R6-7's {1, ε} weight, with a different indicator.
If twin presence is a better indicator than error-set membership,
that is an empirical claim about a feature, not a new mechanism:
the mechanism (train (almost) only on the indicated subset) is JTT's.

### (e) The named neighbour the discovery itself cites — CPA, and Joshi & He's warning

CPA, "Counterfactual Pairwise Augmentation" (arXiv:2610.41149, 2026,
as cited in the discovery files; not independently verified in this
review's searches — no search hit returned it, so its date and
contents are taken on the discovery's word): synthesises a
counterfactual response per item and trains jointly on pointwise +
pairwise data. Creation + pairwise loss, not selection — correctly
distinguished by the discovery, and correctly noted as close in
spirit. It matters here only as one more member of the
counterfactual-pair family occupying the adjacent locus.

Joshi, Nitish, and He He. "An Investigation of the (In)effectiveness
of Counterfactually Augmented Data." ACL 2022, arXiv:2107.00753.
"While features perturbed in CAD are indeed robust features, it may
prevent the model from learning unperturbed robust features; and
(b) CAD may exacerbate existing spurious correlations in the data."
Crowdsourced CAD for NLI "exacerbates word overlap bias (McCoy et
al. 2019) and negation bias" in existing benchmarks, and "the lack of
perturbation diversity limits CAD's effectiveness on OOD
generalization". This is not a kill on its own — it is evidence
*against the payoff*, and it transfers directly to R6-7, amplified:
R6-7 cannot diversify its perturbations at all, because it creates
nothing and can only select the twins the pool happens to contain.
Whatever perturbation types are absent from SNLI/MNLI's accidental
twins, R6-7 cannot teach — and by Joshi & He's mechanism, training
only on the twins it does have will actively prevent learning the
unperturbed robust features, the same failure CAD exhibits. A
selection rule inherits its pool's perturbation-diversity limit as a
hard bound; a creation rule can at least in principle fix it.

McCoy et al., "Right for the Wrong Reasons: Diagnosing Syntactic
Heuristics in Natural Language Inference", ACL 2019 (HANS), is the
diagnostic all of the above is measured against, and needs no
further citation: R6-7's test *is* the HANS test the field has used
for this exact failure since 2019.

### What was not found

No paper was found that states the exact rule "include with weight
1 iff a minimal-pair twin with a different label exists in the
dataset, else weight ε ≈ 0, plain CE, no other change" and tests it.
That literal gap is real and is why criteria (1) and (2) score above
zero rather than at zero. It is a gap in *formulation*, not in
*principle*: every component — twin pairs as the teaching signal,
pre-existing twins identified in the pool, training (almost) only on
an anti-spurious subset, the HANS/MNLI test — is published, and the
conjunction is excluded by the brief. A literature search that finds
no same-name paper but finds the idea's every leg published in the
same task family has found prior art; it has not found novelty.

## 3. The sampling-vs-loss equivalence collapses the "selection, not loss" defence

The weighting slice states the caveat itself, and it is fatal to
the claim as framed: "under SGD with replacement, sampling-weighting
and loss-weighting are equal in expectation, so a reviewer may judge
any of these as 'a loss-weighting rule expressed as a sampling
rule'." R6-7's rule is a binary sampling weight, w_i ∈ {1, ε}. Its
expected gradient is the gradient of the loss Σ_i w_i · CE_i — a
binary per-example loss weight, i.e. a 0/1 importance weight on
plain cross-entropy. That is not a different kind of thing from a
loss weight; it is a loss weight, implemented by resampling. The
slice's defence — "the rules depend on quantities no loss-weighting
rule in rounds 1–5 used (… twin presence …)" — concedes the point
in its own wording: the novelty, if any, rests entirely on the
*quantity the weight depends on* (twin presence), not on the
weighting implementation. And twin presence as a weighting quantity
is Teney's pair identification (§2b) turned into a 0/1 mask, and
JTT's error-set indicator (§2d) with a different indicator. There
is no remaining sense in which "selection" is a distinct mechanism
from "loss weighting by a binary indicator": they are the same
expected update.

Two consequences follow. First, the "relational, no per-example
score can express it" defence is false as stated. Twin presence,
once computed, *is* a per-example binary score: example i gets
score 1 or 0. That the score is computed by looking at the rest of
the dataset does not make it unexpressible as a per-example score —
forgettability is computed by looking at the model's training
trajectory, error-set membership by looking at a first-stage model,
minority status by looking at the dataset's spurious correlations,
and all three are used as per-example selection scores in published
work. Every data-selection rule is "relational" in this sense; if
relationality were novelty, every subset-selection paper would be a
new mechanism. Second, Byrd & Lipton, "What is the Effect of
Importance Weighting in Deep Learning?", ICML 2019
(arXiv:1812.03372), show that for over-parameterised deep networks
on separable data — which SNLI/MNLI fine-tuning of a 7B model is —
"while importance weighting impacts deep nets early in training, …
its effect diminishes over successive epochs" as the net separates
the data. A binary reweighting of a separable fine-tuning problem
has a known, published tendency to wash out; R6-7's test plan does
not address this, and its matched-examples-seen design (repeat the
small twin subset many times) is exactly the regime where the
weighting effect is most likely to be absorbed into memorisation
of the repeated pairs.

## 4. What is genuinely good — and four mechanism problems that sink it

The diagnosis is correct: models learn spurious correlates (lexical
overlap → entailment) and fail HANS; the contrast between minimally
different examples with different labels is, in principle, the
signal that separates the decision-relevant span from everything
else. The test plan is also sound in its choice of datasets and
model — SNLI/MNLI + HANS + Qwen2.5-7B-Instruct LoRA are all public,
and matched-examples-seen is the right control for a sampling claim.
Credit where due: the discovery agent named CAD, CPA and R2-10
honestly, ranked the idea first only on the relational point, and
flagged the locus-change risk in its own ranking note. The full
review finds the risk realised, and the neighbourhood more crowded
than the quick check did — Teney et al. (2020) in particular was
not in the quick check at all.

It still fails, for four mechanism problems — three in the proposal,
one in its test:

**(i) "One decision-relevant span" is undefined, and both ways of
defining it collapse the idea.** There is no operational definition
in the proposal of what counts as a twin: one token? one span?
which spans are "decision-relevant", and who decides — a human,
an edit-distance threshold, an embedding-similarity threshold, a
model? The candidates each collapse it. (a) Exact minimal edit
(one token changed, label flipped): in natural SNLI/MNLI such
pairs are rare accidents, and a label flip on a near-duplicate is
as often annotation noise as a genuine contrast — training only
on those pairs is training largely on label noise, and the
twin-complete fraction of the pool is unmeasured in the proposal
(see §4(ii)). (b) Near-duplicate / embedding-neighbour with a
different label: this is minority/counterexample selection by
another name — the Tu et al. counterexamples and the Yaghoobzadeh
minorities — and the "twin" is doing no work beyond "an example
that contradicts the spurious pattern", which is the published
criterion. (c) Human- or model-generated minimal edits: that is
CAD construction, and the rule becomes "train on CAD pairs",
§2(a). No definition is offered, and the proposal names no
twin-detector, no threshold, and no prevalence number. A rule
whose independent variable is unspecified cannot falsify the idea;
it can only test one arbitrary implementation of it — the same
flaw the R2-10 review found in the determining-premise annotation,
the R2-4 review in the rejection signal, and the R2-9 review in
the mention detector.

**(ii) The twin prevalence in SNLI/MNLI is unmeasured, and the two
possible outcomes are both bad.** The proposal never reports what
fraction of SNLI/MNLI examples have a twin under any definition.
If the fraction is small (the likely case for exact minimal pairs
in a crowdsourced dataset not built to contain them), then at
matched examples seen the twin subset is repeated dozens of times:
the experiment becomes "train a 7B model on a few thousand repeated
pairs", MNLI matched accuracy will almost certainly drop by more
than the 1 pp the kill threshold allows, and any HANS gain is
confounded with small-data memorisation. If the fraction is large
(the likely case only under a loose near-duplicate definition),
then the rule is barely a filter at all, and its effect is
indistinguishable from training on a random large subset — the
quality-filtered baseline would tie it. The proposal's predictions
("gain concentrated on spans the twins vary; deleting one twin hurts
its held-out analogues far more than deleting an unpaired example")
presuppose a twin set large enough to vary spans systematically and
small enough to be selective; no evidence is given that such a set
exists in SNLI/MNLI. The test as specified cannot distinguish
"twin-completeness teaches the boundary" from "repeating a small
subset many times changes HANS", because it has no twin-prevalence
report and no repetition-matched control (the same subset, repeated,
vs a random subset of the same size, repeated the same number of
times).

**(iii) The proposed baselines are strawmen; the real baselines are
missing.** Uniform sampling and quality-filtered sampling are the
baselines named. Neither is the method that would tie R6-7. The
right comparison set is: CAD-only training (Kaushik et al., §2a);
Teney gradient supervision on the same identified pairs (§2b);
forgettable/minority-only second-stage fine-tuning (Yaghoobzadeh,
§2d); JTT upweighting (§2d); and a random subset of the same size
as the twin-complete set, repeated to matched examples seen (the
repetition control from §4(ii)). Any HANS gain R6-7 shows over
uniform sampling is predicted, in the same direction and plausibly
the same magnitude, by all five — because all five train (almost)
only on anti-spurious examples. The discovery's kill threshold
(≥ +5 pp HANS over the *best baseline*) is therefore set against
the wrong "best": against uniform and quality-filtered it may well
pass, and passing it would prove nothing about twin-completeness,
only that training on a small anti-spurious subset helps HANS —
which Tu et al. proved in 2020. A pass that cannot distinguish the
claimed mechanism from five published ones is not a pass; it is a
replication.

**(iv) The idea inherits CAD's failure mode with no way to fix it.**
Joshi & He (§2e) show CAD can exacerbate spurious correlations and
that "the lack of perturbation diversity limits CAD's effectiveness
on OOD generalization". R6-7's twin set is whatever perturbation
types SNLI/MNLI accidentally contains; it cannot add a missing type,
cannot balance types, and — per Joshi & He's mechanism — training
only on the types it has will prevent learning the unperturbed robust
features. The proposal's own causal prediction ("deleting one twin
hurts its held-out analogues") is the flip side of this: the model
learns only the varied spans, so its robustness is bounded by the
twin set's coverage, which is bounded by the pool's accidents. A
selection rule cannot be more diverse than its pool; a creation rule
at least can. This is not a minor limitation to be fixed in
implementation — it is a structural ceiling on the idea's payoff,
inherited from the very literature the idea builds on.

## 5. Scoring rationale

- **(1) Mechanism novelty — 6/20.** The binary twin-presence
  filter with plain CE has no exact published sentence, which earns
  partial credit above zero, and above R2-10's 4 — the loss version
  had its exact loss form published twice over, while the selection
  form has only its every leg published. But the principle (minimal
  pairs teach the boundary) is CAD's (2019), the pre-existing-twin
  identification is Teney's (2020), the subset-selection procedure
  is Yaghoobzadeh's/JTT's (2019–2021), and the same contrast sits
  at two more loci in the same round (R6-1, R6-12). A new locus for
  an old principle is not a new mechanism, and the brief excludes
  combinations even when the exact pairing is unpublished.
- **(2) No prior art — 5/20.** No single paper does *all* of:
  binary twin-presence selection + plain CE + SNLI/MNLI + HANS +
  Qwen2.5-7B-Instruct LoRA. But CAD is the twin-pair training on
  the same data (2019); Teney et al. is the pre-existing-twin
  identification on the same task family (2020); Gardner et al. is
  the minimal-pair construction for the same decision boundary
  (2020); Yaghoobzadeh/JTT are the anti-spurious subset selection
  on the same test (2019–2021). The gap is the exact (selection,
  pre-existing, plain-CE) triple, which is not a novelty gap. Above
  R2-10 (3) and R2-9 (2), which had single exact hits covering the
  whole mechanism; below R2-4 (whose pairing had no exact match).
- **(3) Cannot be done by a trivial baseline — 4/20.** Five
  established routes predict the same HANS gain: CAD-only SFT
  (Kaushik et al.); gradient supervision on identified pairs
  (Teney et al.); minority-only second-stage fine-tuning
  (Yaghoobzadeh et al.); JTT upweighting (Liu et al.); and a
  repetition-matched random subset of the same size. The only
  claimed advantage over these is the twin-presence criterion, and
  §4(i) shows that criterion is either undefined, or label noise,
  or minority selection by another name, or CAD. The sampling-vs-
  loss equivalence (§3) removes even the implementation distinction:
  the rule *is* a binary loss weight. Same band as R2-4 (4); above
  R2-10 (3) only because the exact binary filter was not found
  verbatim.
- **(4) Testable on public data — 17/20.** SNLI/MNLI, HANS and
  Qwen2.5-7B-Instruct LoRA are all public and well specified, the
  kill threshold is pre-registered (HANS ≥ +5 pp, MNLI ≤ 1 pp drop),
  and matched-examples-seen is the right control for a sampling
  claim. Loses 3 points because the twin definition, the twin
  detector, and the twin prevalence in SNLI/MNLI are all
  unspecified (§4(i)–(ii)), so the test as written tests one
  arbitrary implementation, and because the two named baselines
  are not the baselines that could tie it (§4(iii)).
- **(5) Falsifiable — 12/20.** The predictions are real and
  measurable (HANS gain with MNLI tie; gain concentrated on varied
  spans; twin-deletion hurts analogues more than unpaired deletion),
  and the conjunctive kill threshold is stated in advance. Loses 8
  points because passing those predictions would not distinguish
  R6-7 from CAD, Teney, Yaghoobzadeh, JTT, or a repetition-matched
  random subset (all predict the same HANS gain), because there is
  no pre-registered twin-prevalence report or repetition control to
  rule out the small-data confound, and because no held-out
  perturbation-type split is specified to test generalisation to
  twin types never seen in training — the one result that would
  speak to the mechanism rather than the subset.

**Total: 44/100 — KILL.** Above the synthesis idea (43) and R2-10
(39); below R2-4 (47), C8 (48), R2-3 (50), R2-1 (51), R2-5 (52),
R2-2 (54) and C3 (58). Do not build, do not reword, do not re-propose
selection-by-twin-presence in another domain: the twin-pair training
is CAD (2019), the pre-existing-twin identification is Teney et al.
(2020), the anti-spurious subset selection is Yaghoobzadeh/JTT
(2019–2021), the sampling weight is a loss weight in expectation,
and the same contrast is already claimed at two more loci in this
round (R6-1, R6-12). The contrast is real; this selection rule is
not a new mechanism for it.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-7B-Instruct LoRA SFT on SNLI/MNLI as the control; **CAD-only
training — SFT on the original + revised pairs of the SNLI CAD set**
(Kaushik et al., arXiv:1909.12434) as the same-function, data-level
baseline; **gradient supervision on the same identified pairs**
(Teney et al., arXiv:2004.09034) as the same-pair, loss-locus
reference; **forgettable/minority-only second-stage fine-tuning**
(Yaghoobzadeh et al., arXiv:1911.03861) and **JTT upweighting**
(Liu et al., arXiv:2107.09044) as the same-procedure, different-
criterion references on MNLI/HANS; and **a repetition-matched random
subset of the same size as the twin-complete set**, repeated to the
same matched examples seen, as the small-data control. All
comparisons must use the *same* twin-pair identification (detector,
threshold, definition of "one decision-relevant span" stated in
advance) and the *same* twin-complete subset for the CAD, Teney and
random-subset variants, so a win cannot be attributed to hidden
pair selection; and the twin prevalence in SNLI/MNLI under that
definition must be reported before training. The test must be run
on held-out minimal-pair types (span types never present as twins
in training), so memorisation of the training twins cannot pass as
boundary learning.

Pre-registered conjunctive kill threshold — all five, or KILL:

1. **≥ +5.0 pp HANS** over the best baseline (not over uniform
   sampling) — the rule must beat CAD-only *and* Teney *and* JTT,
   not just uniform/quality-filtered;
2. **MNLI matched accuracy within 1.0 pp** of the best baseline
   (the no-regression check);
3. **≥ +3.0 pp HANS over the repetition-matched random subset**
   of the same size — the gain must come from twin-completeness,
   not from training on a small repeated subset;
4. **gain on held-out twin types ≥ 50% of the gain on seen twin
   types** — the boundary must generalise to contrasts never
   present as twins in training, so the effect is not memorisation
   of the training pairs;
5. **twin prevalence reported, and the twin-complete set ≥ 5% of
   the pool** — below that, the experiment is a small-data
   repetition study, not a selection study, and the MNLI tie in
   (2) is uninterpretable.

On the published evidence this threshold was unreachable in
principle for the HANS bars: CAD already posts the twin-pair OOD
gain on NLI (2019–2021), Teney et al. already post the
pre-existing-pair generalisation gain on NLI (2020), and
Yaghoobzadeh/JTT already post substantial HANS/MNLI robustness gains
from training (almost) only on an anti-spurious subset (2019–2021)
— so a binary twin filter would have to beat methods that already
exploit the same pair information, with the same supervision, on the
same datasets, while inheriting CAD's perturbation-diversity ceiling
(Joshi & He 2022) with no way to raise it. The experiment could only
have shown that a published contrast also works when its locus is
the data loader.

## 7. What would change the verdict

Nothing in the current form can change it, and that should be stated
plainly rather than left as an open door. A HANS win over uniform
sampling would not change it (§4(iii): five published routes predict
the same win). A HANS win over CAD-only, Teney and JTT at matched
subset size would be an empirical win for a selection heuristic, and
would raise criterion (3) — but it would not raise criterion (1),
because the win would still be a win *for the contrast*, and the
contrast is published; the mechanism score is capped by the prior
art, not by the effect size. The only thing that could change the
*mechanism* verdict would be a demonstration that selection by
twin presence does something CAD training on the same pairs cannot
do in principle — which is impossible, since CAD training on a
twin-complete pool *is* that selection (§2a) — or a new principle
about *why* twin-completeness changes the learnable function class,
stated as a theorem or a falsifiable prediction no CAD/minority
baseline makes. No such principle is in the proposal, and inventing
one would be a different idea, not a defence of this one. The honest
next step is not to reword R6-7, R6-1 or R6-12: it is to stop counting
the minimal-pair contrast as three ideas, and to treat the round-6
weighting slice's own caveat as the verdict on the whole slice's
form — if sampling is loss in expectation, the novelty of every
weighting candidate rests on its rule, and R6-7's rule is the
contrast, published in 2019.

## 8. Where round 6 stands

R6-7 is the second round-6 candidate reviewed in this file series
(file name `top-idea-round6-review-r2.md`); R6-12 and R6-3 are the
other top-3 candidates named in the round-6 ranking. This review
takes no position on R6-12 or R6-3 beyond the convergence note in
§1: whatever the verdicts on those two are, they should be reached
on the understanding that all three minimal-pair candidates share
one idea, and a PASS for more than one of them would be a PASS for
the same idea three times. R6-7, on its own merits, is KILL at
44/100.

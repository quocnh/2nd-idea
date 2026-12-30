# Full adversarial novelty review — R5-11 Surface-Key Scrambling

Date: 2026-12-01
Reviewer: reviewer-agent
Candidate: R5-11 Surface-Key Scrambling (round 5, static slice R5-S1)
Sources read: `discovery-agent/candidates-round5.md` (§R5-11),
`discovery-agent/candidates-round5-static.md` (§R5-S1),
`discovery-agent/candidates.md` (C1–C9),
`discovery-agent/candidates-round2.md` (R2-1–R2-10),
`discovery-agent/candidates-round3.md` (R3-1–R3-8),
`discovery-agent/candidates-round4.md` (R4-1–R4-10),
`discovery-agent/synthesis-from-discovery.md`.
Method: 10 distinct prior-art web/arXiv searches (listed in §5), plus
reading of the DeconIEP, ALIAS/CIR, ITD, GSM-Symbolic and GSM-SEM
abstracts/full texts returned by those searches.

## 1. The candidate, as stated

> At each forward pass, a fresh random bijective remap of surface keys
> (numbers, entity names, option labels) in embedding space; solve in
> scrambled space, invert the bijection on the answer before emitting it,
> so a memorised mapping keyed to original surface forms cannot fire.

Test (as stated): GSM8K test (deliberately contaminated by fine-tuning
Qwen2.5-7B-Instruct on GSM8K test items) + GSM1k + MMLU. Kill unless
scrambling closes ≥50% of the GSM8K−GSM1k gap with ≤1 pp drop on GSM1k.
Distinct predictions claimed: contaminated accuracy falls toward the clean
level while GSM1k is unchanged; the fall scales with remap distance;
identity remap restores the memorised score exactly.

## 2. Verdict

**KILL — 39/100. Below the 80 pass bar, and below the best honest score
in the whole brainstorm so far (C3 Lookback Repair, 58/100).**

| Criterion (20 pts) | Score | Why (one line) |
|---|---|---|
| (1) Mechanism novelty | 5 | No new primitive: renaming + embedding perturbation + an inverse map. |
| (2) No prior art | 4 | DeconIEP is the same mechanism in the same locus with the same goal; CIR/ITD/GSM-Symbolic are the same operation at text level. |
| (3) Trivial baseline cannot tie | 3 | Text-level renaming + inverse label map (ITD / GSM-Symbolic) ties it with no model change; DeconIEP is a stronger published baseline. |
| (4) Testable on public data | 15 | Public data, open model, clear kill threshold — but the number-remap is underspecified (see §3.3). |
| (5) Falsifiable | 12 | Identity-remap and dose–response controls are sharp, but a pass would not distinguish the mechanism from CIR, ITD or DeconIEP. |
| **Total** | **39/100** | **KILL** |

## 3. The decisive argument

There are three independent kills; any one suffices. They are stated
separately because the candidate fails in three different ways.

### 3.1 It is a combination — and a combination is an automatic fail

Decompose the mechanism into its legs, each of which is a published
operation:

1. **Rename the surface keys** — consistent identifier renaming (CIR).
   Bisharat et al., ALIAS, arXiv:2610.29767 (Oct 2026): "rename every
   identifier of a task consistently and compare the scores on the
   original and renamed tasks" (Wang et al. 2023; Le et al. 2025;
   De Koning et al. 2026; Gulati et al. 2025; Mirzadeh et al. 2025 —
   CIR is a routine diagnostic with a multi-year history, not a new
   operation). GSM-Symbolic (Mirzadeh et al., arXiv:2410.05229, ICLR
   2025) does exactly the number/name re-rolling part on GSM8K itself.
2. **Perturb the input in embedding space at inference time to break
   memorisation** — DeconIEP (see §4.1).
3. **Invert the remap on the answer** — bookkeeping, not a mechanism:
   for names/labels it is a dictionary lookup; for numbers it is not
   even well-defined (see §3.3).

"Random bijective remap in embedding space, then invert" = leg 1
performed at the embedding lookup instead of in text, + leg 2 with a
random structured perturbation instead of a learned one, + leg 3.
No leg is new, and the conjunction of three old legs is a combination,
which the brief excludes even if the exact triple is unpublished.
This is the same failure mode as round-1 D1/D9 and the synthesis's
attempt 5: the novelty, if any, lives entirely in the *combination*,
not in a primitive.

The "in embedding space" qualifier does no work. An embedding remap
of a token is, for a lookup embedding table, exactly a token
substitution: swapping the embedding of "Janet" for "Carlos" is
operationally identical to feeding the text "Carlos". The candidate
names no embedding-space property (no geometry, no interpolation, no
direction, no norm) that a text substitution lacks. If the remap is
implemented as a permutation of embedding rows, it *is* text renaming
with extra steps. If it is implemented as something else (e.g. adding
a vector), it is DeconIEP's bounded perturbation with a different
generator. Either way there is no third thing.

### 3.2 It is DeconIEP's learned perturbation with the learning removed, and CIR's diagnostic moved inside the model — the locus change earlier reviewers killed

DeconIEP (Chai, Yu & Sakuma, "When Benchmarks Leak: Inference-Time
Decontamination for LLMs", arXiv:2601.19334, Jan 2026; ACL 2026) is
the same mechanism in the same place for the same purpose:

- Same locus: inference time, frozen model, input embedding space,
  no parameter or benchmark change.
- Same goal: "steers the evaluated model away from memorization-driven
  shortcut pathways", "recovering clean performance", with "minimal
  degradation in benign utility".
- Same operation: an instance-adaptive perturbation δ = G_θ(e(x))
  added to input embeddings.
- Same evaluation framing: contaminated vs clean benchmarks, with an
  explicit trade-off knob (perturbation budget ζ) between
  decontamination strength and clean-accuracy drop.

R5-11 differs from DeconIEP in exactly three respects, none of which
is a new mechanism:

- **Random instead of learned.** The perturbation generator is a
  random bijection rather than a network trained against a
  less-contaminated reference model. Random-vs-learned is a choice
  of generator, not a new primitive — and it is a strictly weaker
  choice: DeconIEP's generator is *targeted* at memorisation
  pathways, while a random remap perturbs clean and contaminated
  items alike, which is precisely why DeconIEP's paper warns that
  untargeted interventions "interfere with normal inference and lead
  to noticeable performance degradation on clean inputs". R5-11
  removes the one component (the reference-guided targeting) that
  makes DeconIEP work, and calls the removal the novelty.
- **Exact and invertible instead of bounded and approximate.**
  Exactness/invertibility is a *property* of the perturbation, not a
  new computation. A bijection is a special case of a perturbation
  (a permutation of embedding rows); "invertible" describes the map,
  not a mechanism the model performs. And invertibility is only
  meaningful for labels/names (see §3.3); for numbers it fails.
- **No reference model.** Dropping a component is not inventing one.

The other half of the candidate is the same pattern in the other
direction: CIR is an *external diagnostic* (rename the identifiers,
watch the score fall, infer recall). R5-11 moves that diagnostic
inside the model, adds an inverse map, and calls the result a
mechanism. The synthesis (§1, point 3) records the rule this
brainstorm has applied consistently: "A locus change alone is not a
mechanism. Moving a signal from probe → causal use (R2-3), from
text → attention geometry (R2-4), from external MLP → in-model state
(R2-2) — the reviewers killed every one of these as a port, not a
primitive." R5-11 is diagnostic-renaming → in-model-renaming, the
same move. R5-14 (inference-time re-tokenisation) was flagged in its
own quick-check as the same locus-change risk (BPE-dropout moved
from training to inference); R5-11 is its sibling — per-pass
randomisation of the memorised key, at surface level rather than
tokenisation level. If R5-14 is a port, R5-11 is a port of a port:
CIR's renaming, performed per-pass, in embeddings, with an inverse.

### 3.3 The number-remap is incoherent as specified — and the coherent residue is exactly CIR

The candidate remaps "numbers, entity names, option labels" under
one bijection, then "inverts the bijection on the answer". For
**names and labels** this is coherent: permuting labels is
semantics-preserving and invertible by dictionary lookup. That is
CIR, verbatim.

For **numbers** it is not coherent. Numbers enter the computation as
values, not as labels: the answer is a *function* of the numbers, not
a permutation of them. Example: 16 + 3 = 19. Remap 16→23, 3→5;
scrambled computation gives 28. There is no bijection on the answer
that recovers 19 from 28, because 28's digits (2, 8) need not be in
the remap's domain, and the inverse map on digits is not the inverse
of the arithmetic. To make it work the candidate would have to either
(a) restrict the remap to numbers that appear *only* as labels
(a negligible slice of GSM8K), (b) recompute the answer from the
original numbers — i.e. solve the original problem, defeating the
mechanism — or (c) define the remap as a full arithmetic
isomorphism, which is just "solve a different problem" (GSM-Symbolic:
re-roll the numbers, recompute the answer). Option (c) is a benchmark
variant, not a model mechanism, and it is published (GSM-Symbolic;
GSM-SEM, arXiv:2605.07053, May 2026, which generates fresh variants
per run by modifying entities/numbers and recomputing).

So the candidate, as specified, is either incoherent (numbers) or
exactly CIR (names/labels). There is no third, coherent, non-CIR
reading. This also damages testability: the stated test cannot be
implemented for the number slice without silently choosing one of
(a)–(c), and each choice changes what is being tested.

### 3.4 It is a decontamination procedure wearing a decoding costume — excluded by the brief

The round-5 static slice itself flagged this in advance ("the
reviewer should score whether an inference-time intervention that
makes memorised answers unusable is a mechanism inside the model …
or a decontamination procedure wearing a decoding costume (excluded
by the brief)"). R5-11 is the costume case in its purest form:

- Its success metric is a *lower* score on contaminated items
  (gap closure), not a higher capability on any task. No user, and
  no deployment, wants their numbers and names randomly scrambled
  on every forward pass; the mechanism has no use outside evaluation.
- Its entire purpose is stated in DeconIEP/ITD's own terms:
  inference-time decontamination. ITD (Zhu et al., EMNLP Findings
  2024) is literally titled "Inference-Time Decontamination" and
  does the same thing by detecting leaked samples and rewriting them
  ("reduces inflated accuracy by 22.9% on GSM8K and 19.0% on MMLU").
  DeconIEP is its embedding-space successor. R5-11 is a third
  member of that named family, not a new family.
- The brief excludes "a data decontamination pipeline" and "a better
  benchmark". Moving the decontamination from the data pipeline
  (filtering) to the evaluation pass (rewriting, ITD) to the forward
  pass (embedding remap, DeconIEP/R5-11) is a sequence of locus
  changes *within* the excluded category, not an escape from it.
  The static slice's D2 dropped the decontamination pipeline for
  exactly this reason; R5-11 re-enters through the decoding door.

A mechanism that only makes a model score lower on items it has seen
is an evaluation procedure. A fundamental LLM mechanism should change
what the model can do, not what it is allowed to remember at test
time.

## 4. Closest prior art (with citations)

### 4.1 DeconIEP — the decisive neighbour (same locus, same goal, same operation)

- Chai, Yu & Sakuma, "When Benchmarks Leak: Inference-Time
  Decontamination for LLMs", arXiv:2601.19334 (27 Jan 2026), ACL 2026
  (ACL Anthology 2026.acl-long.2071). "A decontamination framework
  that operates entirely during evaluation by applying small, bounded
  perturbations in the input embedding space. Guided by a relatively
  less-contaminated reference model, DeconIEP learns an
  instance-adaptive perturbation generator that steers the evaluated
  model away from memorization-driven shortcut pathways." Figure 1:
  "keeps the prompt fixed and adds a bounded embedding perturbation
  δ = G_θ(e(x)) to suppress memorization shortcuts on leaked samples,
  steering inference toward reasoning and recovering clean
  performance." The paper explicitly positions itself in the
  "inference-time decontamination (Zhu et al., 2024; Dong et al.,
  2024; Zhu et al., 2025)" lineage — the family R5-11 joins.
- Distance from R5-11: perturbation generator (learned vs random)
  and exactness (bounded vs bijective). Neither is a mechanism-level
  difference; the first is a downgrade (untargeted), the second a
  property of the map.

### 4.2 CIR / ALIAS — the operation itself, as a diagnostic

- Bisharat et al., "ALIAS: Evaluating Performance and Memorization
  in LLM-Written TLA+ Specifications", arXiv:2610.29767 (21 Oct
  2026). CIR: "gives every identifier in a task a new name, and
  treat[s] a lower score on the renamed task as evidence of recall",
  with prior uses cited back to Wang et al. (2023), Le et al. (2025),
  De Koning et al. (2026), Gulati et al. (2025), Mirzadeh et al.
  (2025), Li (2026), Yang et al. (2026), Spencer et al. (2026).
- ALIAS also *undermines R5-11's test design*, not just its novelty:
  renaming costs 4.9 pp (Qwen) and 1.3 pp (Gemma) on **unseen**
  tasks, and behaviour-based grading shrinks the renaming drop from
  10.4 pp to ~3 pp (Claude Opus 4.8) and to 0 (GPT-5) — i.e. most of
  the renaming effect is grading/name-cost, not memorisation, and
  renaming hurts clean items too. R5-11's kill threshold (≤1 pp drop
  on GSM1k) is therefore implausible on ALIAS's evidence, and any
  gap closure it observes is confounded with the clean cost of new
  surface forms. The candidate's own predicted dissociation
  (contaminated falls, clean flat) is the prediction ALIAS
  falsifies for renaming as such.

### 4.3 ITD — inference-time decontamination by rewriting (same goal, text level)

- Zhu et al., "Inference-Time Decontamination: Reusing Leaked
  Benchmarks for Large Language Model Evaluation", EMNLP Findings
  2024. Detects leaked samples and rewrites them without changing
  difficulty (rephrase MMLU questions; rewrite GSM8K backgrounds,
  keeping numbers/calculations). "Reduces inflated accuracy by 22.9%
  on GSM8K and 19.0% on MMLU." R5-11's stated effect size (≥50% gap
  closure) is in the range ITD already demonstrates with a text
  rewrite and no model change.

### 4.4 GSM-Symbolic and GSM-SEM — the same operation on GSM8K itself

- Mirzadeh et al., "GSM-Symbolic", arXiv:2410.05229 (ICLR 2025):
  symbolic templates re-roll names and numbers on GSM8K problems;
  all 25 models drop, numbers matter more than names, GSM8K sits on
  the optimistic tail of the variant distribution. This is R5-11's
  number/name remap, published as a benchmark variant — and it shows
  the remap's effect is already measurable without any internal
  mechanism.
- Singh et al., "GSM-SEM", arXiv:2605.07053 (May 2026): stochastic
  per-run generation of semantically variant GSM8K problems
  (entities/attributes/relationships perturbed, answers recomputed),
  ~28% average drop at maximum strictness across 14 SOTA LLMs.
  Fresh-variants-per-run is the per-pass randomisation idea, at the
  dataset level.

### 4.5 The wider inference-time memorisation-suppression family

- Suri, Anand & Bhaskar, "Mitigating Memorization in LLMs using
  Activation Steering" (2025; arXiv:2503.06040): activation steering
  suppresses memorised content and encourages general-knowledge
  responses at inference, no retraining. R5-15 was (rightly) flagged
  as likely killed by this; R5-11 is the same family with a different
  steering signal (a remap instead of a direction).
- Zhang et al., "Mitigating Memorization Where It Happens" (2026;
  arXiv:2602.08901): inference-time probe–steer framework (Gated
  Subspace Steering) that localises verbatim-recall positions via a
  target-vs-reference log-likelihood ratio and applies a correction
  only there — a *targeted* inference-time intervention, which is
  what R5-11's untargeted random remap is not.
- Yang et al., "Rethinking Benchmark and Contamination … with
  Rephrased Samples", arXiv:2311.04850 (Nov 2023): rephrased test
  samples evade n-gram decontamination and inflate scores to GPT-4
  level for a 13B model — the contamination/rephrasing nexus is
  five years old in its modern form.
- Semantic-preserving data augmentation for code models (Jain et
  al.; Liu et al., as surveyed 2026): variable renaming as a
  training-time augmentation — the training-time version of the same
  renaming operation. R5-11's move (training-time augmentation →
  inference-time remap) is another locus change of the killed kind.

## 5. Prior-art searches performed (10 distinct queries, 2026-12-01)

1. DeconIEP inference-time decontamination embedding perturbation
   arXiv 2601.19334
2. ALIAS consistent identifier renaming diagnostic memorisation
   arXiv 2610.29767
3. Inference-time decontamination LLM memorised benchmark
4. Identifier renaming anti-memorisation LLM evaluation contamination
5. Embedding space perturbation break memorisation LLM activation
   steering Suri 2025
6. Test-time augmentation LLM paraphrase renaming numbers GSM8K
   memorization
7. Memorisation suppression inference time LLM decontamination
   Zhu 2024 2025
8. Semantic preserving data augmentation variable renaming code
   models training
9. "Inference-time decontamination" Zhu Dong rephrase memorized
   questions GSM8K MMLU
10. GSM-Symbolic Mirzadeh renaming numbers entities performance
    drop memorization

## 6. Per-criterion scores

### (1) Mechanism novelty — 5/20

No new primitive is named. The mechanism is three published
operations (rename, embed-perturb, invert) composed, with the
"in embedding space" qualifier doing no operational work beyond a
token substitution (§3.1) and the "exact invertible" qualifier
describing a property of the map, not a computation (§3.2). The
number slice is incoherent as specified (§3.3). Partial credit (5,
not 0) only because the *per-pass fresh random* remap with an
inverse map, applied inside the forward pass, is a specific
configuration nobody has published under exactly that name — but
a configuration is not a mechanism, and the brief's combination
rule disposes of it anyway.

### (2) No prior art — 4/20

DeconIEP is a direct hit on locus, goal, operation and evaluation
framing; CIR/ALIAS is a direct hit on the operation; ITD is a
direct hit on the goal and effect size; GSM-Symbolic is a direct
hit on the operation applied to the candidate's own test set.
Four independent direct hits, from 2023–2026, bracket the candidate
from every side (text vs embedding, diagnostic vs mechanism,
learned vs random, benchmark vs model). Partial credit (4, not 0)
only because no single paper publishes the exact triple
(random + bijective + invertible + per-pass + internal).

### (3) Trivial baseline cannot tie — 3/20

Three trivial baselines tie or beat it, each cheaper than the
candidate:

- **Text renaming + inverse label map** (CIR/GSM-Symbolic
  template instantiation, plus a dictionary lookup on the answer
  for names/labels): same gap closure, no model change, no
  embedding surgery. This baseline *is* the candidate with the
  "in embedding space" step deleted.
- **ITD rewriting** (Zhu et al. 2024): 22.9% GSM8K / 19.0% MMLU
  inflation reduction already demonstrated, on the candidate's
  own benchmarks.
- **DeconIEP** (learned, targeted perturbation): strictly
  stronger, because it is targeted at memorisation pathways
  rather than random; a random remap cannot beat a targeted one
  on the clean-accuracy leg of the trade-off, and ALIAS's
  clean-cost evidence (§4.2) says the random version will pay
  more on GSM1k.

A random embedding-noise baseline (unstructured δ of matched
norm) is a fourth control the candidate would also have to beat
to show the *bijection* matters; the discovery file never names
it. Score 3, not 0, only because the identity-remap control
(restores the memorised score exactly) is a genuine causal
signature that a generic noise baseline would not produce as
cleanly.

### (4) Testable on public data — 15/20

The test is well-specified at the dataset/model level (GSM8K
contaminated split + GSM1k + MMLU; Qwen2.5-7B-Instruct; ≥50% gap
closure, ≤1 pp GSM1k drop) and uses only public data and an open
model. Deductions: −5 because the number-remap has no coherent
implementation as specified (§3.3) — the experimenter must
silently choose between label-only remapping, arithmetic
recomputation (GSM-Symbolic), or an undefined digit inversion,
and each choice tests a different claim; and because ALIAS's
clean-cost evidence makes the ≤1 pp GSM1k leg implausible as
stated, so the test as written is likely to fail on its own
terms for a reason that has nothing to do with memorisation.

### (5) Falsifiable — 12/20

The identity-remap control and the dose–response prediction
(fall scales with remap distance) are sharp and would falsify
the mechanism if absent. Deductions: −8 because a *pass* would
not distinguish the mechanism from its neighbours — gap closure
with a ≤1 pp clean drop is exactly what ITD, DeconIEP, CIR and
GSM-Symbolic predict too, so a positive result would be
unattributable; and because the ALIAS confound (renaming hurts
clean items and grading, not just memorised ones) means the
headline dissociation is ambiguous even if observed. Falsifiable
in the narrow sense, not discriminating in the sense the rubric
requires.

## 7. Confusion check against rounds 1–4 and the synthesis

- Not a re-proposal of any round 1–4 candidate: no confidence
  channel (synthesis, killed by Confidence-as-Context, Li &
  Geiping Apr 2025), no register (R2-1/R2-2/R2-6), no provenance
  channel (R2-3), no exclusion memory (R2-4), no citation gate
  (R2-5), no credit diffusion (R2-8, killed by AttnSR), no
  answer-only / marginal-path / decisive-token loss (R4-1–R4-4).
- Closest in-round neighbours: **R5-14** (inference-time
  re-tokenisation — same per-pass randomisation of the memorised
  key, at tokenisation level; BPE-dropout locus move) and **R5-15**
  (recall-direction subtraction — same DeconIEP/Suri family,
  flagged likely killed). R5-11 shares their failure mode
  (locus change + published family) rather than escaping it.
- The candidate does not re-propose BasketSuperHints or any
  search/hint idea.

## 8. Test plan (as stated, with the kill threshold — and the controls the plan omits)

As stated in the discovery file:

1. Contaminate Qwen2.5-7B-Instruct by fine-tuning on GSM8K test
   items (disclosed contamination).
2. Measure GSM8K (contaminated) accuracy under (a) plain greedy,
   (b) Surface-Key Scrambling, (c) paraphrase baseline.
3. Measure GSM1k and MMLU under the same three conditions.
4. **Kill unless scrambling closes ≥50% of the GSM8K−GSM1k gap
   with ≤1 pp drop on GSM1k.**

Controls the plan must add before it can attribute any effect
(their absence is part of the kill, §6):

- (d) **Text-renaming baseline**: CIR/GSM-Symbolic renaming in
  text + inverse label map, no embedding intervention. If (d)
  ties (b), the "in embedding space" claim is dead.
- (e) **DeconIEP baseline** (or its published numbers on the same
  benchmarks). If (e) ties or beats (b) on gap closure at matched
  GSM1k drop, the random-remap claim is dead.
- (f) **Random unstructured embedding noise** of matched norm.
  If (f) ties (b), the *bijection* claim is dead — the effect is
  generic perturbation, not remapping.
- (g) **Identity remap** (must restore the memorised score
  exactly) and **remap-distance dose–response** (must be monotone
  on contaminated items, flat on GSM1k). Failure of either
  falsifies the mechanism as stated.
- (h) **Behaviour-based grading / answer-equivalence grading**
  on GSM1k (per ALIAS): the ≤1 pp leg must be measured net of
  the renaming clean-cost, or the threshold is uninterpretable.
- (i) **Label/name-only vs number-only remap split**: the two
  slices must be reported separately, since only the former is
  coherent as specified (§3.3).

## 9. What would change the verdict

The verdict is a kill on the mechanism as stated. It would change
only on evidence that separates the candidate from *all four*
neighbours at once — a high bar, stated in advance so it is not
moved later:

1. **A coherent number semantics**: a definition of the bijective
   remap under which inversion commutes with arithmetic (or an
   explicit restriction to labels/names with a reason the
   restriction does not collapse the candidate into CIR), plus a
   demonstration that the stated test is implementable for the
   number slice.
2. **A case text renaming cannot do**: an experiment where
   text-level CIR/ITD/GSM-Symbolic renaming fails to close the gap
   (or pays >1 pp on GSM1k) while the internal embedding remap
   closes ≥50% at ≤1 pp — i.e. the embedding locus buys something
   measurable, not just a different implementation of the same
   substitution. ALIAS's evidence points the other way.
3. **A case a bounded perturbation cannot do**: a demonstration
   that the *exact bijective* structure (not just any perturbation
   of matched norm) is the active ingredient — i.e. beating the
   random-noise control (f) and DeconIEP (e) at matched clean
   cost, with the identity-remap and dose–response signatures
   intact.
4. **A use beyond evaluation**: a demonstration that the mechanism
   improves the model on *unseen* tasks (generalisation gain), not
   merely lowers its score on seen ones — otherwise it remains a
   decontamination procedure, excluded by the brief however well
   it works.

Meeting (2) or (3) alone would raise the mechanism-novelty and
baseline scores materially; meeting all four would be needed for
a pass, because the combination rule and the decontamination
exclusion are independent of the empirical result. A mere
successful run of the stated test (gap closure at ≤1 pp) would
**not** change the verdict: it is the predicted outcome of ITD,
DeconIEP, CIR and GSM-Symbolic alike.

## 10. Bottom line

Surface-Key Scrambling is three published operations — rename the
surface keys (CIR, 2023–2026; GSM-Symbolic on GSM8K itself),
perturb the input embeddings at inference time to break
memorisation (DeconIEP, arXiv:2601.19334, ACL 2026), invert the
map on the answer (bookkeeping) — composed, with the learning
removed from DeconIEP and the diagnostic moved inside the model
from CIR. It is a combination (automatic fail), a locus change of
exactly the kind earlier reviewers killed, incoherent for numbers
as specified, and a decontamination procedure wearing a decoding
costume, excluded by the brief. The test is runnable and the
controls are sharp, which is why the testability/falsifiability
scores are the only ones above single digits — but a pass on that
test would not distinguish it from any of its four neighbours.
**KILL, 39/100. Do not pursue.**

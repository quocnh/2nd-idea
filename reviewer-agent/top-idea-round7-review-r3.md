# Adversarial review — round 7 candidate: Rival-Key Lateral Inhibition (R7-11)

Date: 2026-12-01
Agent: reviewer-agent (round 7)
Scope: R7-11 ONLY. Sources reviewed:
`discovery-agent/candidates-round7.md`, section R7-11;
`discovery-agent/candidates-round7-longcontext.md`, section R7-L1;
`discovery-agent/candidates.md` (C1–C9),
`discovery-agent/candidates-round2.md` (R2-1–R2-10),
`discovery-agent/candidates-round3.md` (R3-1–R3-8),
`discovery-agent/candidates-round4.md` (R4-1–R4-10),
`discovery-agent/candidates-round5.md` (R5-1–R5-15),
`discovery-agent/candidates-round6.md` (R6-1–R6-15),
`discovery-agent/synthesis-from-discovery.md`.
Prior-art search: web/arXiv, 2026-12-01, fourteen distinct queries —
lateral inhibition in attention/transformers; Differential Attention
(Ye et al. 2025); Focal Attention (Ram et al. 2025); key–key interaction
in attention; Liu et al. 2026 context-rot / competition; winner-take-all
attention and duplicate-key deduplication; sigmoid attention
(Ramapuram et al.); Inhibited Self-Attention in vision transformers;
SpiLiFormer lateral inhibition; Park "Beyond Deduplication" correlated
distractors; attention duplicate-token redundancy / normalisation mass;
NoLiMa; Mass-Aware Attention; clustered/grouped attention merging
similar keys. This is a real literature search, not a re-read of the
discovery agent's quick check — which, to its credit, named Differential
Attention, Focal Attention, sigmoid attention and vision-transformer
lateral inhibition honestly and claimed no score.

## Verdict: KILL — 55 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 8 |
| 2 | No prior art | 7 |
| 3 | Cannot be done by a trivial baseline | 6 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 16 |
| **Total** | | **55 / 100** |

Pass requires ≥ 80. This is not close. It scores just below round-1 C3
Lookback Repair (58, KILL), just above round-2 R2-2 (54, KILL), and above
R2-5 (52), R2-1 (51), R2-3 (50), C8 (48) and R2-8 (40) — and for a
different reason than any of theirs. No exact prior art for the formula
was found. It is killed because the formula is a recombination of two
moves that are each published several times over — inhibitory subtraction
inside attention, and a pre-softmax multiplicity correction for
correlated distractors — with a new gating variable, and because the
strongest known correction for the exact problem it attacks is a
published baseline its test plan does not even include. On top of that,
an analysis of its own formula (Section 4) shows it is a
within-cluster winner-take-all amplifier, not a correction toward the
truth: it helps only when the evidence already beats every rival
pairwise, and it actively widens the gap the wrong way when a single
rival is ahead — which is Liu et al.'s headline case.

## 1. What R7-11 actually is

Before the softmax, each key's logit is reduced in proportion to its
similarity to other keys that also match the query:

    z_i' = z_i − λ · Σ_{j≠i} sim(k_i, k_j) · σ(z_j)

so mutually similar keys laterally inhibit each other and a cluster of
near-duplicate rivals collectively counts as one competitor, not N.
Test: Liu et al.'s key–value retrieval probe (neutral vs rival filler,
512–32K tokens) + NoLiMa; Qwen2.5-1.5B and Qwen2.5-7B-Instruct,
inference-time attention modification, no retraining. Baselines:
standard softmax, Focal Attention, Differential Attention. Kill unless
rival-filler accuracy rises ≥ 20 pp at 32K with ≤ 2 pp change on
neutral-filler trials, AND it beats Differential Attention on rivals
similar to each other but not to the background filler.

The failure it attacks is real and sharply measured. Liu et al.,
"Length Is Cheap, Competition Is Not" (arXiv:2611.04169, 3 Nov 2026),
show on five open models that neutral filler costs nothing (accuracy
0.97–1.00 up to 32K on Qwen2.5-1.5B) while one statement giving the
queried key a rival value multiplies loss 9–110×, and attention mass
left on the evidence explains up to 58% of loss variance across
126,473 trials while log length explains at most 8%. Nothing in this
review disputes the diagnosis. The question is only whether the
proposed mechanism is new.

## 2. Closest prior art

### 2.1 Differential Attention — the inhibitory-subtraction neighbour (decisive)

Ye et al., "Differential Transformer", arXiv:2410.05258 (7 Oct 2024),
ICLR 2025 oral. The differential attention operator is

    DiffAttn(X) = (softmax(Q1 K1ᵀ/√d) − λ softmax(Q2 K2ᵀ/√d)) V,

two separate softmax maps whose difference is the attention score, so
that shared "common-mode" attention noise cancels — explicitly
analogised by the authors to noise-cancelling headphones and
differential amplifiers. It is trained as an architecture and reports
a multi-needle retrieval gain (55% → 85% for a 3B model).

The discovery's defence is that Differential Attention cancels
common-mode *background*, and does not fire when rivals are similar to
each other but distinct from the background. That defence is asserted,
not established. The second map is a *learned* query–key map: nothing
in the paper restricts what its second projection can represent, and a
cluster of mutually similar rival keys is exactly the kind of shared
structure a learned second head can pick up as common mode. The
candidate's test clause ("beats Differential Attention on rivals
similar to each other but not to the background") is therefore doing
all the work of the novelty claim — and it is an empirical bet, not a
mechanism distinction. As a mechanism, R7-11 is Differential
Attention's move with the subtraction keyed to a different similarity:
DiffAttn subtracts a second *query–key* map; R7-11 subtracts a
*key–key* Gram term. That is a change of which similarity gates the
inhibition. This brainstorm's own precedent kills locus changes as
ports, not primitives: the R2-3 review (causal use vs decodability),
the R2-4 review (negative key vs text list), the R2-5 review (hard
mask as the α = 0 endpoint of soft steering), and synthesis §1 point 3
("a locus change alone is not a mechanism") all apply directly here.

### 2.2 Park, "Beyond Deduplication" — the correction-family neighbour (decisive)

Park, "Beyond Deduplication: Sharp Retrieval Limits for Attention with
Correlated Distractors", arXiv:2610.34682 (26 Oct 2026). This paper
studies *exactly* R7-11's problem — redundant/correlated context
distorting a softmax retrieval step — and *exactly* R7-11's family of
fixes. It separates two effects (repeated items add normalisation mass;
score variation within correlated groups produces extreme individual
scores), and compares ordinary attention against subtracting log
cluster size from pre-softmax scores (multiplicity / count correction)
and averaging scores before exponentiation. Its main result is a sharp
limitation of the count-correction family: subtracting log cluster size
removes multiplicity but retains within-cluster extremes, and even a
temperature chosen *after observing all scores* cannot lower the
required signal below √(2α₁), where α₁ is the exponential rate of the
number of clusters (Theorem 4.1). Averaging scores before
exponentiation suppresses the within-cluster fluctuations and achieves
the strictly better threshold √(2ρα₁), where ρ is the within-cluster
correlation (Theorem 5.1).

R7-11's inhibition is a count correction in this taxonomy. For a
cluster of N near-identical rivals with sim ≈ 1 and σ(z_j) ≈ a, each
rival loses ≈ λ(N−1)·a — a penalty that grows with cluster size, i.e.
a multiplicity penalty, with the σ(z_j) weighting making it a soft
winner-take-all variant of one rather than the pure log-N form. Park's
theorem therefore bounds it: the correction family R7-11 belongs to
has a proven signal threshold that a published alternative
(score-averaging within the cluster) strictly beats, and the
candidate's test plan does not include score-averaging — or any
cluster-aware baseline — at all. Its named baselines are standard
softmax, Focal Attention (temperature, which Park's theorem already
bounds: even oracle temperature cannot beat √(2α₁)) and Differential
Attention. The strongest competitor is missing from the test, which is
why criterion 3 scores as low as it does. Note also that Park treats
the cluster partition as supplied, while R7-11 infers groups from key
similarity on the fly; that inference step is the one part of R7-11
Park does not cover — but inferring groups by key similarity is the
obvious way to obtain the partition, and grouping by similarity inside
attention is itself old (Clustered Attention, §2.6).

### 2.3 SpiLiFormer — lateral inhibition in attention, by name

Zheng et al., "SpiLiFormer: Enhancing Spiking Transformers with Lateral
Inhibition", arXiv:2503.15986 (20 Mar 2025), ICCV 2025. It emulates
lateral inhibition inside spiking-transformer attention to fix
"attention distraction" (over-allocation to irrelevant context): its
FF-LiDiff blocks split the query's channels into excitatory and
inhibitory branches, compute two attention scores and subtract them.
The mechanism differs from R7-11 (query-channel split, not key–key
similarity; spiking/vision, not LLM), so this is not an exact hit. But
it kills the framing: "lateral inhibition" as a named primitive inside
attention, aimed at the same failure (attention over-allocated to
irrelevant context), is published, and its core operation — subtract
an inhibitory attention score — is the same operation R7-11 performs.
R7-11 cannot claim the *idea* of inhibitory attention; it can claim
only the gating variable.

### 2.4 Inhibited Self-Attention (ViT) — inhibition inside self-attention

van der Wal, Strisciuglio & Azzopardi, "Inhibited Self-Attention:
Sharpening Focus in Vision Transformers", arXiv:2607.12881 (submitted
14 Jul 2026). ISA retains and uses negative attention scores to
suppress irrelevant features and sharpen focus on objects, explicitly
positioned against the Differential Transformer as the neighbouring
approach. Again vision, not LLM attention, and a different mechanism
(negative scores retained, not key–key inhibition). It is a third
independent publication of "add inhibition to self-attention" in
2024–2026, which is the family R7-11 joins.

### 2.5 Mass-Aware Attention — the duplicate-invariance signature, occupied

Yu & Ha, "What Softmax Throws Away: Mass-Aware Attention for Evidence
Accumulation", arXiv:2607.22781 (24 Jul 2026). MAA identifies exactly
the repetition-invariance property R7-11 uses as its causal signature
(standard softmax maps three copies of an evidence pattern to the same
aggregate as one copy) and publishes a fix: generalise the L1
denominator to an Lp norm, so the aggregate keeps the effective number
of contributing inputs in its magnitude. MAA goes the opposite
direction from R7-11 (it *preserves* count information in amplitude
rather than collapsing duplicates to one vote), so it is not the same
mechanism — but it occupies the signature. A pass on
duplicate-invariance would not distinguish R7-11 from the already
published observation that softmax throws multiplicity away, and a
rival-filler gain could equally be produced by reweighting the
denominator rather than by key–key inhibition.

### 2.6 Further neighbours (checked, not decisive)

- **Focal Attention**, Ram et al., arXiv:2511.06818 (10 Nov 2025):
  sharpens attention by controlling softmax temperature (fixed or
  learned), 17–82% relative gains on long-context tasks. The discovery
  claims sharpening "changes all logits equally and leaves the rivals'
  relative share untouched". That is stated too strongly — temperature
  scales logit *gaps*, so it does change relative shares whenever
  logits differ — but the substantive point survives: temperature is a
  global monotone rescaling and cannot implement a cluster-size-
  dependent penalty, and Park's theorem bounds even oracle
  temperature. Focal Attention is a legitimate baseline, not a kill.
  Its existence does, however, set the bar the candidate must clear:
  any rival-filler gain must exceed what a tuned temperature already
  delivers, and the test plan should say so explicitly.
- **Sigmoid attention**, Ramapuram et al., arXiv:2409.04431, ICLR 2025
  (Apple): replaces row-wise softmax with an element-wise sigmoid
  (bias −log n), removing the fixed-sum constraint entirely. A
  different published answer to the same competition problem, as the
  discovery says. It shows the "fixed-sum competition" diagnosis has
  already motivated a published architectural change.
- **Clustered Attention**, Vyas, Katharopoulos & Fleuret, NeurIPS
  2020: groups *queries* by similarity (LSH/K-means) and computes
  attention once per centroid — similarity-grouping inside attention
  since 2020, on the query side rather than the key side. Not a kill,
  but it weakens any claim that "grouping by similarity inside
  attention" is itself novel.
- **Compositional Attention**, Mittal et al., ICLR 2022
  (arXiv:2110.09419): adds a soft competition stage between query–key
  combinations and value pairings. A competition stage among
  candidates exists in published attention; it is about search/
  retrieval pairing, not key–key inhibition, so this is a weak
  neighbour — recorded for completeness.
- **R2-4 Exclusion Memory** (killed 47/100): stores rejected
  hypotheses as *negative keys* whose similarity suppresses attention
  scores. Different function (rejection memory, not rival
  consolidation) and different locus (a side memory, not the softmax
  logits), but it shows negative/suppressive key-similarity terms in
  attention were already proposed inside this brainstorm and killed
  as a locus change. R7-11 is the same *kind* of move applied to a
  different failure.
- **NoLiMa**, Modarressi et al., arXiv:2502.05167, ICML 2025: the
  second test dataset. NoLiMa needles require latent association with
  minimal literal overlap; R7-11's inhibition fires on *key
  similarity*, which is weakest exactly where NoLiMa is hardest (no
  literal overlap means low key similarity between needle and
  distractors). The NoLiMa arm of the test is therefore likely to
  show little or nothing, and a null there would not falsify the
  mechanism — it is a mismatched second dataset, not a confirming one.

## 3. The key question, answered

*Is softmax + key–key inhibition a new mechanism, or a variant of
Differential Attention's common-mode cancellation / a temperature
sharpening in disguise?*

It is **not** a temperature sharpening in disguise — that part of the
discovery's defence holds. Temperature is a global rescaling; it cannot
produce a penalty that depends on how many similar keys exist, and
Park's Theorem 4.1 proves even oracle temperature cannot beat the
count-correction threshold. If R7-11 passes its rival-filler test,
temperature cannot explain it.

It **is** a variant of Differential Attention's inhibitory-subtraction
family, with the subtraction gated by key–key similarity instead of by
a second query–key map. The differences are real but they are
differences of *which similarity gates the inhibition*, i.e. a locus
change of a published move — the same kind of change this brainstorm
has killed repeatedly (R2-3, R2-4, R2-5; synthesis §1 point 3). The
only element with no prior art is the specific gating variable
sim(k_i, k_j) · σ(z_j), and a new gating variable on a published
inhibitory operation is not a new mechanism. The candidate is best
described as: Differential Attention's subtraction + Park's
multiplicity correction, with the cluster inferred from the key–key
Gram matrix. That is a combination of two published moves, and the
brief states a combination is an automatic fail.

## 4. An independent problem in the formula itself

Separate from prior art, the formula has a sign problem that narrows
its regime to less than Liu et al.'s failure. The inhibition key i
receives is weighted by the *other* keys' σ(z_j), while the inhibition
it deals out is weighted by its own σ(z_i). Within a cluster of
mutually similar keys, the highest-logit member therefore inhibits its
neighbours most and is inhibited by them least: the mechanism is a
soft winner-take-all amplifier that concentrates the cluster's mass on
its maximum member. Two consequences:

1. **Single-rival case: it can hurt.** Liu et al.'s headline effect is
   a *single* rival statement multiplying loss 9–110×. With one
   rival, the evidence key and the rival key are mutually similar
   (same key, different value), so the evidence is inhibited by the
   rival too. The post-inhibition gap is
   z*' − z_r' = (z* − z_r) − λ·sim·(σ(z_r) − σ(z*)).
   If the evidence is already ahead pairwise (z* > z_r), the rival is
   inhibited more and the gap widens in the right direction. If the
   rival is ahead (z_r > z*, which is precisely the failing case the
   9–110× loss multiplier describes), the *evidence* is inhibited
   more and the gap widens in the wrong direction. R7-11 amplifies
   whichever of the pair is already winning; it does not correct
   toward the truth. Its designed regime is the multi-rival case
   where the evidence beats each rival individually but loses to
   their sum — a real sub-case, but narrower than the failure it
   claims to remove.
2. **Within-cluster extremes survive.** This is Park's point applied
   to R7-11 directly: a single rival with an extreme logit is barely
   inhibited (its neighbours' σ(z) are small) and actively suppresses
   its neighbours, so the cluster collapses onto the extreme member
   rather than onto a representative vote. The "counts as one
   competitor" claim holds only for near-equal rivals.

Either consequence is testable (single-rival slice; extreme-rival
slice), which is why falsifiability still scores well — but both point
the same way: the mechanism's gain, if any, is confined to the
near-equal multi-rival slice, and the test plan's headline threshold
(≥ 20 pp at 32K on rival filler) aggregates over slices where the
formula predicts opposite signs.

## 5. Scores, criterion by criterion

### (1) Mechanism novelty — 8 / 20

Credit: no paper found implements pairwise key–key similarity-gated,
σ(z_j)-weighted pre-softmax inhibition in LLM attention; the exact
formula is new, and the key–key Gram matrix as an inhibitory gate is
not the gate Differential Attention, SpiLiFormer or ISA uses.
Debit: every component is published — inhibitory subtraction inside
attention (DiffAttn 2024; SpiLiFormer Mar 2025, explicitly "lateral
inhibition"; ISA Jul 2026), multiplicity correction for correlated
distractors (Park Oct 2026), similarity grouping inside attention
(Clustered Attention 2020). The new part is one gating choice on a
published operation. A combination of published moves with a new gate
is not a new mechanism under this brainstorm's rules.

### (2) No prior art — 7 / 20

No exact hit on the formula. But Park (Oct 2026) is a near-direct hit
on the problem *and* the correction family, with a theorem bounding
that family and a strictly better published alternative; Differential
Attention (2024) is a direct hit on the inhibitory-subtraction
operation; SpiLiFormer (2025) is a direct hit on the "lateral
inhibition in attention" name and concept. Three independent papers
bracket the idea from three sides. The remaining gap — the specific
gating variable — is thin.

### (3) Trivial baseline cannot tie — 6 / 20

The test plan's baselines are weaker than the literature's. Park's
cluster-score averaging (average scores within a cluster before
exponentiation) is a published, trivially implementable baseline for
the same problem that theory says strictly beats R7-11's correction
family — and it is not in the test plan. Log-cluster-size subtraction
is another. Differential Attention is named but not operational: it is
a from-scratch architecture with learned λ and a learned second map,
so "beats Differential Attention" on a frozen Qwen2.5 inference-time
patch is apples-to-oranges unless a Diff-trained Qwen2.5 (or
published Diff numbers on the same probe, which do not exist) is the
comparator. Focal Attention / tuned temperature is a fair baseline and
R7-11 should beat it, but that is the weakest of the three named
baselines, not the strongest. A pass on the plan as written would not
show the mechanism beats the best known correction.

### (4) Testable on public data — 18 / 20

Strong. The Liu et al. probe is public (code and all 126,473
trial-level measurements released), NoLiMa is public, Qwen2.5-1.5B and
Qwen2.5-7B-Instruct are open weights, and the modification is
inference-time with no retraining. −2: the Liu probe as released has a
reported confound — in the competing-filler generation, keys were
drawn from 51 common nouns without excluding the queried key, so
roughly one filler in 51 restates the queried key with a different
value (i.e. the "competing" condition contains uncontrolled same-key
conflicts), and the repository's corrected single-rival arm (v4) is
reported as written but not run. The test needs a regenerated or
v4-protocol probe before the ≥ 20 pp threshold is meaningful; verify
against the repository rather than trusting the released numbers.
Also underspecified: the similarity metric sim(·,·), the λ selection
procedure (tuned on what split?), and which heads/layers the
modification applies to — all load-bearing for a 20 pp claim.

### (5) Falsifiable — 16 / 20

Sharp predictions: gain concentrated on trials with ≥ 1 rival, zero
on neutral filler; duplicate-invariance of the evidence; beating
Differential Attention on the rivals-similar-to-each-other slice; and
(added by this review) opposite signs on the single-rival-ahead vs
multi-rival slices (§4), which gives the test a way to kill the
mechanism even if the aggregate threshold passes. −4: the
"beats Differential Attention" clause is not operational as specified
(§5.3), so one of the two kill conditions cannot be evaluated without
redefining the comparator; and λ tuned on the test probe would make
the 20 pp threshold non-falsifiable in practice unless the tuning
split is fixed in advance.

## 6. What would change the verdict

The kill is not an exact-hit kill, so it is in principle reversible —
but only by experiment, not by rewording. Any one of these would force
a re-score:

1. **Beat Park's averaging baseline.** On the Liu probe, R7-11 beats
   cluster-score averaging (clusters inferred from the same key
   similarity R7-11 uses) by a clear margin on the rival slice. This
   would show the σ(z_j)-weighted form does something averaging
   cannot, defeating the Theorem 4.1/5.1 bound as applied to it.
   Merely beating temperature or standard softmax would not suffice.
2. **Show Differential Attention cannot represent the case.**
   A trained Diff model (or a proof) showing its learned second map
   cannot pick up a rival cluster that is similar to itself but
   distinct from the background, while R7-11 fixes exactly that slice.
   An assertion that the second map "does not fire" is not evidence.
3. **A better retrieval threshold.** A theoretical result that the
   K Kᵀ-gated form achieves a retrieval threshold better than Park's
   √(2ρα₁) averaging bound, or an empirical single-rival-ahead slice
   where R7-11 *improves* accuracy — which §4 predicts it cannot.
   Either would show the mechanism is more than a WTA amplifier.
4. **A decisive dissociation no baseline can produce.** E.g. the
   duplicate-invariance causal test (duplicating the evidence token
   leaves the answer unchanged while duplicating a rival does not
   change the rival cluster's total mass) *combined* with a
   demonstration that MAA, score-averaging and count correction all
   fail that test. One dissociation against weak baselines is not
   enough; it must survive the strong baselines.

Absent one of these, rewording the mechanism (different sim, different
σ, a learned λ, applying it per-head vs per-layer) is a parameter
change, not a new mechanism, and does not change the verdict.

## 7. Test plan with kill threshold (as specified, with reviewer amendments)

**Datasets.** Liu et al. key–value retrieval probe (neutral vs rival
filler, 512–32K tokens), regenerated under the v4 protocol with a
controlled single-rival arm and the queried key excluded from filler
keys (verify the confound in §5.4 against the repository first);
NoLiMa one-hop + two-hop (250–32K) as a secondary arm, with the
expectation recorded in advance that R7-11 should show little there
(low key similarity in NoLiMa needles).

**Models.** Qwen2.5-1.5B and Qwen2.5-7B-Instruct, frozen, inference-time
attention modification only. Fix in advance: sim(·,·) (cosine),
λ selection (tuned on a held-out split of the probe, not the test
split), and the heads/layers modified (all retrieval heads, or a
stated subset — not chosen post hoc per trial).

**Baselines (amended).** Standard softmax; Focal Attention /
temperature tuned per length (the temperature baseline must be tuned,
not run at τ = 1, or the comparison is meaningless); Differential
Attention — *either* a Diff-trained model on the same probe *or* the
clause dropped and replaced by Park's cluster-score averaging with
clusters inferred from key similarity; log-cluster-size subtraction;
Mass-Aware Attention (denominator variant) for the
duplicate-invariance arm.

**Slices (amended — the aggregate hides the sign).** Report
separately: neutral filler; single rival, evidence ahead pairwise;
single rival, rival ahead pairwise; multi-rival near-equal; multi-rival
with one extreme rival; duplicate-evidence; duplicate-rival.

**Kill threshold.** KILL unless **all** of: (a) rival-filler accuracy
rises ≥ 20 pp at 32K with ≤ 2 pp change on neutral-filler trials;
(b) it beats Differential Attention (or its replacement comparator)
*and* Park's score-averaging baseline on the rivals-similar-to-each-
other slice; (c) the single-rival-ahead slice does not degrade
(§4 predicts it will — a degradation there kills the mechanism even
if (a) passes, because it shows the formula amplifies the leader
rather than correcting toward the truth); (d) duplicate-invariance
holds for the evidence. Any pass that fails (b) or (c) is a pass on a
weak baseline set, not a pass of the mechanism.

## 8. Confusion check against rounds 1–6 and the synthesis

R7-11 is not a re-proposal of any killed candidate. The nearest
in-brainstorm neighbours are R2-4 Exclusion Memory (negative keys
suppress attention to similar content — different function and locus,
killed 47/100 as a locus change) and R2-5 Citation-Gated Attention
(masking, killed 52/100); R7-11 does not reuse either. It does not
touch the synthesis's Persistent Confidence Channel (killed 43/100,
direct prior art) or any round-3/round-4 candidate. The kill here
comes from the external literature (2024–2026 attention papers),
not from an internal duplicate. Note for the record: the synthesis
(§1 point 3) already warned that this brainstorm kills locus changes,
and R7-11 is exactly that pattern one level up — the inhibitory gate
moved from query–key space to key–key space.

## 9. Bottom line

The diagnosis is excellent and the test is sharp, which is why this
scores 55 — the highest of the "recombination, not a mechanism" kills,
just below C3's 58. But the mechanism is Differential Attention's
inhibitory subtraction gated by key–key similarity, applied to a
multiplicity problem whose correction family Park formalised and
bounded six weeks before this round, with a strictly better published
correction the test plan omits. The one new element is a gating
variable, and the formula's own algebra shows it amplifies the
pairwise leader rather than correcting toward the truth in Liu et al.'s
headline single-rival case. **KILL. Do not implement, reword, or
re-propose Rival-Key Lateral Inhibition.**

## References

- Ye, Dong, Xia, Sun, Zhu, Huang & Wei, "Differential Transformer",
  arXiv:2410.05258, 7 Oct 2024; ICLR 2025 (oral).
- Ram, Xia & Soatto, "Learning to Focus: Focal Attention for Selective
  and Scalable Transformers", arXiv:2511.06818, 10 Nov 2025.
- Zheng, Huang, Yu, Zhu, Tang, Yu & Jin, "SpiLiFormer: Enhancing
  Spiking Transformers with Lateral Inhibition", arXiv:2503.15986,
  20 Mar 2025; ICCV 2025.
- van der Wal, Strisciuglio & Azzopardi, "Inhibited Self-Attention:
  Sharpening Focus in Vision Transformers", arXiv:2607.12881,
  14 Jul 2026.
- Park, "Beyond Deduplication: Sharp Retrieval Limits for Attention
  with Correlated Distractors", arXiv:2610.34682, 26 Oct 2026.
- Yu & Ha, "What Softmax Throws Away: Mass-Aware Attention for
  Evidence Accumulation", arXiv:2607.22781, 24 Jul 2026.
- Ramapuram et al., "Theory, Analysis, and Best Practices for Sigmoid
  Self-Attention", arXiv:2409.04431, ICLR 2025 (Apple).
- Liu, "Length Is Cheap, Competition Is Not: Attention Predicts
  Context Rot in Retrieval", arXiv:2611.04169, 3 Nov 2026.
- Modarressi et al., "NoLiMa: Long-Context Evaluation Beyond Literal
  Matching", arXiv:2502.05167, ICML 2025.
- Vyas, Katharopoulos & Fleuret, "Fast Transformers with Clustered
  Attention", NeurIPS 2020.
- Mittal et al., "Compositional Attention: Disentangling Search and
  Retrieval", ICLR 2022 (arXiv:2110.09419).

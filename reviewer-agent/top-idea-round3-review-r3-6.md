# Adversarial review — round 3 candidate: MDL Chain Selection (R3-6)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-6 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-6;
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10);
`discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
Channel 43/100 KILL, plus four further killed attempts).
Prior-art search: web/arXiv, 2026-12-01, ten distinct queries —
(1) minimum description length + chain-of-thought selection;
(2) self-consistency alternatives / confidence-weighted majority vote;
(3) shortest reasoning chain selection / length bias, GSM8K;
(4) Kolmogorov complexity / MDL decoding, language models;
(5) MIDGARD MDL-guided aggregation of reasoning;
(6) best-of-N selection / length-normalised log-probability;
(7) DeepConf confidence-weighted self-consistency / trace logprob;
(8) "minimum description length" decoding, arXiv;
(9) locally typical sampling (Meister et al. 2022);
(10) "Bridging Kolmogorov Complexity and Deep Learning" (ICLR 2026).
This is a real literature search, not a re-read of the discovery
agent's quick check — which, to its credit, named the hard question
itself (shortest-chain may tie it; L(answer|chain) is just
confidence) and ranked the candidate 6th of 8 for that reason.

## Verdict: KILL — 44 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 4 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 14 |
| **Total** | | **44 / 100** |

Pass requires ≥ 80. This is not close. It sits below every round-1/2
top score (best C3 58, R2-2 54) and below R3-1's 50, in the same band
as the synthesis kill (43). The failure is not that a same-name paper
exists. It is worse: the candidate's defining formula, written out,
*is* textbook maximum-likelihood sequence selection, and its two
terms are each, separately, an already-published selector.

## What R3-6 actually is

Sample N = 16 reasoning chains from frozen Qwen2.5-7B-Instruct on
GSM8K + MATH-500. Score each chain c with answer a by the two-part
code length

    score(c, a) = L(c) + L(a | c),

both measured in bits as the model's own −log p, and return the
answer of the minimum-total-description chain — instead of the
majority-vote answer. Baselines named in the discovery file:
self-consistency majority vote and shortest-chain selection.

## The decisive argument: the formula collapses, twice

### Collapse 1 — MDL selection is maximum joint log-probability

By definition of the code the candidate itself specifies:

    L(c) + L(a | c) = −log p(c | q) − log p(a | q, c)
                    = −log p(c, a | q).

So "return the answer of the minimum-total-description chain" is
exactly "return the answer of the chain maximising the joint
probability p(chain, answer | question)". That is MAP / maximum-
likelihood sequence selection — the oldest decoding rule in the
field. Greedy decoding approximates it; beam search approximates
it; best-of-N ranked by sequence log-probability *is* it. The
candidate does not add a principle on top of likelihood
maximisation; it renames likelihood maximisation "MDL". Rissanen's
two-part code (Rissanen 1978) requires a hypothesis code that is
independent of the data it encodes; here the "code" is the same
model that generated the chains, so there is no hypothesis being
described and no compression being measured — the model assigning
high probability to fluent, common reasoning is being re-read as
that reasoning being "simple". A short fluent wrong chain beats a
long correct chain under this score by construction, because
fluency, not correctness, is what −log p rewards.

### Collapse 2 — the two terms are the two existing selectors

The sum separates into two legs, each independently published as
a chain/answer selector:

- **L(c) — the shortest-chain / highest-likelihood leg.** Each
  token contributes a positive −log p term, typically ~0.5–2 nats,
  so L(c) grows near-linearly with chain length. A chain of
  50–200 tokens carries tens to hundreds of bits here, while the
  answer (usually 1–3 tokens, a number) carries a few bits in the
  second term. The second term is therefore swamped: selection is
  ~95%+ the chain term, i.e. short-and-fluent-chain selection with
  a per-token surprisal weighting. Shortest-chain selection is the
  candidate's own named baseline, and shortest-*correct* selection
  is already an established criterion — "Towards Thinking-Optimal
  Scaling of Test-Time Compute for LLM Reasoning" (NeurIPS 2025,
  TOPS) trains on the shortest correct response per problem and
  shows longer CoT hurts on GSM8K/MATH-500. Length-normalised
  log-probability (the standard fix for exactly this length bias,
  since GNMT, Wu et al. 2016) is the textbook baseline the
  candidate as specified does not even include.
- **L(a | c) — the confidence leg.** −log p(answer | chain) is
  the model's confidence in the answer given the chain, in bits.
  Confidence-weighted selection over sampled chains is a crowded,
  published family: Confidence-Informed Self-Consistency (CISC,
  Taubenfeld et al., arXiv:2502.06233, Feb 2025, ACL 2025
  Findings) does weighted majority vote by confidence scores and
  beats self-consistency while cutting the required sample count
  by >40%; DeepConf (Fu et al., arXiv:2508.15260, Aug 2025)
  derives trace confidence from token log-probabilities and uses
  it for confidence-weighted majority voting and filtering;
  Agrawal et al. (arXiv:2510.02377, Oct 2025) select the best
  answer from Best-of-N by a calibrated log-likelihood score and
  report +4% on GSM8K. The Persistent Confidence Channel
  synthesis (43/100 KILL) already established that confidence
  reuse is a published family at every locus.

So the candidate is, arithmetically, shortest-chain × confidence.
That is a combination of two existing selectors, with no new
interaction term: the sum in log-space is the product in
probability space, and neither term does anything the other does
not already do alone. Under the brief a combination is an
automatic fail; this review reaches KILL on the scores alone
without needing to invoke that rule, but the combination
characterisation is correct and is recorded.

### Collapse 3 — it discards the information majority vote uses

Self-consistency works because it approximates the marginal
p(a | q) = Σ_c p(c, a | q): many chains converging on one answer
is evidence for that answer. MDL selection picks the single
largest term of that sum and ignores the rest. If 15 of 16 chains
say A with moderate probability and one chain says B with
slightly higher joint probability, MDL picks B. The candidate is
therefore not a refinement of majority vote but a strictly
less-informed estimator of the same quantity — a single-mode
approximation where the baseline is a (crude) marginalisation.
Its distinct prediction (it wins where the majority is reached by
long meandering chains) is precisely the slice where it is most
likely to lose to the marginal: a correct answer reached by many
independent medium-length chains is the signature self-consistency
exploits, and MDL throws it away.

### The degenerate chain

The score actively rewards answer-leaking chains. A chain that
asserts the answer without deriving it — "The answer is 42, so
the answer is 42" — has tiny L(c) and L(a | c) ≈ 0, and so beats
any genuine derivation. The filler-lengthening causal test the
discovery file proposes (lengthen a chain with filler, selection
should flip away) is passed by *any* length penalty, including
the trivial shortest-chain baseline; it does not distinguish MDL
from its own baseline. Conversely, a correct chain that must be
long because the problem is genuinely multi-step is penalised
for the work it had to do — the same length bias the field
corrects with length normalisation, which the candidate omits.

## Closest prior art

1. **MIDGARD — Nair & Wang, "MIDGARD: Self-Consistency Using
   Minimum Description Length for Structured Commonsense
   Reasoning", arXiv:2405.05189, May 2024 (ACL 2024).** The
   closest headline hit, and the one the discovery quick check
   missed. It is MDL applied to self-consistency aggregation:
   sample multiple reasoning outputs from an LLM, aggregate them
   by minimising an MDL-based description length, explicitly as an
   alternative to majority vote. Differences, stated honestly:
   MIDGARD aggregates *graphs* (nodes/edges) rather than selecting
   a single *chain*, and its description length is an edit cost
   (bits to transform a hypothesis graph into a sampled graph,
   with a λ parameter for add-vs-delete costs), not the two-part
   −log p code. That is a difference of object and of code — but
   it is a locus/object change of exactly the kind this
   brainstorm's reviewers have repeatedly killed as a port, not a
   primitive (R2-3 probe→causal use, R2-4 text→attention geometry,
   R2-5 soft steering→hard mask). The headline claim — "MDL
   replaces majority vote over sampled LLM reasoning" — was
   published in 2024. R3-6 cannot claim it in 2026.
2. **CISC — Taubenfeld et al., arXiv:2502.06233, Feb 2025.**
   Confidence-weighted majority vote over sampled reasoning
   paths; covers the L(a | c) leg and the "instead of majority
   vote" framing.
3. **DeepConf — Fu et al., arXiv:2508.15260, Aug 2025.**
   Token-logprob trace confidence → weighted majority vote /
   filtering; covers both legs in their logprob form (trace
   confidence is a sum of −log p over the chain).
4. **Agrawal et al., arXiv:2510.02377, Oct 2025.** Calibrated
   log-likelihood selection over Best-of-N, GSM8K/MMLU/ARC;
   covers "select the best sampled answer by the model's own
   likelihood" directly.
5. **Self-consistency — Wang et al., arXiv:2203.11171, 2022.**
   The baseline being replaced; majority vote over sampled chains.
6. **TOPS — "Towards Thinking-Optimal Scaling of Test-Time
   Compute for LLM Reasoning", NeurIPS 2025.** Shortest-correct
   chain selection; covers the L(c) leg and shows length alone
   carries signal.
7. **Recursive Concept Evolution, arXiv:2602.15725, 2026.**
   MDL criterion to select concept subspaces (named honestly in
   the discovery file). Different object (subspaces, not chains),
   but it shows MDL-as-a-selection-criterion inside LLM inference
   is itself a live, published construction in 2026.
8. **Shaw et al., "Bridging Kolmogorov Complexity and Deep
   Learning", arXiv:2509.22445, ICLR 2026.** MDL / asymptotically
   optimal description-length objectives for Transformers.
   Different locus (training objectives, not decoding-time
   selection) — a genuine difference, but it occupies the
   "MDL + transformers" principle and shows the principle's
   translation to LLMs is published theory, not an open gap.
9. **Meister et al., "Locally Typical Sampling",
   arXiv:2202.00666, 2022 (TACL 2023).** Information-theoretic
   decoding rule (per-token surprisal near conditional entropy).
   Different rule from MDL selection, but it establishes that
   information-theoretic scoring of generated strings is a
   2022-era decoding idea, not a new axis.
10. **"Effective Reasoning Chains Reduce Intrinsic
    Dimensionality", arXiv:2602.09276, 2026.** MDL / intrinsic-
    dimensionality framing of *why* effective CoT chains work,
    validated on GSM8K — the MDL explanation of CoT effectiveness
    is itself published.

No paper with the *identical* formula — two-part −log p chain
selection on GSM8K/MATH-500 with Qwen2.5-7B, N = 16 — was found
in ten searches, and that narrow absence is the only thing
keeping criterion (2) above zero. It is not a novelty claim: the
formula is the sum of two published selectors, and the MDL
headline is MIDGARD's from 2024.

## Relation to killed ideas (not a re-proposal)

R3-6 is not C1–C9, R2-1–R2-10, or the Persistent Confidence
Channel in another form, and this review does not kill it for
being one. The neighbours worth naming: C3 Lookback Repair
(58/100 KILL) also re-scores by joint likelihood
P(t, t+1 | prefix) — R3-6 is the whole-chain version of the same
MAP idea, which is further evidence the likelihood-selection
family is crowded rather than a distinct kill. The Persistent
Confidence Channel (43/100 KILL) feeds confidence *forward as
an input*; R3-6 uses confidence *as a selection weight* — a
different locus, but the same published confidence-reuse family
(CISC/DeepConf) covers both. R3-6's failure mode is its own:
relabelling, not re-proposal.

## Per-criterion scores

| # | Criterion | Score | Reason |
|---|-----------|-------|--------|
| 1 | Mechanism novelty | 4/20 | The mechanism, written out, is argmax p(chain, answer | q) — MAP sequence selection. The "MDL" label adds no computation beyond the two −log p terms, and each term is a known selector. The only novelty is the name Rissanen gives to a likelihood sum. |
| 2 | No prior art | 5/20 | No identical-formula paper found in 10 searches — but MIDGARD (2024) is MDL + self-consistency aggregation, CISC/DeepConf cover confidence-weighted selection, Agrawal et al. cover log-likelihood Best-of-N selection, and TOPS covers shortest-chain selection. The principle and both legs are published; only the exact pairing of code and object is unclaimed. |
| 3 | Trivial baseline cannot tie | 3/20 | Two trivial baselines tie or beat it by construction: (a) shortest-chain selection — the chain term dominates the total, so MDL ≈ shortest chain on most items; (b) max joint log-probability / beam search — algebraically identical to MDL selection, so it ties on 100% of items. Any win over majority vote is attributable to one of these, not to MDL. |
| 4 | Testable on public data | 18/20 | GSM8K (1,319 test) + MATH-500, Qwen2.5-7B-Instruct frozen, N = 16, baselines named. −2 because the specification leaves the sampling parameters (temperature/top-p/seed) and the answer-span definition for L(a | c) unstated — if the answer tokens are already inside the chain, the second term double-counts or vanishes, and the score changes meaning. |
| 5 | Falsifiable | 14/20 | The crossover predictions are sharp (gain vanishes when chain lengths are similar; filler lengthening flips selection). −6 because a pass would not falsify anything about MDL specifically: any observed win is equally explained by shortest-chain or confidence-weighted selection, so the experiment cannot attribute a win to the claimed mechanism. |

**Total: 44/100 — KILL.**

## What would change the verdict

The verdict would change only if the candidate stopped being a
relabelled likelihood sum. Any one of these would be a genuinely
different claim (none is in the candidate as specified):

- **A code that is not the model's own −log p.** Score chains
  under an independent, fixed universal code (e.g. a separate
  compressor, or a code over *proof steps* / symbolic
  derivations rather than tokens), so L(chain) measures something
  the sampling distribution does not already encode. Then
  minimising description length is not maximising sampling
  probability, and the MAP collapse (Collapse 1) fails.
- **A demonstrated interaction, not a sum.** Show, on a
  pre-registered disagreement slice (items where MDL's answer
  differs from *both* the shortest-chain answer *and* the
  confidence-weighted-vote answer), that MDL beats both single-leg
  selectors by a margin neither explains — i.e. the two terms
  carry independent, complementary signal. As specified, the
  second term is swamped by the first, so no such interaction is
  even measurable.
- **Length-normalised two-part code with a principled
  normaliser.** If the claim were "per-token description length
  of the chain plus per-token description length of the answer",
  the length bias would at least be addressed — but that is a
  different formula, and length-normalised logprob selection is
  itself textbook, so this alone would not reach 80.

Rewording "shortest × confident" as "minimum description length"
does not change the verdict. Adding a λ weight between the two
terms does not either — that is a hyperparameter on a combination,
and tuning it is not a mechanism.

## Test plan (concrete, pre-registered — would confirm the kill)

- **Model:** Qwen2.5-7B-Instruct, frozen, weights as released.
  **Datasets:** GSM8K test (1,319 problems) + MATH-500 (500).
  **Sampling:** N = 16 chains per problem, temperature 0.7,
  top-p 0.95, fixed seed (record it; the discovery file does not
  specify sampling parameters, so fix them before running).
  **Answer extraction:** final numeric answer per dataset
  convention; define L(a | c) as the −log p of the answer tokens
  scored *after* the chain, with the chain excluding the answer
  span (state this explicitly, or the second term is undefined).
- **Methods to run on the identical 16 chains per problem:**
  (a) MDL selection as specified; (b) self-consistency majority
  vote; (c) shortest-chain selection; (d) max joint logprob
  selection (identity check — must agree with (a) on 100% of
  items, by the algebra above; if it does not, the implementation
  is wrong); (e) length-normalised logprob selection
  (mean −log p per token); (f) confidence-weighted majority vote
  (CISC/DeepConf mean-logprob weights); (g) greedy decoding.
- **Report, per dataset:** exact-match accuracy for (a)–(g);
  agreement rates MDL-vs-shortest, MDL-vs-confidence-vote,
  MDL-vs-majority; accuracy on the disagreement subsets (items
  where MDL's answer ≠ shortest-chain's answer, and where MDL's
  ≠ confidence-vote's); mean chain length and mean L(a | c) share
  of the total score (to test the swamping claim); and the
  filler causal test — append neutral filler sentences to the
  MDL-winning chain and check selection flips (expected: yes,
  which shortest-chain also predicts).
- **Pre-registered kill threshold (all must hold, or the idea
  stays killed):** MDL beats the *best* of baselines (b), (c),
  (e), (f) by ≥ +2.0 pp exact-match on GSM8K **and** ≥ +2.0 pp
  on MATH-500, **and** beats shortest-chain alone by ≥ +1.5 pp
  on each dataset, **and** wins on the disagreement subset
  against both single-leg selectors. If MDL merely ties
  shortest-chain or max-logprob (the expected outcome), or beats
  majority vote only on items where shortest-chain also beats it,
  the kill stands and no further variant (λ weighting,
  renormalisation) is pursued without a new mechanism.
- **Cost note:** scoring is one teacher-forced forward pass per
  chain for the logprobs (chains already generated); no training.
  The whole test is a few GPU-hours at most. Its cheapness is
  not a point in the idea's favour — it is a point in favour of
  running it once, watching it tie its own baseline, and stopping.

## Caveats

- Ten web/arXiv searches (2026-12-01) are a literature search,
  not an exhaustive review. A paper with the identical two-part
  formula on a different dataset could exist and was not found;
  finding one would lower criterion (2) further, not raise it.
- The TOPS and "Effective Reasoning Chains" citations are as
  returned by search (NeurIPS 2025; arXiv:2602.09276); the
  MIDGARD, CISC, DeepConf, Agrawal et al., RCE, Shaw et al. and
  Meister et al. arXiv IDs are as returned by search and are the
  load-bearing citations. The MAP-collapse argument does not
  depend on any of them — it follows from the candidate's own
  definition.
- No experiment was run. The verdict is a prior-art and
  first-principles kill, on the same standard as the round-1/2
  reviews. The test plan above is specified so that, if anyone
  runs it, the kill is checkable in one run.

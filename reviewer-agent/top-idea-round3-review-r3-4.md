# Adversarial review — round 3 candidate: Rational-Inattention Attention (R3-4)

Date: 2026-12-01
Agent: reviewer-agent (round 3)
Scope: R3-4 ONLY. Sources reviewed:
`discovery-agent/candidates-round3.md`, section R3-4 (including its DROPPED
list, esp. D12);
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10);
`discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
Channel 43/100 KILL and four further killed attempts);
`reviewer-agent/top-idea-round3-review.md` (R3-1, 50/100 KILL),
`reviewer-agent/top-idea-round3-review-r2.md` (R3-2, 43/100 KILL) and
`reviewer-agent/top-idea-round3-review-r3.md` (R3-3, 42/100 KILL) — same
rubric, same standard.
Prior-art search: web/arXiv, 2026-12-01, eleven distinct queries —
rational inattention + transformer attention / Sims; entmax/sparsemax vs
softmax equivalence; information bottleneck attention / MI penalty;
softmax as entropy-regularised optimisation; Matějka–McKay logit in
neural nets; Adaptively Sparse Transformers / learned per-head sparsity;
InfoBERT; MI-priced / priced attention / learned per-head temperature;
"rational inattention" + LLM attention (arXiv 2024–2026); Litman
entropic-optimal-transport attention; entmax/sparsemax arXiv IDs.
This is a real literature search, not a re-read of the discovery agent's
quick check — which, to its credit, named entmax/sparsemax and InfoBERT
honestly, flagged the collapse question itself, claimed no score, and
ranked R3-4 fourth *because* of that question. The quick check
understated the problem: the collapse is not a risk, it is a theorem,
and it has been published as such — twice over, once in economics
(2015) and once for attention itself (2025).

## Verdict: KILL — 35 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 2 |
| 2 | No prior art | 2 |
| 3 | Cannot be done by a trivial baseline | 2 |
| 4 | Testable on public data | 17 |
| 5 | Falsifiable | 12 |
| **Total** | | **35 / 100** |

Pass requires ≥ 80. This is not close. It is the lowest score of round 3
so far (R3-1 50, R3-2 43, R3-3 42) and sits with the bottom of round 2
(R2-9 36, R2-8 40). Where R3-1 was killed by a cross-domain port and
R3-2/R3-3 by near neighbours, R3-4 is killed by an identity: the
mechanism it proposes, written down exactly as specified, *is*
softmax attention with a temperature and a prior. There is no
neighbour to argue about — the candidate and the baseline are the
same function.

## What R3-4 actually is

Each attention head chooses its attention distribution as the
rational-inattention solution (Sims 2003; Matějka & McKay 2015):
maximise the expected utility of the attended representation minus λ
times the Shannon mutual information between the context and the
attended subset, with λ a learned per-head price of attention. Test:
LongBench + GSM8K, Qwen2.5-1.5B trained from scratch vs softmax /
entmax at matched sparsity. The claimed novelty is that attention
stops being "free softmax(QK^T)" and becomes a priced resource, with
λ (not a temperature or a top-k) as the knob trading accuracy
against information, and with a distinct error structure (graded,
state-dependent errors, largest where two states are hardest to
distinguish) that a temperature/top-k baseline at matched sparsity
should not show.

## The decisive argument: the collapse is a mathematical identity

Write the rational-inattention problem exactly as the candidate
specifies it. An agent chooses a stochastic choice rule p(a|s) over
actions a given state s to maximise expected utility minus λ times
the Shannon mutual information between state and action:

    max_p  E[u(a,s)] − λ · I(S; A).

Matějka & McKay (2015) solved this. The optimal choice rule is the
generalised multinomial logit:

    p(a|s) ∝ p(a) · exp(u(a,s) / λ),

where p(a) is the agent's prior (the unconditional choice
probability). That is the whole content of the Shannon-cost RI
solution: a logit in utility, scaled by the price of information,
times a prior.

Now map it onto attention, exactly as the candidate's own
one-sentence mechanism requires. Actions = tokens j to attend to.
State = the query / context. Utility u(a,s) = the query–key score
q_i · k_j. Prior p(a) = the marginal attention a token receives.
The RI-optimal attention distribution is therefore:

    p(j|i) ∝ π_j · exp(q_i · k_j / λ).

Standard scaled dot-product attention is:

    p(j|i) ∝ exp(q_i · k_j / √d_k).

That is the RI solution with a uniform prior (π_j = 1/n) and λ = √d_k.
The "learned per-head price of attention" λ is a learned per-head
temperature. The "prior" is a learned per-key bias added to the
logits. Neither is new, and neither changes the function class:
softmax with a learned temperature and a learned bias *is* the
rational-inattention solution, not an approximation to it.

This is not an analogy the reviewer is drawing. It is published,
twice, in both directions:

- **Matějka & McKay (2015)** prove the logit form is the solution to
  the Shannon-cost RI problem. The candidate's mechanism *is* that
  solution, with the attention scores substituted for utility.
- **Litman (arXiv:2508.08369, Aug 2025)**, "Scaled-Dot-Product
  Attention as One-Sided Entropic Optimal Transport", proves the
  attention forward pass is the *exact* solution to
  min_p Σ_j p_j c_j − ε·H(p) — maximise similarity minus an entropy
  price, with c_j = −⟨q, k_j⟩. That objective is the RI objective
  with the entropy form of the information cost, and its unique
  solution is softmax with temperature ε. The paper states the point
  explicitly: SDPA "solves a well defined variational problem in its
  forward pass". The optimisation R3-4 proposes to install *is*
  already the forward pass.

So the candidate's central claim — "attention stops being free
softmax(QK^T) and becomes a priced resource" — is false as stated.
Softmax attention already is the priced-resource solution; the
price is √d_k, and it has been there since 2017. Renaming √d_k to λ
and calling it "the price of attention" does not price anything new.

## The two escape hatches, and why both are closed

**Escape hatch 1: "The RI cost is mutual information I(context;
attended subset), not the entropy H(p) of the distribution — that
is a different cost."** Strictly, yes: I(S;A) = E[KL(p(a|s) ||
p(a))], a KL to the *marginal*, not an entropy. But this does not
save the mechanism, for two reasons. First, the *forward map* —
the distribution the head actually computes — is still the
Matějka–McKay logit above; the KL-to-marginal form is exactly what
produces the prior factor π_j in it. The cost's strict form changes
the solution only by introducing the prior, which is a bias term.
Second, pricing information as a KL to a prior / marginal is the
variational information bottleneck, and it is published *on
attention itself*: "Transformers as Communication Systems:
Controlling Information Flow with Bottlenecks" (OpenReview) inserts
a variational information bottleneck after every attention head,
with a β-scaled KL penalty on the attention-mediated write to the
residual stream — an explicit, per-head, learned information price
on attention. InfoBERT (arXiv:2010.02329, ICLR 2021) is the same
construction on representations. So whichever of the two cost forms
the candidate means — entropy or KL-to-marginal — the published
literature already contains it, on attention, with a per-head price.

**Escape hatch 2: "The cost is on the attended *subset* — a
discrete choice of which tokens to attend — not on a soft
distribution."** A hard subset choice under an information price is
hard / top-k attention, which is published many times over (and is
the candidate's own named baseline). And a rate–distortion framing
of subset selection under a price was already considered and dropped
in this same round (D8, rate–distortion KV-cache eviction, C5
family). There is no third reading: the cost is either on a soft
distribution (→ softmax, identity) or on a hard subset (→ top-k,
published).

## Closest prior art

| # | Work | Why it kills or brackets R3-4 |
|---|------|-------------------------------|
| 1 | **Matějka & McKay, AER 2015** — "Rational Inattention to Discrete Choices". Shannon MI cost ⇒ optimal choice rule is the generalised multinomial logit p(a\|s) ∝ p(a)·exp(u/λ). | The candidate's mechanism, solved. With u = q·k this *is* softmax attention with a prior. The mechanism is the baseline's closed form, not a new primitive. |
| 2 | **Litman, arXiv:2508.08369 (Aug 2025)** — "Scaled-Dot-Product Attention as One-Sided Entropic Optimal Transport". | Proves the SDPA forward pass is the exact solution to min Σ p_j c_j − ε·H(p): maximise similarity minus an entropy price. The RI optimisation is already the forward pass. The paper's stated contribution is that it "does not propose a new mechanism" — it shows the existing one already solves the priced problem. |
| 3 | **Pattanayak & Krishnamurthy, arXiv:2102.04594 (2021)** — "Rationally Inattentive Utility Maximization Explains Deep Image Classification". | Proves deep neural networks satisfy the necessary and sufficient conditions for rationally inattentive Bayesian utility maximisation — i.e. deep nets *are* RI maximisers. The RI equivalence to neural computation is published, 2021, with the utility/information-cost reconstruction made explicit. |
| 4 | **Nguyen & Zhu, arXiv:2606.29081 (Jun 2026)** — "Divergence-based Safety Measure for LLMs via Rational Inattention". | Takes "the equivalence between transformer attention used in LLMs and rational inattention" as a *premise* for a safety measure, applied to GPT-2 / GPT-Neo. The equivalence R3-4 would establish is already assumed by published LLM work. |
| 5 | **Correia, Niculae & Martins, EMNLP 2019, arXiv:1909.00015** — "Adaptively Sparse Transformers". | Replaces softmax with α-entmax and *learns the α parameter per attention head* — a learned per-head price of attention, letting each head choose between focused and spread-out behaviour. This is R3-4's "λ a learned per-head price of attention", published in 2019, in the family that contains softmax as its α = 1 endpoint. |
| 6 | **Peters, Niculae & Martins, ACL 2019, arXiv:1905.05702** (α-entmax); **Martins & Astudillo, ICML 2016, arXiv:1602.02068** (sparsemax); Blondel, Martins & Niculae, JMLR 2020. | Attention as the solution to a regularised optimisation, argmax_p ⟨p,s⟩ + H_α(p). At α = 1 (Shannon entropy) this is softmax. The "regularised optimisation" framing and the whole family are published; R3-4's Shannon-cost instance is the α = 1 endpoint of that family. |
| 7 | **Wang et al., arXiv:2010.02329, ICLR 2021** — InfoBERT. | MI-based regularisers on representations: an information-bottleneck penalty suppressing noisy MI between input and representation. The MI-priced representation is published; R3-4's own quick check named it. (Also round-3 D12: information-bottleneck attention was dropped as published on this basis.) |
| 8 | **"Transformers as Communication Systems: Controlling Information Flow with Bottlenecks" (OpenReview)**. | Variational information bottleneck after *every attention head*, β-scaled KL penalty on the attention-mediated write — a per-head information price on attention, trained end to end. The strict KL-to-marginal reading of the RI cost, implemented on attention. |
| 9 | **Zhao & Abdi, ACL SRW 2026** — "Interpretability of LLM Classifiers via the Rational Inattention Theory". | RI theory applied to LLM classifiers, estimating information-cost parameters from LLM behaviour. RI + LLMs as a modelling framework is published. |
| 10 | **Kim, arXiv:2602.08216 (2026)** — "Entropy-Generated Attention Beyond Softmax and Entmax". | Derives attention operators from generalised entropies; "the Shannon sector recovers scaled dot-product Softmax". Confirms that changing the entropy within this family either recovers softmax or is a rescaling — the space R3-4 would innovate in is mapped, and its Shannon point is softmax. |
| 11 | **"Reasoning as Compression", arXiv:2603.08462** — conditional information bottleneck objective for CoT, β weight trading reward against compression. | A further MI-priced objective on LLM computation with a learned price β, published 2026. |

Note what is *absent*: no paper was found that builds an LLM
attention head *named* "rational inattention". That absence is
worthless here, because the equivalence results (#1–#4) make the
naming irrelevant — the thing the name denotes is already the
architecture. This is the round-3 failure mode the discovery file
warned about in advance ("the principle's math, once written down
for tokens, *is* something LLMs already do"), in its purest form:
not a port, not a near neighbour, an identity.

## Per-criterion scoring

**(1) Mechanism novelty — 2/20.** There is no new mechanism. The
RI solution with a Shannon cost is softmax with a prior; the
learned per-head λ is a learned temperature; the prior is a bias.
The only element with no exact published instance is the *framing*
— presenting softmax attention as the solution to an RI problem —
and a framing is not a mechanism. 2 points, not 0, because the
candidate at least states the optimisation cleanly enough that the
collapse is checkable, and because the strict KL-to-marginal
regulariser variant (escape hatch 1) is a distinguishable *loss*,
even though that loss is the VIB family. Nothing in the mechanism
is a new primitive, and it is not a combination either — it is a
relabelling, which fails the brief's "one new mechanism" requirement
more directly than a combination would.

**(2) No prior art — 2/20.** The prior art is not one near
neighbour but a chain spanning 2015–2026 that closes every
reading: the solution form (Matějka & McKay 2015), the equivalence
to neural nets (Pattanayak & Krishnamurthy 2021), the exact
forward-pass result for attention (Litman 2025), the use of the
equivalence as a premise in LLM work (Nguyen & Zhu 2026; Zhao &
Abdi 2026), the learned per-head price (Correia et al. 2019), and
the MI-priced attention construction (InfoBERT 2020; VIB-on-
attention, OpenReview). 2 points, not 0, only because no single
paper carries the exact title "rational-inattention attention for
LLMs" — a naming gap, not a content gap.

**(3) Trivial baseline cannot tie — 2/20.** A trivial baseline
ties *by construction*. Softmax with a learned per-head
temperature and a learned per-key bias is in the same function
class as the candidate's mechanism and computes the same
distribution; α-entmax with learned α per head (Correia et al.
2019) spans a strict superset. Any from-scratch training run of
R3-4 can at best land on a point the baselines already contain.
Worse, the candidate's own "distinct prediction" is
self-contradictory: it predicts the mechanism's errors will differ
from a temperature/top-k baseline at matched sparsity, but the
mechanism *is* a temperature (plus a prior). A faithful
implementation cannot differ from the temperature baseline except
through the prior bias, which is itself a standard component.
2 points because the *sparsity* behaviour at high λ (collapse onto
few tokens) is at least a measurable regime, even though entmax
already occupies it with exact zeros where softmax cannot go.

**(4) Testable on public data — 17/20.** The test as specified is
fully executable on public data: LongBench + GSM8K, Qwen2.5-1.5B
trained from scratch, softmax/entmax baselines at matched
sparsity. Nothing here needs proprietary data or an unbuildable
component. −3 because the "distinct prediction" is not
operationalised: the state-dependent graded-error signature needs a
controlled synthetic task with known state structure (two states
hard to distinguish), which LongBench and GSM8K do not provide, and
the λ–utility correlation is correlational — a head's λ correlating
with its measured utility is also predicted by plain temperature
learning, so it cannot discriminate the mechanism from the
baseline.

**(5) Falsifiable — 12/20.** The candidate makes predictions that
could fail: attention should collapse onto high-utility tokens as λ
rises; errors should be graded and state-dependent; learned λ
should track head utility. Those are checkable, and a run that
showed none of them would falsify the proposal. But the criterion
is scored for falsifiability *of the novelty claim*, and here it is
weak: a "pass" (beating entmax at matched sparsity) would still
not distinguish the mechanism from softmax-with-temperature, since
the mechanism is in the baseline's function class — the test can
kill the candidate but cannot vindicate it. The decisive
falsification has, in effect, already happened on paper: Litman
2025 proves the forward pass solves the priced problem, which is a
falsification of the premise ("attention is unpriced") that does not
need a training run. 12 points for the checkable predictions,
docked for the self-contradictory distinct prediction and for the
fact that passing the test would prove nothing about novelty.

## What would change the verdict

The verdict turns on an identity, so it can only change if the
identity is broken — i.e. if the candidate stops being the
Shannon-cost RI problem. Three routes, in decreasing order of
plausibility, and the bar for each is high because the surrounding
space is mapped:

1. **A non-Shannon, non-Tsallis posterior-separable cost with a
   genuinely different induced operator.** Caplin, Dean & Leahy
   (2019) show RI with non-Shannon costs yields endogenous
   consideration sets and choice rules that are *not* logit. A
   candidate that (a) names a specific posterior-separable cost
   outside the Shannon/Tsallis families, (b) derives its induced
   attention operator in closed form, (c) proves it is not a
   reparameterisation of any regularised prediction map in
   Blondel–Martins–Niculae (2020) or Kim (2026), and (d) beats
   entmax-with-learned-α at matched cost on LongBench, would be a
   different idea. Note that a fixed per-token cost (the most
   obvious non-Shannon cost) yields hard subset selection — top-k,
   published — so the cost would have to be something subtler, and
   the proof in (c) is doing the real work.
2. **Price a different information quantity.** The collapse holds
   because the priced quantity is information about the *context*,
   which attention already prices. If the cost were on information
   the attended representation carries about something attention
   does not already price — e.g. the *future answer*, or the
   *counterfactual* attended set — the identity would not apply.
   But that is the information bottleneck on representations
   (InfoBERT, 2020) or the conditional IB on reasoning traces
   (arXiv:2603.08462, 2026), so the candidate would need to show
   the attention-distribution version differs from both in a way
   that matters empirically, not just in where the penalty sits.
   A locus change alone was killed in every round-1/round-2 review.
3. **An empirical result that contradicts the identity.** If a
   faithful RI implementation beat the best baseline (softmax with
   learned per-head temperature + learned key bias, and entmax
   with learned α per head) by a pre-registered margin at matched
   sparsity *and* matched compute, with the predicted error
   structure on a synthetic two-state task, the identity would
   have to be re-examined — something in the implementation would
   be doing work the closed form does not capture. This is the
   weakest route: given the identity, the prior probability of
   such a result is the probability of optimisation noise or a
   confound, and the burden of proof would be on the proposer to
   rule both out.

Renaming λ, changing the dataset, or moving the price from the
forward map to a training-time regulariser changes nothing: the
regulariser reading is VIB/InfoBERT, and the forward-map reading
is softmax. Do not re-propose this candidate with a different cost
name unless route 1 is fully worked out, with the closed-form
operator and the non-equivalence proof attached.

## Concrete test plan (for the record — the verdict is KILL, this plan exists so the kill is checkable, not as a recommendation to run it)

- **Model:** Qwen2.5-1.5B, trained from scratch, identical data
  budget and recipe across arms. (From-scratch is required: a
  fine-tune of a pretrained model would confound the attention
  price with the pretrained weights.)
- **Datasets:** LongBench (long-context QA/summarisation, where
  attention cost bites) as primary; GSM8K as control; plus a
  *synthetic two-state discrimination task* built for the distinct
  prediction — pairs of contexts that differ only in which of two
  near-identical states holds, so the graded state-dependent error
  signature can be measured directly (LongBench cannot measure it).
- **Arms (all at matched sparsity, measured as mean effective
  support size per head):** (a) R3-4 as specified (RI solution,
  learned λ per head); (b) softmax baseline; (c) softmax with
  learned per-head temperature + learned per-key bias — the
  "RI-equivalent" baseline, which the identity says is the same
  function class as (a); (d) α-entmax with learned α per head
  (Correia et al. 2019); (e) top-k at matched sparsity.
- **Pre-registered kill threshold (any one suffices to KILL):**
  (i) arm (a) does not beat the best of (b)–(e) by ≥ +1.5 pp
  LongBench average; or (ii) arm (a) is statistically
  indistinguishable from arm (c) on both LongBench and the
  synthetic task (two-sided test, p > 0.05 on the difference) —
  which is what the identity predicts; or (iii) the synthetic
  task shows no graded state-dependent error structure for (a)
  beyond what (c) shows. **Pass would additionally require** the
  λ–utility correlation to hold *and* to be absent in arm (c),
  since a correlation that also appears in the temperature
  baseline proves nothing.
- **Cost:** a from-scratch 1.5B training run per arm. This is
  expensive, and the identity already settles the question on
  paper — the run is specified so that the kill is auditable,
  not because running it is a good use of compute.

## Relation to killed ideas (no re-proposal)

- **D12 (round 3, dropped):** information-bottleneck attention,
  dropped as published via InfoBERT. R3-4 is D12 re-derived from
  economics: the MI-priced attention is the same family, and the
  RI derivation adds a name, not a mechanism. The DROPPED list
  already contains the kill.
- **C1 (Consumable Attention, 54/100 KILL) / C5 (54, killed by
  published KL eviction):** different mechanisms, no overlap.
- **Synthesis, Persistent Confidence Channel (43/100 KILL):**
  feeds confidence *forward* as an input channel; R3-4 prices
  attention in the forward map. Different locus, same fate —
  both are things the architecture already does.
- Nothing in C1–C9, R2-1–R2-10, or the synthesis is re-proposed
  here, and nothing in this review re-proposes R3-4 under another
  name.

## Caveats

- Searches were web/arXiv on 2026-12-01 (eleven queries), not an
  exhaustive literature review. The kill does not depend on
  exhaustiveness: it rests on two proved identities (Matějka &
  McKay 2015; Litman 2025) plus the published learned-per-head
  price (Correia et al. 2019). A missed paper could only add a
  third leg.
- The one judgement call in this review is the strictness of the
  MI-vs-entropy distinction (escape hatch 1). The review grants
  the distinction is real as a matter of cost-function
  bookkeeping, and kills on the grounds that (a) the forward map
  is unchanged, and (b) the KL-to-marginal reading is itself
  published on attention (VIB-on-attention). If a future reviewer
  disagrees with (b), the score on criterion (2) could rise by a
  few points — but criterion (1) and (3) would still be near zero,
  because the forward map is softmax either way, and the total
  could not approach 80.
- Scores are on the 5×20 rubric, pass ≥ 80, same standard as
  R3-1 (50), R3-2 (43), R3-3 (42) and the round-1/round-2
  reviews. Do not implement, reword, or re-propose
  Rational-Inattention Attention.

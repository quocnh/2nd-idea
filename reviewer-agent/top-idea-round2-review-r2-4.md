# Adversarial review — round 2 candidate: Exclusion Memory (R2-4)

Date: 2026-12-01
Agent: reviewer-agent (round 2)
Scope: R2-4 ONLY. Sources reviewed:
`discovery-agent/candidates-round2.md`, section R2-4;
`verification-agent/r2-4-r2-6-r2-7-r2-9-r2-10-quick-triage.md`, section R2-4;
`verification-agent/review-list-round2.md` (scoring rubric and prior reviews).
Prior-art search: web/arXiv, 2026-12-01, fourteen queries — negative
attention keys / repulsive attention, negative memory and rejected
hypotheses in LLM reasoning, MemPlan, Negative Knowledge as Failure-aware
Shared Memory, Differential Transformer, LTE / PROCO / ExpNote, "negative
key" attention memory, Cog Attention, Inhibited Self-Attention, unlikelihood
training and diversity penalties, Reflexion, backtracking / tree search in
LLM reasoning, DnA Denoising Attention, and PROCO / ExpNote. This is a real
literature search, not a re-read of the discovery agent's quick check or of
the 2026-11-30 triage — both of which, to their credit, named the close
neighbours honestly and claimed no score.

## Verdict: KILL — 47 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 7 |
| 2 | No prior art | 6 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 14 |
| **Total** | | **47 / 100** |

Pass requires ≥ 80. This is not close. It scores below round-2 R2-2
(54, KILL), R2-5 (52), R2-1 (51) and R2-3 (50), just below round-1 C8
(48), and above only R2-8 (40) — and for a different reason than any of
theirs. R2-8 was killed by an exact hit; R2-4 has no exact hit. It is
killed because the *pairing* it proposes is the obvious cross-product of
two ingredients that are each published several times over, and because
every effect it promises is already delivered, on the very datasets it
names, by established baselines — including one, MemPlan, that delivers
the same function as a hard constraint, which strictly dominates R2-4's
soft suppression on the planning slice.

## What R2-4 actually is

Every hypothesis the model has tested and rejected in the current problem
is stored as a *negative key* in a small side memory, and attention scores
to anything similar to a negative key are actively suppressed (negative
dot product), so a refuted path cannot re-emerge — rejection is a vector,
not a sentence in the context. Test: MATH-500 + GSM8K (multi-attempt
traces) + Blocksworld / TextWorld-style planning traces with dead ends;
Qwen2.5-7B-Instruct, inference-time negative-key memory vs a
text-listed-rejections baseline.

The claim rests entirely on the locus: the *function* (remember refuted
hypotheses, don't re-propose them) is admitted to be published in text
and in symbolic form; the claim is that storing it as a negative
attention key inside the model is a new mechanism. This review judges
that locus change to be a port, not a new mechanism — for the same reason
the R2-5 review judged a hard attention mask to be "the α = 0 endpoint
of PASTA's soft steering" rather than a new principle, and the R2-3
review judged "causal use, not mere decodability" to have already been
crossed. The difference here is that the port is from *two* published
directions at once: the function is published, and the carrier is
published too.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles two published ingredients:

1. **Negative memory of refuted hypotheses** — the content of the side
   memory, and the rule that it prunes re-proposal. Published in three
   loci (§2a–§2c): as text negative hints / notebooks (LTE, PROCO,
   ExpNote, Reflexion), as symbolic exclusion constraints (MemPlan),
   and as typed records in a shared bank (Wang et al.).
2. **Negative / suppressive attention** — the carrier, i.e. attention
   weights that go negative or are actively suppressed so that a token
   is deleted or down-weighted. Published at least five times (§2d):
   Cog Attention (2024), Differential Transformer (2024, ICLR 2025
   oral), Repulsive Attention (EMNLP 2020), Inhibited Self-Attention
   (2026), DnA Denoising Attention (ECCV 2026).

What remains that is arguably new is the pairing: ingredient 1 stored in
the carrier of ingredient 2. The round-2 brief is explicit: "A
combination claim (A+B+C) does not count even if that exact triple is
unpublished." R2-4 is a two-ingredient combination whose exact pairing
has not been found — but the pairing is the obvious cross-product once
both ingredients exist, and neither ingredient needs the other to do its
job. The "negative key" itself, as specified, is not a new attention
primitive either: see §4 for the technical point that a negative dot
product in softmax attention does not suppress anything without an
additional subtractive bias — and with that bias added, the mechanism
is a standard attention-bias / logit-penalty primitive keyed on
embedding similarity.

There is a further dilemma about what kind of thing R2-4 is. As
specified it is *inference-time* on a frozen Qwen2.5-7B-Instruct. There
are only two ways to implement that: (i) as an attention-bias / logit
penalty injected at decoding time against the embeddings of rejected
text — in which case it is a decoding-time penalty rule, in the same
family as repetition penalties, n-gram blocking and contrastive
decoding, and the brief excludes decoding tricks; or (ii) as a trained
architectural change, with the model trained to write and consult
negative keys — in which case it is Cog / Differential / ISA attention
with a different training signal, i.e. a retraining of a published
operator. Either implementation collapses into an existing category.
The proposal cannot have it both ways: it cannot be a new *attention
mechanism* and also be a frozen-model inference-time add-on.

## 2. Closest prior art (full citations)

### (a) The function, in text — LTE, PROCO, ExpNote, Reflexion

Tang, Chenming, Hsiu-Yuan Huang, Weijie Liu, Clive Bai, Saiyong Yang,
and Yunfang Wu. "Do Not Step Into the Same River Twice: Learning to
Reason from Trial and Error." arXiv:2510.26109 (2025). LTE hints the
model with its own previously self-generated incorrect answers — the
incorrect final answers are extracted and provided as explicit guidance
on what to avoid — and "effectively prunes the failure subspace of the
reasoning state space." On mathematical reasoning benchmarks it
outperforms GRPO by 6.38 Pass@1 and 9.00 Pass@k on average for
Qwen3-4B-Base (5.02 / 9.96 for Qwen3-8B-Base). This is R2-4's function,
in text, on the same class of datasets R2-4 names (math reasoning),
with a measured gain larger than anything R2-4 pre-registers.

Wu, Zhenyu, Qingkai Zeng, et al. "Large Language Models Can Self-Correct
with Key Condition Verification" (PROCO). arXiv:2405.14092; EMNLP 2024.
PROCO keeps a set of potentially incorrect answers and uses it as
feedback to correct the previous answer, with the explicit hint "the
answer is likely not in {set of potentially incorrect answers}"; it
"prevents the repetition of previous mistakes." It yields +14.1 accuracy
on three arithmetic reasoning datasets over Self-Correct on
GPT-3.5-Turbo-1106. Again the function, in text, on arithmetic
reasoning — the datasets R2-4 names.

Sun et al., ExpNote ("Experience Notebook"), and Shinn et al.,
"Reflexion: Language Agents with Verbal Reinforcement Learning,"
arXiv:2303.11366 (NeurIPS 2023), complete the text locus. ExpNote
reflects on training examples, extracts abstract rules and "guardrail
notes" identifying recurring errors, and retrieves them at inference to
prevent repeating known mistakes — a persistent memory of failures.
Reflexion stores verbal reflections on failures in an episodic memory
buffer that guides subsequent trials (+11 points HumanEval pass@1,
~+20 EM on HotpotQA). A 2026 replication study (MAR, arXiv:2512.20845)
confirms Reflexion's mechanism and its failure mode — but the failure
mode it documents (degeneration of thought: the agent repeats the same
flawed reasoning across iterations even when failures are identified)
is a property of the *text* carrier being weakly binding, which is
precisely the gap R2-4 claims to fill by geometry. That gap is real;
the question is whether geometry fills it better than the other
published carriers, and §3 says no established reason to think so.

### (b) The function, as a hard constraint — MemPlan

Song, Tengwei, and Robert Hoehndorf. "MemPlan: Memory-Conditioned PDDL
Planning for Partially Observable Text Environments."
arXiv:2610.30379 (21 Oct 2026), NeurIPS 2026. "Negative memory records
execution-refuted assumptions and compiles them into exclusion
constraints, preventing repeated attempts at candidates already
contradicted by feedback." Experiments on TextWorld, ALFWorld and
Robotouille show improved task completion and step efficiency over
language-only and PDDL-aware baselines, with substantially reduced
online token cost vs ReAct.

MemPlan matters twice. First, it is the same function on the same
planning slice R2-4 names (TextWorld), published five weeks before this
review. Second, its exclusion is a *hard* constraint: a refuted
candidate is removed from the problem, so it cannot re-emerge at all.
R2-4's suppression is *soft*: a similarity penalty on attention logits.
A soft penalty is strictly weaker than a hard exclusion at the job of
"a refuted path cannot re-emerge" — it can only make re-emergence less
likely, and it pays for that weakness with the near-miss problem (§4):
similarity-based suppression cannot tell a refuted path from its
near-identical correct neighbour. On the planning slice, the existing
method already dominates the proposed one in principle; R2-4's only
advantage there is that it needs no PDDL domain — but that is a
generality claim, not a mechanism claim, and on the math slice the
text methods of §2a already hold the ground.

### (c) The function, as typed records — Wang et al.

Wang, Hanchun. "Negative Knowledge as Failure-aware Shared Memory for
AutoResearch." arXiv:2606.21024 (19 Jun 2026). A curator agent converts
each failed attempt into a bounded, typed record in a shared bank, and
a downstream research agent explicitly adopts or rejects those records
before proposing its next experiment; "previously explored dead ends
can be avoided, while experimental search is redirected toward
unexplored regions." Same-task retry on ScienceAgentBench: a single
curated negative record lifts pass rate 31.6% → 36.8% with 73.3% fewer
tokens than self-debug; three rounds condensed into one deep record
reach 47.4%, beating three-round self-debug (44.7%). This is the third
independent locus for the function — and it is the most damaging to
R2-4's efficiency claim ("the context window is not spent carrying the
graveyard of dead ends"): Wang et al. show a *text* record can carry
the same information in 296 tokens, a 73.3% reduction over the naive
text baseline. The graveyard is already cheap.

### (d) The carrier — negative attention is published, four times over

Lv, Ang, Ruobing Xie, Shuaipeng Li, Jiayi Liao, Xingwu Sun, Zhanhui
Kang, Di Wang, and Rui Yan. "More Expressive Attention with Negative
Weights" (Cog Attention). arXiv:2411.07176 (11 Nov 2024). "The
attention head can simultaneously delete, copy, or retain tokens by
assigning them negative, positive, or minimal attention weights,
respectively." Cog Attention "shifts the token deletion and copying
function from a static OV matrix to dynamic QK inner products" — i.e.
the *sign of a query-key dot product* deletes a token. That is R2-4's
operator ("attention scores … actively suppressed (negative dot
product)") with the sign doing the deleting, published two years ago,
in decoder-only language models, with open code.

Ye, Tianzhu, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, Gao Huang, and
Furu Wei. "Differential Transformer." arXiv:2410.05258 (Oct 2024),
ICLR 2025 oral. Differential attention computes two softmax maps and
subtracts them, so "attention weights can be positive or negative …
letting the model actively down-weight distractors rather than merely
ignore them"; attention noise drops from ~0.54 to ~0.02 while
attention-to-answer rises from ~0.03 to ~0.30. The suppression of
unwanted content by negative effective attention weights, as a
general architectural operator, published and peer-reviewed.

van der Wal, Peter R.D., Nicola Strisciuglio, and George Azzopardi.
"Inhibited Self-Attention: Sharpening Focus in Vision Transformers."
arXiv:2607.12881 (14 Jul 2026). ISA "retains and utilizes negative
attention scores to suppress irrelevant features and sharpen focus on
objects of interest," in contrast to conventional self-attention,
which "relies solely on positive attention values due to softmax
normalization."

Campos, Ron, Subhajit Maity, Xin Li, Srijan Das, and Aritra Dutta.
"DnA: Denoising Attention for Visual Tasks." arXiv:2606.27372 (25 Jun
2026), ECCV 2026. DnA uses a positive query ("which features belong
to the correct class?") and a *negative query* ("which features do not
belong to the correct class, but are closely associated?"), the latter
scored with a softmin, "to effectively segregate closely associated
adversarial features from the relevant ones." The negative query is
aimed at exactly the hard case R2-4 faces — things that are *closely
associated* with the target but wrong — and DnA is the most recent
paper in this line, published five months before this review.

For completeness: Lin et al., "Repulsive Attention: Rethinking
Multi-head Attention as Bayesian Inference" (EMNLP 2020) already
introduced repulsive (negative) attention between heads to prevent
attention collapse. Negative attention as an idea is six years old;
negative attention as a suppression operator is two years old; a
negative query aimed at closely-associated-but-wrong content is five
months old.

None of §2d stores *rejected reasoning hypotheses* in the negative
branch — that is the honest gap, and the reason criterion 2 is not
zero. But the operator R2-4 needs, and the content it needs to store,
are each published; the review's judgement is that combining a
published operator with a published content type, where the combination
is the first thing anyone would try once both exist, is a port, not a
fundamental mechanism. This is the same judgement the R2-5 review made
about the hard mask (the α = 0 endpoint of PASTA's steering) and the
R2-2 review made about polarity inversion (the operator published by
Kletz et al., the state added on top).

### (e) The search locus — dead ends are already pruned by search

Tree of Thoughts (Yao et al., NeurIPS 2023), LATS (Zhou et al., ICML
2024) and RAP (Hao et al., 2023) already treat reasoning as search
over a tree, keep several partial trajectories alive, and back off from
dead ends — with LATS adding self-reflection on failed trajectories
that "reduce[s] exploration of similar dead-ends." Most directly,
"Search, Fail, Recover: A Training Framework for Correction-Aware
Reasoning" (Pyligent), arXiv:2607.07492 (2026), represents reasoning
as validated search over partial chains, converts search trees with
labelled failures into supervised targets for continue / finish /
*backtrack*, with traces summarising abandoned branches, and improves
solve rate by 13 points on Blocksworld over gold-only SFT (and by 72.7
points on hidden-graph tasks). Pyligent is the backtracking version of
R2-4's idea, trained rather than geometric, on one of R2-4's own named
datasets — and it shows the function being delivered by explicit
failed-branch supervision, which is a stronger and more interpretable
signal than a similarity penalty, because the backtrack target carries
*where* to return to, not just *what* to avoid.

### (f) The token-level locus — unlikelihood training

Welleck et al., "Neural Text Degeneration with Unlikelihood Training,"
arXiv:1908.04319 (2019). Unlikelihood training pushes down the
probability of chosen negative candidates — tokens of the preceding
context, or tokens in repeating n-grams of the model's own
continuation — cutting repeated 4-grams in greedy continuations from
0.442 to 0.058. The principle "train the model to assign lower
probability to its own already-produced wrong content" is seven years
old. R2-4 moves the penalty from the output distribution to the
attention logits and from tokens to hypotheses; the move from
token-level to attention-level penalisation of already-produced content
is a change of site, not of principle.

## 3. A trivial / established baseline can do the same

Five separate established routes cover R2-4's claimed effects, on its
own named datasets:

1. **LTE-style text hints (Tang et al., arXiv:2510.26109)** — the
   proposal's own named baseline family, on math reasoning: +6.38
   Pass@1 / +9.00 Pass@k over GRPO. Any accuracy gain R2-4 could show
   on MATH-500/GSM8K, LTE's method shows first, with no architecture
   change and no attention surgery.
2. **PROCO (Wu et al., EMNLP 2024)** — +14.1 accuracy on arithmetic
   reasoning over Self-Correct, by listing potentially incorrect
   answers as values to avoid. The "re-proposal rate falls" prediction
   is PROCO's published behaviour, in text.
3. **Reflexion episodic memory (Shinn et al., 2023)** — failed
   trajectories stored as verbal reflections and re-read on retry;
   +11 HumanEval pass@1. The memory-of-failure function, with the
   *reason* for failure attached — which a vector cannot carry (§4).
4. **Tree search with backtracking (ToT / LATS / RAP; Pyligent,
   arXiv:2607.07492)** — dead ends are pruned by search state, not by
   re-generation: +13 points on Blocksworld for Pyligent, on R2-4's
   own planning dataset.
5. **MemPlan (Song & Hoehndorf, arXiv:2610.30379)** — hard symbolic
   exclusion of refuted candidates on TextWorld/ALFWorld/Robotouille.
   Where a hard exclusion is expressible, it dominates soft attention
   suppression; where it is not (open math reasoning), routes 1–2
   already hold the ground.

The one signature no text baseline can trivially fake — a *geometric*
suppression effect, i.e. re-proposal falling *without* the rejection
being readable in context — is also not actually delivered by the
mechanism as specified. A negative key suppresses by embedding
similarity, and similarity is indiscriminate (§4). And the efficiency
signature — "the context window is not spent carrying the graveyard"
— is answered by Wang et al. (§2c): a curated text record carries a
failed attempt in 296 tokens, 73.3% fewer than naive self-debug. The
graveyard was never expensive.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: a model that reasons by
trial and error does re-propose refuted paths, rejected hypotheses
live only as text where attention can re-attend to them, and cyclic
retries are a real failure mode. The test plan is also sound in its
choice of datasets and model — MATH-500, GSM8K, Blocksworld/TextWorld
and Qwen2.5-7B-Instruct are all public, and the named baseline
(text-listed rejections) is the right control for the locus claim.
Credit where due: the discovery agent and the triage agent both named
the close neighbours honestly instead of claiming novelty, and R2-4
is the only round-2 survivor for which no exact pairing was found in
any search. That is why it was worth the full review.

It still fails, for three mechanism problems no search was needed to
find — they are in the proposal itself:

**(i) A negative dot product does not suppress anything in softmax
attention.** Softmax outputs are non-negative; a negative logit still
receives positive weight, only smaller. To *actively suppress*
attention to tokens similar to a negative key, the proposal needs a
subtractive bias on those tokens' logits — an attention bias / logit
penalty keyed on similarity to the stored key. That is a standard
primitive (relative attention bias, decoding-time logit bias,
contrastive decoding's penalty term), not a new attention mechanism.
As literally specified, the operator does not do what the sentence
claims; as repaired, it is a standard penalty. Either way there is no
new primitive here.

**(ii) A vector cannot carry the reason for rejection — the near-miss
problem.** In math reasoning a refuted hypothesis is almost always a
near-miss of a correct one: the wrong intermediate value, the wrong
first step of an otherwise sound decomposition, the wrong equation
that shares most of its tokens with the right one. Suppressing
attention to "anything similar to a negative key" therefore also
suppresses the correct neighbour. Text-listed rejections do not have
this problem in the same way: the model can read *why* the attempt
failed ("211 is wrong because 170 + 41 ≠ 221; the error is in the
tens"), and can reuse the sound part of the attempt while avoiding
the faulty part. A negative key stores *what* was rejected and
destroys the *why*; the similarity metric has no access to it. No
threshold, embedding, or layer choice in the proposal addresses this,
and the proposal's own signature — "gain grows with the number of
dead ends" — is exactly where near-miss suppression also grows,
because more dead ends means more of the neighbourhood is poisoned.
A mechanism whose distinctive prediction and whose failure mode grow
together, with no proposed discriminator, is not a clean mechanism.

**(iii) "Tested and rejected" is undefined at inference time.** In
open math reasoning there is no oracle that labels a hypothesis
refuted mid-trace; rejection is itself a judgement the model (or an
external verifier) must make, and the proposal names no verifier, no
rejection detector, and no rule for what counts as a hypothesis (a
step? an equation? a final answer?) or how its key is formed (embedding
of what text, from which layer, pooled how?). Both R2-4 and its text
baseline need the same rejection signal, so the comparison the test
plans is purely about the carrier — but the carrier's construction is
the part left unspecified. A test whose independent variable is
unspecified cannot falsify the idea; it can only test one arbitrary
implementation of it.

## 5. Scoring rationale

- **(1) Mechanism novelty — 7/20.** The pairing (negative memory ×
  negative attention) has no exact published match, which earns
  partial credit above R2-8's 4. But both halves are published
  several times over (§2a–§2d), the "negative key" reduces to a
  standard attention-bias / logit-penalty primitive (§4(i)), and the
  brief excludes combinations even when the exact pairing is
  unpublished. Same band as R2-5 (7) and R2-3 (7), below R2-2 (8),
  whose operator was published but whose state was at least a new
  architectural object.
- **(2) No prior art — 6/20.** No single paper pairs rejected
  hypotheses with negative attention keys — the honest finding of
  every search so far. But the function is published in three loci
  (text, symbolic, typed records, 2023–2026) and the carrier in five
  papers (2020–2026, including two in 2026: ISA and DnA, the latter
  with a negative query aimed at closely-associated-but-wrong
  content). The gap is the exact (content, carrier) pair, which is
  not a novelty gap. Same as R2-2 (6).
- **(3) Cannot be done by a trivial baseline — 4/20.** LTE (+6.38
  Pass@1 on math), PROCO (+14.1 on arithmetic), Reflexion, ToT/LATS/
  Pyligent (+13 on Blocksworld) and MemPlan (hard exclusion on
  TextWorld) each deliver the claimed function on R2-4's own datasets,
  and MemPlan's hard exclusion strictly dominates soft suppression on
  the planning slice. The only claimed advantage over text is context
  efficiency, answered by Wang et al.'s 296-token records. Below
  R2-2/R2-5 (5) and R2-3 (6), above R2-8 (3).
- **(4) Testable on public data — 16/20.** MATH-500, GSM8K,
  Blocksworld/TextWorld, Qwen2.5-7B-Instruct — all public and well
  specified. Loses 4 points because the rejection signal, the
  hypothesis unit, and the key construction are unspecified (§4(iii)),
  so the test as written tests one arbitrary implementation, and
  because the text baseline already achieves the predicted effect,
  the design cannot attribute a win to geometry without the
  equal-rejection-information control it does not name.
- **(5) Falsifiable — 14/20.** The re-proposal-rate prediction and
  the dead-end-gradient prediction are real and measurable, and
  first-attempt accuracy unchanged is a clean control. Loses 6 points
  because both predictions are shared by every dead-end-avoidance
  baseline (so passing them would not distinguish R2-4 from LTE or
  ToT), because near-miss suppression (§4(ii)) confounds the
  dead-end gradient — the signature and the failure mode grow
  together — and because no kill threshold was pre-registered in
  discovery.

**Total: 47/100 — KILL.** Below R2-2 (54), R2-5 (52), R2-1 (51) and
R2-3 (50), just below C8 (48), above R2-8 (40). Do not build, do not
reword, do not re-propose the negative-key variant in another domain:
the function is published in three loci, the carrier in five papers,
and the baselines already post the gains on the named datasets. The
cyclic-retry failure is real; this mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain CoT
as the control; **LTE-style text-listed rejections** (Tang et al.,
arXiv:2510.26109) as the same-function, different-locus baseline;
**PROCO** (Wu et al., arXiv:2405.14092) as the arithmetic-reasoning
baseline; **Reflexion episodic memory** (Shinn et al., arXiv:2303.11366)
as the memory-of-failure baseline; **Tree of Thoughts with
backtracking** as the search baseline on Blocksworld; and **MemPlan**
(Song & Hoehndorf, arXiv:2610.30379) as the hard-exclusion reference
on the planning slice. All comparisons must use the *same* rejection
signal (same verifier, same rejected set) for the geometric and text
variants, so the only difference is the carrier.

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **≥ +3.0 points** final accuracy over the LTE-style
   text-listed-rejections baseline (not over plain CoT) on the
   MATH-500 slice with ≥ 2 dead ends per problem;
2. **re-proposal rate of refuted intermediates at least 50% lower
   (relative)** than that same text baseline, at equal rejection
   information;
3. **first-attempt accuracy within ±1.0 point** of the text baseline
   (the near-miss check: geometric suppression must not poison
   correct neighbours);
4. **≥ +3.0 points** over ToT-with-backtracking on Blocksworld task
   completion.

On the published evidence this threshold was unreachable in principle
for the accuracy bars: LTE already posts +6.38 Pass@1 over GRPO on
math and PROCO +14.1 on arithmetic, so a geometric variant would have
to beat methods that already exploit the same rejection information —
and on the planning slice MemPlan's hard exclusion already does the
job strictly better than a soft penalty can. The experiment could only
have shown that a published function also works when carried by a
published operator.

## 7. Next most reviewable candidate (one paragraph, unscored)

Of the remaining round-2 candidates, R2-9 Entity-State Ledger is the
only one left that survived its quick check alongside R2-4, and it is
the natural fallback: no exact match was found for a per-entity latent
ledger read at question time for narrative state, and its distinctive
prediction (corrupting one ledger entry changes only that entity's
answers) is a causal signature text attention cannot produce. But the
review must weigh EmbedPlan, STRIPS world models and MemPlan — explicit
state tracking is crowded in planning, and the review would need to
decide whether the narrative narrowing is a new mechanism or a port,
the same locus question that killed R2-4, R2-5 and R2-3. R2-6 (Coconut)
and R2-10 (counterfactual-consistency training) were already judged
low priority by the triage, and R2-7's hard gate is the thinnest
distinction in the set. If R2-9 is also killed, the round-2 survivor
list is closed (all ten reviewed, best R2-2 at 54/100) and the case for
stopping the brainstorm is complete.

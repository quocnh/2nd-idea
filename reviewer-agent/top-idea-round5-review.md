# Adversarial review — round 5 candidate: Stake Head with a Quadratic Wagering Payoff (R5-8)

Date: 2026-12-01
Agent: reviewer-agent (round 5)
Scope: R5-8 ONLY. Sources reviewed:
`discovery-agent/candidates-round5.md`, section R5-8;
`discovery-agent/candidates-round5-calibration.md`, section R5-3;
`discovery-agent/candidates.md` (C1–C9);
`discovery-agent/candidates-round2.md` (R2-1–R2-10);
`discovery-agent/candidates-round3.md` (R3-1–R3-8);
`discovery-agent/candidates-round4.md` (R4-1–R4-10, in particular R4-9);
`discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
Channel 43/100 KILL; Confidence-as-Context).
Prior-art search: web/arXiv, 2026-12-01, ten distinct queries (log in
§6) — LLM wagering/betting/stake; proper scoring rules and Brier in LLM
training; P(IK); Confidence Tokens; Gu et al. prediction-market betting;
selective prediction vs MaxProb; quadratic wagering/Kelly; Asaria
abstention; WALLA; RLCR. This is a real literature search, not a re-read
of the discovery agent's quick check — which, to its credit, named
P(IK), Confidence Tokens, Gu et al. and R4-9 honestly and claimed no
score. The quick check missed the two closest hits (WALLA, RLCR), and
it missed the mathematical identity in §2 that decides the review.

## Verdict: KILL — 42 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 3 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 12 |
| **Total** | | **42 / 100** |

Pass requires ≥ 80. This is not close. It sits below every round best
so far except R2-8 (40): C3 58, R2-2 54, R4-1 52, R3-1 50. The kill is
not a near-neighbour judgement call. It is a proof (§2): the wagering
payoff is the Brier score in disguise — the per-example gradient of the
stake head under the wagering payoff is exactly the per-example
gradient of Brier-score training of the affinely reparameterised
confidence q = λs + 1/2. The stake head is a Brier-trained
correctness-probability head with its output relabelled, and a
learned wager head on LLM hidden states with a quadratic payoff is
already published as WALLA (NeurIPS 2026).

## What R5-8 actually is

A separate scalar stake head s ∈ [0,1] on the final hidden state,
trained by reward R = s·(2·1[correct] − 1) − λ·s², with the answer head
trained by ordinary cross-entropy and untouched, the stake never fed
back as input. Optimal stake s* = (2p − 1)/(2λ) clipped at 0, where
p = P(correct). Abstain iff s is below a small threshold. Test:
MMLU + MMLU-Pro + TruthfulQA + TriviaQA; Qwen2.5-7B-Instruct LoRA +
stake head vs max-prob selective prediction, Kadavath P(IK) head,
Asaria label-free abstention LoRA. Kill unless selective accuracy at
80% coverage beats the best baseline by ≥ 3 pp AND stake–accuracy is
linear through (0.5, 0) with R² ≥ 0.9; kill if the stake is a monotone
re-scale of max-prob (rank correlation > 0.95).

The claim rests entirely on the payoff: that pricing confidence as a
wager, rather than reporting it as a probability, is a new mechanism
with a new optimum (linear in p, zero at chance) and a new signal (a
stake that reads the full hidden state). This review shows the payoff
is a reparameterisation of a proper scoring rule, the optimum is the
affine image of the Brier optimum, and the signal is the same
correctness-probability signal P(IK) and RLCR already train.

## 1. The decisive argument: the wagering payoff IS the Brier score

Let y ∈ {0,1} be correctness, p = P(y = 1), and define the induced
confidence q = λs + 1/2. (At the optimum q* = p for every λ; the
clipping s* = 0 for p ≤ 1/2 is q* = 1/2, i.e. the stake reports
"chance" and nothing below it — the truncation discards information
about p < 1/2 rather than adding any.)

Expected payoff:

    E[R] = s(2p − 1) − λs²
         = (1/λ)·[(p − 1/2)² − (q − p)²]

so maximising the expected wagering payoff over s is exactly
minimising (q − p)² — the excess Brier score of q as a forecast of
correctness. Stronger, the identity holds per example, not just in
expectation. The realised gradient of the payoff w.r.t. the stake is

    ∂R/∂s = (2y − 1) − 2λs = 2(y − q),

and the gradient of the negative Brier loss −(q − y)² w.r.t. q is
also 2(y − q). They are identical. SGD on the stake head under the
"wagering payoff" is literally SGD on the induced confidence q under
Brier loss, up to the fixed affine reparameterisation q = λs + 1/2.

Consequences, each fatal on its own:

1. **The learning signal is Brier.** In the population limit the
   stake head converges to the same function as any Brier-trained
   correctness-probability head. The discovery file's defence —
   "the payoff is not a scoring rule on the answer distribution"
   — is true only in the narrow sense that the rule is applied to
   the induced scalar q rather than to the answer distribution.
   A scoring rule on an affine reparameterisation of a probability
   is still a scoring rule, and it has the same optimum, the same
   gradient, and the same population limit. R4-9 was killed at the
   same point: PSPO (arXiv:2611.37158) trains with the Brier score,
   and "both scoring rules share the same population optimum, so
   the mechanism cannot change what is learned in the limit".
   R5-8 is R4-9 with the Brier score applied to a one-dimensional
   head instead of the answer distribution — a locus change on a
   killed quantity, of exactly the kind rounds 1–2 reviewers
   killed (probe → causal use, text → attention geometry,
   reward → loss weight).
2. **The "distinct prediction" is a tautology.** The linear
   stake–accuracy relation through (p = 0.5, s = 0) is the affine
   map q = λs + 1/2 restated. ANY calibrated estimator p̂ of p —
   P(IK), RLCR's q, temperature-scaled max-prob — passed through
   s = (2p̂ − 1)/(2λ) gives exactly that line with R² determined
   only by calibration. The test's second conjunct therefore
   cannot distinguish R5-8 from its own baselines: it is
   satisfied by construction by every competitor, and it is
   entailed by calibration alone. A prediction that every baseline
   also makes is not a distinct prediction.
3. **The stake carries no information P(IK) lacks.** s* is a
   deterministic affine function of p. A P(IK) head outputs an
   estimate of p from the same hidden state (Kadavath et al.
   fine-tune the whole model); applying the affine map to its
   output reproduces the stake exactly. The stake head therefore
   cannot beat P(IK) by ≥ 3 pp on any slice by having a better
   signal — it has the same signal, trained on strictly less
   label information (binary correctness labels vs P(IK)'s soft
   targets from 30 samples per question). The confidently-wrong
   slice argument ("the stake head reads the full final hidden
   state and can learn certain kinds of questions are wrong even
   when peaked, while max-prob cannot") applies word-for-word to
   P(IK), which is a value head on the last token. There is no
   mechanism behind the +3 pp bar; the bar is asserted, not
   derived from any difference between the stake head and P(IK).
4. **The truncation at chance destroys information.** For p < 1/2
   the optimal stake is 0 regardless of whether p is 0.49 or
   0.01. A P(IK) head preserves that distinction; the stake
   throws it away. On the abstention decision this does not
   matter (both abstain), but it means the stake is a strictly
   coarser statistic than the correctness probability it is
   derived from — the opposite direction from a new signal.

## 2. Closest prior art (full citations)

### (a) The wager head + quadratic payoff, published for LLMs — WALLA

"Decentralized Aggregation of LLM Predictions via Wagering
Mechanisms" (WALLA), NeurIPS 2026 (OpenReview, anonymous authors;
paper PDF via OpenReview/NeurIPS 2026). Each model reports a
prediction and a learned wager; the net payout is

    π_i = w_i·(s(p_i, y) − s_{−i} − c₃·w_i),

i.e. wager × score advantage minus a quadratic penalty c₃·w_i² —
R5-8's payoff with the score s(p_i,y) in place of signed correctness
and the leave-one-out pool baseline in place of chance. Theorem 3.3
(score–wager alignment): "the best-response wager is proportional
to the agent's expected score advantage", w* = [A_i]⁺/(2c₃) — the
same clipped-linear optimum as R5-8's s* = (2p − 1)/(2λ), with
A_i = 2p − 1 the expected score advantage over chance. The wager
is produced by "a small wager network w_i = g_θ(h_i)" on the LLM's
hidden representation h_i, with "the base LLM parameters frozen;
only the wager network is trained", trained "to maximize the
empirical net payout" — the same locus (scalar head on hidden
states), the same training signal (realised payout), the same
optimum. It is evaluated on MMLU among four QA benchmarks, and the
paper notes "under the Brier score … higher predictive uncertainty
reduces the expected self-score and hence the wager", i.e. the
wager is a function of the Brier score. The classical mechanism
behind both is the weighted-score wagering mechanism (WSWM),
Lambert et al. (2015), cited by WALLA.

What R5-8 changes relative to WALLA: it drops the multi-model
aggregation (single model instead of a pool), replaces the
leave-one-out baseline with chance (0), and replaces the proper
scoring rule s(p,y) with binary signed correctness. The first is
subtraction, not a mechanism; the second and third are parameter
choices inside WALLA's own template (its payout is defined for any
strictly proper scoring rule s, and its §3.3 learning procedure is
stated for a single agent's wager policy). The remaining use —
threshold the wager to abstain — is selective prediction, the
trivial baseline (Chow 1957; Hendrycks & Gimpel 2017, MaxProb).
So R5-8 is WALLA's wager-learning component plus selective-prediction
gating: a combination of two published things, which the brief
states is an automatic fail even before the Brier identity in §1
is considered. The discovery file's quick check found no "direct
LLM wagering paper"; WALLA is that paper, published at NeurIPS
2026, and its wager network is trained on MMLU — the candidate's
own test set.

### (b) The Brier-trained confidence output, published — RLCR

Damani, Puri et al., "Beyond Binary Rewards: Training LMs to
Reason About Their Uncertainty" (RLCR), arXiv:2507.16806, ICLR
2026. The model generates a prediction and a numerical confidence
q, trained by R_RLCR = 1[y ≡ y*] − (q − 1[y ≡ y*])² — binary
correctness plus a Brier score on the confidence estimate. The
paper proves "this reward function (or any analogous reward
function that uses a bounded, proper scoring rule) yields models
whose predictions are both accurate and well-calibrated", and
reports ECE 0.37 → 0.03 on HotpotQA at maintained accuracy,
outperforming "classifiers trained to assign post-hoc confidence
scores". By §1, R5-8's payoff trains the same quantity as RLCR's
Brier term: the induced q = λs + 1/2 under R5-8's payoff has the
same per-example gradient as q under Brier loss. The differences
are the locus (verbalised confidence token vs scalar head — the
round-1/round-2 reviewers' definition of a port, not a primitive)
and RLCR's extra +1[y ≡ y*] term, which does not change the
calibration optimum. RLCR is the single-model, confidence-output,
Brier-trained version of exactly what R5-8 proposes, published
and evaluated. The discovery file did not name it.

### (c) The correctness-probability head — Kadavath P(IK)

Kadavath et al., "Language Models (Mostly) Know What They Know",
arXiv:2207.05221, 2022. A value head on the last token of the
question, trained by cross-entropy with soft targets (fraction of
30 temperature-1 samples correct) to predict P(IK), the
probability the model will answer correctly; 0.864 AUROC separating
held-out TriviaQA questions the 52B model answers right from wrong.
P(IK) is the same head, the same hidden-state input, the same
correctness target, trained with a strictly proper loss (log score)
whose population optimum is the same p the stake head estimates.
Cross-entropy vs Brier vs wagering payoff are three strictly proper
rules for the same estimand; the choice among them is an optimiser
choice, not a mechanism — the same argument that killed R4-1
(RLVR's objective re-expressed as an SFT mask) and R4-9 (Brier vs
log score share an optimum). Note also that P(IK)'s soft targets
carry strictly more information per question than R5-8's binary
labels, so the stake head is a noisier version of a 2022 baseline.

### (d) The correctness-labelled confidence signal — Confidence Tokens

Chuang et al., "Learning to Route LLMs with Confidence Tokens",
arXiv:2410.13284, ICML 2025 (PMLR 267:10859–10878) — the discovery
file says "ICML 2026"; the proceedings are ICML 2025. Self-REF
trains <CN>/<UN> tokens appended after the answer, labelled by
correctness of the base model, and extracts a confidence score used
for routing and rejection (abstention). Same target (predict
whether the model's own answer is correct), same supervision
(correctness labels), same downstream use (reject/abstain when
unconfident), evaluated on MMLU among others. The difference —
discrete tokens vs a continuous scalar head — is the discrete-vs-
continuous reparameterisation the synthesis review already killed
for the Persistent Confidence Channel (Confidence-as-Context vs
scalar channel, 43/100). A continuous stake is not a new
mechanism relative to a binary confidence token; it is the same
bit with more resolution, and §1 shows even that resolution is
Brier training in disguise.

### (e) The betting/proper-scoring-rule equivalence — Gu et al.; Todasco

Gu, Kagan, Sun, Wu & Xu, "When do prophets profit in prediction
markets?", arXiv:2607.06166, 2026. For any strictly proper scoring
rule S, a "proper" betting strategy depending only on the
forecaster's prediction p and the market price q earns positive
expected profit whenever p outperforms q under S, and is
"essentially the only strategy with such robust profitability
guarantee". This is the general theorem behind §1: betting payoffs
and proper scoring rules are the same object viewed two ways, so a
"wagering" training signal cannot be novel relative to the scoring
rule it encodes. It is not LLM training (no head, no gradient), so
it is a supporting neighbour, not a hit — the discovery file
characterised it correctly. Todasco, "Going All-In on LLM Accuracy:
Fake Prediction Markets, Real Confidence Signals",
arXiv:2512.05998, Dec 2025, shows even prompt-framed betting
elicits stake size as a confidence signal ("whale" bets ≥ 40,000
coins correct ~99%, small bets ~74%) — the stake-as-confidence
observation is not new even behaviourally, though this is a pilot
(n = 100 questions) and a prompt trick, so it is a neighbour only.

### (f) The abstention baseline — Asaria; MaxProb

Asaria et al., "Can a Model Catch Its Own Hallucinations for Free?",
arXiv:2608.26121, 2026: LoRA fine-tuning to answer when frozen
confidence is high and say "I'm not sure" when low, no correctness
labels, matching label-supervised abstention at matched coverage
on 1B–8B models; mean log-probability over the answer span
separates correct from incorrect with AUROC 0.73–0.86, with the
"one blind spot" being confidently-wrong facts. R5-8's claimed
advantage lives exactly on that blind spot, but its signal (a head
on the final hidden state trained on correctness) has no access to
anything Asaria's frozen confidence plus P(IK) lack, and Asaria
shows the frozen signal already captures most of the abstention
gain for free. Varshney et al., "Investigating Selective Prediction
Approaches", arXiv:2203.00211, 2022: across 17 datasets and
IID/OOD/adversarial settings, "none of the existing approaches
consistently and considerably outperforms MaxProb", with typical
gains ~0.28 AUC points — the published base rate against which
R5-8's ≥ 3 pp at 80% coverage must be judged. A trained
calibrator predicting likelihood of correctness (Varshney, Mishra
& Baral, arXiv:2008.09371) is the same function as the stake head
with a different name.

## 3. A trivial / established baseline can do the same

1. **P(IK) + the affine map.** Train Kadavath's head, output
   s = max(0, (2p̂ − 1)/(2λ)). This reproduces the stake
   exactly (same optimum, same linearity prediction, same
   abstention rule), with soft targets that are strictly more
   informative than R5-8's binary labels. Any selective-accuracy
   gain the stake head could show, this baseline shows first.
2. **RLCR's Brier-trained confidence, thresholded.** By §1 the
   training gradients coincide; thresholding RLCR's q at
   q = λτ + 1/2 is the same abstention rule as thresholding s
   at τ. RLCR already demonstrates the calibration gain
   empirically (ECE 0.37 → 0.03).
3. **MaxProb selective prediction.** The documented hard baseline:
   nothing consistently beats it (Varshney et al. 2022), and
   R5-8's stake, if it is (as its own kill condition concedes)
   a monotone re-scale of max-prob, IS MaxProb. The candidate's
   kill condition (rank correlation > 0.95 vs max-prob) is an
   admission that the most likely outcome is identity with the
   trivial baseline — and §1 explains why: the stake head is
   trained to estimate p, and max-prob is the model's existing
   estimate of a closely related quantity (the probability of
   the top answer), so the two are driven toward the same
   ranking by the same data.
4. **A trained calibrator** (Varshney et al., arXiv:2008.09371):
   a small model trained on held-out data to predict likelihood
   of correctness from prediction confidence and difficulty —
   the stake head's function, without touching the base model.

## 4. What is genuinely good — and why it still fails

The diagnosis is correct and well documented: MMLU/TruthfulQA
score only the answer, confidence is free cheap talk, and Kalai
et al. (Nature 2026) and Burns (NeurIPS 2026) show guessing is
the dominant strategy under binary grading. The test plan is
sound as an experiment (public datasets, open model, the right
baselines named — P(IK) and Asaria are exactly the controls that
matter — and a kill condition stated in advance, including the
monotone-re-scale clause, which is honest). Credit where due: the
discovery agent named P(IK), Confidence Tokens, Gu et al. and
R4-9 honestly, claimed no score, and wrote the re-scale kill
condition itself instead of hiding it. That honesty is why R5-8
was worth the full review — it was the cleanest quick-check in
round 5.

It still fails, for three mechanism problems:

**(i) The payoff is a proper scoring rule in disguise.** §1 proves
it: per-example gradients of the wagering payoff and of Brier loss
on q = λs + 1/2 are identical. The "wagering" framing adds no
learning signal beyond Brier, and Brier training of a confidence
output is RLCR (2026) while Brier training of an answer
distribution is PSPO/R4-9 (killed). The candidate's central
distinction — "not a scoring rule on the answer distribution" —
is a statement about where the rule is applied, not what it is.

**(ii) The head is P(IK) with a different loss.** Same input (final
hidden state), same target (P(correct)), same population optimum
p, same downstream use (threshold to abstain). Swapping
cross-entropy for a wagering payoff is a change of strictly proper
loss for the same estimand — the same failure mode as R4-1 (same
objective, different optimiser) and R4-9 (same optimum, different
scoring rule). The learned-wager component is additionally WALLA's
wager network, published at NeurIPS 2026 on MMLU.

**(iii) The distinct prediction is entailed by the baselines.**
Linearity through (0.5, 0) follows from calibration plus the
affine map, so it cannot discriminate; the +3 pp over P(IK) has
no mechanism behind it, since the stake head has the same signal
with noisier labels; and the most likely empirical outcome, by
the selective-prediction literature, is a tie with MaxProb —
which the candidate's own kill condition anticipates. An
experiment whose success conditions are either tautological or
mechanistically unmotivated cannot pass the falsifiability bar
at full marks, however well specified it is.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** No single paper states the
  exact triple (single model, chance baseline, binary signed-
  correctness score) as an abstention mechanism, which earns a
  few points above an exact hit (R2-9: 4, R2-8: 4). But every
  component is published — the wager head and quadratic payoff
  (WALLA), the Brier-trained confidence output (RLCR), the
  correctness head (P(IK)), the confidence-token signal
  (Chuang et al.) — and §1 shows the payoff is Brier under an
  affine map, so the "new" part is a reparameterisation, not a
  primitive. Same band as R2-2 (5) and R2-5 (5), for the same
  reason: a real but insufficient locus/form change on a
  published quantity.
- **(2) No prior art — 3/20.** WALLA is a near-direct hit on the
  wager head + quadratic payoff + clipped-linear optimum,
  evaluated on MMLU; RLCR is a direct hit on the Brier-equivalent
  learning signal for a confidence output; Lambert et al. (2015)
  is the origin of the wagering template. The only gap is the
  exact (single-model, chance-baseline, binary-score) triple,
  which §1 closes by proof rather than by citation. Above the
  synthesis's 2 (direct hit, same dataset) only because no one
  paper contains the whole triple.
- **(3) Cannot be done by a trivial baseline — 4/20.** P(IK) +
  affine map reproduces the stake by construction; RLCR's q
  thresholded is the same abstention rule with identical
  gradients; MaxProb is the documented unbeaten baseline and the
  candidate's own kill condition concedes the stake may just be
  its monotone re-scale. Same as R2-9 (4) and R2-8 (4).
- **(4) Testable on public data — 18/20.** MMLU, MMLU-Pro,
  TruthfulQA, TriviaQA, Qwen2.5-7B-Instruct — all public and
  well specified, the right baselines named, the confidently-wrong
  slice the right slice. Loses 2 points because the test's
  second conjunct (linearity) is non-discriminating by
  construction, so a "pass" on it would carry no information.
- **(5) Falsifiable — 12/20.** The +3 pp conjunct and the
  rank-correlation kill condition are real and measurable, and
  the re-scale clause is a genuine falsifier. Loses 8 points
  because the linearity conjunct is satisfied by construction by
  any calibrated competitor (tautological, not falsifiable in
  any discriminating sense), and because a pass on +3 pp vs
  P(IK) would not distinguish R5-8 from P(IK)+affine — the
  experiment cannot tell "the mechanism works" from "the
  baseline, relabelled". Below R4-1's 16, whose falsifiability
  loss was only the RLVR indistinguishability; here one of the
  two conjuncts is vacuous.

**Total: 42/100 — KILL.** Below C3 (58), R2-2 (54), R4-1 (52)
and R3-1 (50); above only R2-8 (40) among round bests. Do not
build, do not reword, do not re-propose a stake/wager head trained
by a quadratic payoff in another form: the payoff is Brier in
disguise, the head is P(IK), and the wager is WALLA's.

## 6. Prior-art search log (2026-12-01, 10 distinct queries)

1. "language model wagering betting stake confidence answer
   quadratic payoff" → WALLA (NeurIPS 2026); Todasco
   arXiv:2512.05998.
2. "proper scoring rules LLM training Brier score answer
   distribution" → PSPO arXiv:2611.37158; RLCR arXiv:2507.16806.
3. "Kadavath P(IK) language models mostly know what they know
   confidence head" → arXiv:2207.05221.
4. "Confidence Tokens ICML 2026 learning to route LLMs" →
   Chuang et al., arXiv:2410.13284, ICML 2025 (not 2026).
5. "Gu prediction market betting forecasters when do prophets
   profit arXiv 2607.06166" → arXiv:2607.06166 confirmed.
6. "selective prediction learned confidence abstention LLM max
   probability baseline" → Varshney et al. arXiv:2203.00211
   (nothing beats MaxProb); arXiv:2008.09371 (trained calibrator).
7. "quadratic wagering payoff stake machine learning proper
   scoring rule Kelly betting" → Kelly criterion (Kelly 1956);
   betting-as-online-learning (Orabona & Pál 2016).
8. "Asaria label-free abstention LoRA LLM confidence abstain
   token 2608.26121" → arXiv:2608.26121 confirmed.
9. "WALLA decentralized aggregation LLM predictions wagering
   mechanisms NeurIPS 2026 arXiv" → WALLA full text verified:
   payout π_i = w_i(s − s_{−i} − c₃w_i), Theorem 3.3
   w* = [A_i]⁺/(2c₃), wager network on hidden states, MMLU eval.
10. "RLCR reinforcement learning calibration rewards Brier score
    confidence LLM ICLR 2026" → Damani et al.,
    arXiv:2507.16806, ICLR 2026 confirmed.

## 7. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be:
plain Qwen2.5-7B-Instruct greedy as the control; **max-prob
selective prediction** (Hendrycks & Gimpel 2017); **Kadavath
P(IK) head** trained on the same data, plus **P(IK) + affine map
s = max(0, (2p̂ − 1)/(2λ))** as the reparameterisation control —
the baseline this review predicts will tie R5-8 exactly;
**RLCR Brier-trained confidence, thresholded**; and **Asaria
label-free abstention LoRA**. All comparisons on MMLU test +
MMLU-Pro + TruthfulQA (multiple-choice) + TriviaQA, with the
confidently-wrong slice (baseline max-prob ≥ 0.9, answer wrong)
reported separately.

Pre-registered conjunctive kill threshold — all, or KILL (as
specified in the discovery file, with the reparameterisation
control added):

1. **Selective accuracy at 80% coverage beats the best baseline
   by ≥ 3 pp**, including beating P(IK) + affine map — not just
   max-prob — by ≥ 3 pp;
2. **Stake–accuracy relation linear through (0.5, 0) with
   R² ≥ 0.9**, AND the same fit computed for P(IK) + affine map
   does not also satisfy it (otherwise the conjunct is vacuous);
3. **Stake is not a monotone re-scale of max-prob**: Spearman
   rank correlation between stake and max-prob ≤ 0.95, and
   selective accuracy on the confidently-wrong slice beats
   max-prob gating by ≥ 3 pp;
4. **No drop on full-coverage accuracy** (MMLU ≤ 1 pp).

On the evidence of §1 this threshold is unreachable in
principle for bar (1) against the P(IK) + affine control: the
stake head and that control estimate the same quantity with the
same gradients, so a ≥ 3 pp win over it would require the
noisier-labelled estimator to beat the cleaner one on the
cleaner one's own estimand.

## 8. What would change the verdict

- A **proof or experiment showing the stake learns something
  p does not contain** — e.g. the stake head systematically
  beating P(IK) + affine map on the confidently-wrong slice by
  an amount no monotone transform of any correctness-probability
  estimate can achieve, with the information source identified
  (a hidden-state feature P(IK) cannot use, with P(IK) given
  the same head capacity and data). Note this would have to
  overcome §1: any such feature would also be usable by a
  Brier-trained head, so the win would attach to the feature,
  not to the wagering payoff.
- A **wagering payoff whose optimum is not an affine function
  of p** — e.g. a payoff with a genuinely different functional
  form (a non-monotone or multi-peaked optimum, a stake that is
  optimal at an interior p rather than monotone in it), so the
  stake is not a reparameterisation of a probability estimate.
  The current payoff's optimum is affine in p by construction;
  changing λ does not change this.
- **WALLA being retracted or shown not to train a wager head
  on hidden states** — it does, explicitly, so this is not a
  live possibility; listed only for completeness.
- Nothing about the test plan, the datasets, or the motivation
  would change the verdict: the failure is in the mechanism
  (a scoring rule in disguise + a published head + a published
  wager), not in the experimental design.

## 9. Next candidate to review

Per the round-5 ranking, the next reviews are R5-11 Surface-Key
Scrambling and R5-1 Trace-Length Invariance Loss
(`reviewer-agent/top-idea-round5-review-r5-11.md`,
`reviewer-agent/top-idea-round5-review-r5-1.md`). R5-11's
review must weigh ALIAS (arXiv:2610.29767) and DeconIEP (ACL
2026) against the claimed invertible per-pass remap; R5-1's
must weigh SimPO length-normalised reward and length-regularised
DPO/FiMi-RM against the claimed causal severing of length's
effect on the answer distribution. Neither carries a known
closed-form identity of the §1 kind, so their reviews will turn
on the locus-change question rather than on a proof.

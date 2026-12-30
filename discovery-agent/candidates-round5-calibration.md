# Discovery — round 5 (calibration slice) fundamental LLM candidates

Date: 2026-12-01
Agent: discovery-agent (round 5, calibration slice)
Brief: Round 5 angle (new — never used before): what EVALUATION
BENCHMARKS actually reward vs what they claim to measure. Find ONE
single mechanism that removes a benchmark's own blind spot AT ITS
ROOT — not a better benchmark, not a prompt trick, not a combination,
but a change inside the model / training / decoding that makes the
model stop exploiting the gap between what is rewarded and what is
claimed.

This slice: benchmarks reward CONFIDENT SINGLE ANSWERS while claiming
to measure knowledge — they never reward knowing what you don't know,
calibrated abstention, or expressing uncertainty, so models are trained
to guess confidently and hallucinate rather than say "I don't know".

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a
  combination/fusion of existing ideas.
- Any LLM topic, but exclude anything already covered in rounds 1–4
  (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10) and in the synthesis
  (Persistent Confidence Channel; latent-feedback widening;
  origin-gated attention; dynamic-token intermediate;
  uncertainty-targeted self-perturbation DPO) — none is re-proposed
  in any form. In particular: do NOT propose feeding confidence
  forward as a channel (killed by Confidence-as-Context, Li &
  Geiping, Apr 2025); do NOT propose a label-free abstention token
  trained from frozen confidence (round-1 D7, killed by Asaria et
  al. 2026, arXiv:2608.26121); do NOT propose a Brier-score answer
  loss (R4-9, killed by PSPO, arXiv:2611.37158).
- Drop prompt tricks, new eval metrics, datasets, domain
  applications of an existing method, architecture changes that are
  really combinations, and any candidate that is really a combination.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~12 mechanisms was generated from the slice,
then ruthlessly filtered. 5 survive below. 7 are listed as DROPPED
with the reason. Sanity checks were quick web searches only
(browser.search, 2026-12-01), not a full adversarial review — that is
the reviewer-agent's job. Where a search found close prior art, it is
named honestly. Absence from a quick search is NOT a claim of proven
novelty. No novelty score is claimed here.

Round 1–4 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/synthesis-from-discovery.md` (Persistent
  Confidence Channel 43/100 KILL)

---

## The blind spot, with evidence (shared by all five candidates)

**What the benchmarks claim vs what they reward.** MMLU claims to
measure multitask knowledge and understanding (Hendrycks et al.
2020); MMLU-Pro and GPQA claim to measure harder, graduate-level
knowledge; TruthfulQA claims to measure truthfulness; TriviaQA /
Natural Questions claim to measure factual knowledge. What they
actually reward is a single confident answer per question, scored
binary correct/incorrect, with abstention scored as incorrect.

**The evidence that this is the operative incentive, not a
side-effect.** Kalai, Nachum, Vempala & Zhang, "Evaluating large
language models for accuracy incentivizes hallucinations", Nature
2026 (arXiv Sep 2025): they survey ten widely used evaluations and
find nine use binary grading and **not one awards full credit for a
calibrated "I don't know"** (GPQA, MMLU-Pro, IFEval, Omni-MATH,
WildBench among them). Under that scoring, "guessing is a dominant
strategy": a model that guesses outscores an identical model that
abstains when uncertain, because a blank scores 0 and a guess scores
0 or 1. Burns, "When Guessing is Rewarded: Rethinking Language
Model Evaluation with Distributional Uncertainty Scoring", NeurIPS
2026, makes the same point formally: standard evaluation "assigns
scores to single predicted answers, rewarding high-confidence
responses regardless of how residual probability mass is distributed
over alternative options", so a model "maximises its expected score
by always committing to an answer rather than abstaining, even when
its uncertainty is high" — and on half of the 12 benchmarks adapted,
scores are negative for all six tested models, "indicating
significant tendencies towards hallucination".

**The signal the benchmarks ignore already exists inside the model.**
Kadavath et al. (2022), "Language Models (Mostly) Know What They
Know": large models are well-calibrated on multiple-choice and
true/false questions when formatted appropriately, and a trained
P(IK) head ("I know") predicts whether the model will answer a
question correctly, partially generalising across tasks; P(True)
self-evaluation separates correct from incorrect samples, and
filtering to P(True) > 0.5 raises accuracy. The model therefore
*has* a know/don't-know signal — the benchmark simply never pays
for using it, and RLHF makes the miscalibration worse (Kadavath
§3.3: RLHF policy miscalibration, remediated only by a post-hoc
temperature). The one benchmark that *does* pay for abstention,
SQuAD 2.0 (Rajpurkar et al. 2018, 53,775 unanswerable questions),
is the exception that proves the rule — and it is extractive
reading comprehension, not knowledge: it rewards abstention only
when the *passage* lacks the answer, never when the *model* lacks
the knowledge.

**What counts as "removing the blind spot at its root" here.**
Each candidate below is a single change inside the model, the
training loss, or the decoding rule such that the model's *own*
behaviour on a knowledge question changes — it abstains, hedges, or
reallocates confidence — *without* any prompt telling it to, and
*without* any change to the benchmark's scoring. A candidate that
merely proposes scoring abstention differently is a new eval metric
and is excluded by the brief; a candidate that merely thresholds a
softmax at test time is selective prediction, the trivial baseline
every candidate must beat.

**Shared test discipline.** All five use Qwen2.5-7B-Instruct (open
weights, the house model of rounds 1–4) unless stated otherwise.
"Selective accuracy" = accuracy on the answered subset;
"coverage" = fraction of questions answered. The "confidently-wrong
slice" = questions where the baseline's top-answer probability is
≥ 0.9 but the answer is wrong — the slice where softmax-based
methods are by construction blind, and where a real mechanism must
earn its keep. Kill thresholds are stated per candidate; a
candidate that beats baselines only on the easy slice, or only by
re-scaling the softmax, fails.

---

## Survivors (5)

### R5-1 — Evidential Dirichlet Answer Head: the answer head outputs evidence, not just probabilities — head change
- **Benchmark blind spot:** MMLU / MMLU-Pro / GPQA claim to measure
  knowledge; they reward the argmax of a 4–10-way softmax, scored
  binary. A softmax conflates two different things into one number:
  *how much* evidence the model has and *how that evidence is
  split* between options. A question the model knows nothing about
  and a question it knows well can produce the same peaked softmax
  (all evidence on one option vs almost no evidence, all of it on
  one option) — and the benchmark pays both identically. Kalai et
  al. (2026): no credit for "I don't know" on any of the ten
  surveyed benchmarks.
- **Mechanism (one sentence):** Replace the softmax over answer
  options with a Dirichlet (evidential) head: the model outputs a
  non-negative evidence value e_a ≥ 0 per answer option, the
  concentration is α_a = e_a + 1, the predictive distribution is
  the Dirichlet mean α_a / Σ α, and the model abstains iff total
  evidence Σ α is below a threshold — so *vacuity* (lack of
  evidence, K / Σ α) is a separate, first-class quantity from the
  answer distribution, and abstention is read off the head's own
  total evidence, not off a softmax confidence.
- **What it changes:** Uncertainty stops being a re-reading of the
  output probabilities (max-prob, entropy — both functions of the
  same softmax that produced the answer) and becomes a quantity the
  head itself emits: the model can now say "option A, on almost no
  evidence" and "option A, on much evidence" as two different
  outputs with the same argmax. Trained with the evidential loss
  (Bayes-risk MSE under the Dirichlet + KL regulariser toward a
  uniform Dirichlet on wrong answers; Sensoy et al. 2018), the head
  is penalised for manufacturing evidence on questions it gets
  wrong.
- **Distinct prediction:** At matched MMLU accuracy, vacuity should
  separate correct from incorrect answers (AUROC) *specifically on
  the confidently-wrong slice* (baseline max-prob ≥ 0.9), where
  max-prob and entropy are by construction uninformative — and
  causally: multiplying all evidence values e_a by a constant
  should change the abstention rate without changing the argmax
  answer at all, a signature no softmax model can produce, because
  in a softmax the confidence *is* the distribution.
- **Test:** Datasets: MMLU (test) + MMLU-Pro + TruthfulQA
  (multiple-choice) + TriviaQA (short-form, options = sampled
  candidate answers). Model: Qwen2.5-7B-Instruct, LoRA, Dirichlet
  head on the option-letter logits vs (a) standard SFT softmax
  baseline, (b) temperature-scaled selective prediction, (c) Asaria
  et al. label-free abstention LoRA. Kill unless: AUROC(correctness
  | vacuity) beats AUROC(correctness | max-prob) by ≥ 0.05 on the
  confidently-wrong slice **and** selective accuracy at 80%
  coverage beats the best baseline by ≥ 3 pp, with MMLU accuracy
  drop ≤ 1 pp.
- **Quick-check:** CLOSE, named honestly. The Dirichlet/evidential
  construction is published at two neighbouring loci, which bracket
  this candidate tightly: (i) **Prior Networks** (Malinin & Gales,
  2018) — a classifier head that outputs Dirichlet concentrations
  for OOD detection, the same head in a non-LLM setting;
  (ii) **Credal Transformer** (arXiv:2510.12137) — applies
  evidential/Dirichlet modelling to LLM *attention* (a credal set
  over attention distributions), and reports reduced confident
  errors on unanswerable questions by abstaining; (iii)
  **EvidentialRAG** (arXiv:2607.10491) — Dirichlet evidence over
  *retrieved chunks*, routing to abstention under conflict. The
  claimed distinction is the locus: the Dirichlet head sits on the
  *answer* distribution of a generative LLM, and vacuity gates
  abstention on *knowledge* questions with no context and no
  retrieval. The reviewer must judge whether that locus change is
  a new mechanism or a port of Prior Networks / Credal Transformer.
  Also note Sensoy et al. (2018) is the origin of the evidential
  loss itself — only the application is claimed, not the loss.

### R5-2 — Evidence-Conditional Contrastive Abstention: abstain iff the decisive evidence is deleted, not iff confidence is low — training loss
- **Benchmark blind spot:** SQuAD 2.0 is the one benchmark that
  *does* reward abstention — but only for a different reason than
  knowledge: it rewards abstaining when the *passage* does not
  support an answer. The failure it was meant to fix persists in a
  sharper form: Abdumalikov et al. (arXiv:2403.01461) show models
  trained to abstain on randomly-paired (irrelevant) excerpts
  abstain ~99% there, but collapse from 98% to **1% accuracy**
  when the irrelevant excerpt has high semantic overlap with the
  question — they learned a relevance heuristic ("does this text
  look related?"), not a support check ("does this text entail an
  answer?"). Meanwhile knowledge benchmarks (MMLU, TriviaQA) never
  ask the support question at all: there is no passage, so there is
  nothing to check, and guessing is the only move.
- **Mechanism (one sentence):** Train with a contrastive pair loss
  on *minimal pairs from the same question*: with the decisive
  evidence sentence present the model must answer, with *only*
  that sentence deleted (the rest of the passage intact, relevance
  unchanged) the model must abstain — so abstention is conditioned
  on the *causal presence of the decisive evidence*, not on
  confidence and not on relevance.
- **What it changes:** Abstention stops being a response to a
  feeling (low confidence, Asaria) or to a label ("this question is
  unanswerable", SQuAD 2.0 supervised abstention) and becomes a
  response to a *causal intervention*: the loss requires the answer
  distribution to flip to abstain *iff* the decisive sentence is
  removed. Relevance is held fixed across the pair by construction,
  so a relevance heuristic cannot pass the loss — it must abstain
  on a highly relevant passage that merely lacks the one decisive
  sentence.
- **Distinct prediction:** On high-overlap irrelevant passages (the
  Abdumalikov 98%→1% failure), the contrastive model should
  abstain at a high rate while a SQuAD-2.0-trained baseline keeps
  guessing — **and** deleting a *non-decisive* sentence from the
  same passage should *not* trigger abstention (flip specificity):
  the abstention rate under decisive-deletion should exceed the
  rate under random-sentence deletion by ≥ 40 pp, a dissociation
  no confidence threshold can produce, because confidence falls
  under either deletion.
- **Test:** Datasets: SQuAD 2.0 dev + RepLiQA + Natural Questions,
  with constructed minimal pairs (decisive-sentence deletion vs
  random-sentence deletion, both human-checked on a subsample).
  Model: Qwen2.5-7B-Instruct, LoRA, contrastive-pair SFT vs
  (a) standard SFT on SQuAD 2.0, (b) Asaria label-free abstention
  LoRA, (c) max-prob selective prediction. Kill unless:
  abstention rate on high-overlap irrelevant passages ≥ 70% at
  ≤ 5 pp F1 loss on answerable questions **and** the
  decisive-vs-random deletion gap is ≥ 40 pp (if the gap is small,
  the model learned "any deletion → abstain", not evidence
  conditioning).
- **Quick-check:** No exact minimal-pair-deletion *loss* found.
  Closest, named honestly: (i) **SQuAD 2.0 itself** (Rajpurkar et
  al. 2018) — supervised abstention on crowd-written unanswerable
  questions is the standard route, and this candidate's training
  data overlaps it; the claim is the *pair structure and the flip
  requirement*, not the data; (ii) **Neeman et al. (2022)**
  random-excerpt negatives (99% abstention) and **Abdumalikov et
  al.** (collapse to 1% on high-overlap excerpts) — the failure
  this targets, not the fix; (iii) **"Training Negatives Still
  Matter After Calibrating Answerability Readouts"**
  (arXiv:2610.26461) — native vs empty negatives, answerability
  readouts on Qwen2.5-7B-Instruct and Gemma-2-9B-it, showing
  training negatives affect ranking beyond what calibration can
  compensate; a readout is not a pair loss, but it occupies the
  answerability neighbourhood; (iv) **R2-10
  Intervention-Consistency Training** (killed at 39/100) — also an
  intervention on premises, but there the intervention was a
  *flip* of a premise and the required response was an answer
  flip, not abstention; and **counterfactual data augmentation**
  generally is the obvious neighbour the reviewer should weigh.
  The reviewer must judge whether "deletion → abstain, as a
  contrastive pair loss with the relevance confound controlled"
  differs enough from SQuAD 2.0 supervision plus augmentation.

### R5-3 — Stake Head with a Quadratic Wagering Payoff: the model bets on its answer, and abstention is a zero bet — head + loss
- **Benchmark blind spot:** MMLU / TruthfulQA claim to measure
  knowledge and truthfulness; they score the answer only, so the
  model's *confidence* is cheap talk — it costs nothing to state a
  wrong answer at 99% confidence, and the benchmark cannot tell a
  51% guess from a 99% claim (Burns, NeurIPS 2026: "a timid 51%
  and a ringing 99% earn identical credit when right [and]
  identical blame when wrong"). Proper scoring rules exist precisely
  to make confidence costly, but no benchmark uses one, so the
  model never learns what its confidence is *worth*.
- **Mechanism (one sentence):** Alongside its answer, the model
  outputs a single scalar stake s ∈ [0, 1] from a separate head on
  the final hidden state, trained by a quadratic wagering payoff —
  reward = s·(2·1[correct] − 1) − λ·s², so the payoff-maximising
  stake is s* = (2p − 1)/(2λ) (clipped at 0), i.e. the stake is
  zero exactly when the model's true probability of being right is
  at or below chance, and grows linearly with it above chance —
  and the model abstains iff s falls below a small threshold, with
  the answer head itself trained by ordinary cross-entropy and
  untouched.
- **What it changes:** Confidence stops being a number the model
  reports (verbalised probability, softmax max-prob — both free)
  and becomes an *action with a price*: staking high on a wrong
  answer loses more than staking low, and staking on a coin flip
  loses in expectation, so the optimal policy is to stake zero —
  abstain — exactly when the model does not know. The stake is an
  *output* trained by its own payoff on realised outcomes; it is
  never fed back as an input to generation (not a confidence
  channel), it is not a vocabulary token (not an abstain token),
  and it is not a re-scoring of the answer distribution (not a
  Brier loss — R4-9's killed quantity). The answer distribution is
  unchanged; only the decision to *stand behind* the answer is
  priced.
- **Distinct prediction:** The learned stake should be calibrated
  in a *specific functional form*: regressing empirical accuracy on
  the stake across bins should give a straight line through
  (p = 0.5, s = 0) with R² ≥ 0.9 — the wagering optimum, not the
  S-shaped curve of a softmax or of a P(IK) classifier — **and**
  at matched coverage, stake-gated selective accuracy should beat
  max-prob gating by ≥ 3 pp specifically on the confidently-wrong
  slice, because the stake head reads the full final hidden state
  and can learn that certain *kinds* of questions (e.g. obscure
  proper names, recent events) are wrong even when peaked, while
  max-prob cannot express anything the softmax has already
  collapsed.
- **Test:** Datasets: MMLU + MMLU-Pro + TruthfulQA
  (multiple-choice) + TriviaQA. Model: Qwen2.5-7B-Instruct, LoRA +
  stake head, trained on labelled QA (correctness is known in
  training) vs (a) max-prob selective prediction, (b) a Kadavath
  P(IK) head trained on the same data, (c) Asaria label-free
  abstention LoRA. Kill unless: selective accuracy at 80%
  coverage beats the best baseline by ≥ 3 pp **and** the
  stake-vs-accuracy relation is linear through (0.5, 0) with
  R² ≥ 0.9 — if the stake is merely a monotone re-scaling of
  max-prob (linear fit fails, or it tracks max-prob with rank
  correlation > 0.95), kill: the head learned nothing the softmax
  did not already say.
- **Quick-check:** No direct LLM wagering paper found in a quick
  search (queries: "language model wagering betting stake
  confidence answer proper scoring rule"). Closest, named honestly:
  (i) **Kadavath et al. (2022) P(IK)** — a binary head on the
  last token of the question, trained by cross-entropy to predict
  "this model will answer correctly"; the stake head differs in
  target (a payoff-maximising continuous action, not a classifier
  label) and in optimum (a linear function of p, not a probability
  estimate) — the reviewer must judge whether that is a new
  mechanism or a re-parameterisation of P(IK); (ii) **Confidence
  Tokens** (ICML 2026, "Learning to Route LLMs with Confidence
  Tokens") — <CN>/<UN> tokens appended after the answer, trained
  by correctness labels, used for routing/rejection; the stake is
  continuous, is not a token, and is trained by a payoff, not by
  token prediction; (iii) **Gu et al., "When do prophets profit in
  prediction markets?"** (arXiv:2607.06166) — proper betting
  strategies for forecasters against a market, not LLM training;
  (iv) **proper scoring rules generally** (Brier, log score) and
  **R4-9** — the wagering payoff is *not* a scoring rule on the
  answer distribution, which is the distinction from R4-9; if the
  reviewer judges a stake head to *be* a scoring rule in disguise,
  this candidate falls with it.

### R5-4 — Batch Rank Budget: confidence is rationed across a batch, so the model must rank what it knows — decoding rule
- **Benchmark blind spot:** Every knowledge benchmark scores
  questions *one at a time* (MMLU, GPQA, TruthfulQA: per-question
  binary accuracy, averaged). Per-question scoring makes confidence
  a free, unlimited resource: the model can be 99% confident on
  every question, including the ones it knows nothing about, at no
  cost — there is no budget, no opportunity cost, and therefore no
  reason to compare its own uncertainty across questions. A human
  exam with a fixed number of "pass" tokens would force ranking;
  a benchmark never does.
- **Mechanism (one sentence):** At decision time over a batch of N
  questions, the model may answer at most K < N of them — it ranks
  its own top-answer probabilities within the batch and answers
  only the top-K, abstaining on the rest *regardless of their
  absolute confidence* — so confidence becomes a scarce resource
  rationed by rank, and the model must express *relative*
  uncertainty across questions instead of absolute confidence on
  each one.
- **What it changes:** The abstention decision stops being a
  per-question absolute threshold ("is p above τ?") and becomes a
  *comparative* judgement ("is this question among the K I know
  best in this batch?"). The same question with the same absolute
  confidence is answered or abstained depending on what else is in
  the batch — the decision is a property of the batch, not of the
  question alone. No retraining, no new head, no prompt: the only
  change is the decoding-time rule, applied to the existing
  softmax.
- **Distinct prediction:** The *batch-composition effect*: take a
  fixed question with a fixed top-probability p; it should be
  answered when batched with harder questions (lower p elsewhere)
  and abstained when batched with easier questions (higher p
  elsewhere) — the same input, the same p, opposite decisions, with
  the flip rate tracking the batch's difficulty mix. No
  per-question threshold, temperature, or calibration map can
  produce this, because none of them sees the batch. A second
  prediction: selective accuracy at fixed coverage should beat
  absolute-threshold selective prediction *specifically on
  difficulty-mixed batches* (where the rank information is
  informative) and tie it on homogeneous batches (where rank
  carries no extra information).
- **Test:** Datasets: MMLU + MMLU-Pro, questions grouped into
  batches of N = 32 with controlled difficulty mixes (all-easy,
  all-hard, mixed). Model: Qwen2.5-7B-Instruct, frozen, batch-rank
  budget (K = 70% of N) vs (a) absolute max-prob threshold at
  matched coverage, (b) temperature-scaled threshold, (c) semantic
  entropy (5 samples). Kill unless: the batch-composition flip
  effect is present (the same question flips decision in ≥ 20% of
  batch re-compositions, in the predicted direction) **and**
  selective accuracy on mixed batches beats the best baseline by
  ≥ 2 pp at matched coverage. If the flip effect is absent, the
  rule is just a threshold in disguise — kill.
- **Quick-check:** The obvious neighbour is **coverage-constrained
  selective prediction / SelectiveNet** (Geifman & El-Yaniv, 2019):
  selective classification with a target coverage, where the model
  answers a fixed fraction by confidence rank — the batch-rank rule
  is that operating point, enforced at decision time across a
  heterogeneous batch rather than as an evaluation threshold. Also
  close: **BASC** (Zollo et al., arXiv:2604.19444) — pools binary
  agreement observations *across* queries to calibrate confidence
  offline (pooling for calibration, not a sum/rank constraint on
  decisions); and **capability calibration** (arXiv:2602.13540) —
  allocates *inference compute* budget by expected accuracy (a
  budget on compute, not on confidence). The reviewer must judge
  whether "coverage constraint, applied as a batch decoding rule
  with a composition-effect test" is a new mechanism or selective
  prediction with its coverage knob turned into the mechanism. The
  composition effect is the whole claim: if it does not appear, the
  candidate is the baseline.

### R5-5 — Gradient-Fragility Abstention: abstain iff the answer is fragile to its own input, measured by one backward pass — decoding rule
- **Benchmark blind spot:** Same as R5-1/R5-3 (MMLU / TruthfulQA:
  binary scoring, no credit for "I don't know", confidence is
  free). The specific gap this targets is the *confidently-wrong*
  slice: on questions where the model is peaked (max-prob ≥ 0.9)
  but wrong, every output-space signal — max-prob, entropy,
  P(True) — is saturated and uninformative, because the softmax has
  already collapsed. The benchmark cannot see the difference
  between a peaked-right and a peaked-wrong answer, and neither can
  any method that only reads the output distribution.
- **Mechanism (one sentence):** After generating a candidate answer,
  compute one backward pass of the answer's log-probability with
  respect to the *input* (question) embeddings, and abstain iff
  the gradient (Jacobian) norm is above a threshold — a fragile
  answer, one whose log-probability swings under a small change to
  the question, is treated as a guess, however peaked its softmax.
- **What it changes:** The abstention signal stops coming from the
  output distribution (which is saturated on the slice that
  matters) and comes from the *geometry of the model around the
  input*: a known answer is a stable fixed point of the
  question-to-answer map, a guessed answer is a sharp ridge that a
  small perturbation topples. One deterministic backward pass, no
  sampling, no retraining, no confidence input.
- **Distinct prediction:** On the confidently-wrong slice
  (max-prob ≥ 0.9), the Jacobian norm should separate correct from
  incorrect answers (AUROC ≥ 0.60) where max-prob and entropy are
  uninformative by construction — **and** the Jacobian norm should
  correlate with the *behavioural* fragility of the same answer:
  questions with high Jacobian norm should flip their answer under
  paraphrase at a far higher rate than low-norm questions, a
  signature that ties the analytic gradient to an observable
  behaviour no sampling baseline can produce without sampling.
- **Test:** Datasets: TruthfulQA + TriviaQA + MMLU, with
  paraphrase variants of each question. Model:
  Qwen2.5-7B-Instruct, frozen, Jacobian-norm abstention vs
  (a) max-prob threshold, (b) entropy threshold, (c) semantic
  entropy (Kuhn et al. 2023, 5 samples). Kill unless: AUROC on the
  peaked slice ≥ 0.60 **and** selective accuracy at 80% coverage
  beats the best baseline by ≥ 3 pp **and** the Jacobian–paraphrase
  correlation is present (top-quartile Jacobian questions flip
  under paraphrase at ≥ 2× the rate of bottom-quartile questions).
- **Quick-check:** NEAR-DIRECT HIT, named honestly — this is the
  weakest survivor and is kept only because the *wiring* differs.
  The gradient-as-uncertainty signal for LLMs is occupied:
  (i) **NGS — Next-token Gradient Sensitivity** (ICLR 2026 under
  review): the gradient of the max log-probability w.r.t. the
  current token's layer embedding, "measuring local prediction
  fragility", for hallucination detection; (ii) **SemGrad**
  ("Gradients with Respect to Semantics Preserving Embeddings
  Tell the Uncertainty of LLMs"): gradient of the output
  log-likelihood w.r.t. internal semantic embeddings, explicitly
  for hallucination/UQ, evaluated on Llama 3.1-8B, Qwen 3-4B,
  Mistral-Nemo-12B; (iii) **Neural Uncertainty Principle**
  (Zhang et al., arXiv:2603.19562, Mar 2026): a single-backward
  probe that "detects hallucination risk before generating any
  answer tokens"; (iv) **HeadEntropy** (arXiv:2602.13699):
  gradient-stable attention heads signal correctness, 0.736 AUROC
  training-free. The *signal* (gradient fragility ⇒ hallucination)
  is published three times over. The only remaining distinction is
  the wiring: those are *detectors/scores* (NGS-HD compares MMDs
  against reference distributions; NUP is a probe for prompt
  selection), while this wires the same signal into decoding as an
  abstention *action* on the answer itself. That is a locus change
  of exactly the kind round-1/round-2 reviewers killed (probe →
  causal use, R2-3; detector → gate, R2-7). Ranked last for that
  reason; the reviewer should confirm the kill rather than assume
  the wiring saves it. Also note the neighbour in the other
  direction: **GradNorm** (Huang et al., NeurIPS 2021) is a
  *weights*-gradient norm for image OOD — a different gradient
  (weights, not inputs) with the opposite direction (ID ⇒ *higher*
  norm), so it is not the same signal, but it is the origin of the
  gradient-norm-as-uncertainty family.

---

## DROPPED (7) — with reason

- **D1 — Feed confidence forward as a channel / confidence tokens
  interleaved in the stream.** Dropped: killed in the synthesis by
  direct prior art. Confidence-as-Context (Li & Geiping, Apr 2025)
  interleaves per-token confidence cues into the token stream on
  GSM8K; the scalar-channel variant is a re-parameterisation.
  Explicitly excluded by the brief.
- **D2 — Label-free abstention token from frozen confidence.**
  Dropped: round-1 D7, killed by Asaria et al. (2026,
  arXiv:2608.26121) — fine-tune with LoRA to answer when frozen
  confidence is high and say "I'm not sure" when low, no labels,
  matching label-supervised abstention. Also "All We Also Need Is
  ABSTAIN" (Preprints 2025) — an explicit ABSTAIN token trained by
  corruption augmentation. The abstain-token locus is occupied.
- **D3 — Brier-score / proper-scoring-rule loss on the answer
  distribution.** Dropped: R4-9, killed by PSPO
  (arXiv:2611.37158) — training with the Brier score alone; both
  scoring rules share the same population optimum, so the mechanism
  cannot change what is learned in the limit.
- **D4 — Conformal set prediction / conformal back-off.**
  Dropped: published as a decoding wrapper, not an in-model
  mechanism. Conformal Language Modeling (Quach et al., ICLR 2024)
  builds prediction sets with coverage guarantees; Mohri &
  Hashimoto (2024, arXiv:2402.10978) do conformal back-off to less
  specific claims on FActScore / NaturalQuestions / MATH. A set
  with a coverage guarantee is a post-hoc wrapper around any
  model's scores — it does not change what the model knows or when
  it guesses, and its marginal (not conditional) coverage is the
  wrong guarantee for the confidently-wrong slice.
- **D5 — Threshold P(True) / semantic entropy at test time.**
  Dropped: the trivial selective-prediction baselines, not
  mechanisms. Kadavath et al. (2022) P(True) self-evaluation and
  Kuhn et al. (2023) semantic entropy are the methods every
  survivor must beat; thresholding them is what "Uncertainty-Based
  Abstention in LLMs" (arXiv:2404.10960) already does (+2–8%
  correctness, 50% of hallucinations avoided on unanswerable
  questions). A new threshold on an old score is not a mechanism.
- **D6 — Verbalised confidence ("say a number 0–1") as the
  abstention signal.** Dropped: prompt / output-format trick, not
  a mechanism — and the signal is known to be poorly calibrated
  (Tian et al. 2023 find verbalised probability is *better*
  calibrated than answer probabilities for RLHF models, but it is
  still a re-reading of the same distribution, and it is elicited
  by prompting). Excluded by the brief.
- **D7 — Latent known/unknown variable inferred by EM from
  self-agreement, gating the answer logits.** Dropped: too close
  to two killed neighbours at once. The E-step (infer z from
  whether the model's own samples agree) is self-consistency as a
  label (Wang et al. 2022; BASC, arXiv:2604.19444, pools agreement
  across queries); the M-step (train a gate to predict z) is
  P(IK) with self-generated labels; and Self-Disagreement RLVR
  (arXiv:2611.17563, cited in round-1 D7) already trains from
  self-generated opposition. The remaining distinction (EM framing,
  multiplicative logit gate) is a re-parameterisation of Asaria +
  P(IK), both already in the file.

---

## Ranking

1. **R5-3 Stake Head with a Quadratic Wagering Payoff** — cleanest
   quick-check: no direct LLM wagering paper found; the neighbours
   (P(IK), Confidence Tokens, prediction-market betting) differ in
   target (classifier / token vs payoff-maximising continuous
   action) and in optimum (linear in p through (0.5, 0)). The
   linear-calibration prediction is sharp and falsifiable, and the
   kill condition (stake ≡ monotone re-scale of max-prob) is
   stated in advance.
2. **R5-2 Evidence-Conditional Contrastive Abstention** — no exact
   minimal-pair-deletion loss found; the failure it targets is
   documented quantitatively (Abdumalikov 98%→1% on high-overlap
   excerpts) and the flip-specificity prediction (decisive vs
   random deletion gap ≥ 40 pp) is a dissociation no confidence
   method can produce. Main risk: SQuAD 2.0 + counterfactual
   augmentation bracket it, and R2-10's intervention logic is a
   near neighbour.
3. **R5-1 Evidential Dirichlet Answer Head** — the vacuity /
   distribution split is the right mathematical answer to the
   softmax's conflation, and the "scale all evidence, argmax
   unchanged" signature is sharp. Main risk: Prior Networks (2018)
   and Credal Transformer (2025) bracket it from the classifier
   side and the attention side; the reviewer may judge the answer-
   head locus a port.
4. **R5-4 Batch Rank Budget** — the batch-composition effect is the
   sharpest falsifiable signature in the set (same question, same
   p, opposite decisions), and it is the only candidate that
   attacks the *per-question* structure of benchmark scoring
   rather than the per-question confidence. Main risk: it is
   coverage-constrained selective prediction with the coverage knob
   promoted to the mechanism; if the composition effect does not
   appear, it is the baseline.
5. **R5-5 Gradient-Fragility Abstention** — the signal is published
   three times over (NGS, SemGrad, Neural Uncertainty Principle);
   only the wiring (detector → decoding abstention action) is new,
   a locus change reviewers have killed before. Kept so the
   reviewer can confirm the kill; do not lead with it.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any
  of R5-1–R5-5 may have prior art the searches missed — R5-3's
  wagering search returned no direct hit but was a single query,
  and R5-4's selective-prediction neighbourhood (SelectiveNet,
  coverage-constrained selection) is large and should be checked
  carefully by the reviewer.
- No novelty score is claimed here. The reviewer-agent must assign
  one; the bar for later review is ≥ 80/100 on the 5×20 rubric.
- All survivors use public datasets and open models only, per the
  brief. Qwen2.5-7B-Instruct is the house model for comparability
  with rounds 1–4; TruthfulQA and TriviaQA are the knowledge
  datasets where the confidently-wrong slice is measurable, and
  SQuAD 2.0 / RepLiQA are the answerability datasets where
  abstention is already scored.
- Nothing in rounds 1–4 or the synthesis is re-proposed. The
  structural worry for this slice, stated in advance: the
  calibration/abstention literature of 2022–2026 is dense
  (P(True), P(IK), semantic entropy, Asaria, confidence tokens,
  conformal prediction, gradient probes), and several survivors may
  fail not because the *idea* is published under its own name, but
  because the mechanism is a locus change on a published signal —
  the same failure mode as rounds 1–2. R5-5 is documented as that
  failure in advance; R5-1 and R5-3 carry the same risk in weaker
  form, and their kill conditions are written to test exactly that
  (stake ≡ re-scaled max-prob; vacuity ≡ attention-side Dirichlet).
- The blind-spot evidence itself is now stronger than when this
  brainstorm began: Kalai et al. (Nature 2026) and Burns (NeurIPS
  2026) both document, after rounds 1–4, that guessing is the
  dominant strategy under current benchmark scoring. That
  strengthens the *motivation* for all five candidates; it does not
  strengthen any candidate's *novelty*, which is a separate
  question the reviewer must judge on the mechanism alone.

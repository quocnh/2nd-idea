# Full adversarial novelty review — R5-1 Trace-Length Invariance Loss

Date: 2026-12-01
Reviewer-agent. Candidate: R5-1, from `discovery-agent/candidates-round5.md`
(section R5-1) and `discovery-agent/candidates-round5-surface.md` (section R5-1).
Round-5 angle: what evaluation benchmarks reward vs what they claim to measure;
surface-form slice (length / verbosity).

## 1. The candidate, restated precisely

- **Blind spot:** RLHF reward models and LLM judges reward longer responses.
  Singhal et al. 2023: a purely length-based reward reproduces most RLHF
  gains. Zheng et al. 2023: zero-information padding preferred 91.3% of the
  time by two LLM judges.
- **Mechanism:** During training, the model's final-answer distribution is
  penalised by a KL invariance loss between the distribution conditioned on
  a short reasoning trace and the distribution conditioned on the same trace
  padded with filler / restatement:
  `L_inv = KL( p(a | q, trace_short) || p(a | q, trace_short + filler) )`.
  The answer the model assigns probability to cannot change when the trace
  gets longer.
- **Claimed distinction:** length stops being a channel through which reward
  can flow into the answer. It does not price length (R4-7), does not debias
  the scorer (SimPO, FiMi-RM), and does not change the reward — it severs
  length's causal effect on the answer distribution inside the generator.
- **Test:** GSM8K + MATH-500 with filler-insertion variants and a step-count
  split; Qwen2.5-7B-Instruct, LoRA; invariance loss vs standard SFT vs
  length-penalised RL. Kill unless filler-KL falls by ≥80% vs baseline AND
  accuracy on the 5+ step slice drops by ≤1 pp.
- **Distinct prediction:** filler insertion leaves the answer distribution
  unchanged (KL ≈ 0); accuracy gain from genuinely needed extra steps is
  unchanged — a dissociation between length and steps.

## 2. Prior-art searches performed (11 distinct queries, 2026-12-01)

1. Length bias / verbosity bias in RLHF and LLM judges (Singhal 2023).
2. SimPO length-normalised reward in DPO (Meng et al., NeurIPS 2024).
3. FiMi-RM length debiasing of the reward model (ACL 2026).
4. Length-regularised DPO / length debias in reward models.
5. Consistency training, KL divergence, paraphrase invariance of the answer
   distribution in LLMs.
6. R-Drop consistency regularisation, bidirectional KL between output
   distributions.
7. Reasoning trace length, filler padding, chain-of-thought length.
8. Length-controlled win rate, length penalty, concise reasoning, token budget.
9. e1 adaptive control of reasoning effort, J = E[R − λT].
10. Consistency loss fine-tuning, paraphrase-augmented training, KL on the
    answer.
11. ODIN dual-head reward model decoupling length from quality.

## 3. Closest prior art (with citations)

### 3.1 The loss itself is published: KL consistency between answer distributions under meaning-preserving alterations

**Elazar, Kassner, Ravfogel & Ravichander, "Measuring and Improving
Consistency in Pretrained Language Models", TACL 2021, arXiv:2102.01017.**
Consistency is defined as invariance of behaviour under meaning-preserving
alternations in the input. The paper proposes exactly a KL-divergence loss
to align the model's predicted distributions across paraphrases of the same
query, and demonstrates improved consistency on BERT after training with it.
R5-1 is the same loss form (KL between output distributions under two
versions of the same content), with the alteration changed from
"paraphrase the query" to "pad the trace with filler". Filler padding is a
meaning-preserving alteration of the conditioning context; paraphrase is a
meaning-preserving alteration of the query. The loss, the invariance goal,
and the construction (two views of the same content, KL between the
resulting distributions) are identical. This is the nearest direct hit on
the *mechanism*, as opposed to the goal.

**Kumar, "Striking a Balance: Alleviating Inconsistency in Pre-trained
Models for Symmetric Classification Tasks", arXiv:2203.13491 (2022).**
A drop-in fine-tuning objective based on KL or Jensen–Shannon divergence
added to cross-entropy, requiring the output distribution to be invariant
under a meaning-preserving transformation of the input (here, swapping the
order of two inputs). Same construction again: CE + a KL/JS consistency
term enforcing invariance of the output distribution under an input
transformation that should not matter. R5-1 swaps in a different
transformation (trace padding) and a different output (the answer
distribution of a generative LLM rather than a classifier label).

**Liang et al., "R-Drop: Regularized Dropout for Neural Networks",
arXiv:2106.14448, NeurIPS 2021.** Bidirectional KL divergence between the
output distributions of two sub-models on the same input, added to the
task loss. The KL-between-two-distributions-of-the-same-content
regulariser is textbook by 2021 and widely used in LLM fine-tuning. R5-1
replaces "two dropout sub-models" with "two trace lengths" as the source
of the two distributions. That is a change of *what varies*, not of the
regulariser.

Together, Elazar (2021), Kumar (2022) and R-Drop (2021) establish that
"KL between output distributions under a meaning-preserving variation,
added to the task loss" is a standard, decade-old tool. R5-1 contributes
one new choice of variation: filler-padding of the reasoning trace.
A new augmentation dimension is not a new mechanism — it is a new
application of a published loss, of exactly the kind this project has
killed repeatedly (R2-3 probe → causal use; R2-5 prompt → mask;
R4-1 RL reward → SFT mask; R4-3 RL reward → SFT loss weight).

### 3.2 The goal is published five times over in the length-debiasing literature

The candidate's goal — make length unable to change what gets rewarded or
selected — is the stated goal of the entire length-bias literature.
Only the locus differs (scorer/reward vs generator):

- **SimPO, Meng, Xia & Chen, "SimPO: Simple Preference Optimization with
  a Reference-Free Reward", arXiv:2405.14734, NeurIPS 2024.** Implicit
  reward `r = (β/|y|) log π(y|x)`: the average log-probability of a
  sequence, i.e. length-normalised. Prevents the model from exploiting
  response length to achieve higher reward. Changes the reward, not the
  answer distribution.
- **FiMi-RM, Zhao et al., "Bias Fitting to Mitigate Length Bias of Reward
  Model in RLHF", arXiv:2505.12843, ACL 2026.** Learns the non-linear
  length–reward relation with a fitting model and decouples length from
  reward while preserving preference modelling. Fixes the scorer.
- **ODIN, Chen et al., "ODIN: Disentangled Reward Mitigates Hacking in
  RLHF", arXiv:2402.07319, ICML 2024.** Two-head reward model; the
  length-correlated head is discarded in RL, eliminating the reward's
  correlation with length (Pearson 0.451 → −0.03). Fixes the scorer.
- **Length-regularised DPO, Park et al., "Disentangling Length from
  Quality in Direct Preference Optimization", arXiv:2403.19159 (2024).**
  Regularisation that prevents length exploitation in DPO; up to 20%
  improvement in length-controlled win rate.
- **SamPO, "Eliminating Biased Length Reliance of DPO via Down-Sampled
  KL Divergence", arXiv:2406.10957.** Down-samples the KL terms to remove
  DPO's length reliance; +5–12% over DPO. Note: this one already uses KL
  machinery to remove length reliance inside DPO.
- **e1, Kleinman et al., "e1: Learning Adaptive Control of Reasoning
  Effort", arXiv:2510.27042 (Oct 2025).** Frames the objective as
  `J = E[R − λT]` and trains adaptive effort control by RL; 1.9–3.7× CoT
  length reduction at matched accuracy. This is R4-7's killer and the
  length-pricing pole of the literature.
- **Length-controlled evaluation, Dubois et al. 2024 (AlpacaEval LC):**
  the field's settled fix is to model the length bias in the *metric* and
  subtract it, not to make the generator invariant.

None of these is the same *object* as R5-1's KL loss (see §4). But all of
them are the same *goal*, and the project has consistently held that
moving a published goal from the scorer/reward into the generator via a
standard loss is a locus change, not a new mechanism.

### 3.3 The trace-length neighbourhood is itself active

- **Wang et al., "Does Verbose Chain-of-Thought Really Help?",
  arXiv:2606.30128.** Controlled filler / verbosity interventions on CoT:
  length-matched non-reasoning filler recovers none of the verbose-trace
  gain; extra tokens leave accuracy essentially unchanged for
  independently-trained reasoners. The filler-insertion intervention the
  candidate proposes as its *test* is already an established experimental
  manipulation — the candidate's test is a published probe, and its
  headline result (filler does nothing) is close to already known.
- **Chain of Draft and trace-pruning work (2025–2026):** ~92% of a
  verbose trace is removable at matched accuracy; reasoning length is
  already known to be largely stylistic rather than load-bearing. This
  weakens the premise that trace length exerts a strong causal effect on
  the answer that needs severing: if filler already barely moves the
  answer, the KL loss is severing a weak causal link.

### 3.4 Neighbours inside this project

- **R4-7 Earn-Your-Tokens (per-token price λ on length).** Distinct from
  R5-1: R4-7 prices length; R5-1 constrains the answer distribution. The
  candidate is not a re-proposal of R4-7, and that distinction is real.
  But both target the same quantity (length's influence on the answer),
  and R4-7 was itself near-killed by e1 (arXiv:2510.27042), which frames
  exactly `J = E[R − λT]`.
- **R4-1 Answer-Only Loss (CE on answer tokens only).** Distinct loss,
  but note the interaction in §5: the trivial baseline that threatens
  R5-1 is filler-augmented SFT with answer-only CE — i.e. R4-1's loss on
  R5-1's data. R4-1 was itself judged the same objective as RLVR in a
  different optimiser.
- **R5-2 Output-Format Consistency Loss (same round).** R5-2 is the
  *identical mechanism template* — KL consistency of the final-answer
  distribution across variations — with the variation dimension swapped
  from trace length to output format. The discovery file ranks R5-2 as
  near-killed by Liu et al. 2026 multi-format training. If the
  KL-consistency-over-variations construction is not a new mechanism for
  format, it is not one for length either; the two must be judged by the
  same standard. R5-1's variation dimension (length) has a *denser*
  prior-art neighbourhood than R5-2's (format), so R5-1 cannot survive
  on grounds that would kill R5-2.

## 4. The key question: invariance loss vs length-normalised reward — same quantity in a different optimiser?

**The narrow charge, taken literally, fails — but the candidate still dies.**

SimPO's object and R5-1's object are genuinely different mathematical
quantities:

- SimPO: a scalar reward for a whole response, `r = (β/|y|) log π(y|x)`,
  used inside a Bradley–Terry preference loss over *pairs of responses*.
  It normalises the score of a completed sequence by its length.
- R5-1: a divergence between two conditional distributions over the
  *answer*, `KL(p(a | short trace) || p(a | long trace))`, used as a
  regulariser alongside the task loss. It constrains what the model
  believes about the answer given two contexts.

These are not the same quantity. SimPO cannot express "the answer
distribution must not move when the trace is padded", because SimPO never
compares two conditionings of the same answer — it compares two different
responses. The discovery file's defence on this narrow point is correct,
and a reviewer who killed R5-1 *solely* by asserting identity with SimPO
would be wrong.

**But that is not the kill. The kill is two steps up:**

1. **The loss is a textbook consistency regulariser, not a new
   primitive.** Elazar (2021) already published KL-between-distributions-
   under-meaning-preserving-alteration as a training loss; R-Drop (2021)
   and Kumar (2022) published the same construction in neighbouring
   forms. R5-1 instantiates that construction with a new alteration
   (filler padding). Under this project's established standard, a new
   augmentation plugged into a published loss is an application, not a
   mechanism — the same standard that killed R2-3 (probe → causal use),
   R2-5 (prompt → mask), R4-1 (RL reward → SFT mask) and R4-3 (RL reward
   → SFT loss weight). R5-1 is the same move once more: length-debiasing
   moved from the scorer/reward (SimPO, FiMi-RM, ODIN, SamPO,
   length-regularised DPO) into the generator via a standard KL loss.
   The locus changed; the quantity being made length-independent (what
   the model is rewarded for / what it commits to) did not change in any
   way that produces a new prediction. The round-4 failure mode is
   therefore present in substance even though the literal "same quantity"
   charge against SimPO fails: it is the same *goal*, pursued with a
   published *tool*, at a new *locus*.
2. **The filler-padding construction is data augmentation, and the loss's
   marginal contribution over augmentation is unproven and mathematically
   suspect (see §5).** What is new in R5-1 reduces to: train on traces
   padded with filler. That is an augmentation scheme. The KL loss on top
   of it is the standard consistency regulariser for exactly that scheme.

So: not "SimPO in a different optimiser". Rather: "Elazar/R-Drop
consistency loss applied to a filler-padding augmentation, in service of
a goal SimPO/FiMi-RM/ODIN already pursue at the scorer". That is a
combination of a published loss and a published goal, joined by a new
augmentation — and a combination is an automatic fail under the brief.

## 5. The decisive argument: the trivial baseline ties the headline metric

The candidate's kill metric is filler-KL — the very quantity its loss
minimises. That is circular on its own, but the deeper problem is that a
trivial baseline achieves the same metric without any new loss:

**Baseline: SFT on filler-augmented data with plain answer cross-entropy.**
Take the same training pairs the candidate constructs (short trace and
filler-padded trace, same gold answer) and train with ordinary CE on the
answer under both contexts, no KL term. Then:

- `L_CE(short) = −log p_short(gold)` and `L_CE(long) = −log p_long(gold)`.
- As both CE terms go to zero, both distributions converge to the same
  one-hot distribution on the gold answer — hence
  `KL(p_short || p_long) → 0` automatically.

The KL invariance loss is mathematically redundant with answer CE on
augmented data, *on the candidate's own headline metric*. The KL term can
only matter where the model is wrong or uncertain — where it would enforce
that the model is *consistently wrong in the same way* under both traces,
which is not obviously desirable and is not what the accuracy test
measures. The candidate names "standard SFT" and "length-penalised RL" as
baselines but does **not** name the filler-augmented SFT baseline — the
one that shares its data and differs only by omitting the KL term. That
ablation is the experiment that would isolate the loss from the
augmentation, and it is missing from the test plan. Until it is run, the
honest reading is that R5-1's effect is the augmentation's effect, and
augmentation is not a mechanism.

Two further weaknesses compound this:

- **Test-validity gap.** The "long trace" in training is a short trace
  plus *artificially inserted* filler. A real model's naturally long trace
  is not a short trace plus filler; it is a different generation. The
  filler-KL test therefore measures invariance to the training
  augmentation, not invariance to natural verbosity. A model can pass
  filler-KL and still shift its answer under a naturally long trace.
  The kill threshold measures the intervention, not the deployed
  behaviour.
- **The loss rewards trace-insensitivity in general.** The KL term as
  stated penalises *any* movement of the answer distribution when the
  trace lengthens. The only thing stopping the model from satisfying it
  by learning to ignore late trace tokens entirely — which would destroy
  genuinely-needed long reasoning — is the simultaneous CE term. The
  5+ step accuracy guard (≤1 pp drop) is the right guard, but it means
  the CE term, not the KL term, is doing the work of preserving real
  reasoning. The mechanism's success condition depends on the old loss,
  not the new one.

## 6. What is genuinely new (credited honestly)

- No paper found applies a KL invariance loss specifically to the
  *answer distribution* with respect to *reasoning-trace length* in a
  generative LLM. The (trace-length × answer-distribution) cell of the
  consistency-loss grid is unfilled. That is a real, checkable fact, and
  it is why this is not a 20–30/100 direct-hit kill like some round-2
  candidates.
- The dissociation prediction (filler invariance with genuinely-needed
  steps unaffected) is sharp and falsifiable in principle.
- The distinction from R4-7 (price vs sever) is real: R5-1 is not a
  re-proposal of R4-7.

But an unfilled cell of a published grid is not a new mechanism — it is
a new application. The grid (KL consistency × variation dimension) was
published in 2021; length is one more dimension on it, and the
length-debiasing goal is the most heavily published goal in the round.
That is worth partial credit on novelty and prior art, not a pass.

## 7. Scores (5 × 20, pass ≥ 80)

| # | Criterion (0–20) | Score | Reason |
|---|---|---|---|
| 1 | Mechanism novelty | 6 | The KL invariance loss is a textbook consistency regulariser (Elazar 2021; R-Drop 2021; Kumar 2022). The only new element is the choice of variation — filler-padding of the trace. A new augmentation dimension plugged into a published loss is an application, not a new primitive. Partial credit because no paper does this exact (trace-length × answer-distribution) instantiation. |
| 2 | No prior art | 6 | No *exact* match, but three near-direct hits on the loss form (Elazar KL paraphrase consistency; Kumar KL/JS consistency loss; R-Drop bidirectional KL) plus a dense length-debiasing family covering the same goal at the scorer/reward (SimPO, FiMi-RM, ODIN, length-regularised DPO, SamPO, e1). The loss is published; the goal is published five times over; only the pairing is new. |
| 3 | Trivial baseline cannot tie | 5 | Decisive weakness. Filler-augmented SFT with plain answer CE drives filler-KL to ~0 by construction (both distributions → the same one-hot gold), without any KL term — the candidate's headline metric is achievable by the baseline it does not name. Length-penalised RL / SimPO already achieve length-invariance of the rewarded quantity. The KL term's marginal contribution over augmentation is unproven and mathematically suspect. |
| 4 | Testable on public data | 18 | GSM8K + MATH-500, Qwen2.5-7B-Instruct, LoRA — fully public, clear baselines, stated kill threshold. −2 because the "filler" construction (what counts as filler vs restatement) and the step-count split need pinning down before the test is runnable as stated. |
| 5 | Falsifiable | 12 | The kill threshold is stated in advance (filler-KL −80% AND 5+ step accuracy ≤1 pp drop) and the length-vs-steps dissociation is sharp. −8 because the primary metric is circular (the loss minimises it by construction), so a "pass" on filler-KL would not distinguish the mechanism from augmented SFT, and because the test measures invariance to artificial padding rather than to natural verbosity. |
| | **Total** | **47 / 100** | **KILL** |

**Verdict: KILL — 47/100.** Below the 80 pass bar, below the best honest
score in the project (C3 Lookback Repair, 58/100) and below R2-2 (54/100),
above R2-8 (40/100). In line with the round-1–4 pattern: a published loss
+ a published goal + a new augmentation dimension, judged by the same
standard that killed the locus moves in R2-3, R2-5, R4-1 and R4-3.

## 8. The decisive kill argument (one paragraph)

R5-1 is Elazar (2021) / R-Drop (2021) KL consistency training with the
variation changed to filler-padding of the reasoning trace, in service of
a length-debiasing goal that SimPO, FiMi-RM, ODIN, length-regularised DPO
and SamPO already pursue at the scorer. The loss form is published, the
goal is published, and the only new element is the augmentation — and the
augmentation alone, trained with plain answer cross-entropy, drives the
candidate's own headline metric (filler-KL) to zero, because two
distributions both trained toward the same one-hot gold answer have zero
KL between them. The KL term's contribution over that trivial baseline is
unproven, the test does not include that baseline, and the kill metric is
the loss itself. That is a combination of a published loss and a published
goal joined by data augmentation — an automatic fail under the brief, and
the same locus-move failure that killed R2-3, R2-5, R4-1 and R4-3.

## 9. What would change the verdict

1. **The missing ablation (decisive).** Run filler-augmented SFT with
   plain answer CE (no KL term) as a baseline. If the KL-loss model beats
   it on filler-KL by a substantial margin at matched accuracy — i.e. the
   loss adds something the augmentation does not — the "augmentation, not
   a mechanism" charge falls. If it ties (the mathematically expected
   outcome), the kill stands and no rewording can save it. This
   experiment must be *pre-registered* as the pass condition, because the
   candidate's current kill threshold does not include it.
2. **A distribution-shape claim CE cannot achieve.** Show the KL term
   preserves the *shape* of the answer distribution (including
   wrong-answer mass and calibration) under padding, where CE collapses
   both distributions to one-hot and destroys calibration — with a metric
   (e.g. ECE under padding, or KL on the non-gold mass) that CE cannot
   tie. That would make the KL term load-bearing rather than redundant.
   It would also require re-framing the candidate around distribution
   shape, which is a different claim from the one reviewed here.
3. **A theoretical separation from length-normalised reward.** Prove
   that KL invariance and length-normalised reward have different fixed
   points with a behavioural signature no reward fix can produce (e.g. a
   case where the reward is length-invariant yet the answer distribution
   still moves under padding, and the KL loss fixes it). A worked example
   with a measured effect would be needed, not an assertion.
4. **Natural-verbosity invariance.** Replace artificial filler with
   naturally generated long traces (same problem, model's own long vs
   short generations) and show the KL-trained model is invariant there
   while augmented SFT is not. This would close the test-validity gap —
   but it would also need to survive point 1, since augmented SFT may tie
   there too.

Rewording the loss (symmetric KL, JS divergence, a different filler
recipe) would not change the verdict: those are re-parameterisations of
the same published consistency construction.

## 10. Test plan (as proposed, with the missing baseline added)

- **Datasets:** GSM8K + MATH-500, each item with (a) a filler-insertion
  variant (zero-information padding: restatement, repeated list items,
  "to summarise" paragraphs) and (b) a step-count split (1–2 steps vs
  5+ steps). Add (c) a natural-verbosity split: the model's own short vs
  long generations for the same problem, to close the test-validity gap.
- **Model:** Qwen2.5-7B-Instruct, LoRA, as proposed.
- **Arms (all on identical data):** (i) standard SFT; (ii) length-penalised
  RL; (iii) **filler-augmented SFT with plain answer CE (the missing
  baseline — same pairs, no KL term)**; (iv) filler-augmented SFT + KL
  invariance loss (the candidate).
- **Metrics:** filler-KL between `p(a | short)` and `p(a | padded)`;
  accuracy on the 5+ step slice; accuracy on the natural-verbosity split;
  ECE under padding (distribution-shape check).
- **Kill threshold (strengthened):** KILL unless **all three** hold:
  (a) filler-KL falls ≥80% vs standard SFT baseline AND accuracy on the
  5+ step slice drops ≤1 pp (the candidate's own threshold); **(b) the
  KL-loss arm beats the filler-augmented-SFT arm (iii) on filler-KL by
  ≥20% relative at matched accuracy** — isolating the loss from the
  augmentation; (c) no accuracy drop on the natural-verbosity split.
  Failure of (b) alone is a kill: it proves the mechanism is the
  augmentation.

## 11. Relation to killed ideas (checked, not confused)

- **R4-7 Earn-Your-Tokens:** distinct (price vs sever); not re-proposed.
  R4-7's killer (e1, arXiv:2510.27042, `J = E[R − λT]`) is cited here
  only as length-literature context.
- **R4-1 Answer-Only Loss:** distinct loss, but R4-1's loss *is* the
  trivial baseline's loss in §5 — the candidate's worst enemy is built
  from a neighbouring killed idea's mechanism.
- **R5-2 Output-Format Consistency Loss:** same KL-consistency template,
  different variation dimension. Judged by the same standard; R5-1's
  neighbourhood is denser, so it cannot survive where R5-2 is near-killed.
- **C8 Self-Perturbation Preference (killed 48/100):** unrelated (DPO on
  perturbed outputs, not a consistency loss on the answer distribution).
- **Synthesis Persistent Confidence Channel (killed 43/100):** unrelated
  (confidence fed forward as input, not an invariance loss).

## 12. Sources

- Singhal, Goyal, Xu & Durrett, "A Long Way to Go: Investigating Length
  Correlations in RLHF", arXiv:2310.03716 (2023).
- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
  2023 (91.3% preference for zero-information padding).
- Meng, Xia & Chen, "SimPO: Simple Preference Optimization with a
  Reference-Free Reward", arXiv:2405.14734, NeurIPS 2024.
- Zhao et al., "Bias Fitting to Mitigate Length Bias of Reward Model in
  RLHF" (FiMi-RM), arXiv:2505.12843, ACL 2026.
- Chen et al., "ODIN: Disentangled Reward Mitigates Hacking in RLHF",
  arXiv:2402.07319, ICML 2024.
- Park et al., "Disentangling Length from Quality in Direct Preference
  Optimization", arXiv:2403.19159 (2024).
- "Eliminating Biased Length Reliance of DPO via Down-Sampled KL
  Divergence" (SamPO), arXiv:2406.10957.
- Kleinman et al., "e1: Learning Adaptive Control of Reasoning Effort",
  arXiv:2510.27042 (Oct 2025).
- Elazar, Kassner, Ravfogel & Ravichander, "Measuring and Improving
  Consistency in Pretrained Language Models", TACL 2021,
  arXiv:2102.01017.
- Kumar, "Striking a Balance: Alleviating Inconsistency in Pre-trained
  Models for Symmetric Classification Tasks", arXiv:2203.13491 (2022).
- Liang et al., "R-Drop: Regularized Dropout for Neural Networks",
  arXiv:2106.14448, NeurIPS 2021.
- Wang et al., "Does Verbose Chain-of-Thought Really Help?",
  arXiv:2606.30128.
- Dubois et al., "Length-Controlled AlpacaEval", 2024.
- Discovery files read: `discovery-agent/candidates-round5.md`,
  `discovery-agent/candidates-round5-surface.md`,
  `discovery-agent/candidates.md`, `discovery-agent/candidates-round2.md`,
  `discovery-agent/candidates-round3.md`,
  `discovery-agent/candidates-round4.md`,
  `discovery-agent/synthesis-from-discovery.md`.

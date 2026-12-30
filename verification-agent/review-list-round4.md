# Review list — round 4 — LLM brainstorm, fundamental ideas only

Date: 2026-12-01
Brief: one new mechanism per idea, not a combination; public datasets
and open models only; honest scores, no inflation. Bar for proceeding:
≥ 80/100. Round 4 used a different generation angle from rounds 1–3
and from the synthesis: generate ONLY from the OPTIMISATION TARGET —
what next-token prediction actually rewards, what RLHF/RLVR reward
actually selects for, what benchmark metrics actually measure — and
what single mechanism changes the QUANTITY being optimised (the loss /
reward / data-weighting / evaluation target), while the architecture
and the decoding stay standard. The mechanism must be a change to the
loss / reward / data-weighting / evaluation target, stated as one
principle, not a new module, not a new attention variant, not a new
register or memory.

Coordinator note: no subagents were available at depth 2, so the
coordinator carried out the four roles sequentially itself, in order
(discovery → implementation → reviewer → verification), and says so
here rather than claiming a fan-out that did not happen.

## Headline — honest result

**No candidate in round 4 passes. Best honest score is 52/100.**

The top three candidates were all adversarially reviewed with real
prior-art searches (2026-12-01) and all three were killed, in the
43–52 band. Per the task instruction, reviewing stopped at the top
three: no candidate scored ≥ 80, so there was no winner to stop at,
and the remaining seven survivors were not reviewed. Do not implement
R4-1, R4-3, or R4-4 as novel ideas, and do not reword them to look
stronger — the failures are about the principles, not the wording.

This is the LAST round in the current instruction: if nothing passes,
report honestly and stop — do not start a round 5. Nothing passed.
This file is that report. The ICML/commit step for
github.com/quocnh/2nd-idea.git (instructed 2026-12-01) still has
nothing to commit: no candidate in any round has passed.

---

## 1. R4-1 — Answer-Only Loss — 52/100 — KILL (best of round 4)

- **Mechanism (one sentence):** In SFT on reasoning data, the
  cross-entropy loss is computed ONLY on the final-answer tokens
  and is exactly zero on every reasoning token, so reasoning is
  optimised only through its effect on the answer, never by
  imitation of a gold reasoning trace.
- **Quantity optimised, before vs after:** Before: mean CE over all
  response tokens (reasoning + answer) — imitate the gold trace.
  After: CE over answer tokens only — maximise log p(answer |
  question, reasoning-as-context).
- **Score:** 52/100 (mechanism novelty 7, no prior art 6, cannot be
  done by a trivial baseline 5, testable on public data 18,
  falsifiable 16).
- **Why it fails:** The quantity is RLVR's, in RL form: DeepSeek-R1 /
  Shao et al. (2024) reward only the final answer, reasoning never
  directly supervised, at scale (AIME 2024 15.6 → 77.9 for R1-Zero).
  R4-1 re-expresses that quantity as an SFT loss mask — a change
  of optimiser, not of quantity. And the closest paper documents
  the split's consequence as a failure, not a capability:
  "Reasoning-Trace Collapse" (Twist et al., arXiv:2605.21127, 2026)
  finds answer-only fine-tuning collapses valid reasoning while
  accuracy stays high. Under teacher forcing, zero loss on reasoning
  tokens cannot teach the model which reasoning tokens to generate,
  so the expected endpoint is direct-answer behaviour — which
  direct-answer SFT reaches trivially.
- **Closest prior art:** RLVR / DeepSeek-R1 (Guo et al., 2025; Shao
  et al., 2024); Tulu 3 (2024); Twist et al. (arXiv:2605.21127).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16, answer-only SFT; GSM8K (1,319) + MATH-500; baselines
  standard SFT / RLVR-GRPO / direct-answer SFT; kill unless
  ≥ +2.0 pp over the best baseline AND ≥ +4.0 pp on the noisy-trace
  slice, with reasoning validity falling as predicted and MMLU
  drop ≤ 1.0.
- **Files:** `discovery-agent/candidates-round4.md` (R4-1),
  `discovery-agent/top-idea-round4.md` (R4-1 detail),
  `implementation-agent/top-idea-round4.md` (§1),
  `reviewer-agent/top-idea-round4-review.md`.

## 2. R4-3 — Answer-Information-Gain Loss — 46/100 — KILL

- **Mechanism (one sentence):** Each reasoning step's CE loss is
  weighted by its information gain about the final answer —
  IG = H(answer | prefix) − H(answer | prefix + step) — so steps
  that narrow down the answer count and steps that leave the answer
  distribution unchanged count for (nearly) nothing.
- **Quantity optimised, before vs after:** Before: mean CE over all
  tokens, regardless of whether a token helps determine the answer.
  After: Σ_t IG_t · CE_t, where IG_t is the step's measured entropy
  reduction over the answer.
- **Score:** 46/100 (mechanism novelty 6, no prior art 5, cannot be
  done by a trivial baseline 4, testable on public data 17,
  falsifiable 14).
- **Why it fails:** The quantity is published as a measurement (Guo,
  "Measuring Reasoning Utility via Conditional Entropy Reduction",
  arXiv:2508.20395, 2025: I(Y;Z|X) = H(Y|X) − H(Y|X,Z), per step,
  on MATH) and its use as a training signal is published as an RL
  reward (InfoDensity, arXiv:2603.17310: AUC + monotonicity rewards
  on conditional-entropy reduction, matching/surpassing baselines
  at lower token usage). The remaining distinction is the locus
  (reward → SFT loss weight), of the kind earlier reviewers killed.
  Worse, IG is measured by the model's own entropy, so it rewards
  committing to a wrong answer exactly as much as committing to a
  right one, and it collapses toward the surprise-weighting family
  round 1 already killed (D8: SuRe, DRaFT-Q, CurveTQ).
- **Closest prior art:** Guo (arXiv:2508.20395); InfoDensity
  (arXiv:2603.17310); TokenProbe (arXiv:2609.33970).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16, IG-weighted SFT; GSM8K + MATH-500; baselines uniform SFT /
  length-penalised SFT / InfoDensity RL; kill unless ≥ +2.0 pp over
  the best baseline AND ≥ +4.0 pp accuracy-per-token vs the
  length-penalised baseline, with the step-removal signature and
  the shuffled-IG ablation not tying, and MMLU drop ≤ 1.0.
- **Files:** `discovery-agent/candidates-round4.md` (R4-3),
  `implementation-agent/top-idea-round4.md` (§2),
  `reviewer-agent/top-idea-round4-review-r2.md`.

## 3. R4-4 — Marginal-Path Likelihood — 43/100 — KILL

- **Mechanism (one sentence):** Instead of CE on one gold reasoning
  chain, train to maximise the marginal likelihood of the correct
  final answer, log Σ_z p(answer | question, z) · p(z | question),
  summed over the model's own sampled reasoning paths z that reach
  the correct answer — no single gold path is ever imitated.
- **Quantity optimised, before vs after:** Before: log p(gold chain,
  answer | question) — one path, imitated exactly. After:
  log P(correct answer | question) = log Σ_z p(answer, z |
  question) — the answer's total probability over every path
  that leads to it.
- **Score:** 43/100 (mechanism novelty 5, no prior art 4, cannot be
  done by a trivial baseline 3, testable on public data 17,
  falsifiable 14).
- **Why it fails:** Direct hit. "Variational Reasoning for Language
  Models" (ICLR 2026) treats CoT as a latent variable and the
  correct answer as the observation, derives the training objective
  from the ELBO, introduces a variational posterior with an answer
  hint, updates with IWAE multi-trajectory bounds, proves RFT and
  GRPO are special cases, and reports wins on Qwen2.5/Qwen3 — the
  same objective, in the same notation, on the same model family.
  JEPO and LaTRO are the same formulation twice more. And the plain
  marginal statement, without the variational posterior, is
  intractable as stated (the sum over all paths z is exponential);
  the trainable version *is* the published version, and it needs a
  second trained network (the posterior) — a combination, which the
  brief excludes. Self-consistency (Wang et al., 2022,
  arXiv:2203.11171) already marginalises over paths at test time,
  for free (+17.9 on GSM8K).
- **Closest prior art:** Variational Reasoning for Language Models
  (ICLR 2026); JEPO (Tang et al.); LaTRO (Chen et al.); Wang et
  al. (arXiv:2203.11171).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16, marginal-path training (ELBO/IWAE, K=8 paths); GSM8K +
  MATH-500; baselines single-path SFT / GRPO / self-consistency
  K=8 / the published variational method; kill unless ≥ +2.0 pp
  over the best baseline AND ≥ +4.0 pp on the multi-path slice AND
  beats self-consistency by ≥ +1.0 pp, with MMLU drop ≤ 1.0.
- **Files:** `discovery-agent/candidates-round4.md` (R4-4),
  `implementation-agent/top-idea-round4.md` (§3),
  `reviewer-agent/top-idea-round4-review-r3.md`.

---

## 4–10. Other round-4 discovery survivors — NOT adversarially reviewed, no score claimed

These survived discovery's quick check but were not put through the
full adversarial review, because the top three were killed first and
no candidate reached the 80 bar that would have stopped the review.
No novelty score is claimed for any of them; any of them may also have
prior art the quick check missed. Each carries a named near-kill from
discovery itself.

- **R4-2 Decisive-Token Loss** — CE weighted by a token's causal
  influence on the final answer, measured by counterfactual
  intervention. Test: GSM8K + MATH-500, Qwen2.5-7B-Instruct.
  Closest neighbour: DIRECT HIT — "Beyond Uniform Credit: Causal
  Credit Assignment for Policy Optimization" (Khandoga et al.,
  Feb 2026), Counterfactual Importance Weighting, per-token weights
  in [0.5, 4.0] from answer-probability drop. Also AttnSR
  (arXiv:2611.07932, R2-8's killer).
- **R4-5 Hindsight-Optimal Token Loss** — CE to the token that, in
  hindsight, maximises the eventual outcome. Test: GSM8K +
  MATH-500, Qwen2.5-7B-Instruct. Closest neighbours: SEED,
  HindSearch, TRIAL (arXiv:2608.07371) — hindsight distillation
  family, active in 2026.
- **R4-7 Earn-Your-Tokens Loss** — optimise log p(correct answer) −
  λ · (reasoning tokens). Test: GSM8K + MATH-500,
  Qwen2.5-7B-Instruct. Closest neighbour: e1 (arXiv:2510.27042)
  frames exactly J = E[R − λT]; TokenProbe (arXiv:2609.33970).
- **R4-8 Worst-Paraphrase Minimax Loss** — loss is the MAX CE over a
  paraphrase group, not the mean. Test: GSM8K paraphrase groups +
  RobustAlpaca, Qwen2.5-7B-Instruct. Closest neighbours: group DRO
  (Sagawa et al., 2020); Latent Adversarial Paraphrasing (EMNLP 2025).
- **R4-6 Verifier-Conditional Likelihood** — CE only on model samples
  the verifier accepts. Test: GSM8K + MATH-500,
  Qwen2.5-7B-Instruct. Closest neighbour: EXACT HIT — rejection-
  sampling fine-tuning (RFT), STaR (Zelikman et al., 2022), ReST.
- **R4-9 Brier-Score Answer Loss** — final answer trained with the
  Brier score, not cross-entropy. Test: GSM8K + MATH-500 + MMLU,
  Qwen2.5-7B-Instruct. Closest neighbour: DIRECT HIT — "Beyond
  Sharpening: Proper Scoring Policy Optimization" (arXiv:2611.37158,
  PSPO: training with the Brier score alone). Both scoring rules
  share the same population optimum.
- **R4-10 Self-Agreement Distribution Loss** — KL toward the model's
  own consensus answer distribution, not the gold. Test: GSM8K +
  MATH-500, Qwen2.5-7B-Instruct. Closest neighbours:
  self-consistency (Wang et al., 2022); self-distillation; GRPO
  sharpening (PSPO paper). Its own distinct prediction is a
  degradation where the majority is wrong.

## Dropped at discovery (12, no score)

D1 surprise/curvature-weighted token loss (round-1 D8: SuRe,
DRaFT-Q, CurveTQ); D2 intervention-consistency loss (R2-10, 39/100);
D3 backward credit diffusion as a loss weight (R2-8, 40/100, AttnSR);
D4 confidence/uncertainty-weighted DPO (synthesis attempt 5,
DetailDPO/TARS/CW-DPO); D5 MDL training objective (ICLR 2026 MDL
training objectives); D6 multi-token prediction loss (Gloeckle et
al., 2024); D7 "apply DPO/GRPO/RLVR" (applying an existing optimiser
is not a mechanism); D8 focal loss / hard-example mining (Lin et
al., 2017); D9 length penalty / concise-CoT reward (token-budget RL,
many times over); D10 self-perturbation DPO (C8, 48/100); D11
premise-flip sensitivity as a training loss (C7 + R2-10); D12
optimise the verifier's judgement by training a verifier (RLHF,
Ouyang et al., 2022).

## Verdict

**Round 4 found nothing to pursue. Best honest score 52/100 (R4-1),
then 46 (R4-3) and 43 (R4-4) — all far below the 80 bar.**

Do not implement any of the top three. Do not reword them to look
stronger — each was killed on its principle by named prior art, and
rewording cannot change that. The round-4 angle (change what is
optimised) failed in the way its own discovery file predicted: the
2024–2026 objective literature (RLVR, GRPO, STaR/RFT, process
rewards, variational reasoning, proper-scoring RL) is dense enough
that almost every new quantity has already been optimised under a
different name — and a change of optimiser (policy gradient →
cross-entropy, reward → loss weight) is a change of implementation,
not of quantity. That is a different failure from rounds 1–3 — a
collapse of the *quantity* distinction, not of the mechanism, the
translation, or the literature search — and it is, on this evidence,
the hardest failure to route around, because it does not depend on
the density of any one literature: the quantities themselves are the
standard ones.

## Standing across all rounds — FINAL, per the current instruction

Best honest score across round 1, round 2, the synthesis, round 3,
and round 4 remains **C3 Lookback Repair at 58/100 (round 1)**.
Round 2's best was R2-2 at 54/100; the synthesis's best was 43/100;
round 3's best was R3-1 at 50/100; round 4's best is R4-1 at 52/100.
Nineteen candidates have now been adversarially reviewed with real
prior-art searches and all nineteen are KILL: C1 54, C2 47, C3 58;
R2-2 54, R2-5 52, R2-1 51, R2-3 50, R2-4 47, R2-7 41, R2-8 40,
R2-6 40, R2-10 39, R2-9 36; R3-1 50, R3-2 43, R3-3 42; R4-1 52,
R4-3 46, R4-4 43; plus the synthesis at 43 and C8 at 48. No candidate
in any round has come within 22 points of the 80 bar.

**Stop here. Do not start a round 5 under the current instruction.**
The ICML/commit step for github.com/quocnh/2nd-idea.git has nothing
to commit yet. If Mark wants to continue, the decision is his: a new
instruction with a different bar, a different angle, or acceptance
that the fundamental-idea bar at 80/100 is not being met by this
generation method.

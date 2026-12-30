# Review list — round 3 — LLM brainstorm, fundamental ideas only

Date: 2026-12-01
Brief: one new mechanism per idea, not a combination; public datasets
and open models only; honest scores, no inflation. Bar for proceeding:
≥ 80/100. Round 3 used a different generation angle from rounds 1–2
and from the synthesis: generate ONLY from first principles in OTHER
FIELDS — control theory, information theory, neuroscience, economics /
game theory — translating ONE named principle from ONE named field into
ONE LLM mechanism, with the field's own math carried over.

## Headline — honest result

**No candidate in round 3 passes. Best honest score is 50/100.**

The top three candidates were all adversarially reviewed with real
prior-art searches (2026-12-01) and all three were killed, in the
42–50 band. Per the task instruction, reviewing stopped at the top
three: no candidate scored ≥ 80, so there was no winner to stop at,
and the remaining five survivors were not reviewed. Do not implement
R3-1, R3-2, or R3-3 as novel ideas, and do not reword them to look
stronger — the failures are about the principles, not the wording.

If Mark wants to continue, the next step is a genuinely different
generation angle, not an implementation run on these three (whose most
likely outcome is a pre-registered kill on all three) and not another
assembly of the same parts. Note also the standing instruction
recorded 2026-12-01 (MEMORY.md): Mark asked for the brainstorm review
full cycle to run until it gets a completed novel idea, then for the
idea to be written as an ICML LaTeX template and committed, including
a compiled PDF, to github.com/quocnh/2nd-idea.git. Round 3 did not
produce that idea — no candidate passed — so the ICML/commit step has
nothing to commit yet. The repo quocnh/2nd-idea exists and is empty;
the Muse GitHub App currently only has access to basket-super-hints,
so 2nd-idea will likely need to be added to the app before any paper
can be pushed.

---

## 1. R3-1 — Koopman Rollout Planning — 50/100 — KILL (best of round 3)

- **Mechanism (one sentence):** Learn an observable map φ and a linear
  Koopman operator K on the frozen LLM's top-layer hidden states such
  that φ(h_{t+1}) = K φ(h_t), then score candidate continuations by
  rolling K forward k steps in closed form (matrix powers) and reading
  the predicted states through the LM head — planning k tokens ahead
  with one matrix power instead of k autoregressive forward passes.
- **Score:** 50/100 (mechanism novelty 7, no prior art 5, cannot be
  done by a trivial baseline 5, testable on public data 18,
  falsifiable 15).
- **Why it fails:** The construction (Koopman lift + linear rollout +
  linear error accumulation, with the theorem) is published as the
  Koopman World Model for video planning, and latent planning for LLMs
  is published (RAP 2023; JEPA/LAGO/SALT, including state-affine —
  i.e. linear — latent dynamics). The remaining distinction is the
  axis (token-time instead of layer-depth) and the domain (text
  instead of video) — a port, not a new mechanism. Worse, the closest
  paper's headline finding (Kayal & Dashti 2026) is that LLM dynamics
  are already near-linear (R² ≈ 0.99), so the lift may add nothing;
  and the planner needs a value head v(z), which is the component
  doing the work — a Dreamer-style model-based planner with a linear
  dynamics model, or an approximate beam search.
- **Closest prior art:** Koopman World Model (Spectral World Models,
  OpenReview 2026); RAP (Hao et al., arXiv:2305.14992, 2023); SALT
  (arXiv:2609.33595, 2026); Kayal & Dashti (arXiv:2611.29113, 2026);
  KOROL; DeepKoopFormer (2026).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, frozen,
  φ + K + ψ trained on the model's own greedy rollouts; GSM8K (1,319)
  + MATH-500 (split by consequence distance) + Blocksworld; baselines
  greedy / beam-4 / MCTS at matched FLOPs; kill unless ≥ +2.0 pp
  overall AND ≥ +4.0 pp on the long-consequence slice, with linear
  (not exponential) Koopman residual growth and no MMLU drop.
- **Files:** `discovery-agent/candidates-round3.md` (R3-1),
  `discovery-agent/top-idea-round3.md` (R3-1 detail),
  `implementation-agent/top-idea-round3.md` (§1),
  `reviewer-agent/top-idea-round3-review.md`.

## 2. R3-2 — Sparse-Coding Bottleneck Layer — 43/100 — KILL

- **Mechanism (one sentence):** At one mid-layer, the hidden state is
  re-coded as a sparse combination of k ≈ 16 atoms from a learned
  overcomplete dictionary (m ≫ d), trained jointly with the
  next-token loss, and downstream layers read only the sparse code —
  the model's own representation, not a probe, is a sparse dictionary
  code (Olshausen & Field 1996).
- **Score:** 43/100 (mechanism novelty 6, no prior art 4, cannot be
  done by a trivial baseline 4, testable on public data 16,
  falsifiable 13).
- **Why it fails:** The jointly-trained sparse language model already
  exists — the Sparse Transformer (arXiv:2610.19907, 2026) trains a
  TopK-sparse MLP language model from scratch with next-token loss
  (+43% AutoInterp over loss-matched dense) — and a TopK-gated wide
  MLP *is* a sparse dictionary code (the paper says so itself), so
  R3-2's separate encoder/decoder is a re-parameterisation of it.
  e2e-SAE (Braun et al. 2024) already optimises dictionary features
  for output behaviour; transcoder adapters already place a sparse
  module inside the model trained with next-token KL; an end-to-end
  SAE bottleneck already exists for encoders. The remaining
  distinction (dictionary, one mid-layer, generative LM) is a change
  of where, not of what — and the plan cannot isolate the dictionary
  from the bottleneck, so a win could not be attributed to sparse
  coding.
- **Closest prior art:** Sparse Transformer (Korznikov et al.,
  arXiv:2610.19907, 2026); e2e-SAE (Braun et al. 2024); transcoders
  (Dunefsky et al. 2024) and transcoder adapters (arXiv:2602.20904);
  SAEs (Bricken et al. 2023; Templeton et al. 2024; Gao et al. 2024);
  Kobayashi & Schug bottleneck principle (2024).
- **Test that was planned (not run):** Qwen2.5-1.5B trained from
  scratch with the dictionary layer; WiC + SuperGLUE + GSM8K +
  metaphor control; baselines dense / SAE probe / TopK = d ablation;
  kill unless ≥ +3.0 points on WiC AND ≥ 70% monosemantic atoms AND
  causal clamp locality, with ≤ 2.0-point drop on metaphor.
- **Files:** `discovery-agent/candidates-round3.md` (R3-2),
  `implementation-agent/top-idea-round3.md` (§2),
  `reviewer-agent/top-idea-round3-review-r2.md`.

## 3. R3-3 — Shapley-Value KV Eviction — 42/100 — KILL

- **Mechanism (one sentence):** Each cached token's value is its
  Shapley value — its average marginal contribution to the next-token
  distribution (KL to the full-cache distribution) over random
  coalitions of other cached tokens, estimated by Monte Carlo
  permutation sampling — and the lowest-Shapley tokens are evicted.
- **Score:** 42/100 (mechanism novelty 5, no prior art 4, cannot be
  done by a trivial baseline 4, testable on public data 16,
  falsifiable 13).
- **Why it fails:** Shapley for KV cache is published (CoKV,
  arXiv:2502.17501 — Shapley over heads, 97.29% of full-cache
  performance); token-level Shapley is published (TokenShapley,
  TokenSHAP — Monte Carlo Shapley per token); and the KL utility is
  C5's criterion, killed in round 1 by Behavior-Preserving KV Cache
  Compression — LOO is the single-coalition special case of Shapley,
  so R3-3 is C5 with more coalitions. And the pair prediction is
  backwards: leave-one-out already credits each member of a
  complementary pair (each is individually necessary), while
  Shapley's advantage is for *substitutes*, where it splits credit
  and ranks both below what eviction wants. The block-level
  implementation also destroys the signature (within-block decisions
  are made by attention mass, not Shapley), and the game itself does
  not fit the resource (players and utility change every step; the
  efficiency axiom sums to zero).
- **Closest prior art:** CoKV (arXiv:2502.17501); TokenShapley
  (arXiv:2507.05261); TokenSHAP (arXiv:2407.10114);
  Behavior-Preserving KV Cache Compression (arXiv:2610.06479, EMNLP
  2026); DistillCache; H2O; KVP (Apple, 2026).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, frozen,
  training-free eviction; LongBench multi-evidence slices + synthetic
  two-token-evidence task + GSM8K control; baselines H2O / LOO-KL /
  CoKV; kill unless ≥ +1.0 F1 on LongBench at 25% budget AND ≥ +5.0
  points pair-preservation over LOO-KL, with ≤ 2× H2O latency.
- **Files:** `discovery-agent/candidates-round3.md` (R3-3),
  `implementation-agent/top-idea-round3.md` (§3),
  `reviewer-agent/top-idea-round3-review-r3.md`.

---

## 4–8. Other round-3 discovery survivors — NOT adversarially reviewed, no score claimed

These survived discovery's quick check but were not put through the
full adversarial review, because the top three were killed first and
no candidate reached the 80 bar that would have stopped the review.
No novelty score is claimed for any of them; any of them may also have
prior art the quick check missed. Each carries a named near-kill from
discovery itself.

- **R3-4 Rational-Inattention Attention** — each head's attention
  distribution is the solution to Sims' rate–distortion problem
  (maximise expected utility minus λ·I(context; attended)).
  Test: LongBench + GSM8K, Qwen2.5-1.5B. Closest neighbours: entmax /
  sparsemax (attention as regularised optimisation, 2019); InfoBERT
  (IB, 2020). The hard question: the Matějka–McKay logit solution
  with a Shannon cost *is* softmax with a prior — the translation may
  collapse into a relabelling of what attention already computes.
- **R3-5 Kelly Rollout Allocation** — allocate the tree-search /
  best-of-N rollout budget across candidate prefixes by the Kelly
  fraction (edge over odds, log-wealth maximisation). Test: MATH-500
  + GSM8K, Qwen2.5-7B-Instruct. Closest neighbours: TRACE
  (arXiv:2606.11119), Uncertainty-Aware Allocation
  (arXiv:2610.22858), MCTS/UCB. Likely verdict: a formula swap inside
  the budget-allocation family.
- **R3-6 MDL Chain Selection** — sample N CoT chains, return the
  answer of the minimum two-part code length chain
  (L(chain) + L(answer|chain)). Test: GSM8K + MATH-500,
  Qwen2.5-7B-Instruct. Closest neighbours: Recursive Concept Evolution
  (arXiv:2602.15725, MDL for concept selection); ICLR 2026 MDL
  training objectives; locally typical sampling. Likely verdict: the
  shortest-chain baseline ties it, and L(answer|chain) is confidence.
- **R3-7 Schmitt-Trigger Commitment** — a two-threshold hysteresis
  latch on the answer-preference log-odds during reasoning; while
  latched, decoding is biased against answer-flipping tokens. Test:
  GSM8K + MATH-500 + StrategyQA, Qwen2.5-7B-Instruct. Closest
  neighbours: "When Does a Language Model Commit?"
  (arXiv:2605.06723, 2026, diagnostic); commit–abstain circuit
  literature. Likely verdict: "answer family" underspecified, and the
  latch is a decoding constraint (the R2-7 gate-vs-filter dilemma).
- **R3-8 BCM Adapter Training** — a small adapter trained without
  backprop by the BCM sliding-threshold local plasticity rule
  (Δw ∝ φ(y, θ)·x, θ = E[y²]). Test: GSM8K then MATH-500 sequential
  SFT + MMLU, Qwen2.5-1.5B. Closest neighbours: local learning rules
  generally (Krotov–Hopfield); EWC (2017) as the gradient-based
  answer to the same forgetting problem. Likely verdict: the payoff is
  comparative (less forgetting than Adam) with a long history of local
  rules losing to backprop on capability.

## Dropped at discovery (20, no score)

D1 VCG/Vickrey MoE routing (exact hit: Mixture of Bidders,
arXiv:2512.10969, Dec 2025; also sequential auctions,
arXiv:2610.22201); D2 Kalman-filter ICL/belief tracking (exact hit:
Kiruluta, arXiv:2601.06100, Jan 2026; Kalman Linear Attention);
D3 Lyapunov-guided decoding (LCAD, ICLR 2026 under review; LC-CoSR);
D4 PID/entropy feedback temperature control (Mirostat 2021; Entropic
Online Sampling; Entropic-Time Inference, arXiv:2603.03310); D5
predictive coding transformer (PredNet 2016; PC beyond Gaussian,
NeurIPS 2022; Rao 2025); D6 active inference / expected-free-energy
decoding (Hashash et al. 2026 — test-time search IS EFE minimisation;
Friston et al., Nat. Commun. 2026); D7 Hebbian / fast-weight test-time
update (DeltaNet / Titans family); D8 rate–distortion KV eviction
(C5 family: Behavior-Preserving KV Cache Compression; KVP;
probabilistic eviction); D9 Wyner–Ziv side-information compression
(combination); D10 prediction-market (LMSR) aggregation (weighted
self-consistency reworded); D11 EWC / synaptic consolidation (2017);
D12 information-bottleneck attention (InfoBERT 2020); D13 turbo /
belief-propagation decoding (debate / iterative refinement family);
D14 Slepian–Wolf distributed compression (two-encoder combination);
D15 Gelfand–Pinsker dirty-paper coding (R2-5 family); D16
complementary learning systems (combination); D17 dendritic /
microcircuit / grid cells / phase coding (vague, or RoPE); D18 H∞
robust control (adversarial training); D19 model-predictive-control
decoding (beam / MCTS family; RAP); D20 successive-cancellation /
polar-code decoding (constrained decoding).

## Verdict

**Round 3 found nothing to pursue. Best honest score 50/100 (R3-1),
then 43 (R3-2) and 42 (R3-3) — all far below the 80 bar.**

Do not implement any of the top three. Do not reword them to look
stronger — each was killed on its principle by named prior art, and
rewording cannot change that. The round-3 angle (generate from first
principles in other fields) produced well-posed experiments, but it
failed in the way its own discovery file predicted: the field's math,
once written down for tokens, turns out to be something LLMs already
do (softmax is the rational-inattention solution; the dynamics are
already near-linear; sparse codes are what SAEs find; Shapley scores
already exist per token), or something already published in another
domain (Koopman world models for video, Sparse Transformers, CoKV).
That is a different failure from rounds 1–2 — a collapse of the
translation, not a missing paper — and it is, on this evidence, the
hardest failure to route around, because it does not depend on the
density of the LLM literature.

## Standing across all rounds

Best honest score across round 1, round 2, the synthesis, and round 3
remains **C3 Lookback Repair at 58/100 (round 1)**. Round 2's best was
R2-2 at 54/100; the synthesis's best was 43/100; round 3's best is
R3-1 at 50/100. Fifteen candidates have now been adversarially
reviewed with real prior-art searches and all fifteen are KILL:
C1 54, C2 47, C3 58; R2-2 54, R2-5 52, R2-1 51, R2-3 50, R2-4 47,
R2-7 41, R2-8 40, R2-6 40, R2-10 39, R2-9 36; R3-1 50, R3-2 43,
R3-3 42; plus the synthesis at 43 and C8 at 48. No candidate in any
round has come within 22 points of the 80 bar.

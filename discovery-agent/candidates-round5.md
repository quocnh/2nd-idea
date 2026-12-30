# Discovery — round 5 fundamental LLM candidates (merged)

Date: 2026-12-01
Coordinator merge of three parallel discovery slices, each on a different
part of the round-5 angle.

## Round-5 angle

What EVALUATION BENCHMARKS actually reward vs what they claim to measure.
Each candidate is ONE single mechanism that removes a benchmark's own
blind spot AT ITS ROOT — inside the model / training / decoding, not a
better benchmark, not a prompt trick, not a combination.

Slices (parallel discovery subagents, 2026-12-01):
- Surface form over substance: `discovery-agent/candidates-round5-surface.md`
- Confident answers over calibrated abstention: `discovery-agent/candidates-round5-calibration.md`
- Static / saturated / gameable benchmarks: `discovery-agent/candidates-round5-static.md`

ID mapping (the slice files collide on R5-1..R5-5; unified IDs below):
- Surface slice R5-1..R5-5 → R5-1..R5-5
- Calibration slice R5-1..R5-5 → R5-6..R5-10
- Static slice R5-S1..R5-S5 → R5-11..R5-15

No novelty score is claimed here. Quick checks only, not full reviews.

---

## Survivors (15)

### R5-1 — Trace-Length Invariance Loss (surface)
- Blind spot: RLHF rewards / LLM judges reward longer responses
  (Singhal et al. 2023: length-only reward reproduces most RLHF gains;
  Zheng et al. 2023: zero-information padding preferred 91.3%).
- Mechanism: KL invariance loss between the final-answer distribution
  conditioned on a short reasoning trace and on the same trace padded
  with filler, so the answer cannot change when the trace gets longer.
- Prediction: filler insertion leaves the answer distribution unchanged
  (KL ≈ 0); accuracy gain from genuinely needed extra steps unchanged.
- Test: GSM8K + MATH-500 with filler-insertion variants and a
  step-count split; Qwen2.5-7B-Instruct LoRA vs SFT and length-penalised
  RL. Kill unless filler-KL falls ≥80% vs baseline AND accuracy on the
  5+ step slice drops ≤1 pp.
- Quick-check: no exact match. Closest: SimPO length-normalised reward
  (changes the reward, not the answer distribution); length-regularised
  DPO / FiMi-RM (fix the scorer, not the generator); R4-7 prices length
  rather than severing its causal effect. Surface slice rank 1.

### R5-2 — Output-Format Consistency Loss (surface)
- Blind spot: GSM8K/MATH extract by rigid format (`#### `, `\boxed{}`);
  weaker models swing up to 33 pp under perturbation, almost all format.
- Mechanism: same problem rendered in N output formats, KL consistency
  loss requires identical final-answer distribution across all N.
- Prediction: accuracy with a non-canonical format equals canonical
  within 1 pp (baseline drops ≥5 pp).
- Test: GSM8K + MATH-500 under 5 formats; Qwen2.5-7B-Instruct LoRA.
  Kill unless cross-format spread <2 pp with no canonical drop.
- Quick-check: NEAR-KILLED — Liu et al. (arXiv:2606.11643, Jun 2026)
  multi-format training (question format + SFT augmentation). Surviving
  distinction is output format + KL loss, a locus+loss change of the
  kind earlier reviewers killed. Surface slice rank 5.

### R5-3 — Hedge–Entropy Coupling Loss (surface)
- Blind spot: judges reward hedging; linguistic vs internal confidence
  correlate ≈0.135 across 30 models (Zhang et al. 2026).
- Mechanism: loss couples hedge-token rate to the entropy of the model's
  own answer distribution — hedges penalised when low-entropy, required
  when high-entropy.
- Prediction: hedge–entropy correlation rises to ≥0.7; ECE on
  TruthfulQA improves at matched accuracy.
- Test: TruthfulQA + TriviaQA + GSM8K; Qwen2.5-7B-Instruct LoRA.
  Kill unless correlation ≥0.6 AND ECE improves ≥0.05, no accuracy drop.
- Quick-check: no exact match. Closest: Mielke et al. (2022) linguistic
  calibration via surrogate-reader RL — same quantity, different
  optimiser. Surface slice rank 2.

### R5-4 — Surface-Token Loss Masking (surface)
- Blind spot: LLM judges favour markdown over identical plain prose
  (style bias 0.31–0.76, 2026); SFT teaches format/style by construction.
- Mechanism: during SFT, cross-entropy loss is exactly zero on surface
  tokens (markdown scaffolding, list markers, boilerplate, format
  markers), so the model never learns to produce surface form.
- Prediction: content accuracy unchanged when required style is
  switched; unmasking one surface-token class restores sensitivity for
  that class only.
- Test: GSM8K + MATH-500 + AlpacaEval under two styles/formats;
  Qwen2.5-7B-Instruct LoRA. Kill unless cross-style spread <2 pp with
  no content-accuracy drop.
- Quick-check: no paper masking format/style tokens inside the response.
  Closest: prompt-vs-completion masking only; R4-1 masks reasoning
  tokens (orthogonal class). Risk: surface/content classification may
  reduce to a hand-built stoplist. Surface slice rank 3.

### R5-5 — Answer-Position Invariance (surface)
- Blind spot: benchmarks extract the answer from a fixed last position.
- Mechanism: final answer placed at a uniformly random position during
  training plus a consistency loss requiring identical answer
  distribution across positions.
- Prediction: answer-first accuracy equals answer-last within 1 pp
  (baseline drops ≥5 pp on answer-first).
- Test: GSM8K + MATH-500, answer required first vs last;
  Qwen2.5-7B-Instruct LoRA. Kill unless gap <2 pp, no answer-last drop.
- Quick-check: no exact match. Closest: round-1 C6 answer-first training
  (one fixed position vs invariance over positions). Surface slice rank 4.

### R5-6 — Evidential Dirichlet Answer Head (calibration)
- Blind spot: MMLU softmax conflates how much evidence with how it
  splits; a no-evidence and a much-evidence question can give the same
  peaked softmax. Kalai et al. (Nature 2026): no benchmark awards full
  credit for "I don't know".
- Mechanism: replace the answer softmax with a Dirichlet head — per-option
  evidence e_a ≥ 0, α_a = e_a + 1, abstain iff total evidence Σ α is low,
  so vacuity is a first-class quantity separate from the distribution.
- Prediction: vacuity separates correct from incorrect on the
  confidently-wrong slice (max-prob ≥0.9); scaling all evidence changes
  abstention without changing argmax.
- Test: MMLU + MMLU-Pro + TruthfulQA + TriviaQA; Qwen2.5-7B-Instruct
  LoRA vs softmax SFT, temperature-scaled selective prediction, Asaria
  abstention LoRA. Kill unless AUROC(vacuity) beats AUROC(max-prob) by
  ≥0.05 on the confidently-wrong slice AND selective accuracy at 80%
  coverage beats best baseline by ≥3 pp, MMLU drop ≤1 pp.
- Quick-check: CLOSE — Prior Networks (Malinin & Gales 2018, Dirichlet
  head for OOD, non-LLM); Credal Transformer (arXiv:2510.12137,
  Dirichlet on attention, not the answer head); EvidentialRAG
  (Dirichlet over retrieved chunks). Distinction is the locus: Dirichlet
  on the answer distribution of a generative LLM. Calibration slice rank 3.

### R5-7 — Evidence-Conditional Contrastive Abstention (calibration)
- Blind spot: SQuAD 2.0 rewards abstention only when the passage lacks
  the answer; models learn a relevance heuristic — Abdumalikov et al.
  show abstention collapses 98%→1% on high-overlap irrelevant excerpts.
- Mechanism: contrastive pair loss on minimal pairs — decisive evidence
  sentence present → answer; only that sentence deleted (relevance
  unchanged) → abstain.
- Prediction: abstention on high-overlap irrelevant passages is high,
  and decisive-vs-random deletion abstention gap ≥40 pp.
- Test: SQuAD 2.0 dev + RepLiQA + Natural Questions with constructed
  minimal pairs; Qwen2.5-7B-Instruct LoRA vs SQuAD-2.0 SFT, Asaria
  LoRA, max-prob selective prediction. Kill unless abstention ≥70% on
  high-overlap irrelevant passages at ≤5 pp F1 loss on answerable
  questions AND deletion gap ≥40 pp.
- Quick-check: no exact minimal-pair-deletion loss found. Closest:
  SQuAD 2.0 supervision; Neeman et al. (2022) random-excerpt negatives;
  answerability readouts (arXiv:2610.26461); R2-10 intervention logic
  (flip, not abstention). Calibration slice rank 2.

### R5-8 — Stake Head with a Quadratic Wagering Payoff (calibration)
- Blind spot: MMLU/TruthfulQA score only the answer, so confidence is
  free cheap talk — a 51% guess and a 99% claim earn identical credit
  (Burns, NeurIPS 2026).
- Mechanism: a separate scalar stake head s ∈ [0,1] on the final hidden
  state, trained by reward = s·(2·1[correct] − 1) − λ·s², so the optimal
  stake is s* = (2p − 1)/(2λ) clipped at 0 — zero exactly at chance,
  linear in p above it; abstain iff s is below a small threshold. The
  answer head is untouched; the stake is never fed back as input.
- Prediction: regressing empirical accuracy on stake gives a straight
  line through (p = 0.5, s = 0) with R² ≥ 0.9; stake-gated selective
  accuracy beats max-prob gating by ≥3 pp on the confidently-wrong slice.
- Test: MMLU + MMLU-Pro + TruthfulQA + TriviaQA; Qwen2.5-7B-Instruct
  LoRA + stake head vs max-prob selective prediction, Kadavath P(IK)
  head, Asaria LoRA. Kill unless selective accuracy at 80% coverage
  beats best baseline by ≥3 pp AND the stake–accuracy relation is linear
  through (0.5, 0) with R² ≥ 0.9; if the stake is a monotone re-scale of
  max-prob (rank correlation >0.95), kill.
- Quick-check: no direct LLM wagering paper found. Closest: Kadavath
  P(IK) head (classifier, not payoff-maximising action); Confidence
  Tokens (ICML 2026, tokens, not a continuous stake); Gu et al.
  prediction-market betting (not LLM training); proper scoring rules
  and R4-9 (the payoff is not a scoring rule on the answer
  distribution). Calibration slice rank 1.

### R5-9 — Batch Rank Budget (calibration)
- Blind spot: benchmarks score questions one at a time, so confidence
  is an unlimited free resource — the model can be 99% confident on
  every question at no cost.
- Mechanism: at decision time over a batch of N questions, answer at
  most K < N — rank top-answer probabilities within the batch, answer
  only the top-K, abstain on the rest regardless of absolute confidence.
- Prediction: batch-composition effect — the same question with the same
  p is answered with harder batchmates and abstained with easier ones;
  selective accuracy beats absolute-threshold baselines on mixed batches.
- Test: MMLU + MMLU-Pro in batches of N=32 with controlled difficulty
  mixes; Qwen2.5-7B-Instruct frozen, K=70% of N vs max-prob threshold,
  temperature threshold, semantic entropy. Kill unless the flip effect is
  present (same question flips in ≥20% of re-compositions, in the
  predicted direction) AND selective accuracy on mixed batches beats best
  baseline by ≥2 pp at matched coverage.
- Quick-check: closest is coverage-constrained selective prediction /
  SelectiveNet (2019) — the batch-rank rule is that operating point
  enforced at decision time. Also BASC (pooling for calibration, not a
  decision constraint) and capability calibration (budget on compute,
  not confidence). Calibration slice rank 4.

### R5-10 — Gradient-Fragility Abstention (calibration)
- Blind spot: on the peaked-but-wrong slice (max-prob ≥0.9) all
  output-space signals are saturated.
- Mechanism: one backward pass of the answer's log-probability w.r.t.
  input embeddings; abstain iff the Jacobian norm is above a threshold.
- Prediction: Jacobian norm separates correct from incorrect on the
  peaked slice (AUROC ≥0.60) and correlates with paraphrase-flip rate.
- Test: TruthfulQA + TriviaQA + MMLU with paraphrase variants;
  Qwen2.5-7B-Instruct frozen vs max-prob, entropy, semantic entropy.
  Kill unless AUROC ≥0.60 AND selective accuracy at 80% coverage beats
  best baseline by ≥3 pp AND top-quartile Jacobian questions flip under
  paraphrase at ≥2× the bottom-quartile rate.
- Quick-check: NEAR-DIRECT HIT — NGS (ICLR 2026 under review), SemGrad,
  Neural Uncertainty Principle (arXiv:2603.19562), HeadEntropy. Only the
  wiring (detector → decoding abstention action) is new. Calibration
  slice rank 5.

### R5-11 — Surface-Key Scrambling (static)
- Blind spot: GSM8K/MMLU reward retrieving a (question-string →
  answer-string) mapping keyed to exact surface forms; GSM8K→GSM1k gap
  up to 8 pp, 29.1% of MMLU items contaminated.
- Mechanism: at each forward pass, a fresh random bijective remap of
  surface keys (numbers, names, labels) in embedding space; solve in
  scrambled space, invert the bijection on the answer.
- Prediction: contaminated-item accuracy falls toward the clean level
  while GSM1k is unchanged; the fall scales with remap distance;
  identity remap restores the memorised score exactly.
- Test: GSM8K test (deliberately contaminated split) + GSM1k + MMLU;
  Qwen2.5-7B-Instruct fine-tuned on GSM8K test items. Kill unless
  scrambling closes ≥50% of the GSM8K−GSM1k gap with ≤1 pp drop on GSM1k.
- Quick-check: no exact match. Closest: ALIAS consistent identifier
  renaming as a diagnostic (arXiv:2610.29767, no inverse map, not a
  mechanism); DeconIEP (ACL 2026, learned bounded perturbation, not an
  exact invertible remap). Static slice rank 1.

### R5-12 — Verbatim-Decay Loss (static)
- Blind spot: next-token training rewards verbatim reproduction of
  training sequences.
- Mechanism: training penalty proportional to the model's own
  verbatim-reproduction score per sequence — sequences already
  reproducible verbatim are penalised in proportion to how memorised
  they are.
- Prediction: verbatim completion accuracy collapses while
  paraphrase-of-the-same-fact accuracy stays flat.
- Test: GSM8K train (deliberately memorised) + GSM1k + MMLU;
  Qwen2.5-1.5B vs standard SFT vs Goldfish loss. Kill unless verbatim
  completion falls ≥50% relative with ≤1 pp drop on GSM1k.
- Quick-check: CLOSE — Goldfish loss (Hans et al., arXiv:2406.10209)
  drops tokens blindly/uniformly to prevent memorisation forming;
  this penalises in proportion to measured verbatim score, targeting
  already-memorised sequences only. Static slice rank 3.

### R5-13 — Premature-Confidence Answer Block (static)
- Blind spot: a benchmark rewards the correct answer however produced;
  a memorised answer is high-confidence before any derivation exists.
- Mechanism: at decoding, if answer probability exceeds a threshold
  before any derivation token has been generated, mask answer tokens
  and force a derivation first.
- Prediction: the effect is concentrated (≥80%) on above-threshold
  items; a blanket minimum-thinking baseline spreads it across all items.
- Test: GSM8K test (contaminated) + GSM1k; Qwen2.5-7B-Instruct vs
  greedy and budget-forcing baselines. Kill unless the block closes
  ≥50% of the gap with ≤1 pp GSM1k drop and concentration ≥80%.
- Quick-check: no exact match. Closest: budget forcing (s1, unconditional
  minimum thinking); Confidence-as-Context (uses confidence, does not
  block on it); R3-7 Schmitt trigger (commits rather than blocks).
  Static slice rank 2.

### R5-14 — Inference-Time Re-tokenisation (static)
- Blind spot: memorised answers are keyed to one fixed deterministic
  BPE segmentation.
- Mechanism: re-tokenise the input with randomly sampled BPE merges on
  every forward pass of a frozen model, so the memorised token sequence
  never occurs.
- Prediction: contaminated accuracy falls toward clean level, scaling
  with tokenisation distance; deterministic tokenisation restores the
  memorised score; a subword-regularised model shows a smaller effect.
- Test: GSM8K test (contaminated) + GSM1k; Qwen2.5-7B-Instruct at
  several dropout rates vs deterministic vs BPE-dropout-trained model.
  Kill unless ≥50% gap closure with ≤1 pp GSM1k drop.
- Quick-check: CLOSE — BPE-dropout (Provilkov et al. 2020) is the same
  operation at training time only, inference deterministic. The claim is
  the locus move to inference on a frozen model. Static slice rank 4.

### R5-15 — Recall-Direction Subtraction (static)
- Blind spot: a memorised and a derived answer score identically, though
  they may be different hidden-space directions.
- Mechanism: contrastively identify the hidden-space direction separating
  verbatim recall from derivation of the same item; subtract its
  projection at the answer token only.
- Prediction: contaminated accuracy falls toward clean level, clean
  accuracy unchanged; a random norm-matched direction does nothing;
  adding the direction back restores the memorised score.
- Test: GSM8K test (contaminated) + GSM1k; Qwen2.5-7B-Instruct vs
  random-direction control vs greedy. Kill unless ≥50% gap closure with
  ≤1 pp GSM1k drop and random-direction control ≤10% of the effect.
- Quick-check: LIKELY KILLED — Suri et al. (2025) activation steering
  to suppress memorisation; DeconIEP steers away from memorisation
  pathways. Distinction is contrastive identification + answer-token-only
  application. Static slice rank 5.

---

## Ranking — top 3 for full review

1. **R5-8 Stake Head with a Quadratic Wagering Payoff** — cleanest
   quick-check in the round: no direct LLM wagering paper; neighbours
   differ in target and optimum; the linear-calibration prediction is
   sharp and the kill condition (stake ≡ re-scaled max-prob) is stated
   in advance.
2. **R5-11 Surface-Key Scrambling** — no exact match for an internal,
   invertible, per-pass remap; CIR is a diagnostic and DeconIEP a
   learned approximate perturbation; identity-remap causal test is sharp.
3. **R5-1 Trace-Length Invariance Loss** — no exact match; the blind
   spot is the best-documented in the round; severs length's causal
   effect on the answer rather than pricing it or debiasing the scorer.
   Main risk: same quantity as length-normalised reward in a different
   optimiser (the round-4 failure mode).

Next: R5-7 (contrastive abstention) and R5-6 (Dirichlet head) are the
closest runners-up; R5-2 and R5-10 are near-killed and should not be
led with; R5-15 is likely killed.

# Review list — LLM brainstorm, fundamental ideas only

Date: 2026-11-29
Brief: one new mechanism per idea, not a combination; public datasets and open models only; honest scores, no inflation. Bar for proceeding: ≥ 80/100.

## Headline — honest result

**No candidate in this round passes. Best honest score is 58/100.**

The top three candidates were all adversarially reviewed with real prior-art searches (20 searches, 2026-11-29) and all three were killed. Do not implement C1–C3 as novel ideas, and do not reword them to look stronger — the failures are about the principles, not the wording.

If Mark wants to continue, the next step is a new brainstorm round, not an implementation run on these three (whose most likely outcome is a pre-registered kill on all three).

---

## 1. C3 — Lookback Repair — 58/100 — KILL (best of the round)

- **Mechanism (one sentence):** After sampling token t+1, re-score token t given t+1 and replace t if another token gives higher joint likelihood P(t, t+1 | prefix) — one backward repair step, greedy, frozen model, no search.
- **Score:** 58/100 (mechanism novelty 9, no prior art 7, cannot be done by a trivial baseline 6, testable on public data 19, falsifiable 17).
- **Why it fails:** The principle — revise a committed token using future context — is Deliberation Networks (Xia et al., NeurIPS 2017). Latent Lookahead (Noci et al., Apple, 2026), BackPlay (2026) and LED (2026) already do look-back/lookahead revision. Beam search already performs the same joint re-scoring over a longer horizon, so C3 is a strictly weaker, post-hoc version of its own kill baseline. The signal is also self-defeating: token t+1 was generated conditioned on the wrong token t and adapts to it, so P(wrong t, fluent t+1) is usually higher than P(right t, t+1).
- **Closest prior art:** Deliberation Networks (Xia et al., 2017); beam search subsumes the computation.
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, frozen, greedy; GSM8K (1,319) + MATH-500; baseline beam search width 4; kill if C3 − beam-4 < +1.0 pp exact-match.
- **Files:** `discovery-agent/candidates.md` (C3), `implementation-agent/top-idea.md` (C3), `reviewer-agent/top-idea-review.md` (§3).

## 2. C1 — Consumable Attention — 54/100 — KILL

- **Mechanism (one sentence):** Each context token carries a finite attention budget that decays multiplicatively in proportion to the attention mass it has already received, so a heavily used token becomes progressively harder to attend to again.
- **Score:** 54/100 (mechanism novelty 8, no prior art 5, cannot be done by a trivial baseline 7, testable on public data 18, falsifiable 16).
- **Why it fails:** This is coverage, published a decade ago. Tu et al. (ACL 2016) and See, Liu & Manning (ACL 2017, arXiv:1704.04368) already maintain a cumulative-attention vector `c^t = Σ a^{t'}` per token and feed it back to reduce future attention to already-attended tokens to stop repetition. C1 changes only the decay formula (multiplicative per-head budget, inference-time, frozen model), not the principle. Repetition/frequency penalties (CTRL, 2019; HF built-in) also capture much of the predicted effect for free, and H2O's evidence — past attention predicts future importance — argues against C1's core bet.
- **Closest prior art:** Coverage — Tu et al. (2016); See, Liu & Manning (2017).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, frozen; LongBench multi-evidence slice (HotpotQA + 2WikiMultihopQA + MuSiQue, 600) + GSM8K control; baseline best of standard attention / sliding-window-2048 / H2O-50%; kill if C1 F1 − best baseline F1 < +1.0 point.
- **Files:** `discovery-agent/top-idea.md` (C1 brief), `implementation-agent/top-idea.md` (C1), `reviewer-agent/top-idea-review.md` (§1).

## 3. C2 — Gradient-Space Debate — 47/100 — KILL

- **Mechanism (one sentence):** Agents never exchange text; each computes the gradient of its own loss on the shared prompt, and a shared adapter is updated by averaging only the gradient coordinates on which a majority of agents agree in sign.
- **Score:** 47/100 (mechanism novelty 7, no prior art 6, cannot be done by a trivial baseline 5, testable on public data 15, falsifiable 14).
- **Why it fails:** A combination, not a fundamental mechanism: sign filter = signSGD's majority vote (Bernstein et al., ICML 2018); debate = Du et al. (2023); non-text collaboration with shared gradients = RecursiveMAS (2026); pseudo-label = standard self-training. Worse, the sign filter is vacuous as stated: with 3 agents and binary signs a 2–1 majority exists on every coordinate, so no coordinate is ever discarded — the magnitude gate needed to make it do work changes the idea into a different sign-and-magnitude rule. The pseudo-label gradients are also circular: the filter deletes the disagreeing (informative) coordinates and keeps the agreeing (uninformative) ones.
- **Closest prior art:** signSGD (Bernstein et al., 2018); Du et al. (2023); RecursiveMAS (2026).
- **Test that was planned (not run):** Qwen2.5-7B-Instruct + 3× LoRA r=16; GSM8K (1,319) + MATH-500; baselines single-agent greedy / text debate / FedAvg / self-consistency@3; kill if C2 − best baseline < +1.0 pp exact-match.
- **Files:** `discovery-agent/candidates.md` (C2), `implementation-agent/top-idea.md` (C2), `reviewer-agent/top-idea-review.md` (§2).

---

## 4–9. Other discovery survivors — NOT adversarially reviewed, no score claimed

These survived discovery's quick check but were not put through the full adversarial review, because the top three were killed first. No novelty score is claimed for any of them; any of them may also have prior art the quick check missed.

- **C4 Sign-Flip Freezing** — freeze a parameter permanently the second time its gradient changes sign in a short window. Test: Qwen2.5-1.5B, GSM8K SFT + MMLU. Quick-check caveat: search was narrow; optimiser literature (signSGD, freeze-out) needs checking.
- **C5 Leave-One-Out Eviction** — evict a KV token only if removing it (nearly) doesn't change the next-token distribution (KL). Test: LongBench, Qwen2.5-7B-Instruct vs H2O. Risk: cost of the approximation may collapse the distinction.
- **C6 Answer-First Consistency Training** — emit the final answer before reasoning; loss on reasoning only insofar as it is consistent with the committed answer. Test: GSM8K + CommonsenseQA. Not searched in depth.
- **C7 Premise-Flip Sensitivity (metric)** — score = accuracy drop when a single premise token is swapped for its semantic opposite. Test: SNLI/MNLI + GSM8K. A metric, not a model change; not searched in depth.
- **C8 Self-Perturbation Preference** — DPO pair = model's own response vs the same response with one token perturbed; no human pairs, no judge. Test: UltraFeedback prompts + TruthfulQA. Closest neighbours: VisualDeltas / TEMPLE (input perturbation, other modalities).
- **C9 Tool-to-Weight Transfer** — tool results never enter context as text; each is distilled by one gradient step on a small adapter. Test: ToolBench / GSM8K + calculator. Thinnest distinction from test-time training; not searched in depth.

## Dropped at discovery (10, no score)

D1 multi-token prediction + CoT + retrieval fusion (combination); D2 prompt recipes (prompt trick); D3 superlative-query dataset for BasketSuperHints (dataset, excluded topic); D4 elastic test-time memory (already published: Titans, arXiv:2501.00663); D5 ephemeral CoT erasure (too close: Coconut, arXiv:2412.06769); D6 fork-token branching (too close: Local Branch Routing, arXiv:2606.25354); D7 label-free abstention (already published: Asaria et al. 2026, arXiv:2608.26121); D8 curvature/surprise-weighted token loss (crowded: SuRe, DRaFT-Q, CurveTQ); D9 BasketSuperHints + RAG + self-consistency (combination, excluded); D10 KV-cache merging of near-duplicate tokens (already published: KVMerger, arXiv:2407.08454).

## Recommendation

Do not implement C1, C2, or C3. The next step, if Mark wants one, is a new brainstorm round — ideally with a different generation angle, since the first round's top three all turned out to be re-parameterisations or combinations of decade-old / well-known mechanisms (coverage, signSGD, deliberation networks, beam search).

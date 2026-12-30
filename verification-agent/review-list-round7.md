# Verification — review list, round 7 (final round)

Date: 2026-12-01
Agent: verification-agent
Sources verified as existing and read in full:
- `discovery-agent/candidates-round7.md` (15 candidates, unified IDs R7-1–R7-15)
- `implementation-agent/top-idea-round7.md` (top 3: R7-1, R7-7, R7-11; build/eval plans + pre-registered kill thresholds)
- `reviewer-agent/top-idea-round7-review.md` (R7-1)
- `reviewer-agent/top-idea-round7-review-r2.md` (R7-7)
- `reviewer-agent/top-idea-round7-review-r3.md` (R7-11)

Pass bar throughout: ≥ 80/100. All verdicts and scores below are recorded exactly as written in the review files. Nothing has been re-scored here.

Round-7 angle: failure modes of the strongest open models on public benchmarks in the last 12 months, traced to one root cause, with one single mechanism proposed to remove that root cause. Three parallel discovery slices: reasoning/math, knowledge/factuality, long-context/multi-hop/instruction.

---

## Reviewed candidates (3)

### 1. R7-1 — Residue Number System (RNS) Arithmetic

- Review file: `reviewer-agent/top-idea-round7-review.md`
- Verdict: **KILL — 40/100** (pass ≥ 80)
- Score breakdown (5 × 20, exactly as written):
  - (1) Mechanism novelty: 6/20
  - (2) No prior art: 5/20
  - (3) Trivial baseline cannot tie: 4/20
  - (4) Testable on public data: 15/20
  - (5) Falsifiable: 10/20
  - Total: 40/100
- Decisive prior art: **IntSeqBERT, arXiv:2603.05556 (March 2026)** — a trained transformer encoding integers with sin/cos modulo embeddings for 100 residues (moduli 2–101), fused via FiLM, with a probabilistic CRT-based Solver converting predictions into concrete integers (7.4× improvement over a tokenised-Transformer baseline). That is the candidate's mechanism — residue-tuple input encoding of integers + CRT reconstruction at the output — in a trained transformer; the remaining differences are task and locus, not mechanism. Supporting: Prime Fourier Embeddings, arXiv:2606.23044 (June 2026), publishing the CRT-decomposition principle as a trained number representation; and Shen, Bubeck et al., arXiv:2311.14737 (2023), already achieving essentially perfect direct multiplication to 12–15 digits via a positional-encoding change, saturating the candidate's target regime.
- Test / kill threshold (as specified in `implementation-agent/top-idea-round7.md` §1, conjunctive — all, or KILL): (1) multiplication accuracy at 4–5 digits beats the best baseline by ≥ 20 pp; (2) multiplication accuracy at 1–2 digits drops ≤ 1 pp vs the best baseline; (3) the carry-failure error signature is absent — among R7-1 multiplication errors at 4–5 digits the carry-failure fraction is ≤ 5%, AND at least 90% of single-residue corruptions change the decoded answer exactly as CRT predicts; (4) GSM8K unscaled accuracy drops ≤ 2 pp vs the standard digit-token baseline. The reviewer notes this threshold is unpassable as specified against the named Shen baseline, which already saturates 4–5-digit multiplication, and that the central error signature is mathematically wrong as stated (without redundant moduli, a single residue error is globally catastrophic after CRT, not confined).

### 2. R7-7 — Premise-First Layer Schedule

- Review file: `reviewer-agent/top-idea-round7-review-r2.md`
- Verdict: **KILL — 44/100** (pass ≥ 80)
- Score breakdown (5 × 20, exactly as written):
  - (1) Mechanism novelty: 6/20
  - (2) No prior art: 5/20
  - (3) Cannot be done by a trivial baseline: 4/20
  - (4) Testable on public data: 16/20
  - (5) Falsifiable: 13/20
  - Total: 44/100
- Decisive prior art: **Chen et al., arXiv:2605.05957 (May 2026)** — the source paper documenting the failure itself publishes two layer-aware interventions on the same diagnosis: Correction Direction Steering (CDS), correction rate 0% → 58.2% on Qwen3.5-9B (nearly four times the candidate's 15 pp kill threshold), and Dynamic Payload Amplification (DPA). Supporting: AutoPASTA (Zhang et al., arXiv:2409.10790, 2024) — automatically identify key sentences, then steer attention to them (the select-then-steer pipeline, of which the premise finder + hard mask is a harder, layer-restricted instantiation); Huang et al., arXiv:2611.29107 (Nov 2026) — hard attention masks to a selected span on frozen models; FAITH (Yuan et al., arXiv:2402.19103, 2024) — inference-time attention intervention on false premises, ~20% gain, already above the 15 pp bar. The reviewer judges the mask schedule plus a premise finder to be two mechanisms (the finder is load-bearing and unspecified), and a layer-schedule mask to be the same hard-mask family as killed R2-5 Citation-Gated Attention (52/100), moved from the step locus to the layer locus.
- Test / kill threshold (as specified in `implementation-agent/top-idea-round7.md` §2, conjunctive — all, or KILL): (1) correction rate on the Chen 300-item set rises ≥ 15 pp over the unmasked baseline, on both Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; (2) correction rate beats both CDS/DPA steering and the premise-check prompt baseline by ≥ 5 pp on the Chen set, on both models; (3) clean-control accuracy drops ≤ 3 pp vs the unmasked baseline, on both models; (4) the gain is largest where task framing is long and the false claim short (long-task stratum gain ≥ short-task stratum gain + 5 pp), AND the isolated-false-claim correction rate changes by ≤ 5 pp. The reviewer notes the threshold as stated in the discovery file sits 43 points below CDS's published gain, and gives a stricter amended threshold in §6 of the review (beat the best baseline, including prompt-level premise isolation and AutoPASTA, by ≥ 3 pp, plus an oracle-finder control and schedule-specificity checks).

### 3. R7-11 — Rival-Key Lateral Inhibition

- Review file: `reviewer-agent/top-idea-round7-review-r3.md`
- Verdict: **KILL — 55/100** (pass ≥ 80)
- Score breakdown (5 × 20, exactly as written):
  - (1) Mechanism novelty: 8/20
  - (2) No prior art: 7/20
  - (3) Cannot be done by a trivial baseline: 6/20
  - (4) Testable on public data: 18/20
  - (5) Falsifiable: 16/20
  - Total: 55/100
- Decisive prior art: **Differential Attention / Differential Transformer, Ye et al., arXiv:2410.05258 (Oct 2024), ICLR 2025 oral** — inhibitory subtraction inside attention (softmax(Q1K1ᵀ) − λ·softmax(Q2K2ᵀ)), explicitly as common-mode cancellation; R7-11 is that inhibitory-subtraction move gated by key–key similarity instead of a second query–key map. And **Park, "Beyond Deduplication", arXiv:2610.34682 (Oct 2026)** — studies exactly this problem (correlated distractors distorting softmax retrieval) and this correction family, proves a signal threshold for the count-correction family R7-11 belongs to, and shows cluster-score averaging strictly beats it; that stronger baseline is not in the candidate's test plan. Supporting: SpiLiFormer, arXiv:2503.15986 (Mar 2025) — lateral inhibition inside attention by name, aimed at attention distraction; Inhibited Self-Attention, arXiv:2607.12881 (Jul 2026). No exact prior art for the formula itself was found; the kill is recombination (inhibitory subtraction + multiplicity correction, with a new gating variable), plus the reviewer's formula analysis showing the mechanism is a within-cluster winner-take-all amplifier that widens the gap the wrong way when a single rival is ahead — Liu et al.'s headline case.
- Test / kill threshold (as specified in `implementation-agent/top-idea-round7.md` §3, conjunctive — all, or KILL): (1) rival-filler accuracy at 32K rises ≥ 20 pp over standard softmax, on both Qwen2.5-1.5B and Qwen2.5-7B-Instruct; (2) neutral-filler accuracy at 32K changes by ≤ 2 pp (absolute) vs standard softmax, on both models; (3) on the rival-cluster slice at 32K (rivals similar to each other, background filler unrelated), lateral inhibition beats the Differential Attention port by ≥ 5 pp, on both models; (4) duplicate-invariance holds — duplicating the evidence pair changes accuracy by ≤ 2 pp (absolute) vs the unduplicated rival condition at 32K, on both models. The reviewer amends this in §7 (add Park's score-averaging and log-cluster-size baselines, report single-rival-ahead vs multi-rival slices separately, and require no degradation on the single-rival-ahead slice).

---

## Unreviewed round-7 survivors (12) — no score claimed

No verdict and no novelty score is claimed for any of the following. They were not led with for the reason given in one line each, taken from `discovery-agent/candidates-round7.md` (slice rank and quick-check):

- **R7-2 — Unbound-Variable Placeholder:** reasoning slice rank 2, not the slice leader — the closest runner-up behind R7-1, with no in-model placeholder-and-binding mechanism found in the quick check.
- **R7-3 — Blind Step Re-derivation:** reasoning slice rank 3 — crowded neighbourhood (PRMs score steps, ScalePRM aggregates verifications that see the step, Weng et al. backward verification).
- **R7-4 — Semantic-Type Plausibility Gate:** reasoning slice rank 4 — no typed-quantity mechanism found, but ranked behind R7-1/R7-2/R7-3 in its slice.
- **R7-5 — Magnitude–Digit Consistency Gate:** reasoning slice rank 5 (lowest in its slice) — close to Check Token (Ding et al., arXiv:2611.18564), a generic post-hoc check.
- **R7-6 — Frequency-Routed Storage:** factuality slice rank 5 (lowest in its slice) — tightly bracketed by Titans (surprise-gated memory), Memory Layers (sparse store), and RETRO/RAG.
- **R7-8 — Answer-Masked Justification:** factuality slice rank 2, not the slice leader — a closest runner-up behind R7-7, with the sharpest dissociation in the round, but ranked behind the premise-first schedule.
- **R7-9 — Veracity-Factored Head:** factuality slice rank 4 — closest to ITI steering, DExperts/contrastive decoding, and R5-6 Dirichlet head.
- **R7-10 — Supersession-Pair Training:** factuality slice rank 3 — closest to knowledge editing (ROME/MEMIT, the opposite operation), temporally ordered pretraining, and time-aware LMs.
- **R7-12 — Value-Matched Retrieval:** long-context slice rank 2, not the slice leader — follows the two closest runners-up (R7-2, R7-8) in the ranking.
- **R7-13 — EOS-Gated Constraint Satisfaction:** long-context slice rank 3 — no EOS-gating mechanism found, but ranked behind R7-11/R7-12 in its slice.
- **R7-14 — Context-Scaled Thinking Floor:** long-context slice rank 4 — near-killed in the quick check: s1 budget forcing is the same EOS-masking rule with a fixed schedule, so this is a schedule change, the likely verdict.
- **R7-15 — Reasoning-Phase Positional Re-anchoring:** long-context slice rank 5 (lowest in its slice) — near-killed in the quick check: RiRoPE (arXiv:2611.37952, 27 Nov 2026) gives selected tokens consecutive positions and reports +6.14 RULER points at 64K, so a reviewer may well judge this a port.

Do not implement, reword, or re-propose any of R7-1–R7-15 on the basis of this round. The three reviewed candidates are KILL; the twelve unreviewed survivors were not reviewed, so no claim is made about them beyond the quick-check reasons above.

---

## Final status — whole brainstorm

Rounds 1–7 complete. Best overall across all rounds still C3 Lookback Repair 58/100 (round 1). Total full adversarial reviews now 34 (31 before round 7 + 3 in round 7), all KILL. No winning idea, no ICML paper, and nothing to commit to 2nd-idea (github.com/quocnh/2nd-idea.git).

# Synthesis review list — one idea derived from the discovery

Date: 2026-11-30
Brief: derive ONE novel idea FROM rounds 1 and 2, not a fresh brainstorm.
Bar for proceeding: ≥ 80/100. Quick prior-art check only — not a full
adversarial review.

## Headline — honest result

**No synthesis survives. The one proposed idea is KILL, 43/100.**

## 1. Persistent Confidence Channel — 43/100 — KILL

- **Mechanism (one sentence):** At each decoding step, the scalar
  confidence of the sampled token (top-1 minus top-2 logit margin)
  is appended as a single continuous channel to the next token's
  input embedding, so future tokens are produced in view of how
  uncertain the model was at every prior step.
- **Score:** 43/100 (mechanism novelty 3, no prior art 2, cannot be
  done by a trivial baseline 4, testable 18, falsifiable 16).
- **Why it fails:** Direct prior art, same idea and same dataset.
  Li & Geiping, "Confidence-as-Context: Persistent Uncertainty
  Signals for Autoregressive Generation", 18 April 2025, interleaves
  per-token confidence cues into the token stream (entropy-guided
  interleaving, Full/Ans/Reason-INTL), evaluated on GSM8K and
  BIG-Bench-Mistake. The scalar-channel encoding vs interleaved
  tokens is a re-parameterisation, not a new mechanism.
- **Test that was planned (not run):** Qwen2.5-7B-Instruct, LoRA
  r=16; GSM8K test (1,319) + MATH-500, split by the margin of the
  earliest token in each chain; baselines greedy, self-consistency@3,
  Confidence-as-Context (Full-INTL); kill unless ≥ +2.0 pp over the
  best baseline overall and ≥ +4.0 pp on low-confidence-early
  chains.
- **Files:** `discovery-agent/synthesis-from-discovery.md` (§2–§4).

## Other synthesis attempts tested and killed (§3 of the same file)

- **Widen the feedback channel (feed back the whole hidden state):**
  killed by Wang et al., "Full-bandwidth transformer",
  arXiv:2608.08888, Aug 2026 (latent feedback, Math500 0.27 → 0.37).
- **Origin-gated attention (attention split by token origin):**
  killed three times — "Heads of Security" (Oct 2026, per-head
  gates by trust channel), "Origin Is All You Need"
  (arXiv:2609.21088), CIV (arXiv:2508.09288, 0% attack success).
- **Allocate a new token for a derived intermediate value:**
  killed by the dynamic-vocabulary family — zip2zip (NeurIPS 2025),
  Retrofitting Dynamic Tokenization (ACL 2025), Generation with
  Dynamic Vocabulary (arXiv:2410.08481).
- **Uncertainty-targeted self-perturbation DPO (from C8):** killed
  in principle by DetailDPO (arXiv:2604.23113, minimal
  detail-perturbation pairs), TARS, SceneAlign, and CW-DPO
  (uncertainty-weighted DPO negatives).

## Verdict

Do not implement or reword the Persistent Confidence Channel or any
of the other four attempts. The synthesis step reached the same
conclusion as rounds 1 and 2: every gap the discovery identified
already has a published mechanism from 2025–2026. The only cheap
step not yet exhausted is a full adversarial review of C8
(Self-Perturbation Preference), the one discovery survivor with no
direct kill in any check so far — now hemmed in by DetailDPO and
related minimal-perturbation DPO work.

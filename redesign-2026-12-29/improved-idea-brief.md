# Second research idea — improve & make publishable: honest result

*2026-12-29. Request: "for the second research idea, improve it and make it publishable."
Method: mechanism-level redesign attempts on the four strongest killed candidates
(C3 58, R7-11 55, R2-2 54, R4-1 52), fresh Dec-2026 prior-art searches, then an
independent adversarial review tasked with breaking the kills. Rules unchanged:
ONE fundamental mechanism, not a combination; public-data testable; honest score,
bar 80/100.*

## Verdict

**No candidate can be made publishable as a fundamental mechanism. Every genuine
redesign scored BELOW its original** — because removing the kill reason moves the
idea onto published ground. This is structural, not a search failure.

| Candidate | Original | Best genuine redesign | Redesign score | Why it still dies |
|---|---|---|---|---|
| C3 Lookback Repair | 58 | Fixed-Point Lookback Repair (coordinate ascent to 1-opt joint-likelihood optimum, exact full-suffix conditionals) | **54 KILL** | Iterated conditional modes / hill-climbing rescoring (Deoras & Jelinek 2009/2011, ARCA 2023); self-generated suffix adds no information; O(S·k·T²) vs compute-matched best-of-n/MBR; likelihood ≠ correctness (Stahlberg & Byrne 2019; Eikema & Aziz 2020) |
| R7-11 Rival-Key Lateral Inhibition | 55 | Gram-preconditioned (deconvolution) attention | **43–45 KILL** | Published as LUCID Attention (arXiv:2602.10410, Feb 2026); fork: correctness-selective suppression has no truth signal in (logits, key sims), retrieval sharpening is LUCID's |
| R2-2 Negation Scope Register | 54 | Z₂-odd sign-equivariant residual channel | **50 KILL** | Equivariance doesn't read the cue; bypass-or-bottleneck dilemma; needs pretraining from scratch; Kletz CoNLL 2025, Doan Nov 2026, Zhou ICML 2026 (shortcut override is the real failure), Oskin NC-FFN 2026 |
| R4-1 Answer-Only Loss | 52 | — none exists | **41 KILL** (revised down) | Exact mechanism now published twice: SFTKey Key-Tag (Dec 2025) and EKLAV (2026); every escape (staging, placement, soft mask, on-policy) is a named paper or a combination |

Adversarial review confirmed all kills, correcting details (LUCID is a cousin, not
literally identical; Mix&Match/Mask-Predict are family resemblance, not identity —
Deoras + ICM + ARCA alone kill C3; Huang self-correction is the wrong citation for
MAP pathology). Corrections clean the reasoning, not the outcome.

## The one publishable path (honest label: workshop tier, NOT the 80 bar)

A rigorous **characterization / negative-result paper** on exact lookback repair:
*"Exact lookback repair: likelihood gains don't buy correctness."*

- Compute-matched comparison: greedy / beam / best-of-n + likelihood rerank / MBR /
  coordinate ascent (sweep counts), 2 open models, tasks spanning reasoning
  (GSM8K), MC (MMLU-style), code (HumanEval), format-constrained extraction.
- Measure ΔlogP vs Δaccuracy, flip taxonomy (surface flips help, content flips
  hurt), candidate-set/order effects, fixed-point stability (flips, displacement,
  ΔlogP) as error predictor: AUROC vs token entropy and semantic entropy.
- Pre-register: gains concentrate in surface-form tasks, reverse on reasoning.
- Venue fit, honestly: Insights from Negative Results in NLP workshop (EMNLP
  co-located) ~65–75% if well executed; ACL/EMNLP Findings ~25–35%; main
  ACL/EMNLP/ICLR <15%. **Score as a publishable project: 62/100.** It does not
  meet Mark's fundamental-mechanism bar and must not be sold as doing so.
- Decisive pilot stop rules: if coordinate ascent doesn't beat compute-matched
  best-of-n by >2 points anywhere AND stability AUROC doesn't beat entropy by
  >0.03, kill even the workshop version.

## Pilot run on this machine

Ran `pilot/pilot_fixed_point.py`: distilgpt2, CPU, 40 two-digit additions,
fixed-length 8-token draft, top-5 candidates, 2 sweeps, vs greedy and beam-4.
Measured: greedy/repair/beam accuracy all **0/40** (floor effect — distilgpt2
cannot do this task, so accuracy is uninformative); repair raised joint logP by
**+0.108 nats mean** with 9 total flips, beam-4 raised it by **+6.92 nats**;
repair beat beam-4's logP on **0/40**. Honest reading: at this scale repair
barely moves likelihood and never reaches beam's optimum — consistent with the
kill, but the accuracy floor means this pilot cannot test the ΔlogP/Δaccuracy
dissociation. A Qwen2.5-0.5B-Instruct rerun was attempted and abandoned
(CPU-throttled, >10 min without finishing prompt 1 of 40 due to 151k-vocab
logits). The decisive pilot in the outline needs a GPU or a competent small
model; exact setup is in `paper-outline-characterization.md`.

## What would have to change for a fundamental second idea

The obstructions are structural: self-generated suffix (no new information),
signal-free geometry (occupied), equivariance bottleneck, objective already
optimised by RLVR. A new fundamental idea needs a new *source of signal* or a
new *invariant with a correctness justification* — not a cleverer variant of
these four. Options: (1) accept the workshop characterization paper as closure;
(2) close the thread; (3) start a fresh discovery round seeded by a failure
mode with an external signal (e.g. the negation-override question Zhou/Doan/Yoon
converge on: the polarity computation exists in frozen models — what suppresses
it, and can suppression be removed without training?). Option 3 is a new
candidate, not a resurrection.

## Decision needed from Mark

Pick one: **(A)** run the decisive pilot properly (2 models × 2 tasks,
compute-matched) toward the workshop paper; **(B)** close the fundamental-LLM
thread; **(C)** seed a fresh round from the negation-override / external-signal
angle. Nothing has been committed to GitHub.

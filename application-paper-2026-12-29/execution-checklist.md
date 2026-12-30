# Execution checklist — from draft to submittable application paper

*2026-12-29. Nothing submitted, nothing committed to GitHub.*

## Already done
- [x] Application chosen: structured output generation (function-call JSON +
      text-to-SQL), post-hoc repair when constrained decoding unavailable/
      unsupported/incomplete. Alternatives evaluated and rejected with reasons
      (e-commerce/ESCI: no gold generation target; code: execution feedback
      dominates, long outputs; MC/reasoning: predictable negative, 1-token
      answers; IE: subcase of winner).
- [x] Journal targets under constraints (no MDPI, Q1/Q2, no mandatory fee):
      Applied Intelligence > Journal of Intelligent Information Systems >
      Language Resources and Evaluation > SN Computer Science; ESWA optional
      fast Q1 attempt. See journal-targets.md.
- [x] Manuscript draft with pre-registered RQs/hypotheses, method, experiment
      design, placeholder results structure. See manuscript-draft.md.
- [x] Pilot 1 (arithmetic, distilgpt2): repair +0.108 nats, beam +6.92,
      repair beat beam logP 0/40, accuracy floor 0/40.
- [x] Pilot 2 (JSON normalization, SmolLM2-135M, N=40): repair exact
      26→28/40, validity unchanged 31/40, never harmful, ~3.7× beam
      wall-clock; format failures are insert/delete-type, unfixable by
      substitution repair. Code/results in pilot/.

## Experiments still to run (the real work)
1. **Implementation hardening** (~1 week part-time): batched exact repair with
   KV-cache suffix rescoring on GPU; candidate sets (k=5/10/20, schema-forced
   candidates); sweep orders; validator hooks (JSON Schema, SQL parser +
   execution sandbox); constrained-decoding baseline (XGrammar/Outlines);
   compute accounting (forward passes, candidate evals, latency, FLOPs).
2. **Data prep**: BFCL single-turn subset (~1,000 cases), Spider dev (1,034),
   BIRD Mini-Dev/dev (~500–1,534). Fixed prompts; dev/test split for policy
   derivation vs evaluation.
3. **Main grid**: 2 models (~1–3B and ~7–8B open instruct, logit access) ×
   2 tasks × ~9 methods (greedy, beam-4, best-of-n likelihood, best-of-n
   validator-first, self-consistency, MBR, constrained, repair-always,
   repair-validator-triggered). Repair is the cost driver: T≈30–80 tokens,
   k=5–10, 1–2 sweeps ⇒ roughly 150–1,600 suffix scorings per output before
   batching; validator-triggered arm cuts this by the invalid-rate factor.
4. **Ablations**: sweeps, order, token-type-restricted repair, k, repair
   after beam/best-of-n.
5. **Selective-policy derivation + out-of-sample validation** (held-out split,
   cross-task, cross-model).
6. **Statistics**: paired bootstrap CIs, McNemar/permutation, TOST
   equivalence for negative claims, multiple-comparison correction.
7. **Writing**: fill [TODO-EXP] placeholders, verified BibTeX (every citation
   checked), figures (Pareto frontier), limitations, reproducibility
   statement; format to target journal template (Springer LNCS-style for
   Applied Intelligence/JIIS).

## Compute estimate (honest range, to be refined after a GPU timing run)
- Pilot 2 CPU reference: 135M model, repair 15.7 s/record, 244 forward
  rows/record. GPU batching changes this by orders of magnitude; do a
  50-record timing run on the target GPU first and re-estimate.
- Planning estimate: **~40–120 A100/H100 GPU-hours** for the full grid +
  ablations at 1–8B scale (repair arms dominate; sampling/beam arms are
  cheap). At typical cloud rates (~$1.5–3/GPU-hr) ≈ **$60–360** if rented.
  A single consumer GPU (24 GB, e.g. RTX 4090) could do it in ~1–3 weeks of
  overnight runs. CPU-only is not feasible beyond pilots (Qwen2.5-0.5B CPU
  attempt already abandoned as too slow).

## What Mark needs to provide / decide
1. **GPU access** (the one hard resource): cloud budget (~$100–400), a
   workstation GPU, or Walmart-internal compute if policy allows personal
   research on public data — public datasets only either way, nothing
   Walmart-internal in the paper.
2. **Quartile system**: Scimago vs JCR — decides whether LRE / SN Computer
   Science count as Q1/Q2 for his purpose.
3. **Target order confirmation**: ESWA lottery first, or straight to Applied
   Intelligence / JIIS.
4. **Time**: ~3–6 weeks part-time for implementation + runs + writing,
   assuming GPU access; journal review adds ~2–8 months depending on venue.
5. Authorship/affiliation line and whether Walmart affiliation may be listed
   (check employer publication policy before submission — do not assume).

## Honest publishability assessment
- As an application/decision-guide paper (not fundamental research): yes,
  realistically publishable in a lower Q1/Q2 no-fee journal **if** executed
  at the scale above with compute-matching, equivalence-tested negative
  claims, and an out-of-sample-validated selective policy. Rough outlooks
  (judgement, not guarantees): ESWA ~5–10%; Applied Intelligence ~35–50%;
  JIIS ~30–45%; LRE ~40–55% (Scimago caveat, slow); SN Computer Science
  ~55–70%. Sequential submission across the list makes eventual Q1/Q2
  placement likely (~75–85%) if the work is sound.
- **Single biggest risk:** the result is negative in the wrong way — repair
  never beats compute-matched resampling anywhere AND the selective policy
  shows no cost advantage, leaving a pure negative result that no-fee Q1/Q2
  journals (which reward positive contributions) desk-reject as "no advance."
  Pilot 2 already shows validity gains are unlikely (insert/delete format
  errors); the paper's positive leg must come from content-token correction
  + cost-aware policy, or it drops to safety-tier venues. Secondary risks:
  modern instruct models leave too little failure headroom (mitigate: small
  models, complex schemas, stronger-model ceiling control — without
  manufacturing an unrealistic failure regime); scoop by constrained-decoding
  benchmarks if framed as validity-only (mitigate: semantic endpoints +
  decision-guide framing).
- Pre-registered stop rule stands: no >2 pp win over compute-matched
  resampling anywhere AND no selective-policy cost advantage ⇒ reframe as
  pure decision guide and go straight to LRE/SN tier, or stop.

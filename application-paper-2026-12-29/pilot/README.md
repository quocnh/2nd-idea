# Pilot: exact lookback repair on structured-output (JSON) generation

Run 2026-12-29. Code: `pilot_json_repair.py`, results: `pilot-results.json`.

## Design
- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`, CPU (2 threads; 4 thrashed on this box).
  Calibration first: distilgpt2 few-shot JSON was 12/12 valid but 0/12 exact
  (copied exemplar content); SmolLM2-135M on plain name/age/city/zip/member
  extraction was 12/12 valid and exact (ceiling). The normalization task below
  gave greedy 10/12 schema-valid, 6/12 exact on a 12-record calibration set.
- Task (N=40 synthetic records, seed 12345, 1-shot prompt): messy record ->
  strict JSON `{"joined": "YYYY-MM-DD", "plan": "pro_monthly", "seats": 12,
  "balance": 1240.50, "active": true}` — date reformatting, plan code,
  seats word->int, balance $-string->number, active yes/no->bool.
- Greedy draft until `}` (mean T=48.2 tokens). Beam-4 at fixed length T.
  Repair: ONE reverse coordinate-ascent sweep, candidates = top-5 draft-logit
  tokens per position, flip kept iff exact joint logP of the whole completion
  rises (suffix re-scored exactly with cropped prefix KV cache).
- Metrics: JSON parse, schema-valid (exact keys + types), exact match,
  fields correct /5, joint logP, flips, fix/break, wall-clock, forward rows.

## Results (N=40)

| method | parse | schema-valid | exact | fields/5 | mean dlogP vs greedy | sec/record | fwd rows/record |
|---|---|---|---|---|---|---|---|
| greedy | 31/40 (77.5%) | 31/40 (77.5%) | 26/40 (65.0%) | 3.75 | — | 2.75 (incl. prompt) | 48 |
| repair (1 sweep, K=5) | 31/40 (77.5%) | 31/40 (77.5%) | 28/40 (70.0%) | 3.80 | +0.050 | 15.72 | 244 |
| beam-4 (fixed T) | 29/40 (72.5%) | 29/40 (72.5%) | 27/40 (67.5%) | 3.58 | +0.158 | 4.23 | 190 |

- Repair flips: 5 total in 4/40 records, all content tokens (digits), 0 structural.
  Fix exact 2, break exact 0; fix schema 0, break schema 0.
- Beam: fix schema 0, break schema 2 (higher logP, invalid JSON); beam text =
  greedy text in 33/40; repair text = beam text in 36/40; repair beat beam
  logP in 0/40. Total runtime 908.5 s.
- The 2 repair exact-fixes were date digits (e.g. `"2026-12-02"` -> `"2026-12-25"`,
  +1.27 nats; `"2025-01-15"` -> `"2025-03-15"`, +0.67 nats), matching beam's answer.
- All 9 greedy schema failures kept surface format from the input
  (`"seats": seven`, `"balance": $2,344.66`) — errors whose fix needs a
  deletion/replacement the fixed-length substitution sweep never chose,
  because the already-generated suffix is consistent with the wrong format.
  Neither repair nor beam fixed any of the 9.

## Interpretation / limits
- On this task repair is a conservative, never-harmful version of beam's
  logP gain: it captured the exact-match wins beam found (and avoided beam's
  2 validity breaks) at ~3.7x beam's wall-clock. It did NOT improve validity:
  format errors here are insertion/deletion-type, outside substitution repair.
- Tiny model, synthetic templated records, N=40, 1 sweep, K=5, beam fixed to
  greedy length. Numbers are pilot-scale; exact-rate differences are 1-2 records.
- Application-paper implication: substitution-only lookback repair helps
  content-token slips inside an already-valid format; a validity story needs
  insert/delete moves or a validity-aware objective, not joint logP alone.

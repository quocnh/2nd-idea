# When Does Likelihood Repair Help Structured Generation? A Compute-Matched Study of Exact Full-Conditional Coordinate Ascent for Function Calls and SQL

*Application-paper draft, 2026-12-29. Status: DRAFT — results section contains only two small pilots actually run; full experiments are designed but NOT yet run. Placeholders marked [TODO-EXP]. Target: lower-rank Q1/Q2 journal, no MDPI, no mandatory publication fee (see journal-targets.md).*

## Abstract (draft — claims bracketed until experiments run)

Frozen open language models increasingly serve as structured-output engines —
emitting JSON function calls and SQL — yet a single wrong token can make an
output unparseable, schema-invalid, or valid but semantically wrong.
Practitioners facing such failures must decide how to spend the next unit of
inference compute: constrained decoding, resampling (best-of-n / MBR), or
post-hoc repair of the draft. We study the strongest training-free form of
repair, exact full-conditional coordinate ascent ("lookback repair"): each
token of a greedy draft is replaced by the argmax of its exact conditional
given the prompt and the entire generated suffix, iterated to a fixed point of
joint likelihood. On [TODO-EXP: BFCL function calling and Spider/BIRD
text-to-SQL, two open models 1–8B], compute-matched against greedy, beam
search, best-of-n likelihood reranking, validator-triggered resampling, MBR
selection, and constrained decoding, we measure syntactic validity, schema
validity, semantic correctness (AST correctness / execution accuracy), and
incremental cost per additional correct output. [TODO-EXP: headline result.]
Token-type-stratified analysis shows [TODO-EXP: where edits help/harm]. We
derive and validate out-of-sample a selective-repair policy that chooses among
constrained decoding, resampling, and repair based on error type and expected
correction yield per unit compute. The contribution is not a new decoding
mechanism — coordinate-ascent revision is known — but a compute-matched
decision guide for deploying frozen models as structured-output engines,
including when repair should not be used.

**Keywords:** structured generation; function calling; text-to-SQL; decoding;
compute-matched evaluation; inference cost; small language models

## 1. Introduction

- Deployment setting: small/medium frozen open LLMs as JSON/SQL generators in
  APIs and database interfaces; constrained decoding unavailable, unsupported
  for complex schemas, or absent in closed APIs without grammar control.
- Failure taxonomy (conceptual contribution): (i) syntactic validity
  (parseable), (ii) schema/interface validity (fields, types, function/table/
  column names), (iii) semantic correctness (right arguments / execution
  result). Different inference-time interventions act on different layers.
- The decision problem: given a wrong/invalid structured output and a fixed
  extra-compute budget, spend it on repair, resampling, or constraint?
- Repair defined exactly; no-new-information caveat stated up front (suffix is
  self-generated); candidate-set restriction disclosed.
- Contributions: (1) compute-matched comparison across both tasks and two
  model scales; (2) token-type decomposition of beneficial/harmful edits;
  (3) cost-per-corrected-output analysis; (4) validated selective-repair
  policy; (5) pre-registered hypotheses and equivalence testing for negative
  claims.

Research questions / hypotheses (pre-registered):
- RQ1 Validity: repair gives small validity gains for small models,
  concentrated in structural tokens. (Pilot 2 below complicates this:
  format failures were insertion/deletion-type and substitution repair fixed
  none — hypothesis to be revised before full run, honestly.)
- RQ2 Semantic correctness: validity gains exceed semantic gains; repair
  grows the valid-but-wrong category.
- RQ3 Compute-matched decision value: resampling dominates on semantic
  correctness; repair competitive only validator-triggered on failures.
- RQ4 Token types: beneficial edits concentrate in structural/schema tokens;
  copied/free-value edits neutral-or-harmful. (Pilot 2 found the opposite in
  miniature: all 5 flips were content/digit tokens, 2 beneficial, 0 harmful.)
- RQ5 Selective repair: initial invalidity + low-confidence local tokens
  predict benefit better than total likelihood gain.
- RQ6 Scale: benefit shrinks as base structured-output competence rises.

## 2. Related work (skeleton — verify every citation before submission)

- Iterative/hill-climbing decoding: Deoras & Jelinek (2011), iterative
  decoding for MT (http://aclweb.org/anthology/D11-1103.pdf); ICM/coordinate
  ascent lineage; ARCA (2023) [verify full citation].
- Deliberation Networks (Xia et al., NeurIPS 2017): second-pass revision with
  draft context — trained, unlike our frozen repair.
- MAP pathology: Stahlberg & Byrne (2019), "On NMT Search Errors and Model
  Errors"; Eikema & Aziz (2022), sampling-based MBR vs beam curse
  (arXiv:2108.04718).
- Self-correction without external feedback: Huang et al. (2024), "Large
  Language Models Cannot Self-Correct Reasoning Yet" (arXiv:2310.01798) —
  intrinsic correction often degrades; equivalent-cost baselines required.
- Constrained decoding: Outlines, XGrammar (Dong et al., 2024);
  JSONSchemaBench (2025, arXiv:2501.10868) — coverage collapses on complex
  schemas; constrained decoding can improve downstream quality.
- Structured-output benchmarks: BFCL (Patil et al.; v4 ~5,088 cases,
  Apache-2.0); Spider (Yu et al., 2018; 10,181 questions, 200 DBs); BIRD
  (Li et al., 2023; 12,751 pairs, CC BY-SA 4.0).
- Execution-feedback repair for SQL/code: stronger signal than likelihood;
  cited as the preferred alternative when execution is available
  [add 2–3 verified citations].
- Best-of-n / self-consistency / MBR selection literature [add citations].

Positioning sentence (honest): "We claim no new mechanism. The contribution
is a compute-matched, token-type-stratified evaluation and a validated
inference policy for a realistic deployment decision."

## 3. Method

### 3.1 Exact lookback repair
Given prompt x and greedy draft y of length T, coordinate ascent sweeps
positions i (order ablated: L→R, R→L, random); candidate set C_i = top-k
draft-logit tokens plus original token (k ablated: 5, 10, 20; schema-valid
tokens optionally forced in); replace y_i by argmax over C_i of
log P(y_i|x,y_<i) + log P(y_>i|x,y_≤i), suffix re-scored exactly; keep flip
only if joint logP rises; stop at fixed point or max sweeps (1 vs 2 vs
convergence). Fixed-length substitution only — insertion/deletion errors are
out of scope and counted as such. Cost model: O(sweeps · T · k) suffix
scorings; report forward passes, candidate evaluations, tokens, latency,
approx FLOPs for every method. "Exact" = exact full conditional within the
disclosed candidate set; audit subset checks how often unrestricted argmax
falls outside C_i [TODO-EXP].

### 3.2 Baselines (all compute-matched / Pareto-reported)
Greedy; beam-4; best-of-n by likelihood; best-of-n validator-first;
self-consistency/majority on canonicalized outputs; MBR with AST/SQL
structural similarity utility; constrained decoding (XGrammar/Outlines)
where schema supported; repair-every-output; repair-only-invalid
(validator-triggered); schema-restricted repair.

### 3.3 Selective-repair policy
Trigger features: parse/schema failure, invalid identifier, low-confidence
local token, output length, schema complexity, first-sweep edit count/ΔlogP.
Policy derived on a development split, evaluated untouched on test split and
across tasks/models (out-of-sample validation is mandatory for reviewer
credibility).

## 4. Experimental design [TODO-EXP — not yet run]

- Tasks: (a) BFCL single-turn (simple/multiple/parallel), primary endpoint
  AST/function-call correctness; secondary JSON validity, function-selection
  accuracy, argument F1. (b) Spider dev (1,034) + BIRD dev or Mini-Dev,
  primary endpoint execution accuracy; secondary parse validity,
  schema-identifier accuracy, valid-but-wrong rate.
- Models: one small open model ~1–3B and one ~7–8B, chosen for logit access
  and reproducibility (e.g. Qwen2.5-Instruct family); optional stronger model
  as ceiling control. Frozen weights, fixed prompts, temperature only where
  sampling is the method.
- Compute matching: match/report forward passes, candidate evaluations,
  generated tokens, wall-clock latency, GPU type, approx FLOPs; present
  cost–quality Pareto frontier and incremental cost per additional valid /
  semantically correct output. No single matching rule pretended unique.
- Metrics: three-layer validity/correctness above; ΔlogP vs Δcorrectness;
  edit taxonomy by token type (structural, schema identifier, enum/keyword,
  copied value, free semantic value, numeric literal) with beneficial /
  harmful / neutral rates; repair success conditional on initial invalidity.
- Statistics: pre-registered primary endpoints and minimum practically
  important difference (1 pp execution/AST accuracy); paired bootstrap CIs;
  McNemar/paired permutation for correctness changes; equivalence testing
  (TOST) for negative claims — "not significant" alone is insufficient;
  multiple-comparison correction across token types; stratification by
  initial validity and difficulty.
- Ablations: sweeps; sweep order; token-type-restricted repair (structural
  only / identifiers only / all); candidate-set size; repair after greedy vs
  after beam/best-of-n; validator-triggered vs always.
- Stop rules (pre-registered): if repair never beats compute-matched
  resampling by >2 pp on any primary endpoint AND selective policy shows no
  cost advantage, paper is reframed as pure decision-guide/negative result
  and target journal drops to safety tier (see journal-targets.md).

## 5. Results

### 5.1 Pilot 1 — arithmetic, likelihood only (already run, 2026-12-29)
distilgpt2, CPU, 40 two-digit additions, 8-token draft, top-5, 2 sweeps:
accuracy 0/40 for greedy/repair/beam-4 (floor effect, uninformative);
repair +0.108 nats mean joint logP (9 flips), beam-4 +6.92 nats; repair beat
beam logP on 0/40. Reading: at tiny scale repair barely moves likelihood and
never reaches beam's optimum.

### 5.2 Pilot 2 — JSON normalization (already run, 2026-12-29)
SmolLM2-135M-Instruct, CPU, N=40 synthetic records (seed 12345), messy record
→ strict JSON (date/plan/seats/balance/active normalization), 1-shot prompt;
greedy draft mean 48.2 tokens; repair = 1 reverse sweep, top-5 candidates,
flip kept iff exact joint logP rises; beam-4 at fixed greedy length.

| method | parse/schema-valid | exact | fields/5 | mean ΔlogP | sec/rec | fwd rows/rec |
|---|---|---|---|---|---|---|
| greedy | 31/40 (77.5%) | 26/40 (65.0%) | 3.75 | — | 2.75 | 48 |
| repair | 31/40 (77.5%) | 28/40 (70.0%) | 3.80 | +0.050 | 15.72 | 244 |
| beam-4 | 29/40 (72.5%) | 27/40 (67.5%) | 3.58 | +0.158 | 4.23 | 190 |

Flips: 5 total in 4/40 records, all content (digit) tokens, 0 structural.
Repair: fix-exact 2, break-exact 0, fix-schema 0, break-schema 0. Beam:
break-schema 2 (higher logP, invalid JSON). Repair beat beam logP 0/40;
repair text = beam text 36/40. All 9 greedy schema failures preserved input
surface format (e.g. `"seats": seven`); neither repair nor beam fixed any —
the suffix is already consistent with the wrong format and fixing needs
insert/delete moves substitution repair cannot make. Limits: tiny model,
synthetic templated records, N=40 (gaps = 1–2 records), 1 sweep, k=5.
Interpretation: substitution-only repair acted as a conservative,
never-harmful subset of beam's likelihood gain for content-token slips inside
an already-valid format, at ~3.7× beam wall-clock; it is not a validity fix.

### 5.3 Full experiments [TODO-EXP — placeholder structure]
- Table 1: main results per task/model/method (validity layers, semantic
  accuracy, cost per corrected output) with paired CIs.
- Figure 1: cost–quality Pareto frontier per task.
- Table 2: token-type edit taxonomy (beneficial/harmful/neutral).
- Table 3: selective-repair policy, out-of-sample, vs always-repair and
  compute-matched resampling.
- Analysis: ΔlogP–Δcorrectness dissociation; valid-but-wrong dynamics;
  failure cases (insert/delete-type format errors; adapted-suffix
  contamination).

## 6. Discussion / practitioner guidance [TODO-EXP]
Decision rule of the form: constrained decoding when schema validity is the
bottleneck and supported; best-of-n/MBR when semantic correctness dominates;
selective repair only for [conditions found], where expected correction
yield per forward pass exceeds resampling. Break-even conditions stated in
cost-per-corrected-output terms.

## 7. Limitations
Mechanism not novel; fixed-length substitution cannot fix insert/delete
errors (pilot evidence); candidate-set-relative optimum; exact repair
expensive; constrained decoding preferable where available; execution
feedback preferable for SQL/code where available; short outputs only;
small/medium open models — generalization to frontier models untested.

## 8. Conclusion [TODO-EXP]

## References
[TODO: build verified BibTeX from §2 skeleton; no citation enters the final
manuscript without checking the source.]

## Reproducibility statement (planned)
Public datasets only (BFCL, Spider, BIRD); frozen open models; prompts,
seeds, candidate sets, and compute accounting released with code on
acceptance/submission per journal policy. No proprietary/Walmart data.

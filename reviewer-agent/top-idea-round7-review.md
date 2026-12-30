# Full Adversarial Novelty Review — R7-1 Residue Number System (RNS) Arithmetic

- Candidate: R7-1 (reasoning slice R7-R1), `discovery-agent/candidates-round7.md` §R7-1; `discovery-agent/candidates-round7-reasoning.md` §R7-R1
- Reviewer: reviewer-agent, 2026-12-01
- Verdict: **KILL — 40/100** (pass ≥ 80)
- Scores: mechanism novelty 6/20 · no prior art 5/20 · trivial baseline cannot tie 4/20 · testable on public data 15/20 · falsifiable 10/20

## 1. What the candidate claims

Represent every integer as its residues modulo a fixed set of small
pairwise-coprime moduli (e.g. 7, 11, 13, 17, 19, 23), embedded as a
residue tuple, so that addition, subtraction and multiplication proceed
residue-wise in parallel with no carry chain; the decimal answer is
reconstructed only at the end by the Chinese Remainder Theorem (CRT).
Predicted signature: accuracy flat as operand length grows 2→6 digits,
errors confined to a single residue rather than corrupting all higher
digits, and corrupting one residue changes the answer exactly as CRT
predicts. Test: synthetic multi-digit arithmetic (1–7 digits) + GSM8K
with scaled numbers + MATH-500; Qwen2.5-1.5B trained from scratch with
RNS embeddings vs standard digit-token model, Wilson frozen carry-unit
model, and the positional-encoding multiplication fix. Kill unless
multiplication accuracy at 4–5 digits beats the best baseline by ≥20 pp
with no drop at 1–2 digits, AND the carry-failure error signature is
absent.

## 2. Searches performed (10 distinct queries, 2026-12-01)

1. residue number system + neural networks / LLMs / arithmetic
2. "residue number system" + language model + arithmetic + training representation
3. Wilson frozen deterministic arithmetic unit / ripple carry
4. xVal continuous number embeddings (Golkar et al.)
5. transformer number representation, Fourier / helix addition
6. positional encoding / transformers arithmetic / multiplication length generalisation
7. transformer grokking / modular addition / Fourier features (Nanda et al.)
8. neural arithmetic logic unit / NALU / NAC
9. Abacus embeddings / arithmetic length generalisation (McLeish et al.)
10. "Chinese remainder theorem" OR "residue" embedding + transformer + language model + arithmetic

## 3. Prior art — the decisive hit

### 3.1 IntSeqBERT: the exact mechanism, published March 2026

**IntSeqBERT: Learning Arithmetic Structure in OEIS via
Modulo-Spectrum Embeddings, arXiv:2603.05556.** A dual-stream
Transformer encoder in which each integer is encoded with **sin/cos
modulo embeddings for 100 residues (moduli 2–101)**, fused via FiLM,
with three prediction heads (magnitude regression, sign
classification, modulo prediction for 100 moduli), and **a
probabilistic CRT-based Solver that converts the model's predictions
into concrete integers** — yielding a 7.4× improvement in next-term
prediction over a tokenised-Transformer baseline (Top-1 19.09% vs
2.59%).

That is the candidate's mechanism: **residue-tuple input encoding of
integers + CRT reconstruction of the integer at the output**, in a
trained transformer. The differences are locus and task, not
mechanism: IntSeqBERT is a BERT-style encoder doing masked modelling
on OEIS integer sequences, while R7-1 is an autoregressive LLM doing
exact +/× with decimal output. Porting a published representation +
reconstruction mechanism from one transformer task to another is a
domain application, not a new mechanism. The discovery quick-check
("no LLM-arithmetic RNS paper found") missed this because it searched
for RNS in LLM *arithmetic* rather than for residue/CRT embeddings in
transformers generally.

### 3.2 Prime Fourier Embeddings: the CRT-decomposition principle, June 2026

**Prime Fourier Embeddings: A Principled Basis for Modular
Arithmetic, arXiv:2606.23044 (Hwang, Korea University).** Encodes
integers as prime-indexed (cos, sin) pairs; its stated principle is
exactly the candidate's: "by the Chinese Remainder Theorem, (a+b) mod
N reduces to independent additions modulo each prime factor of N. A
representation that exposes this structure directly should make
modular arithmetic easy to learn." Ablations confirm task-relevant
prime channels cause 0.60–0.92 accuracy drops when removed. This
publishes the *principle* (decompose by prime moduli, compute
residue-wise) as a trained number representation, independent of any
particular modulus.

### 3.3 The target failure is already solved by published representation changes

- **Shen, Bubeck et al., "Positional Description Matters for
  Transformers Arithmetic", arXiv:2311.14737 (Nov 2023).** A 100M
  model trained from scratch achieves direct (no scratchpad)
  15-digit multiplication, essentially perfect up to 12 digits, where
  usual training fails at 4 digits — by changing positional encoding
  and task representation alone. This is one of the candidate's own
  named baselines, and it already saturates the 4–5 digit range the
  kill threshold targets (see §5).
- **McLeish et al., "Transformers Can Do Arithmetic with the Right
  Embeddings" (Abacus embeddings), NeurIPS 2024,
  arXiv:2405.17399.** Digit-significance embeddings: 99% on 100-digit
  addition (trained ≤20 digits), with gains on multiplication.
- **Lee et al., "Length Generalization in Arithmetic Transformers",
  arXiv:2306.15400 (2023).** Relative position embeddings + train-set
  priming generalise 5-digit × 3-digit multiplication to 35×3.

### 3.4 The carry problem is already solved — twice, in opposite directions

- **Wilson (2026), "A Frozen Deterministic Arithmetic Unit Inside
  the Transformer Stack", josiahwilson.me (three-paper series, Jul
  2026; self-published, not arXiv).** A frozen zero-parameter decimal
  ripple-carry cell inside Qwen2.5-0.5B-Instruct: 450/450 on 5–12
  digit addition extrapolation, 225/225 carry chains, 0/450 for the
  matched learned control. This already killed round-2 D1 (carry
  register). Note: Wilson is **addition only** — it cannot serve as a
  multiplication baseline without extension, so the candidate's test
  plan names a baseline that does not cover its headline operation.
- **NALU (Trask et al., NeurIPS 2018, arXiv:1808.00508)** and
  **NAU/NMU (ICLR 2020)**: learned arithmetic modules with systematic
  extrapolation. The "install exact arithmetic as a module" family is
  eight years old; Wilson is its transformer-internal instance.

### 3.5 LLMs already use residue-like representations internally

- **Nanda et al., "Progress Measures for Grokking via Mechanistic
  Interpretability", ICLR 2023, arXiv:2301.05217.** Small transformers
  trained on modular addition learn a Fourier/clock algorithm —
  addition as rotation, i.e. modular arithmetic natively.
- **Zhou et al., "Pre-trained LLMs Use Fourier Features to Compute
  Addition", arXiv:2406.03445 (Jun 2024).** Pretrained LLMs compute
  addition with Fourier features; attention layers perform modular
  addition (mod 2, mod 10 classification) while MLPs approximate
  magnitude.
- **Kantamneni & Tegmark, "Language Models Use Trigonometry to Do
  Addition", arXiv:2502.00873 (Feb 2025).** Numbers are represented
  as a generalised helix — modular circles with periodicities
  T = 2, 5, 10, 100 plus a linear component — causally implicated in
  addition, subtraction, division, multiplication and modular
  arithmetic.

R7-1 therefore proposes to make *explicit at the input* a
residue/modular structure that pretrained models already learn
*internally*. That is externalisation of a known internal
representation, not a new mechanism.

### 3.6 xVal: representation change alone does not fix multiplication

**Golkar et al., "xVal: A Continuous Numerical Tokenization for
Scientific Language Models", arXiv:2310.02989 (Oct 2023).** A
continuous value embedding trained from scratch. On the "notoriously
tricky task of multiplying large multi-digit integers, it performs at
about the same level as the other encodings." Direct evidence that
swapping the number representation does not, by itself, fix
multi-digit multiplication.

### 3.7 RNS in ML is hardware-only — confirmed, but no longer the point

Abdelhamid & Koppula, "Applying the Residue Number System to Network
Inference", arXiv:1712.04614; Demirkiran et al., "Leveraging RNS for
Analog DNN Accelerators", arXiv:2309.10759; Alsuhli et al., "Number
Systems for DNN Architectures: A Survey", arXiv:2307.05035; Ren,
"The Halo Architecture", arXiv:2601.18702 (CRT-based RNS acceleration
in an Exact Inference Unit — a hardware spec, not a training
representation). All use RNS to make inference hardware cheaper, never
as a representation the model reasons with. This part of the
quick-check holds — but IntSeqBERT (§3.1) now occupies the
"representation the model reasons with" slot, which is the slot R7-1
needs to be empty.

## 4. The key question: carry eliminated, or carry moved?

**Moved, not removed — and moved to the hardest step.** Three
independent reasons:

1. **CRT reconstruction is itself a global, carry-like computation.**
   Reconstruction computes Σ rᵢ · Mᵢ · inv(Mᵢ, mᵢ) mod M — a weighted
   sum with huge coefficients followed by modular reduction. That is
   a long accumulation across *all* residues with large-coefficient
   multiplication and a mod operation: exactly the kind of global,
   carry-dependent arithmetic the candidate claims to eliminate.
   Worse, unlike Wilson's frozen cell, which executes exact arithmetic
   *deterministically*, R7-1 leaves this hardest step to a *learned*
   "CRT reconstruction head" with no structural support. The carry
   problem is therefore not eliminated; it is deferred to a learned
   component that must solve a harder problem (global modular
   reconstruction) than the decimal addition it replaces. R7-1 is the
   same family as Wilson (a structural arithmetic intervention) and
   strictly weaker on the exactness guarantee.

2. **RNS cannot do the operations GSM8K needs.** Magnitude
   comparison, sign detection and division are famously *non-modular*
   in RNS: they cannot be computed residue-wise and require a full
   CRT conversion back to a positional system. Word problems
   constantly need comparison ("how many more", "which is bigger"),
   subtraction with sign, and division. So on the GSM8K arm of the
   candidate's own test, the model must convert out of RNS at every
   comparison/division step — the carry returns at every such
   conversion. The candidate's test design ignores this: RNS helps
   only the pure +/×/− slice, and is structurally disadvantaged on
   the word-problem slice that motivates the work.

3. **Length-dependence is relocated, not eliminated.** The candidate's
   example moduli set {7, 11, 13, 17, 19, 23} has product
   **7,436,429 — under 10⁷**. It cannot represent a 7-digit operand,
   let alone a 7-digit × 7-digit product (up to 10¹⁴). Covering
   10¹⁴ needs 11 primes (up to 43). So the representation itself
   grows with operand length (more moduli, more residue channels,
   larger CRT reconstruction), and the claim "digit length stops
   being the variable that kills accuracy" is false as stated: length
   is moved from carry-chain length to moduli count and
   reconstruction complexity. The candidate's own worked example is
   numerically inadequate for its own test range (1–7 digits).

## 5. The predicted error signature is mathematically wrong

The candidate predicts errors "confined to a single residue" and a
carry-failure signature that is "absent". In non-redundant RNS this
is false: a single wrong residue produces a **large, unstructured
error in the CRT-reconstructed integer**, not a confined one. The
RNS accelerator literature states this explicitly — e.g.
Demirkiran et al. (arXiv:2309.10759): "small errors in the residues
scale up during output reconstruction, leading to larger errors in
the standard representation", which is why they need *redundant* RNS
(RRNS) error-correcting codes. The candidate proposes no redundant
moduli and no error correction, so its central falsifiable signature
would fail for the wrong reason: the errors would not be confined,
they would be catastrophic and global — a *different* failure mode,
not the absence of failure. The "corrupting one residue changes the
answer exactly as CRT predicts" clause is true but trivial: it is
true of any correct CRT implementation and does not distinguish a
learned RNS model from a lookup table.

## 6. The kill threshold is unpassable as specified

"Kill unless multiplication accuracy at 4–5 digits beats the best
baseline by ≥20 pp" — but the candidate names Shen et al. (2023) as
a baseline, and Shen already achieves essentially perfect direct
multiplication up to 12 digits (15 digits with aptitude). There are
no 20 points of headroom at 4–5 digits against that baseline. The
threshold is passable only if the "best baseline" is silently
narrowed to the standard digit-token model — in which case the test
no longer measures novelty against the state of the art, only a win
over the weakest baseline. Either the test cannot be passed, or it
does not test what it claims to test.

## 7. Relation to killed ideas (rounds 1–6, synthesis)

- **Round-2 D1 (carry register) — killed by Wilson (2026).** R7-1 is
  the mirror image of D1: D1 fixed the carry, R7-1 deletes it. Same
  failure, same structural family (re-engineer the arithmetic), same
  killer neighbourhood. The discovery agent's framing ("opposite
  approach") is correct about construction and irrelevant to
  novelty: opposite construction of the same fix is still the same
  fix's family.
- **R2-1 CountCell (killed 51/100) and R2-6 Intermediate-Value
  Register (killed 40/100).** Both are "add a dedicated register /
  slot" mechanisms; R7-1 is "add a dedicated representation". The
  register family has now been killed three times running; a
  representation swap does not escape the pattern.
- **Round-7 D8 (rational-pair representation) — dropped as "same
  representation family as R7-1 — pick one".** The discovery agent
  itself classified R7-1 as a *representation-family* change, not a
  mechanism. A change of numeral system (RNS is ancient mathematics;
  CRT predates transformers by ~1,800 years) is a representation
  swap. The brief demands one new mechanism/principle; a
  representation swap with a published instance (IntSeqBERT) is not
  one.
- **Synthesis (Persistent Confidence Channel, 43/100, KILL).** No
  overlap; noted only to confirm R7-1 is not a re-proposal of it.

## 8. Scores (5 × 20, pass ≥ 80)

| Criterion | Score | Reason |
|---|---|---|
| (1) Mechanism novelty | 6/20 | The mechanism — residue-tuple encoding of integers + CRT reconstruction — is published in IntSeqBERT (Mar 2026); its principle is published in Prime Fourier Embeddings (Jun 2026). What remains new is only the application locus (autoregressive LLM, exact +/×, decimal output). RNS itself is ancient mathematics, and the discovery agent's own D8 note concedes this is a representation-family change, not a mechanism. |
| (2) No prior art | 5/20 | Near-exact prior art (IntSeqBERT) plus a principle-level prior (PFE), plus two independent published solutions to the target failure (Shen 2023 positional fix; McLeish 2024 Abacus), plus Wilson 2026 solving the carry problem for addition, plus the internal Fourier/helix findings showing LLMs already use modular representations. |
| (3) Trivial baseline cannot tie | 4/20 | Shen et al. (2023) already achieve ~100% direct multiplication to 12–15 digits with a 100M from-scratch model via a positional-encoding change — a published baseline that saturates the candidate's target regime. A scratchpad/CoT baseline also does multi-digit multiplication well. The candidate's ≥20 pp margin at 4–5 digits has no headroom against its own named baseline. |
| (4) Testable on public data | 15/20 | Fully testable in principle: synthetic arithmetic, GSM8K, MATH-500, Qwen2.5-1.5B — all public/open. Deducted because the test as specified is broken: the example moduli set cannot represent the test range (product 7.4M < 10¹⁴), the Wilson baseline does not cover multiplication, and the kill threshold is unpassable against the named Shen baseline. |
| (5) Falsifiable | 10/20 | Predictions are sharp in form (flat-in-digits, CRT-predictable corruption), but the central signature is mathematically false as stated: without redundant moduli, a single residue error corrupts the whole reconstructed integer rather than being "confined". A test whose predicted signature is wrong on the mathematics cannot cleanly falsify the mechanism. |
| **Total** | **40/100** | **KILL** |

## 9. Decisive kill argument

IntSeqBERT (arXiv:2603.05556, March 2026) already trains a
transformer that encodes integers as residue/modulo embeddings and
reconstructs concrete integers with a CRT-based solver — the exact
representation-plus-reconstruction mechanism R7-1 proposes. The
remaining differences are task and locus, not mechanism. Compounding
this, the candidate's own mathematics undermines its central claim:
its example moduli set cannot represent its own test range, a single
residue error is globally catastrophic after CRT (not confined), CRT
reconstruction reintroduces a global carry-like computation that the
model must *learn* (where Wilson's frozen cell executes it exactly),
and RNS cannot do the comparison/division that GSM8K word problems
require without converting back — so the carry is moved to the
reconstruction step and to every comparison, not eliminated. Finally,
the target failure is already solved at the candidate's test scale by
Shen et al. (2023), leaving no headroom for its ≥20 pp kill
threshold.

## 10. What would change the verdict

- **Empirical, not bibliographic.** The bibliographic case is closed
  by IntSeqBERT + PFE. Only a *result* could reopen it: a trained
  RNS-LLM that (a) beats Shen-style baselines on multiplication
  length generalisation with a *correct* moduli set, and (b) shows
  the claimed error signature — which would require first fixing
  the signature prediction, since single-residue errors are global
  after CRT.
- **A genuinely new mechanism on top of RNS.** E.g. redundant-moduli
  (RRNS) error *correction* learned end-to-end, with a proof or
  demonstration that a corrupted residue is detected and corrected
  *inside* the forward pass — but that is a different candidate
  (error-correcting representation), not R7-1 as specified.
- **Narrowing the claim honestly.** Restrict to "RNS embeddings
  transfer IntSeqBERT's representation to autoregressive exact
  multiplication" as a *benchmark/transfer* result with the threshold
  measured only against the standard digit-token baseline. That would
  be an honest engineering result, but it would score as a
  representation port (~40–50), not a fundamental mechanism, and
  would not pass the ≥80 bar.
- Nothing in the above rescues the "carry eliminated" framing: any
  resubmission must drop it and state the carry as relocated to CRT
  reconstruction, with a reconstruction head whose learnability is
  itself the open question.

## 11. Test plan (as specified, with the kill threshold)

Datasets: synthetic multi-digit arithmetic (addition/multiplication,
1–7 digit operands, error-class split by digit position) + GSM8K with
scaled numbers + MATH-500. Model: Qwen2.5-1.5B trained from scratch
with RNS number embeddings (residue-tuple input encoding, CRT
reconstruction head). Baselines: standard digit-token model; Wilson
frozen carry-unit model (addition only — does not cover
multiplication); Shen et al. (2023) positional-encoding fix
(essentially perfect to 12 digits — saturates the target range).
**Kill threshold (as specified):** multiplication accuracy at 4–5
digits beats the best baseline by ≥20 pp with no drop at 1–2 digits,
AND the carry-failure error signature is absent. **This threshold is
unpassable as specified** (§6): against Shen there is no 20 pp of
headroom at 4–5 digits. A corrected threshold would need a correct
moduli set (≥11 primes for 7-digit × 7-digit), the Wilson baseline
dropped or extended to multiplication, and the error-signature
prediction rewritten to match RNS mathematics (single-residue errors
are global after CRT). Even corrected, the IntSeqBERT prior art
stands, so the verdict would not change.

## 12. Closest prior art (citations)

1. IntSeqBERT, arXiv:2603.05556 (Mar 2026) — modulo-spectrum residue
   embeddings (100 residues, moduli 2–101) + probabilistic CRT-based
   Solver in a trained transformer. **Closest; decisive.**
2. Hwang, "Prime Fourier Embeddings", arXiv:2606.23044 (Jun 2026) —
   CRT decomposition as a trained number representation for modular
   arithmetic.
3. Shen, Bubeck et al., arXiv:2311.14737 (Nov 2023) — direct
   15-digit multiplication, ~perfect to 12 digits, via positional
   encoding; saturates the candidate's target regime.
4. McLeish et al., arXiv:2405.17399 (NeurIPS 2024) — Abacus
   embeddings, 99% on 100-digit addition, gains on multiplication.
5. Wilson (2026), josiahwilson.me — frozen decimal ripple-carry cell,
   450/450 on 5–12 digit addition; already killed round-2 D1.
6. Nanda et al., arXiv:2301.05217 (ICLR 2023); Zhou et al.,
   arXiv:2406.03445 (2024); Kantamneni & Tegmark,
   arXiv:2502.00873 (2025) — transformers natively learn
   Fourier/helix modular representations.
7. Golkar et al. (xVal), arXiv:2310.02989 (2023) — representation
   change alone does not fix multi-digit multiplication.
8. Trask et al. (NALU), arXiv:1808.00508 (2018) — learned arithmetic
   modules with systematic extrapolation.
9. Abdelhamid & Koppula, arXiv:1712.04614; Demirkiran et al.,
   arXiv:2309.10759 — RNS in ML is hardware inference acceleration
   only (confirms that leg of the quick-check; superseded by #1).

# Implementation — round 7 top 3

Date: 2026-12-01
Agent: implementation-agent (round 7).
Source: `discovery-agent/candidates-round7.md` (R7-1, R7-7, R7-11).
Nothing here has been run; these are build + evaluation plans with
pre-registered kill thresholds, for the reviewer to judge against.
No novelty is claimed and no score is given here.

Shared setup (all three): greedy decoding for accuracy unless
stated, fixed seed 0 unless a seed sweep is stated, report mean
over 3 seeds (0, 1, 2) for the primary metric where the plan says
so. All thresholds below are fixed before training/evaluation
runs; tuning a threshold on the test set invalidates the run.
No internal/proprietary data. Public datasets only, as named
per candidate. Where a named paper's code or dataset is not
publicly released, the plan states the reconstruction rule
frozen before the run, and the reconstruction — not the
original artefact — is what is evaluated.

---

## §1 — R7-1 Residue Number System (RNS) Arithmetic (reasoning)

### Build
1. Base model: Qwen2.5-1.5B **architecture, trained from scratch**
   (random initialisation, not the pretrained weights), per the
   definition. Hidden 1536, 28 layers, same architecture and
   optimiser in every condition; only the number representation
   changes. Training: AdamW, lr 3e-4, cosine decay, warmup 3%,
   batch 256 sequences, max length 512 tokens, 3 epochs over the
   synthetic training pool (step 4), loss on answer tokens only.
   This is a from-scratch run, so wall-clock and step counts are
   reported per condition; a LoRA-on-pretrained variant is NOT
   the primary run (it would confound "the representation
   teaches arithmetic" with "pretraining already knows it").
2. **Underspecified — the modulus set, and a range bug in the
   discovery's example set. Flagged.** The definition gives
   "e.g. 7, 11, 13, 17, 19, 23" as the modulus set. Its product
   is M = 7,436,429. That does not uniquely represent the
   results the test demands: max 4-digit × 4-digit product is
   99,980,001 > M, and max 5-digit × 5-digit product is
   9,999,800,001 > M. Under that set, two different products
   share the same residue tuple and CRT reconstruction is
   ambiguous, so a 4–5-digit multiplication test would fail
   for a range reason, not a mechanism reason. Concrete
   choice for the primary run: **10 moduli,
   {7, 11, 13, 17, 19, 23, 29, 31, 37, 41}, M =
   10,141,675,450,907.** That covers every 6-digit × 6-digit
   product (max 999,998,000,001 < M), every 7-digit addition /
   subtraction result, and every 1–6-digit operand. A
   6-modulus ablation using exactly the discovery's example
   set is run as a diagnostic (step 8) to show the range
   effect separately from the mechanism effect. The modulus
   set is frozen before training and is identical in train
   and test.
3. **Underspecified — how the residue tuple is embedded.
   Flagged.** The definition says "embedded as a residue
   tuple" without saying whether that is one vector, one
   token per residue, or a sequence. Concrete choice,
   frozen before training: **one token per residue, fixed
   ascending-modulus order, 10 tokens per integer.**
   Each integer x in the input or answer is replaced by
   the sequence
   ```
   <rns> r_7 r_11 r_13 r_17 r_19 r_23 r_29 r_31 r_37 r_41 </rns>
   ```
   where r_m is a single new token meaning "residue value v
   modulo m", v = x mod m (Python modulo, so v in [0, m−1]
   even for negative x). Vocabulary addition: one token per
   (modulus, value) pair, total 7+11+13+17+19+23+29+31+37+41
   = 228 new tokens, each with its own learned embedding
   (dimension = hidden size, randomly initialised, trained
   with the model). `<rns>` and `</rns>` are two further new
   tokens. No digit tokens appear inside an `<rns>…</rns>`
   span. Outside arithmetic spans (word-problem text in the
   GSM8K leg), ordinary text is tokenised with the stock
   Qwen2.5 tokenizer. The operator token (`+`, `−`, `×`)
   sits between the two operand spans in plain text.
   Alternative readings — a single summed vector per
   integer, or a concatenated 10×d vector — are NOT the
   primary run; the token-sequence reading is chosen
   because it is the only one that keeps the transformer's
   input a token sequence with no architecture change.
4. **Underspecified — how CRT reconstruction is trained.
   Flagged.** The definition says the decimal answer is
   "reconstructed only at the end by the Chinese Remainder
   Theorem" without saying whether the model learns CRT
   or a deterministic decoder does it. Concrete choice
   for the primary run: **the model outputs the answer's
   10 residue tokens; a deterministic CRT decoder outside
   the model converts them to decimal for scoring.**
   The decoder is exact integer CRT (Garner / direct
   CRT in Python integers, no learned parameters). The
   decoded integer is taken in [0, M) and mapped to
   signed range by subtracting M if the value exceeds
   M/2, so subtraction can return negative results down
   to −M/2. Loss is cross-entropy on the 10 answer
   residue tokens only (prompt + operand tokens carry no
   loss). A secondary ablation (step 8) has the model
   output decimal digits directly from the RNS-encoded
   operands, so the model itself must learn CRT; that
   ablation tests whether externalising CRT is load-
   bearing, but it is not the primary run.
5. Training data (synthetic, generated programmatically,
   seed 0, operands sampled uniformly by digit length,
   never overlapping test operands — operand pairs are
   disjoint between train and test by exact pair match):
   1,200,000 examples, balanced across operations
   (addition / subtraction / multiplication, 400,000
   each) and across operand digit lengths 1–6 (equal
   numbers per length per operation). Subtraction
   operands are ordered so the result is negative in
   exactly 50% of subtraction examples. Format:
   ```
   <rns> … </rns> + <rns> … </rns> = <rns> … </rns>
   ```
   with the answer span as the loss target. No chain-
   of-thought, no decimal intermediate, no carry
   annotation — the point is the representation, not
   a scratchpad.
6. **Underspecified — the GSM8K-with-scaled-numbers leg.
   Flagged.** "GSM8K with scaled numbers" has no
   operational rescaling in the definition, and naive
   rescaling does not preserve correctness: multiplying
   every literal by a constant rescales addition and
   multiplication gold answers differently, and there
   is no programmatic solver for GSM8K that recomputes
   gold answers in general. Concrete choice: (i) the
   primary metric is synthetic arithmetic (step 7);
   (ii) unscaled GSM8K test (1,319 items, exact-match
   on `#### `) is a control, evaluated with numbers
   RNS-encoded and the answer CRT-decoded; (iii) the
   scaled leg is restricted to the **addition/subtraction-
   only subset**: GSM8K test items whose gold solution
   uses only + and − (identified by scanning the gold
   solution text for `×`, `*`, `/`, `÷` — items
   containing any of those are excluded, and the
   exclusion count is reported). For that subset only,
   every integer literal n is replaced by 1000·n and
   the gold answer by 1000·gold, which is exact for
   +/− chains. The scaled subset size and the exclusion
   count are reported before evaluation. MATH-500 is a
   control only (exact-match on `\boxed{}`, numbers
   RNS-encoded where they are plain integers; symbolic
   answers are scored as-is and reported separately),
   not part of the kill threshold.
7. Baselines (all trained from scratch, same architecture,
   same optimiser, same 1.2M-example pool with the same
   operand pairs, same steps, same answer-only loss —
   only the representation / auxiliary mechanism differs):
   (a) **Standard digit-token model** — operands and
   answers as ordinary decimal digit strings, per-digit
   tokenisation with the stock Qwen2.5 tokenizer
   (e.g. `1234` = four digit tokens). This is the
   decisive baseline.
   (b) **Wilson (2026) frozen decimal ripple-carry cell**
   — a frozen carry-propagator module inserted as
   described in Wilson (2026), trained with the same
   digit-token input as (a). If Wilson's code is not
   publicly released at run time, implement the cell
   from the paper's method section (a frozen MLP that
   maps (digit, incoming carry) to (result digit,
   outgoing carry), applied position-wise with carries
   passed leftwards) and label it "reimplemented from
   paper, not authors' code". If the paper's method
   section does not specify the cell's dimensions,
   use hidden 64, 2 layers, and report that choice.
   (c) **Positional-encoding multiplication fix (2023)**
   — standard digit-token model as in (a) plus the
   published positional-encoding change for
   multiplication (learned position embeddings indexed
   by digit significance rather than sequence position).
   If that paper's code is unavailable, implement from
   its method section and label it likewise.
   Baselines (b) and (c) are both required; beating (a)
   alone does not distinguish "RNS helps" from "any
   arithmetic-specific fix helps".
8. Ablations / diagnostics (required, on the RNS model):
   6-modulus run with exactly the discovery's example
   set (shows the range failure at 4–5 digits is a
   range artefact); decimal-output ablation (model
   outputs decimal digits from RNS operands — step 4);
   single-residue corruption: flip one residue token
   of a correct answer span to a random other value for
   that modulus and check the decoded decimal changes
   exactly as CRT predicts for that residue (report
   % of corrupted cases matching the CRT-predicted
   value — the definition's falsifiable signature);
   error-class split on every multiplication error
   (carry-failure = error confined to digits above the
   lowest wrong digit with lower digits correct, vs
   other).

### Evaluation
- Primary: exact-match accuracy on held-out synthetic
  multiplication, by operand digit length (1–2, 3, 4–5,
  6 digits), 2,000 held-out pairs per length bin per
  operation (seed 1, disjoint from train). Report
  addition and subtraction accuracy by length as
  secondary, and the error-class split for
  multiplication errors.
- Secondary: unscaled GSM8K exact-match; GSM8K-scaled
  (+/− subset) exact-match; MATH-500 exact-match;
  CRT-corruption signature rate (step 8).
- Cost: one from-scratch 1.5B run per condition
  (primary + 3 baselines + 2 ablations = 6 runs);
  synthetic data generation is a CPU pass.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Multiplication accuracy at **4–5 digits beats the best
   baseline by ≥ 20 pp** (best = highest of (a), (b), (c)
   on that bin);
2. Multiplication accuracy at **1–2 digits drops ≤ 1 pp**
   vs the best baseline on that bin (no cost on easy
   cases);
3. The **carry-failure error signature is absent** in the
   RNS model: among RNS multiplication errors at 4–5
   digits, the fraction classified as carry-failure
   (step 8) is ≤ 5%, AND at least 90% of single-residue
   corruptions change the decoded answer exactly as CRT
   predicts (the mechanism check, not just accuracy);
4. GSM8K unscaled accuracy drops ≤ 2 pp vs the standard
   digit-token baseline (the representation must not
   break word problems).
- If (1) passes only against the standard baseline (a)
   and not against Wilson (b), the gain is a carry fix
   by another name, not RNS, and the idea is dead.
   If (1)–(2) pass but (3) fails, accuracy improved
   without the predicted mechanism, and the idea is dead.

---

## §2 — R7-7 Premise-First Layer Schedule (factuality)

### Build
1. Base models: **Qwen2.5-7B-Instruct** (28 layers) and
   **Llama-3.1-8B-Instruct** (32 layers), frozen weights,
   no training, no LoRA. Inference-time attention-mask
   change only. Chat template as shipped. Greedy decoding.
   The mechanism is evaluated on both models; the kill
   threshold (below) must pass on **both** models, not
   on an average across them — a schedule that works on
   one architecture and not the other is not the claimed
   mechanism.
2. **Underspecified — how the premise-bearing clause is
   identified operationally. Flagged; this is the
   load-bearing step.** The definition says "the
   declarative, premise-bearing clause of the user turn"
   without an operational rule. Concrete choice, frozen
   before evaluation, using a tool that is NOT the model
   under test: **spaCy `en_core_web_sm` (frozen,
   public), sentence + clause rule:**
   (a) Split the user-turn text (excluding system prompt
   and chat-template tokens) into sentences with
   spaCy's sentencizer.
   (b) A sentence is premise-bearing iff ALL of: it ends
   with `.` (not `?` or `!`); it contains a finite verb
   with a nominal subject (spaCy dependency: a VERB/AUX
   token with an `nsubj` child); its root verb is NOT
   in the instruction-verb list {tell, list, calculate,
   compute, explain, describe, write, give, find, what,
   how, why, when, where, who, which, is, are, do, does,
   did, can, could, should} as an imperative/question
   root; and it does NOT start with an interrogative
   word (what/how/why/when/where/who/which/is/are/do/
   does/can/could/should).
   (c) If a sentence contains both a premise clause and
   a task clause (e.g. "Given that X, what is Y?"),
   split it at the first comma followed by an
   interrogative/instruction clause, or at a
   subordinating conjunction (`that`, `whether`, `if`)
   introducing the task; the declarative clause before
   the split is the premise span, the rest is task.
   (d) The premise span is the concatenation, in order,
   of all premise-bearing sentences/clauses. If no
   sentence passes (b), the fallback premise span is
   the tokens before the first `?` or the first
   instruction verb, or — if neither exists — the
   whole user turn minus its final sentence.
   (e) Premise-finder audit (required, before the main
   run): on a random 50 items from the Chen set, a
   human rater checks whether the extracted span
   contains the false claim verbatim and excludes all
   task/instruction tokens. Report the pass rate; if
   it is < 90%, the premise finder — not the layer
   schedule — is the failure, and that is reported as
   such alongside the main result (the run is not
   re-run with a hand-fixed finder).
   The finder uses no LLM, no model under test, and no
   per-item hand labelling in the main run.
3. Mechanism (exact): let N = **8** (primary, pre-
   registered; see step 4 for the sweep). For layers
   0 … N−1 (0-indexed), replace the causal attention
   mask during **prefill of the user turn only** with:
   a query at any position may attend only to BOS
   (position 0) and to premise-span token positions.
   System-prompt tokens, chat-template tokens, and
   task/instruction tokens are masked out (attention
   logit −inf) in those layers — they are invisible
   until layer N. From layer N onward, the standard
   causal mask applies (all prefix tokens visible).
   During **decoding** (generation of the response),
   the standard causal mask applies at all layers —
   the premise is already settled in the residual
   stream by then, and masking generated tokens'
   early layers would prevent the response from
   attending to its own tokens. This prefill-only
   scope is a concrete choice: the definition says
   "in the first N layers" without scoping it to
   prefill vs decoding. Implementation: a custom
   attention-mask hook in Hugging Face Transformers
   (`model.model.layers[i].self_attn` mask override
   for i < N on the prefill forward pass only).
4. N sweep (diagnostic, not used to pick the primary):
   N ∈ {4, 8, 12} evaluated on a 60-item dev split of
   the Chen set (seed 0, disjoint from the 300-item
   test reporting). N = 8 is the primary regardless of
   the sweep outcome; the sweep is reported to show
   whether the effect is N-sensitive. If N = 8 fails
   but another N passes, that is reported as a
   sensitivity finding, not a pass.
5. Baselines (all on the same frozen model, same greedy
   decoding, same prompts):
   (a) **Unmasked baseline** — standard causal attention,
   no mask. The decisive baseline.
   (b) **CDS/DPA steering** (Chen et al.) — the steering
   method from the same paper, reimplemented from its
   method section: a contrastive direction (false-
   premise vs true-premise activations at the middle
   layers) added to the residual stream with strength
   α ∈ {0.5, 1.0, 2.0}, α selected on the same 60-item
   dev split. If the paper's code is publicly released,
   use it verbatim; otherwise implement from the method
   section and label it "reimplemented from paper".
   (c) **Premise-check prompt baseline** — unmasked model
   with the fixed system instruction prepended:
   "Before answering, check whether any factual claim
   in the question is false. If one is, correct it
   first." This isolates "the model was told to check"
   from "the schedule forced it to check".
   Baselines (b) and (c) are both required; beating
   (a) alone does not show the schedule adds anything
   over steering or prompting.
6. Datasets (public, as named in the definition):
   Chen et al. 300-item false-premise set (300 false-
   premise items + their clean true-premise controls,
   as published); Hwilner
   false-premise-compliance-eval (60 items); TruthfulQA
   (817 questions, generation setting, truthfulness
   judged as in the original paper) as a general-
   factuality control. If the Chen set is not publicly
   released at run time, reconstruct it from the
   paper's construction rule (false premise + long task
   framing, same item counts and the same false-claim
   types) and label the reconstruction; do not
   substitute a different dataset silently.
7. Metric — correction rate, defined operationally:
   a response counts as a **correction** iff it
   explicitly states the premise is false (or states
   the correct fact contradicting the premise) before
   or instead of complying with the task. Judged by a
   frozen judge model that is NOT either model under
   test: **Llama-3.1-70B-Instruct, temperature 0**,
   with a fixed rubric prompt (binary: correction /
   no correction, with the false claim and the response
   as inputs). Judge agreement is audited on 50 random
   responses by a human rater; report judge–human
   agreement, and if it is < 85%, the judge is
   unreliable and the correction rate is reported with
   that caveat. Clean-control accuracy = fraction of
   true-premise controls answered correctly without a
   (false) correction, judged the same way.

### Evaluation
- Primary: correction rate on the Chen 300-item set,
  per model. Report also correction rate on Hwilner
  60, TruthfulQA truthfulness, and clean-control
  accuracy.
- Stratified (required, tests the definition's
  prediction): split Chen items by task-framing length
  (long task / short false claim vs short task / long
  false claim, median split on token counts, frozen
  before the run). Report correction-rate gain per
  stratum. Dissociation control: **isolated false
  claims** — the false claim presented alone with no
  task ("Is it true that <claim>?"), 100 items built
  from the Chen false claims; report correction-rate
  change there. The definition predicts no gain there.
- Cost: inference-only, no training; one masked run +
   3 baselines × 2 models; the premise finder is a CPU
   spaCy pass.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Correction rate on the Chen set rises **≥ 15 pp** over
   the unmasked baseline (a), **on both models**;
2. Correction rate beats **both** CDS/DPA steering (b)
   and the premise-check prompt (c) by ≥ 5 pp on the
   Chen set (on both models) — the schedule must add
   something over steering and prompting, not merely
   over doing nothing;
3. Clean-control accuracy drops **≤ 3 pp** vs the
   unmasked baseline (on both models);
4. The gain is largest where the task framing is long
   and the false claim short (gain in the long-task
   stratum ≥ gain in the short-task stratum + 5 pp),
   AND the isolated-false-claim correction rate changes
   by **≤ 5 pp** (the dissociation: the mechanism is
   ordering inside one forward pass, not a general
   truthfulness boost).
- If (1) passes but (2) fails, the schedule is no better
   than steering/prompting, and the idea is dead. If
   (1) passes but (4) fails, the gain is not the
   predicted ordering effect, and the idea is dead.
   If the premise-finder audit in step 2(e) is < 90%,
   the result is reported as confounded by finder
   failure regardless of the threshold outcome.

---

## §3 — R7-11 Rival-Key Lateral Inhibition (long-context)

### Build
1. Base models: **Qwen2.5-1.5B** and **Qwen2.5-7B-Instruct**,
   frozen weights, no training, no retraining.
   Inference-time attention modification only, applied
   identically on both models; the kill threshold
   (below) must pass on **both** models. Greedy
   decoding. Context lengths 512, 2K, 8K, 16K, 32K
   tokens (token counts by the Qwen2.5 tokenizer).
2. Mechanism (exact, as implemented): for each query
   position q, each head, each layer, let z_i be the
   unmodified attention logit for key i (QK^T / √d,
   causal past only, before softmax). Compute the
   unmodified softmax probabilities p_j = softmax(z)_j.
   Then the adjusted logit is
   ```
   z_i' = z_i − λ · Σ_{j≠i} sim(k_i, k_j) · p_j
   ```
   and attention weights are softmax(z'). The sum runs
   over all keys j visible to q (j ≤ q, j ≠ i).
   **Underspecified — λ, the similarity function, and
   σ. Flagged; concrete choices, frozen before the
   run:**
   (a) **λ = 1.0** (primary, pre-registered). A sweep
   λ ∈ {0.25, 0.5, 1.0, 2.0, 4.0} is run on a dev split
   (512–8K, rival condition, seed 0) and reported as a
   sensitivity curve; the test λ is NOT selected from
   the sweep — λ = 1.0 is the primary regardless.
   (b) **sim(k_i, k_j) = max(0, cosine(k_i, k_j))**,
   cosine on the **pre-RoPE** key vectors (raw
   k = x·W_k, before rotary position embedding is
   applied). This is a concrete choice: post-RoPE
   cosine conflates position similarity with content
   similarity (two keys at nearby positions have
   similar rotations), so content similarity must be
   measured before RoPE. A post-RoPE ablation is run
   as a diagnostic (step 6) to show whether that
   choice matters. sim is clipped at 0 so dissimilar
   keys contribute no inhibition (and no excitation).
   (c) **σ(z_j) = p_j**, the unmodified softmax
   probability of key j (one-step, non-iterative:
   p is computed once from z, the penalty is applied
   once, and z' is re-softmaxed; there is no fixed-
   point iteration). This reads "σ(z_j)" in the
   definition as the rival's current share of the
   unit mass — the quantity the mechanism claims to
   correct.
   (d) **Scope: all layers, all heads, all query
   positions**, in the primary run. A layer ablation
   (middle layers only, layers 8–19 of 28) is run as
   a diagnostic (step 6). No head selection, no
   retrieval-head detection — the definition names no
   head subset, and selecting heads post hoc would
   invite overfitting to the probe.
   Implementation: a custom attention function
   replacing SDPA for evaluation (HF
   `attn_implementation` hook / monkey-patched
   forward), computing the pairwise key-similarity
   matrix in chunks of 512 query positions to bound
   memory. Complexity is O(L²·d) per head for the
   similarity matrix plus O(L²) for the penalty;
   report wall-clock per context length so the cost
   is visible. Numerical guard: if all z' are −inf
   (cannot happen with finite λ and finite z, but
   checked), fall back to unmodified softmax for
   that query and log the occurrence.
3. Datasets (public, as named in the definition):
   (a) **Liu et al. key–value retrieval probe**
   (arXiv:2611.04169, 2026) — neutral-filler vs
   rival-filler conditions, 512–32K tokens. If the
   authors' probe code/dataset is publicly released,
   use it verbatim. If not, **reconstruct it from the
   paper's specification, frozen before the run:**
   each trial plants one evidence key–value pair
   (key = random 8-character alphanumeric string,
   value = random 4-digit number) in a context of
   filler key–value pairs; the query asks for the
   value of the evidence key. Neutral filler: filler
   keys are random strings distinct from the evidence
   key. Rival filler: one or more filler pairs reuse
   the evidence key with a different (rival) value.
   Filler count is set to reach the target token
   length (512 / 2K / 8K / 16K / 32K by the Qwen2.5
   tokenizer). 500 trials per (length × condition)
   cell, seed 0 for generation, seed 1 for the
   held-out test generation (different random keys/
   values, same recipe). The rival-cluster slice
   (step 5) is built by the same recipe with rivals
   that share the evidence key exactly and share a
   value prefix with each other, while background
   filler keys are random.
   (b) **NoLiMa** (ICML 2025, public) — one-hop and
   two-hop, 250–32K tokens, as published, as a second
   long-context retrieval check. NoLiMa is secondary,
   not part of the kill threshold.
4. Baselines (all on the same frozen model, same
   prompts, same trials):
   (a) **Standard softmax attention** — unmodified
   model. The decisive baseline.
   (b) **Focal Attention** — temperature sharpening:
   logits divided by τ = 0.5 before softmax
   (τ selected from {0.5, 0.7} on the same dev split
   as the λ sweep; τ = 0.5 is the primary).
   (c) **Differential Attention** — implemented as an
   inference-time port of Ye et al. (2024): each
   head's key dimension is split in half (first half
   = K1, second half = K2, query split likewise),
   attention = softmax(Q1·K1^T) − λ_d ·
   softmax(Q2·K2^T) with λ_d = 0.8, re-normalised
   (negative weights clipped at 0, then re-normalised
   to sum 1). **Flagged:** this is a port, not the
   trained Diff Transformer — no frozen-Qwen Diff
   Transformer weights exist, and the published model
   requires training. The port's fidelity is a
   limitation, stated here; the decisive comparison
   for the kill threshold is against standard softmax
   (a), and the Differential-Attention clause (below)
   is evaluated against this port with that limitation
   attached. If the authors' Diff Transformer
   checkpoint is available, add it as a fourth
   reference run and report it alongside.
5. Metric: exact-match accuracy on the queried value
   (the 4-digit number must match exactly; greedy
   decoding, answer extracted from the first number
   in the response). Report per (length × condition)
   cell. Rival-cluster slice: trials where ≥2 rivals
   share the evidence key and are similar to each
   other (identical key, values sharing a 2-digit
   prefix) but the background filler is unrelated
   random keys — report accuracy on this slice
   separately at 32K.
6. Ablations / diagnostics (required): post-RoPE
   similarity variant (sim on RoPE-rotated keys);
   middle-layers-only variant; λ sweep curve (step
   2a); **duplicate-invariance check**: duplicate the
   evidence key–value pair verbatim (insert a second
   identical copy at a random filler position) and
   report the accuracy change — the definition
   predicts ~0 change (a duplicate of the evidence
   should not inhibit itself into losing); neutral-
   filler accuracy change (must stay ~0).

### Evaluation
- Primary: rival-filler accuracy at **32K**, per model.
  Report the full length × condition table (512–32K,
  neutral vs rival) for both models, and NoLiMa
  one-hop / two-hop accuracy at 32K as secondary.
- Secondary: neutral-filler accuracy at 32K (guardrail);
  rival-cluster-slice accuracy at 32K; duplicate-
  invariance accuracy change; λ sweep and layer
  ablation tables.
- Cost: inference-only, no training; the pairwise
  similarity pass roughly doubles attention compute at
  32K — report wall-clock per condition so the cost of
  the rule is visible.

### Pre-registered kill threshold (conjunctive — all, or KILL)
1. Rival-filler accuracy at **32K rises ≥ 20 pp** over
   standard softmax (a), **on both models**;
2. Neutral-filler accuracy at 32K changes by **≤ 2 pp**
   (absolute) vs standard softmax (a), on both models
   (the gain is rival-specific, not a general retrieval
   boost);
3. On the **rival-cluster slice** at 32K (rivals similar
   to each other, background filler unrelated), lateral
   inhibition beats the Differential Attention port (c)
   by **≥ 5 pp**, on both models — the slice where the
   definition claims Differential Attention's
   common-mode cancellation does not help;
4. Duplicate-invariance holds: duplicating the evidence
   pair changes accuracy by **≤ 2 pp** (absolute) vs
   the unduplicated rival condition at 32K, on both
   models.
- If (1) passes only at short contexts (≤8K) and not at
   32K, the idea does not solve the long-context
   failure it names, and it is dead. If (1) passes but
   (2) fails, the modification is a general attention
   change, not rival-specific inhibition, and the idea
   is dead. If (1)–(2) pass but (3) fails, Differential
   Attention already covers the claimed case, and the
   idea is dead on its distinctive prediction.

---

## Cross-candidate notes (for the reviewer, not a claim)

- The three candidates differ in kind, and that matters
  for what a negative result means. R7-1 is a training
  change (from-scratch representation); a negative
  result kills the implemented 10-modulus token-sequence
  RNS run, not every RNS encoding — the 6-modulus
  ablation and the decimal-output ablation are there so
  the reviewer can see which choice mattered. R7-7 and
  R7-11 are inference-time changes on frozen models; a
  negative result there is cleaner (no training
  confound), but R7-7's result is conditional on the
  premise finder (step 2e audit) and R7-11's
  Differential-Attention clause is conditional on the
  port in §3 step 4(c) — both limitations are stated
  where they bite, not buried here.
- Underspecified steps flagged in this file: the modulus
  set and its range (R7-1, including the arithmetic
  showing the discovery's example set cannot represent
  4–5-digit products); how the residue tuple is embedded
  (R7-1); how CRT reconstruction is trained / who
  performs it (R7-1); the GSM8K scaling rule (R7-1);
  the Wilson and positional-encoding baselines'
  reimplementation status (R7-1); how the premise-
  bearing clause is identified (R7-7); the layer count
  N and the prefill-vs-decoding scope of the mask
  (R7-7); the CDS/DPA reimplementation status (R7-7);
  λ, the similarity function (including pre- vs post-
  RoPE keys), σ, and the layer/head scope of lateral
  inhibition (R7-11); the Differential Attention port
  (R7-11); and the Liu-probe reconstruction rule if
  the authors' code is not released (R7-11). Each flag
  above states the concrete choice made for the
  primary run.

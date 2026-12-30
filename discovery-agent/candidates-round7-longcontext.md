# Discovery — round 7 fundamental LLM candidates (long-context / multi-hop / instruction slice)

Date: 2026-12-01
Agent: discovery-agent (round 7, long-context slice)
Brief: round-7 angle — failure modes of the STRONGEST OPEN MODELS on public
benchmarks in the last 12 months, traced to ONE root cause. Start from a
documented, measured failure — not from a mechanism you like — trace it to
one root cause, and propose ONE single mechanism that removes that root
cause. This slice covers LONG-CONTEXT / MULTI-HOP / INSTRUCTION failures
(LongBench, needle-in-haystack, multi-hop QA, instruction-following).

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/
  fusion of existing ideas. A combination claim (A+B+C) does not count
  even if that exact triple is unpublished.
- Any LLM topic within the slice, but exclude anything already covered in
  rounds 1–6 (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10, R5-1–R5-15,
  R6-1–R6-15) and in the synthesis — none is re-proposed in any form. In
  particular: no KV eviction, no Shapley eviction, no citation-gated
  attention, no evidence-dispersion weighting, no batch-rank budget.
- Drop prompt tricks, new benchmarks, datasets, domain applications of an
  existing method, and any candidate that is really a combination.
- Every survivor names a public dataset + an open model it could be tested
  on. No internal/proprietary data.

Method: started from five documented failures below, each with numbers
from papers/measurements dated 2025–2026, then derived one mechanism per
failure. Sanity checks were quick web searches only (browser.search,
2026-12-01), not a full adversarial review — that is the reviewer-agent's
job. Where a search found close prior art, it is named honestly. Absence
from a quick search is NOT a claim of proven novelty. No novelty score is
claimed here.

Round 1–6 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/candidates-round5.md` (R5-1–R5-15)
- `discovery-agent/candidates-round6.md` (R6-1–R6-15)
- `discovery-agent/synthesis-from-discovery.md`

---

## Survivors (5)

### R7-L1 — Rival-Key Lateral Inhibition: similar keys inhibit each other inside attention — context rot / retrieval
- **Documented failure (with numbers):** Liu et al., "Length Is Cheap,
  Competition Is Not" (arXiv:2611.04169, 2026), key–value retrieval on
  five open models (Qwen2.5-0.5B/1.5B, SmolLM2-1.7B, OLMo-2-1B,
  Llama-3.2-3B). Neutral filler costs nothing: accuracy stays 0.97–1.00
  up to 32K tokens on Qwen2.5-1.5B. Statements in the *format of the
  evidence*, placed at the same positions, drop accuracy to 0.11–0.21.
  A single statement giving the queried key a *rival value* multiplies
  the loss by 9–110×, and every additional rival adds to it. Inside the
  model, one quantity tracks the failure: the attention mass left on the
  evidence explains up to 58% of the variance in loss across 126,473
  trials; log context length explains at most 8%. Length is cheap;
  competition is not.
- **Single root cause traced:** Softmax attention is a fixed-sum
  competition with no interaction between keys: N near-identical rival
  keys each collect their own share of the unit mass, so a cluster of
  rivals collectively out-votes the single true evidence — even though
  the rivals are, as a group, one competitor. The model has no
  mechanism by which keys that say nearly the same thing suppress each
  other; the vote is split, never consolidated.
- **Mechanism (one sentence):** Before the softmax, each key's logit is
  reduced in proportion to its similarity to other keys that also match
  the query — z_i' = z_i − λ · Σ_{j≠i} sim(k_i, k_j) · σ(z_j) — so
  mutually similar keys laterally inhibit each other and a cluster of
  near-duplicate rivals collectively counts as one competitor, not N.
- **What it changes:** Competition stops being key-vs-query only and
  becomes key-vs-key as well: the attention distribution is the outcome
  of an interaction among the candidates, not a ranking of independent
  bids. A lone evidence key facing a cluster of rivals keeps its mass;
  a cluster facing a lone rival does not multiply its vote by its size.
- **Distinct prediction:** The gain is concentrated exactly on trials
  with ≥1 rival (same-key conflicting value) and is zero on
  neutral-filler trials (no rivals, nothing to inhibit) — a dissociation
  no temperature or sharpening baseline can produce, since sharpening
  changes all logits equally and leaves the rivals' *relative* share
  untouched. And causally: duplicating the evidence token itself should
  not change the answer (duplicate-invariance), whereas a softmax
  baseline splits mass across the duplicates and degrades.
- **Test:** Dataset: Liu et al.'s key–value retrieval probe (neutral vs
  rival filler, 512–32K tokens) + NoLiMa (latent-association retrieval).
  Model: Qwen2.5-1.5B and Qwen2.5-7B-Instruct (open weights),
  inference-time attention modification, no retraining. Baselines:
  standard softmax, Focal Attention (temperature sharpening), and
  Differential Attention (common-mode subtraction) at matched compute.
  Kill unless rival-filler accuracy rises ≥20 pp at 32K with ≤2 pp
  change on neutral-filler trials, AND the mechanism beats Differential
  Attention on rivals that are similar to *each other* but not to the
  background filler (the case common-mode subtraction cannot fix).
- **Quick-check:** No transformer attention mechanism with pairwise,
  similarity-gated lateral inhibition between keys was found. Closest,
  named honestly: (i) Focal Attention (Ram et al., arXiv:2511.06818) —
  sharpens attention by temperature, which rescales all logits and does
  not change the rivals' collective share; (ii) Differential Attention
  (Ye et al. 2025) — subtracts two softmax maps to cancel *common-mode*
  background, which does not fire when rivals are similar to each other
  but distinct from the background; (iii) sigmoid attention (Ramapuram
  et al. 2025, Apple) — removes the fixed-sum constraint entirely, a
  different (and published) answer to the same competition problem; the
  claim here rests on keeping softmax and adding *key–key* interaction
  rather than removing normalisation. (iv) Lateral inhibition itself is
  a neuroscience primitive (winner-take-all circuits) and has been used
  in vision transformers (Iqbal et al.), but no LLM attention
  application was found. Reviewer must judge whether "softmax +
  key–key inhibition" differs enough from Differential Attention's
  two-softmax subtraction to be a new mechanism.

### R7-L2 — Value-Matched Retrieval: the query is scored against value vectors, not key vectors — inferential (non-literal) retrieval
- **Documented failure (with numbers):** Modarressi et al., NoLiMa
  (ICML 2025, arXiv:2502.05167) — needles with minimal lexical overlap
  with the question, so retrieval requires a latent association
  (e.g. "Semper Opera House" → Dresden). 13 models claiming ≥128K
  context; at 32K, 11 of 13 drop below 50% of their short-context
  baseline. Llama 3.3 70B without CoT falls 98.3% → 16.7% at 32K
  (31.8% with CoT); GPT-o1 reaches only 60.1% at 32K; DeepSeek
  R1-Distill-70B 49.4%. The authors' diagnosis: "these declines stem
  from the increased difficulty the attention mechanism faces in longer
  contexts when literal matches are absent." A 2026 CIBench measurement
  sharpens it for an open model: Qwen3.5-122B-A10B scores 34% on NoLiMa
  at 32K (22% at 64K) with reasoning off, but 91% with reasoning on —
  the latent association is computable, just not at retrieval time.
- **Single root cause traced:** Retrieval and reasoning happen in the
  wrong order in a single pass: the retrieval query is built from the
  question's *surface* tokens, and the needle's key encodes its surface
  form, so with no literal overlap q·k for the needle is near zero and
  lexically similar distractors win — while the association that would
  identify the needle (opera house → Dresden) lives in the model's
  weights and is only ever computed *after* retrieval, during
  reasoning, when it is too late. Search is over surface identity; the
  content that would match is in the values, which are never searched.
- **Mechanism (one sentence):** In designated retrieval heads, the
  attention score is q·v_j — the query matched against the *value*
  vector of each context token, with no separate key projection — so
  search and readout operate over one and the same representation, and
  a token is retrieved for what it *contains*, not for what its surface
  form *looks like*.
- **What it changes:** Search stops being a match on a learned
  surface-identity code (the key) and becomes a match on content (the
  value): the key/value split — search by one code, read out by
  another — is abolished in retrieval heads, so a needle whose content
  is associatively linked to the question can be found even when its
  surface shares nothing with the question.
- **Distinct prediction:** The gain is concentrated on the zero-literal-
  overlap slice (NoLiMa one-hop and two-hop) and is zero — or negative —
  on literal needle-in-a-haystack (where surface matching is already
  exact), a falsifiable crossover. And causally: swapping a needle's
  value vector with a distractor's should flip retrieval, while swapping
  its key vector should not — a signature no query–key mechanism can
  produce, since for it the key swap is the flip.
- **Test:** Dataset: NoLiMa (one-hop + two-hop, 250–32K tokens) +
  standard NIAH (literal control) + RULER. Model: Qwen2.5-7B-Instruct,
  retrieval heads converted to value-matching (frozen weights,
  inference-time scoring change; a LoRA variant that learns the
  value-matching heads is the second arm). Baselines: standard
  attention, CoT prompting, and HyDE-style query expansion.
  Kill unless NoLiMa accuracy at 32K rises ≥15 pp over the standard-
  attention baseline with ≤2 pp change on literal NIAH, AND the
  value-swap causal test flips retrieval while the key-swap test does
  not.
- **Quick-check:** No exact match found for scoring attention by
  query–value dot product. Closest, named honestly: (i) Compositional
  Attention (Mittal et al., ICLR 2022) — disentangles search (query–key)
  from retrieval (value) into separate pools and composes them; it
  keeps query–key search and changes *which* value is read out, while
  this abolishes the key and searches the values themselves;
  (ii) HyDE (2023) — generates a hypothetical answer document in *text*
  to bridge the lexical gap, a prompt-level query expansion, not an
  attention-internal scoring change; (iii) dense-retrieval query encoders
  (DPR) — a learned query mapping, but outside the model, over a
  separate index. Reviewer must judge whether "search over the readout
  vectors" is a new primitive or a re-parameterisation of Compositional
  Attention's disentangling.

### R7-L3 — EOS-Gated Constraint Satisfaction: the end-of-sequence token is masked until a verifier head says every instruction constraint is met — prospective-memory / instruction failure
- **Documented failure (with numbers):** "Did You Forget What I
  Asked? Prospective Memory Failures in Large Language Models" (ACL
  2026, TrustNLP) — verifiable IFEval-style formatting constraints
  composed with benchmark tasks of increasing load, 3 model families,
  8,000+ prompts. Compliance drops 2–21% under concurrent task load,
  and the drop is sharply type-dependent: *terminal* constraints
  (requiring action at the response boundary, e.g. "end with…") degrade
  most, up to 50%, while avoidance constraints are nearly immune.
  Interference is bidirectional: adding format constraints can collapse
  task accuracy, e.g. one model's GSM8K accuracy falls 93% → 27%.
  A salience-enhanced prompt format recovers most compliance (90–100%),
  showing the knowledge is present — it is the *remembering-to-act* at
  the boundary that fails. Same pattern from the other side: IFBench
  (Pyatkin et al. 2025) — leading models score below 50% on 58 unseen
  verifiable constraints despite high IFEval scores (Qwen2.5-7B base:
  87.8 IFEval / 53.7 IFBench).
- **Single root cause traced:** A constraint is a deferred intention:
  it is encoded once, at the start, and must be *acted on at a future
  point* (the response boundary) — but nothing in the architecture
  re-presents it at that point. By the time generation reaches the
  boundary, the hidden state is dominated by hundreds of task tokens,
  and the EOS decision is taken on the basis of local fluency ("this
  looks like a good place to stop"), with no check against the
  instruction. The failure is therefore concentrated exactly where the
  check is absent: at the boundary, on terminal constraints.
- **Mechanism (one sentence):** At every decoding step where the model
  would emit EOS, a small verifier head scores the generated-so-far
  text against the instruction constraints, and EOS is masked (generation
  continues) until the head reports all constraints satisfied — the
  stop decision is gated on constraint satisfaction, by architecture,
  not by prompt.
- **What it changes:** Stopping stops being a fluency judgement and
  becomes a checked judgement: the model cannot finish while a
  constraint is unmet, so a terminal constraint ("end with X") is
  enforced at the only point it can be enforced — the boundary — and
  the check is a decoding-time gate, not a second pass, a re-read, or
  a prompt reminder.
- **Distinct prediction:** The gain is concentrated on terminal
  constraints (the boundary slice) and is zero on avoidance constraints
  (already robust) — a dissociation no salience prompt can produce,
  since prompting helps both. And causally: ablating the gate (allowing
  EOS whenever the model wants it) must restore the full under-load
  failure, while *weakening* the verifier (random satisfaction scores)
  must produce rambling non-termination rather than compliance — the
  gate, not the verifier's knowledge, is the active ingredient.
- **Test:** Dataset: IFEval + the prospective-memory paradigm
  (IFEval-style constraints composed with GSM8K / TriviaQA / MMLU at
  increasing load) + IFBench (unseen constraints). Model:
  Qwen2.5-7B-Instruct, frozen base + small verifier head trained on
  verifiable-constraint checking (IFEval + IFTRAIN verification
  functions). Baselines: greedy decoding, budget forcing (minimum
  thinking), salience-enhanced prompting, and self-verify prompting.
  Kill unless terminal-constraint compliance under load recovers to
  within 5 pp of the no-load baseline with ≤2 pp drop on avoidance
  constraints AND ≤1 pp drop on GSM8K accuracy, and the gate-ablation
  control restores the failure.
- **Quick-check:** No EOS-gating-on-constraint-satisfaction mechanism
  found. Closest, named honestly: (i) R2-7 Falsity-Gated Deference
  (killed 41/100) and R3-7 Schmitt-Trigger Commitment — both wire an
  internal signal as a *gate*, but on agreement and on answer
  preference, not on EOS and not on instruction constraints; the
  reviewer must judge whether "gate, but on the stop token and on
  constraints" is a new mechanism or the same gate moved to a new
  locus; (ii) constrained decoding (grammar/lexical, e.g. Outlines) —
  enforces *form* during generation, not satisfaction of semantic
  constraints at the boundary; (iii) self-verification prompting and
  budget forcing — prompt-level mitigations, explicitly excluded by
  the brief, and named here as baselines, not the mechanism.

### R7-L4 — Context-Scaled Thinking Floor: the minimum reasoning length grows with input length — multi-needle reasoning failure
- **Documented failure (with numbers):** Wang et al., "Reasoning on
  Multiple Needles In A Haystack" (arXiv:2504.04150, MNIAH-R) — multi-
  hop supporting documents embedded in a distracting haystack, with
  memory-based answering filtered out (questions the model can answer
  from parametric knowledge alone are removed). After filtering,
  accuracy drops significantly as context length increases, with
  open-source models declining more steeply than commercial ones — and
  the authors' causal finding is that the decline "is primarily driven
  by the reduction in the length of the thinking process as the input
  length increases": the longer the input, the *shorter* the model
  thinks. Corroborated by the NoLiMa reasoning gap: Qwen3.5-122B-A10B
  scores 34% at 32K with reasoning off vs 91% with reasoning on
  (CIBench, 2026) — thinking is the difference between failure and
  success, and it is exactly what shrinks.
- **Single root cause traced:** The model's stopping/thinking-budget
  decision is calibrated to short inputs: as the input grows, the
  model spends *less* compute on the part of the task that actually
  needs more — searching and integrating more evidence — because
  nothing ties the reasoning budget to the amount of context that must
  be processed. The thinking length is a free variable that drifts
  down with length; the failure is a budget misallocation, not a
  capability limit.
- **Mechanism (one sentence):** EOS is masked until the number of
  generated reasoning tokens reaches a floor that grows with input
  length — floor = c · log2(N) reasoning tokens for an N-token input —
  so the reasoning budget is a function of the context that must be
  searched, not a fixed constant.
- **What it changes:** The thinking budget stops being an accident of
  the model's stopping behaviour and becomes a schedule tied to input
  size: long inputs *must* buy long thinking, by decoding rule, with
  no prompt, no second model, and no retraining.
- **Distinct prediction:** The gain grows monotonically with context
  length (zero at short context, largest at 32K+) — a dose–response no
  fixed-floor baseline can produce, since a fixed floor helps short and
  long inputs equally. And causally: a floor that grows *faster* than
  log N (e.g. linear in N) must overshoot and waste tokens without
  further accuracy gain, while a floor that grows *slower* (constant)
  must leave the long-context decline intact — the log-N shape itself
  is the falsifiable claim.
- **Test:** Dataset: MNIAH-R (multi-needle reasoning, filtered) +
  NoLiMa at 8K/16K/32K + LongBench v2 (multi-hop slices). Model:
  Qwen2.5-7B-Instruct (frozen) and Qwen3-8B (thinking-capable),
  decoding-time EOS masking only. Baselines: greedy decoding, s1
  budget forcing (fixed minimum thinking), and a fixed floor matched
  on total thinking tokens. Kill unless accuracy at 32K rises ≥8 pp
  over greedy AND beats the token-matched fixed floor by ≥3 pp, with
  the gain monotone in context length (gain at 32K ≥ 2× gain at 8K).
- **Quick-check:** No context-length-scaled thinking floor found.
  Closest, named honestly, and it is close: s1 budget forcing
  (Muennighoff et al. 2025) — a *fixed* minimum thinking length
  enforced by EOS masking; the claim here is only the *schedule*
  (floor as a function of input length), and the reviewer must judge
  whether a different schedule for the same EOS-masking rule is a new
  mechanism or a parameter change. Also adjacent: token-budget RL and
  concise-CoT (which *cap* thinking rather than floor it), and
  "adaptive compute" generally. Ranked below the top 3 for that reason.

### R7-L5 — Reasoning-Phase Positional Re-anchoring: retrieved evidence is re-indexed to a fresh short positional frame before reasoning — length-alone reasoning failure
- **Documented failure (with numbers):** Du et al., "Context Length
  Alone Hurts LLM Performance Despite Perfect Retrieval"
  (arXiv:2510.05381, 2025) — 5 open- and closed-source models on math,
  QA, and coding. Even when models can *perfectly retrieve* all relevant
  information, performance still degrades 13.9%–85% as input length
  grows. Llama-3's HumanEval accuracy falls 50% at 30K tokens despite
  near-perfect retrieval; harmless whitespace distractors cause a 48%
  drop on a variable-summation task. Most decisively: the degradation
  persists even when the filler tokens are completely *masked* from
  attention (the model attends only to the relevant tokens) and even
  when all relevant evidence is placed immediately before the question.
  Length alone — not retrieval, not distraction, not attention mass —
  hurts reasoning.
- **Single root cause traced:** The residual degradation is purely
  positional: the evidence tokens' representations were computed at
  large RoPE positions, thousands of tokens from the question, so the
  *reasoning* computation operates on representations at a geometry
  the model never saw in training (short-context relative distances) —
  even though the attention pattern is correct. No attention fix can
  touch this, because attention is already perfect in the masked control.
- **Mechanism (one sentence):** At the boundary between reading and
  reasoning, the already-selected evidence tokens' key/value entries
  are re-anchored to a fresh positional frame — consecutive position
  IDs starting at 0, contiguous with the question — so the reasoning
  phase operates on the evidence at short-context geometry, inside a
  single forward pass on a frozen model.
- **What it changes:** Position stops being a property of where a token
  happened to sit in the document and becomes a property of the phase
  of computation: reading uses document positions, reasoning uses a
  compact frame in which the evidence and the question are neighbours.
  The evidence is not re-fed as text (no new prompt, no second pass);
  its *positional coordinates* are rewritten.
- **Distinct prediction:** The gain is concentrated exactly on the
  masked-filler slice — the control where every attention-based fix
  must score zero, because attention is already restricted to the
  evidence — and is zero on short contexts (where re-anchoring changes
  nothing). And causally: re-anchoring the *filler* instead of the
  evidence must not help, and re-anchoring with *shuffled* evidence
  order must hurt, isolating position (not selection) as the active
  ingredient.
- **Test:** Dataset: Du et al.'s synthetic suite (variable summation,
  GSM8K, HumanEval with whitespace/masked filler at 4K–30K) + RULER +
  LongBench v2. Model: Qwen2.5-7B-Instruct (frozen), inference-time
  KV re-anchoring at the reasoning boundary. Baselines: standard
  decoding, "Retrieve then Solve" prompting (Du et al.'s own
  mitigation), and Focal Attention. Kill unless the masked-filler
  degradation is closed by ≥50% (e.g. the 48% VarSum drop cut to ≤24%)
  with ≤1 pp drop on short-context controls, AND Retrieve-then-Solve
  does not match it at equal tokens.
- **Quick-check:** NEAR-KILLED — named honestly. RiRoPE (Zhu et al.,
  arXiv:2611.37952, 27 Nov 2026), "Native Position Reindexing for
  Sparse Attention", gives each query's selected tokens consecutive
  positions in their original order and reports +6.14 RULER points at
  64K over a sparse-attention RoPE+YaRN baseline (74.10 → 80.24),
  retaining ~90% of its 64K score at 512K. StreamingLLM already
  reindexes surviving cache tokens during decoding. The surviving
  distinction claimed here is the *locus and phase*: inference-time
  re-anchoring of already-selected evidence, on a frozen dense model,
  applied only at the reading→reasoning boundary (not native sparse-
  attention training, not cache compaction) — and the falsifiable
  signature is the masked-filler control, which RiRoPE never tests.
  A reviewer may well judge this a port of RiRoPE to the reasoning
  phase. Ranked last for that reason. Also adjacent: the RoPE-geometry
  retrofit that rewrites distant KV into trained ranges (2026), and
  content-based addressing (arXiv:2609.07314), which replaces positional
  addressing across units entirely.

---

## DROPPED (7) — with reason

- **D1 — Attention-temperature sharpening scaled by log N (context-
  length-adaptive tempering).** Dropped: published twice over. Focal
  Attention (Ram et al., arXiv:2511.06818) sharpens attention by
  (fixed or learned) temperature with 17–82% relative gains on
  long-context tasks; Bruce (2026), "Attention Sinks at Long Context",
  proves a log-N dilution law and proposes tempering scaled by
  log N / log N_train, which "provably keeps both" retrieval and
  abstention. The log-N schedule is the published remedy.
- **D2 — Sigmoid attention for retrieval heads (remove the fixed-sum
  constraint).** Dropped: published as a drop-in replacement.
  Ramapuram et al. (2025, Apple), "Theory, Analysis, and Best
  Practices for Sigmoid Self-Attention", with FlashSigmoid; also
  used in Qwen3-Next's gated attention family. Applying it to
  retrieval is a port, not a mechanism.
- **D3 — Position-uniform attention re-weighting ("Found in the
  Middle" calibration).** Dropped: already killed in round 2 (D8).
  "Found in the Middle" (ACL 2024 Findings) identifies the U-shaped
  attention bias and proposes a calibration mechanism; re-proposing
  it for the weakest-link failure does not change it.
- **D4 — Permutation self-consistency over document orders.**
  Dropped: published. Tang et al. (2023), "Found in the Middle:
  Permutation Self-Consistency", marginalises over shuffled list
  orders (+34–52% for Mistral on ranking). An ensemble over orders,
  not a mechanism.
- **D5 — Citation-gated / hard-masked attention per reasoning step.**
  Dropped: R2-5, killed at 52/100. Re-proposing it for the weakest-
  link failure (mask to cited spans) does not change it.
- **D6 — Separate instruction stream / multi-stream roles.**
  Dropped: published. "Multi-Stream LLMs" (arXiv:2605.12460) splits
  system, user, thinking and tool output into parallel streams with
  interdependent attention, explicitly to enforce instruction
  hierarchy; Cornell's dual-stream (state vs prediction) separates
  streams architecturally. A dedicated instruction stream is that
  architecture, not a new mechanism.
- **D7 — KV-cache eviction by attention mass / Shapley / LOO.**
  Dropped: excluded by the brief, and killed repeatedly in rounds
  1–3 (C5, R3-3). No eviction criterion is proposed in this slice.

---

## Ranking

1. **R7-L1 Rival-Key Lateral Inhibition** — cleanest quick-check: no
   transformer lateral-inhibition mechanism found; the failure is the
   sharpest in the slice (neutral filler costs nothing, one rival
   multiplies loss 9–110×, attention mass on evidence explains 58%
   of loss variance vs ≤8% for length); the duplicate-invariance and
   rival-only-gain predictions are sharp and no baseline in the set
   can produce them. Main risk: the reviewer may judge it a variant
   of Differential Attention's common-mode cancellation.
2. **R7-L2 Value-Matched Retrieval** — no exact match for query–value
   scoring; the failure is the most extreme in the slice (Llama 3.3
   70B 98.3% → 16.7% at 32K without CoT) and the reasoning-off/on gap
   (34% vs 91% for Qwen3.5-122B) shows the association is computable
   but mistimed. Main risk: Compositional Attention (ICLR 2022) as
   the disentangling neighbour.
3. **R7-L3 EOS-Gated Constraint Satisfaction** — no EOS-gating
   mechanism found; the failure is sharply typed (terminal constraints
   up to 50% degradation, avoidance constraints immune) and the gate
   targets exactly the boundary where the check is absent. Main risk:
   the gate family is crowded (R2-7, R3-7) and the reviewer may judge
   it the same gate at a new locus.
4. R7-L4 Context-Scaled Thinking Floor — no length-scaled floor found,
   but s1 budget forcing is the same EOS-masking rule with a fixed
   schedule; a schedule change is the likely verdict.
5. R7-L5 Reasoning-Phase Positional Re-anchoring — the sharpest
   falsifiable signature in the set (must fix the masked-filler
   degradation no attention fix can fix), but RiRoPE (Nov 2026) is a
   near-direct hit on the reindexing mechanism itself.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any of
  R7-L1–R7-L5 may have prior art the searches missed — R7-L2 and R7-L3
  were searched once each in their specific form, and the reviewer
  should check their neighbourhoods (compositional attention,
  constrained decoding, gating literature) carefully.
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the
  brief. Nothing in rounds 1–6 or the synthesis is re-proposed; the
  two ideas that looked most promising on first generation — log-N
  attention tempering and a separate instruction stream — were both
  killed by the quick check and are in the DROPPED list (D1, D6),
  which is the round-7 angle working as intended: the long-context
  literature of 2025–2026 is active enough that the obvious mechanism
  for each failure is often already published, usually in the same
  paper that documents the failure.
- A structural note for the reviewer: R7-L1 and R7-L5 both attack
  failures where the diagnosing paper itself shows an attention fix
  cannot work (Liu et al.: length explains ≤8% of loss variance;
  Du et al.: masked filler still degrades). R7-L1 answers by changing
  *how keys interact*; R7-L5 answers by changing *positions*. Those
  are the two non-attention directions the controls leave open.

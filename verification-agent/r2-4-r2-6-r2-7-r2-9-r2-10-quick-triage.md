# Quick triage — R2-4, R2-6, R2-7, R2-9, R2-10 unreviewed survivors (llm-brainstorm round 2)

Date: 2026-11-30
Purpose: Round 2 reviewed R2-1, R2-2, R2-3, R2-5, R2-8 — all KILL (best R2-2 at 54/100).
Round 1's last survivor C8 was also killed 2026-11-30 (48/100). These five
round-2 survivors were never adversarially reviewed and carry no score.
This is a cheap middle step, in the same style as
`verification-agent/c4-c9-quick-triage.md` (2026-11-29): one quick web search
per candidate, 2026-11-30. This is NOT a full review and claims NO novelty
score. A quick search that finds nothing is not proof of novelty; a quick
search that finds a match is a strong reason not to spend a full review on
that candidate.

Source file: `discovery-agent/candidates-round2.md` (R2-4, R2-6, R2-7, R2-9,
R2-10 definitions, with their own named close neighbours).

## Results

### R2-4 Exclusion Memory — SURVIVES quick check
- Candidate: rejected hypotheses stored as *negative keys* in a side memory;
  attention to anything similar to a negative key is actively suppressed, so
  a refuted path cannot re-emerge.
- Found: no exact match. Closest in this search: "Negative Knowledge as
  Failure-aware Shared Memory for AutoResearch" (arXiv:2606.21024) — failed
  attempts converted into bounded, typed records in a shared bank that a
  downstream research agent explicitly inspects before proposing the next
  experiment. That is negative knowledge as *text records in a bank for an
  agent*, not negative attention keys inside the model.
- Already-known neighbours (from discovery): MemPlan compiles negative memory
  into symbolic exclusion constraints for a PDDL planner; LTE / PROCO /
  ExpNote list failed attempts as text negative hints or notebooks. None
  stores rejection as a negative attention key.
- Verdict: the only one of the five with no new close hit in this search.
  Worth a full adversarial review if Mark wants one more review.

### R2-6 Intermediate-Value Register — WEAK, Coconut is the main threat
- Candidate: for g(f(x)), the intermediate f(x) must be written into a
  dedicated latent register, and g may read *only* that register, never x.
- Found: Coconut (Hao et al., arXiv:2412.06769) confirmed — the last hidden
  state is fed back as the next input embedding instead of being decoded to
  a token, so reasoning happens in continuous latent space; a continuous
  thought can carry several plausible next steps at once. A 2026 formal
  comparison (Xu) treats Coconut and looped Transformers as the latent-
  thought family.
- No paper found with R2-6's exact rule (forced, single-slot, information-
  flow constraint between two named functions, g reads only the register).
  But that rule is a constrained, single-slot version of Coconut's general
  latent step, and discovery already flagged R2-6 as the weakest of the top
  group for exactly this reason.
- Verdict: low priority. A full review would most likely kill it on Coconut,
  not on a missing exact match.

### R2-7 Falsity-Gated Deference — POSSIBLE BUT THIN, no hard gate found
- Candidate: the model's own falsity signal (attention heads that fire when a
  statement is false) wired as a *hard gate* on the deference pathway, so
  above threshold the model cannot output agreement with a false premise.
- Found: the circuit is confirmed published — Pandey et al., arXiv:2604.19117
  (Apr 2026): the same small set of heads carries a "this statement is
  wrong" signal in isolated evaluation and under pressure to agree; silencing
  them flips sycophancy 28% to 81% in Gemma-2-2B while factual accuracy
  barely moves; anti-sycophancy DPO cuts sycophancy 46–93%. Also:
  "Sycophancy Hides Linearly in the Attention Heads" (arXiv:2601.16644) —
  steering via probes on sparse middle-layer attention heads mitigates
  sycophancy.
- No paper found using that signal as a *hard architectural gate on
  agreement* rather than as a probe, ablation, or steering intervention.
  That is the only new element, and discovery already called it the
  thinnest distinction in the survivor list.
- Verdict: possible second choice, behind R2-4. A full review would need to
  decide whether "gate, not probe/steer" is a new mechanism or an
  application of a known circuit.

### R2-9 Entity-State Ledger — SURVIVES quick check, crowded neighbourhood
- Candidate: each entity in a narrative gets a dedicated state vector in a
  small ledger, updated by a learned transition whenever that entity is
  mentioned or acted on; the model reads the ledger, not the raw text, when
  asked what an entity currently holds, knows, or is.
- Found: no exact match. Closest in this search are *not* in-model latent
  ledgers: GSW Memory (UCLA) turns a narrative into a network of actors,
  roles and states, but as a corpus index / workspace built by an extractor,
  not a latent ledger read during generation; "Ledger" for coding agents
  (Wang et al., arXiv:2608.00808) is a deterministic runtime layer tracking
  observation/modification state in text, not a model; StateWeaver tracks
  story-state for long-horizon video generation, as a multi-agent
  coordination system.
- Already-known neighbours (from discovery): EmbedPlan learns explicit
  transition dynamics over frozen embeddings for planning; STRIPS world
  models learn state representations for planning; MemPlan keeps graph
  memory for planning. Those are planning world models, not a per-entity
  latent ledger for narrative state at question time.
- Verdict: survives this quick check. A full review would still need to
  judge whether the narrative narrowing is a new mechanism or a port of
  explicit state tracking.

### R2-10 Intervention-Consistency Training — WEAK, counterfactual training is close
- Candidate: during training, a premise embedding is replaced by its semantic
  opposite, and a loss requires the answer to flip if and only if the
  intervened premise is the one the answer should depend on.
- Found: no exact match for that loss, but two close neighbours. (1)
  "Reasoning Elicitation in Language Models via Counterfactual Feedback" —
  trains on paired factual and counterfactual questions and rewards logical
  coherence (necessity / sufficiency); DPO with causal-consistency feedback
  rewards joint answers across factual and counterfactual prompts that
  satisfy causal consistency. (2) "Right for the Wrong Reasons: Epistemic
  Regret Minimization for Causal Rung Collapse in LLMs" (Chang, Stanford,
  arXiv:2602.11675) — formalises the same failure (accuracy with no gradient
  signal distinguishing P(Y|X) from P(Y|do(X))) and proposes a belief-
  revision objective penalising causal errors independently of task success.
- R2-10's claim rests on the loss being about flip behaviour under a
  do-intervention on a premise embedding, not accuracy on augmented
  counterfactual data. The neighbours above already train for causal
  consistency across factual/counterfactual pairs, so the distinction is
  narrow.
- Verdict: low priority. A full review would most likely kill it on the
  counterfactual-consistency family, not on a missing exact match.

## Recommendation

Do not review all five. The cheap next step, if Mark wants one more review,
is a single full adversarial review of **R2-4 Exclusion Memory**, with
**R2-9 Entity-State Ledger** as the fallback — those are the two that
survived this quick check. R2-7 is a possible but thin third choice.
R2-6 and R2-10 are low priority on the evidence above.

If R2-4 is also killed, that closes the round-2 survivor list (all ten
reviewed, best R2-2 at 54/100) and the case for stopping the brainstorm is
much stronger, at the cost of one review, not five.

## What this does not do

- No score is claimed for any of R2-4, R2-6, R2-7, R2-9, R2-10.
- No full review was started. Mark's pending choice (review the remaining
  five, or stop) is still his; this adds a cheaper option, in the same way
  the C4–C9 triage did on 2026-11-29.
- R2-1, R2-2, R2-3, R2-5, R2-8 and C8 remain killed; nothing here rewords
  or revives them.

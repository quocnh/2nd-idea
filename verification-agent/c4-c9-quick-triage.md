# Quick triage — C4–C9 unreviewed survivors (llm-brainstorm round 1)

Date: 2026-11-29
Purpose: Round 1 killed C1–C3 (best 58/100, C3 Lookback Repair). C4–C9 survived
discovery but were never adversarially reviewed and carry no score. This is a
cheap middle step before a full round 2: five quick prior-art searches,
2026-11-29, one per candidate except C7 (not searched — see below).
This is NOT a full review and claims NO novelty score. A quick search that
finds nothing is not proof of novelty; a quick search that finds a match
is a strong reason not to spend a full review on that candidate.

Source files: `discovery-agent/candidates.md` (C4–C9 definitions),
`verification-agent/review-list.md` (§4–9, unreviewed list).

## Results

### C5 Leave-One-Out Eviction — KILL on quick check
- Candidate: evict a KV token only if removing it (nearly) doesn't change the
  next-token distribution, measured by KL.
- Found: "Behavior-Preserving KV Cache Compression", arXiv:2610.06479,
  EMNLP 2026 (KAIST). It scores candidate evictions by estimating the
  compressed-cache logits induced by removal and evaluating KL to the
  full-cache next-token distribution, using pre-eviction forward statistics
  to avoid separate masked forwards. That is C5's mechanism, published.
- Also: DistillCache (Aug 2026) — KL-guided adaptive KV-cache eviction,
  RL policy trained with a per-step KL reward to preserve the full-cache
  output distribution.
- Verdict: do not review further. C5 is already published.

### C6 Answer-First Consistency Training — WEAK, evidence against it
- Candidate: emit the final answer before reasoning; loss on reasoning only
  insofar as it is consistent with the committed answer.
- Found: "Preemptive Answer Attacks on Chain-of-Thought Reasoning"
  (Xu et al., arXiv:2405.20902) — preemptive answers significantly impair
  reasoning across CoT methods. And "Answer-Conditioned Chains of Thought
  Degrade Verifiable-Reasoning Distillation" — training on answer-conditioned
  chains drops verifiable-reasoning accuracy by up to ~27 points on the
  hardest problems, with early-answer rationalisation as the mechanism.
- No paper found that trains with an answer-first consistency loss, but the
  published evidence points the opposite way from C6's predicted benefit.
- Verdict: low priority. A full review would most likely kill it on the
  evidence above, not on a missing exact match.

### C9 Tool-to-Weight Transfer — WEAK, thin distinction from test-time training
- Candidate: a tool result never enters context as text; it is distilled by
  one gradient step on a small adapter.
- Found: Titans (arXiv:2501.00663), TTT-E2E / Test-Time Learning for LLMs,
  and dynamic evaluation — test-time gradient updates on a small weight set
  / adapter from the input itself are an established family. C9's claimed
  distinction (only a tool result, only one step, separate adapter, base
  never sees the tool text) is a narrowing of that family, not a new
  primitive. A 2026 measurement (arXiv:2610.33025) also finds writing facts
  with next-token loss stores format, not fact (~30% recall under chat
  prompting vs ~80% in context) — the verbatim-reproduction problem the
  discovery brief already flagged for C9.
- Verdict: low priority.

### C4 Sign-Flip Freezing — CROWDED, no exact match found
- Candidate: during fine-tuning, permanently freeze a parameter the second
  time its gradient changes sign within a short window.
- Found (neighbours, not an exact match): Cautious Optimizers — ignore
  optimizer updates whose sign disagrees with the current gradient;
  QAT oscillation work (Nagel et al., 2022, arXiv:2203.11086) — oscillation
  dampening and iterative weight freezing to overcome weight oscillation;
  Flipout pruning (2022) — uses sign flips / oscillations around 0 during
  training as a saliency signal for pruning.
- No paper found with C4's exact rule (second sign flip, short window,
  permanent freeze, LLM SFT). The neighbourhood is crowded enough that a
  full review would likely score it low, as happened to C1.
- Verdict: possible but weak second choice, behind C8.

### C8 Self-Perturbation Preference — ONLY ONE WITH NO DIRECT KILL FOUND
- Candidate: DPO pair = the model's own response vs the same response with
  one token perturbed; no human pairs, no judge, no second model.
- Found: no exact match in this quick search. Closest: VisualDeltas /
  TEMPLE (input perturbation, other modalities — already noted in the
  discovery brief) and Ambiguity Awareness Optimization (arXiv:2511.23391),
  which re-weights DPO tokens shared by both answers — about token-level
  gradient conflict inside DPO, not about self-perturbation pairs.
- Caveat: absence from one quick search is NOT novelty. The full reviewer
  still needs to check self-training / consistency / corruption-based
  preference literature properly.
- Verdict: the only C4–C9 candidate worth a full adversarial review.

### C7 Premise-Flip Sensitivity (metric) — NOT SEARCHED
- Left unsearched in this triage. It is a metric, not a model change, so
  it was already ranked weakest as a "fundamental LLM idea" in discovery.
  No claim made either way.

## Recommendation

Do not run a full round 2 yet, and do not review C4–C9 wholesale.
The cheap next step is one full adversarial review of C8 only, on the
same ≥80/100 rubric as round 1, with C4 as the fallback if C8 is killed.
If C8 is also killed, that is a second clean negative and the case for
stopping — or for a round 2 with a genuinely different generation angle —
is much stronger, and it will have cost one review, not a whole round.

## What this does not do

- No score is claimed for any of C4–C9.
- No round 2 was started. Mark's pending choice (round 2 with a different
  angle, or stop) is still his; this adds a third, cheaper option.
- C1–C3 remain killed; nothing here rewords or revives them.

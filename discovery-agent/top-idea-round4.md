# Top idea — round 4: Answer-Only Loss (R4-1)

Date: 2026-12-01
Agent: discovery-agent (round 4)
Source: `discovery-agent/candidates-round4.md`, R4-1 (ranked #1 of 10).

## Mechanism (one sentence)

In supervised fine-tuning on reasoning data, the cross-entropy loss
is computed ONLY on the final-answer tokens and is exactly zero on
every reasoning token, so reasoning is optimised only through its
effect on the answer, never by imitation of a gold reasoning trace.

## Quantity optimised, before vs after

- Before: mean CE over all response tokens (reasoning + answer),
  i.e. maximise log p(reasoning, answer | question) — imitate the
  gold trace, token by token.
- After: CE over answer tokens only, i.e. maximise log p(answer |
  question, reasoning-as-context). The reasoning tokens are context
  the model must generate at inference but is never directly graded
  on producing during training. Architecture, attention, decoding,
  and data are unchanged; only the loss mask changes.

## Why this is the round-4 top idea

- Cleanest quick-check of the round: no exact SFT paper was found
  that splits the loss mask *inside* the response (reasoning vs
  answer). Standard SFT masks the loss to response tokens, but the
  response includes the reasoning.
- The closest hits are the same objective in a different optimiser
  (RLVR / DeepSeek-R1: reward only on the final answer, reasoning
  never directly supervised) and a loss-masking study that documents
  the failure mode ("Reasoning-Trace Collapse", Twist et al.,
  arXiv:2605.21127, 2026: answer-only fine-tuning collapses valid
  reasoning while accuracy stays high). Both are named in the
  discovery file; the reviewer must judge whether "RLVR's objective,
  expressed as an SFT loss mask" is a new mechanism or a change of
  optimiser, and whether the collapse finding kills the payoff.
- It is a pure objective change, which is the round-4 angle: one
  loss mask, no new module, no new attention variant, no register,
  no memory, no prompt trick.

## Distinct prediction (falsifiable)

Answer accuracy should rise on problems where gold reasoning traces
are noisy or stylistically misleading (the model is freed from
imitating bad traces), while the model's generated reasoning should
become shorter and less gold-like — and, by design, reasoning
*validity* (not accuracy) should fall or collapse. That dissociation
is the signature: if reasoning validity does NOT fall, the mechanism
is not doing what it claims; if accuracy does not rise where gold
traces are noisy, the payoff is absent.

## Test (planned, not run)

- Model: Qwen2.5-7B-Instruct, LoRA r=16.
- Data: GSM8K train (gold reasoning traces) + MATH-500 train split;
  test on GSM8K test (1,319) + MATH-500.
- Treatment: answer-only SFT (loss mask = 1 only on final-answer
  tokens, 0 on all reasoning tokens).
- Baselines: (1) standard SFT on the same traces (loss on all
  response tokens); (2) RLVR/GRPO outcome-only RL from the same
  starting checkpoint (the same objective in RL form); (3) SFT
  with loss on reasoning only (the mirror image, as a control).
- Controls: MMLU (generalisation, must not drop > 1.0 point);
  reasoning-validity rate measured by the Twist et al. structural
  parsing (valid / empty / missing / truncated traces).
- Pre-registered kill threshold (see implementation file):
  ≥ +2.0 pp exact-match over the best baseline on GSM8K + MATH-500
  AND ≥ +4.0 pp on the noisy-trace slice AND reasoning validity
  falling as predicted (the dissociation), with MMLU drop ≤ 1.0.
  If accuracy does not beat RLVR, the SFT-mask form adds nothing
  over the published RL form.

## Honest caveats

- The SFT-vs-RL distinction may be exactly the kind of locus change
  earlier reviewers killed (probe → causal use, text → attention
  geometry, reward → loss weight). RLVR already optimises this
  quantity, at scale, with published results (DeepSeek-R1).
- The collapse literature points against the payoff: if the model
  is never graded on reasoning tokens, the cheapest way to maximise
  answer log-probability under teacher forcing is to emit minimal
  or empty reasoning and answer directly — which is a capability
  loss, not a gain, and is exactly what Twist et al. document.
- No novelty score is claimed here. The reviewer-agent must assign one.

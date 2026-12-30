# Synthesis from the discovery — LLM brainstorm

Date: 2026-11-29/30
Agent: synthesis-agent (not a fresh brainstorm)
Brief: derive ONE novel idea FROM everything discovered in rounds 1 and 2 —
not a fresh free brainstorm, not a re-proposal of a killed candidate, not a
rewording. Start from the kill reasons and the patterns across kills, and
from the still-unreviewed survivors (R2-4, R2-6, R2-7, R2-9, R2-10, C8,
C4). Then do a quick adversarial prior-art check on the proposed idea.
If it is killed, say so honestly — do NOT deliver a killed idea as novel.

## 1. What the discovery showed

Read in full: `discovery-agent/candidates.md` (C1–C9, 10 dropped),
`discovery-agent/candidates-round2.md` (R2-1–R2-10, 10 dropped),
`verification-agent/review-list.md`, `verification-agent/review-list-round2.md`,
`reviewer-agent/top-idea-review.md`, `reviewer-agent/top-idea-round2-review.md`,
`reviewer-agent/top-idea-round2-review-r2-3.md`,
`reviewer-agent/top-idea-round2-review-r2-8.md`,
`verification-agent/c4-c9-quick-triage.md`.

The pattern across all eight adversarially reviewed kills
(C1 54, C2 47, C3 58; R2-2 54, R2-5 52, R2-1 51, R2-3 50, R2-8 40):

1. **The signal already exists internally, but its readout / use is
   blocked — the bottleneck is the output, not the representation.**
   Counts are linearly decodable at R² > 0.99 but nearly orthogonal to
   the digit-token output rows (Garcia, arXiv:2605.03258, R2-1 kill).
   Negation components are correct inside the model, but late-layer
   attention promotes shortcuts and overrides them; ablating those
   heads fixes it with no training (Zhou et al., ICML 2026, R2-2 kill).
   A source trace in the KV cache is causally effective in frozen
   models (Afendulev et al., arXiv:2610.32109, R2-3 kill). A polarity
   subspace is causally effective at 99.6–99.9% reversal under
   intervention (Doan et al., arXiv:2611.23185, R2-2 kill). The falsity
   signal fires, but the deference circuit wins (Pandey et al. 2026,
   R2-7, unreviewed). Every candidate that *added* a representation
   for a signal the model already had was killed on this pattern.
2. **The obvious mechanism was published in the same paper that
   documented the failure — often within months.** Garcia (2026)
   documents the counting readout bottleneck *and* repairs it with a
   small LoRA (83.1% greedy). Zhou (2026) documents the negation
   shortcut *and* fixes it by ablation. AttnSR (Wu et al.,
   arXiv:2611.07932, 5 Nov 2026) *is* R2-8, published 24 days before
   the brainstorm. D2's checksum token was published as "Check Token"
   (Ding et al., arXiv:2611.18564, +10.8 pp). D1's carry register was
   published as a frozen arithmetic unit (Wilson 2026).
3. **A locus change alone is not a mechanism.** Moving a signal from
   probe → causal use (R2-3), from text → attention geometry (R2-4),
   from external MLP → in-model state (R2-2), from discrete tag →
   continuous vector (R2-3), from soft steering → hard mask at α = 0
   (R2-5), from input perturbation → output perturbation (C8's
   distinction vs VisualDeltas/TEMPLE) — the reviewers killed every
   one of these as a port, not a primitive.
4. **A trivial baseline subsumes the computation.** Beam search
   subsumes C3's joint re-scoring. LoRA readout repair subsumes
   R2-1. Unlikelihood training (Hosseini et al. 2021, 4% top-1 error
   on Negated LAMA) subsumes R2-2. Probe + context-aware decoding
   (Shi et al., NAACL 2024, 2.9× on conflict QA, no training) subsumes
   R2-3. AutoPASTA / CRAFT / IRCoT subsume R2-5.
5. **Every candidate ADDED something — a register, a channel, a gate,
   a mask, a head, a loss. None SUBTRACTED the overriding pathway.**
   The only intervention in the kill literature that *worked* by
   subtraction was Zhou's ablation of late-layer shortcut heads.
   No candidate proposed subtraction as the mechanism itself.
6. **The one gap no candidate exploited is the inter-step feedback
   channel.** A decoder's only feedback from step t to step t+1 is
   the sampled token ID. Everything else computed at step t — the
   full distribution, the margin, the entropy, the top-layer hidden
   state — is discarded. The model therefore treats its own
   uncertain tokens exactly like certain ones, which is the root of
   hallucination snowballing: once a wrong token is generated it is
   replayed as ground truth, and later tokens condition on it
   (Zhang et al., "How Language Model Hallucinations Can Snowball",
   2023 — models identify 67% (ChatGPT) / 87% (GPT-4) of their own
   mistakes when asked *separately*, but not during generation).
   No round-1 or round-2 candidate touched the feedback channel at
   all: C3 revised a token *after* seeing the future, R2-8 diffused
   a reward *backwards*, but nothing fed the step's own uncertainty
   *forwards* into the next step.
7. **The remaining unreviewed survivors are all in crowded
   neighbourhoods, and the one with the cleanest quick check (C8,
   self-perturbation DPO) is now hemmed in too** — see §3, attempt 4.
   R2-4 (negative attention keys), R2-6 (intermediate register,
   Coconut neighbour), R2-7 (falsity gate, circuit published),
   R2-9 (entity ledger, planning world-models), R2-10
   (intervention-consistency, counterfactual augmentation) and C4
   (sign-flip freezing, crowded optimiser neighbourhood) each carry
   a named close neighbour in the discovery files.
8. **The 2025–2026 literature is dense enough that the "obvious"
   mechanism for a documented failure is usually already published.**
   Rounds 1 and 2 both ended at 54–58/100 for this reason, and the
   synthesis below shows the same pattern one level up: the gap
   identified in point 6 was also already filled.

## 2. The ONE proposed idea (from the discovery)

### Persistent Confidence Channel — feed the step's own uncertainty forwards

- **Mechanism (one sentence):** At each decoding step, the scalar
  confidence of the sampled token — the margin between the top-1 and
  top-2 logits, or equivalently the entropy of the step's
  distribution — is appended as a single continuous channel to the
  next token's input embedding, so that every future token is
  produced in view of how uncertain the model was at every prior
  step, and low-confidence generated tokens are thereby marked as
  unreliable premises rather than replayed as certain fact.
- **Root failure it removes:** Hallucination snowballing. During
  teacher-forced training the model only ever conditions on
  ground-truth prefixes; at inference it conditions on its own
  tokens, and the decoding loop discards the one signal that would
  tell it which of those tokens to distrust — its own confidence.
  The next step sees only the token ID, so a token chosen at 31%
  and a token chosen at 99% are indistinguishable inputs, and the
  model over-commits to its early mistakes (Zhang et al. 2023).
- **What it changes:** Uncertainty stops being a transient,
  immediately-discarded scalar used only to gate a sampler or
  trigger a detector, and becomes a persistent, per-step input to
  generation itself. This is the *forward* counterpart to C3's
  backward repair and R2-8's backward credit diffusion: instead of
  revising the past with the future, it informs the future with the
  past's uncertainty. It is one scalar channel — not a register, not
  a gate, not a mask, not a second model.
- **Distinct prediction:** Accuracy should improve specifically on
  reasoning chains whose *first* low-confidence token occurs early
  (the snowball signature): on those chains the model should hedge,
  re-derive, or correct, while on chains where every token was
  high-confidence there should be no change. And causally: feeding
  a *fake* high confidence for a deliberately wrong token should
  make snowballing worse than feeding the true low confidence — a
  signature no sampling baseline can produce, because no baseline
  sees the confidence at all.
- **Test (planned, not run):** Model Qwen2.5-7B-Instruct, LoRA
  r=16, trained with the confidence channel on GSM8K train.
  Datasets: GSM8K test (1,319) + MATH-500, split by the margin of
  the earliest token in each chain (low- vs high-confidence
  chains). Baselines: greedy decoding; self-consistency@3; and
  Confidence-as-Context (Full-INTL) as the named prior-art
  baseline (see §3). Kill unless the channel beats the *best*
  baseline by ≥ +2.0 pp exact-match overall **and** the gain is
  concentrated on the low-confidence-early chains (≥ +4.0 pp
  there, ≤ +0.5 pp on high-confidence chains), with no drop on
  MMLU.

## 3. Quick prior-art check (2026-11-30, web/arXiv search)

### The headline idea is KILLED — direct prior art, same dataset

**Li, X. & Geiping, J., "Confidence-as-Context: Persistent
Uncertainty Signals for Autoregressive Generation", 18 April 2025**
(https://xueyan-lii.github.io/files/Entropy_guided_generation.pdf).
The paper identifies the *exact* gap quoted in §1 point 6 —
"the uncertainty computed at each step is typically consumed
immediately, to gate a sampler or trigger a detector, and then
discarded, leaving subsequent generations blind to the full history
of past confidence" — and proposes "entropy-guided interleaving",
interleaving per-token confidence cues directly into the token
stream as lightweight confidence tokens, in three variants
(Full-INTL, Ans-INTL, Reason-INTL), evaluated on **GSM8K** and
BIG-Bench-Mistake. That is the proposed idea, published 19 months
before this synthesis, on the same evaluation dataset. The only
difference is the encoding (discrete confidence *tokens* interleaved
in the stream vs a continuous scalar *channel* appended to the
embedding) — a re-parameterisation of the same mechanism, of
exactly the kind the round-1/round-2 reviewers killed (C1's decay
form, R2-5's α = 0 endpoint, R2-3's discrete-vs-continuous tag).

Supporting hits in the same family, all found in the same search
passes: confidence tokens as a routing/rejection signal (ICML 2026,
"Learning to Route LLMs with Confidence Tokens", <CN>/<UN> tokens);
UAT-LITE, uncertainty-aware attention (MC-dropout token uncertainty
down-weighted inside self-attention); SACOD, entropy-gated
selective context-aware decoding (IJCNLP-AACL 2026); ADAS,
attention-discounted adaptive sampling for diffusion LMs
(arXiv:2606.10829). The confidence-as-input family is occupied at
every locus (token, attention, decoding).

### Three further synthesis attempts, also killed

These were the other candidates derived from the discovery patterns
before the headline idea was chosen. Each was quick-checked and
killed; they are recorded here so the work is not repeated.

**Attempt 2 — Widen the feedback channel (feed back the whole
hidden state, not just the token).** Killed by **Wang et al.,
"Full-bandwidth transformer", arXiv:2608.08888, 9 Aug 2026**:
"Decoding compresses the model's entire top-layer state, a
D-dimensional vector, down to a single symbol carrying at most
log₂|V| bits" — the exact gap in §1 point 6, stated as the paper's
motivation. Latent feedback fuses the previous top-layer hidden
state with the sampled token embedding through a gated linear unit
and feeds it back as the next input; 1B models trained to 400B
tokens, Math500 0.27 → 0.37, GSM8K 64.5% → 67.9%. The general
"feed back more than the token" family is published, and a
confidence-only channel is a strict 1-dimensional subset of it.

**Attempt 3 — Origin-gated attention (attention split by token
origin, so untrusted / generated tokens cannot steal attention
mass from trusted ones).** Killed three times over:
(i) **"Heads of Security: Learned Attention Gates Improve Prompt
Injection Robustness", arXiv, 27 Oct 2026** (Imperial / Tübingen):
per-head learned gate logits indexed by (query channel, key
channel), trust channels for system/user/generated vs tool output
vs template, log-sigmoid added pre-softmax — the exact mechanism.
(ii) **Zhang, Huang & Gu, "Origin Is All You Need:
Provenance-Aware Transformers", arXiv:2609.21088**: a ring ID per
token encoding origin, origin embeddings, a learnable origin
attention bias and origin scale.
(iii) **Gupta, "Contextual Integrity Verification (CIV)",
arXiv:2508.09288, Aug 2025**: cryptographically signed trust
labels, attention hard-masked pre-softmax by trust, 0% attack
success rate. The provenance-blindness gap (§1, R2-3's neighbourhood)
is filled at every level of enforcement.

**Attempt 4 — Allocate a new token for a derived intermediate
value (R2-6's gap: the intermediate must live somewhere).**
Killed by the dynamic-vocabulary family: **zip2zip, NeurIPS 2025,
arXiv:2506.01084** (LZW hypertokens, dynamic embedding layer,
inference-time vocabulary expansion); **"Retrofitting Large
Language Models with Dynamic Tokenization", ACL 2025,
arXiv:2411.18553** (hypernetwork-predicted embeddings for merged
tokens on the fly); **Liu et al., "Generation with Dynamic
Vocabulary", arXiv:2410.08481** (arbitrary text spans as generation
bricks). The mechanism (a dynamically computed embedding for a
token outside the fixed vocabulary) is published; using it for a
derived intermediate value rather than for compression is a port,
of the kind R2-6's reviewer already flagged against Coconut.

**Attempt 5 (checked, not proposed) — Uncertainty-targeted
self-perturbation DPO, derived from C8.** C8 (DPO on own response
vs one-token-perturbed own response) was the only discovery
survivor with no direct kill in the triage. Targeting the
perturbation at the model's lowest-margin token instead of a random
one does not save it: **DetailDPO, arXiv:2604.23113** constructs
minimal-detail-perturbation DPO pairs differing in exactly one
detail dimension, with gradient concentration on detail tokens
(42–61% detail-error reduction on Qwen2.5); **TARS, ECCV 2026**
does token-adaptive perturbation inside DPO; **SceneAlign**
builds hard-negative DPO pairs by targeted structural
intervention; **CW-DPO** weights DPO negatives by the model's own
token log-probability (uncertainty weighting). Minimal-perturbation
DPO, targeted perturbation, and uncertainty-weighted DPO are each
published; combining them with C8's self-generation is a
combination, which the brief excludes.

## 4. Provisional score + caveats

| Criterion (20 pts) | Score | Why |
|---|---|---|
| (a) Mechanism novelty | 3 | The exact mechanism (persistent confidence cues fed back into generation) is Confidence-as-Context (Apr 2025). The scalar-channel encoding vs interleaved tokens is a re-parameterisation, not a new primitive. |
| (b) No prior art | 2 | Direct prior art, same evaluation dataset (GSM8K), same motivation, same predicted effect. |
| (c) Cannot be done by a trivial baseline | 4 | Confidence-as-Context *is* the baseline; UAT-LITE / SACOD cover the attention and decoding variants. A pass would not distinguish the channel from the published token version. |
| (d) Testable on public data | 18 | GSM8K + MATH-500 + Qwen2.5-7B-Instruct, clear baselines and kill threshold. |
| (e) Falsifiable | 16 | The snowball-signature prediction (gain concentrated on low-confidence-early chains, fake-confidence causal test) is sharp. −4 because a pass would still not distinguish the mechanism from Confidence-as-Context. |
| **Total** | **43 / 100** | **KILL. Below 80, below every round-1/round-2 top score except R2-8 (40).** |

**Caveats, stated plainly:** this is a *quick* prior-art check
(web/arXiv search, 2026-11-30), NOT a full adversarial review.
A full review could still change the score — but only downwards
in the direction the evidence points, since the kill is a direct
hit on the same idea and dataset, not a near neighbour. The
Confidence-as-Context kill is the strongest of the four attempts
documented here: it is not "the same family", it is the same
mechanism. Do not implement, reword, or re-propose the Persistent
Confidence Channel, the latent-feedback variant, the origin-gated
attention variant, or the dynamic-token variant.

## 5. What this synthesis actually found

The synthesis step reached the same conclusion as rounds 1 and 2,
one level up: **the discovery's gaps are already filled.** Every
gap the discovery identified — the discarded confidence signal,
the narrow feedback channel, provenance-blind attention, the
missing token for a derived value, the unperturbed self-output —
has a published mechanism from 2025–2026, usually in the same
paper that documented the failure, and usually evaluated on the
same public dataset the discovery named (GSM8K). That is itself
the finding, and it is stronger than a single kill: four
independent synthesis attempts, from four different patterns in
the discovery, were each killed by direct prior art.

What remains, honestly: the still-unreviewed survivors R2-4,
R2-6, R2-7, R2-9, R2-10 and C4 — each with a named close
neighbour and no score claimed — and C8, the one discovery
survivor with no direct kill in any check so far, now hemmed in
by DetailDPO / TARS / SceneAlign / CW-DPO on the
minimal-perturbation principle. The only cheap step that has not
been exhausted is a full adversarial review of C8 on the same
≥ 80/100 rubric. Beyond that, the evidence of three rounds
(round 1, round 2, and this synthesis) is that this generation
method is not reaching the 80 bar for a fundamental LLM idea.

## Files

- This file: `discovery-agent/synthesis-from-discovery.md`
- Review-list entry: `verification-agent/synthesis-review-list.md`
- Sources: `discovery-agent/candidates.md`,
  `discovery-agent/candidates-round2.md`,
  `verification-agent/review-list.md`,
  `verification-agent/review-list-round2.md`,
  `reviewer-agent/top-idea-review.md`,
  `reviewer-agent/top-idea-round2-review.md`,
  `reviewer-agent/top-idea-round2-review-r2-3.md`,
  `reviewer-agent/top-idea-round2-review-r2-8.md`,
  `verification-agent/c4-c9-quick-triage.md`

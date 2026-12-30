# Adversarial review — C1 Consumable Attention, with fallbacks C2 and C3

Date: 2026-11-29
Agent: reviewer-agent (independent adversarial reviewer)
Sources reviewed:
- `discovery-agent/candidates.md`
- `discovery-agent/top-idea.md` (C1 formal sketch)
- `implementation-agent/top-idea.md` (C1, C2, C3 pinned-down plans)
Brief: one SINGLE fundamental new mechanism, not a combination, prompt,
dataset, or application. Bar for proceeding: honest score ≥ 80/100.
Method: real prior-art search, 2026-11-29, via browser.search (web + arXiv),
11 distinct search angles for C1, 5 for C2, 4 for C3 (20 searches total).
Search is documented below; absence from a search is not treated as novelty.

## Verdict (headline)

| Candidate | Score /100 | Verdict |
|---|---|---|
| C1 Consumable Attention | **54** | **KILL** |
| C2 Gradient-Space Debate | **47** | **KILL** |
| C3 Lookback Repair | **58** | **KILL** |

**No candidate passes. None is recommended for implementation.**
Best honest score in the set is C3 at 58/100 — still 22 points below the bar.
Do not reword any of the three to look stronger; the failures below are
about the principles, not the wording.

---

## 1. C1 — Consumable Attention ("use-it-and-lose-it")

### 1.1 The claim, as stated

Each context token carries a finite budget B_i, initialised to 1, per
layer/head. Attention is `alpha_{t,i} ∝ B_i(t) · exp(q_t·k_i/√d)`, and
after each generated token `B_i(t+1) = B_i(t) · (1 − λ·alpha_{t,i})`,
no recovery. A token heavily attended to becomes progressively harder
to attend to again. Predicted signature: less repetition and more even
evidence spread on long multi-evidence contexts; a falsifiable crossover
where it *hurts* on short single-decisive-fact contexts (GSM8K control).

### 1.2 Prior-art search (11 angles)

1. "attention budget decay token cumulative attention use-it-and-lose-it"
2. "attention mass consumption token already attended decay future attention"
3. "H2O heavy hitter KV cache eviction attention sink sliding window"
4. "RWKV time decay attention position decay linear attention Mamba forgetting"
5. "coverage mechanism neural machine translation attention history penalize repeated attention Tu 2016"
6. "thermodynamic attention entropy KV cache eviction"
7. "refractory attention habituation token fatigue repeated attention suppression"
8. "arXiv cumulative attention score decay token future attention weight reduced already attended"
9. "See Liu Manning pointer generator coverage loss sum attention distributions avoid repetition 2017"
10. "repetition penalty decoding CTRL Keskar 2019 penalize repeated tokens"
11. Neighbours checked in the same passes: StreamingLLM / attention sinks,
    SnapKV, ALiBi, NoHairCache (2026), Fractional Decay KV-Cache (FD-KVC).

### 1.3 Closest prior art — the kill

**Coverage (Tu et al., 2016; See, Liu & Manning, 2017) is the same
principle, published a decade ago.**

- Tu, Z., Lu, Z., Liu, Y., Liu, X. & Li, H. (2016). *Modeling Coverage
  for Neural Machine Translation.* ACL 2016, pp. 76–85.
  https://aclanthology.org/P16-1008.pdf — "We maintain a coverage vector
  to keep track of the attention history. The coverage vector is fed to
  the attention model to help adjust future attention, which lets [the]
  system consider more about untranslated source words." The stated
  problem is over-translation: a source word attended to repeatedly.
- See, A., Liu, P. J. & Manning, C. D. (2017). *Get To The Point:
  Summarization with Pointer-Generator Networks.* ACL 2017.
  arXiv:1704.04368 — adapts Tu et al.'s coverage explicitly to stop
  repetition: `c^t = Σ_{t'<t} a^{t'}` (the sum of all previous attention
  distributions, i.e. exactly "cumulative attention already received"),
  fed into the attention score as `e^t_i = v^T tanh(W_h h_i + W_s s_t +
  w_c c^t_i + b)`, "to avoid repeatedly attending to the same locations",
  plus a coverage loss `covloss_t = Σ_i min(a^t_i, c^t_i)` that
  penalises attending to a token in proportion to how much it has
  already been attended to. Coverage "almost eliminated repetition"
  on CNN/Daily Mail.

Mapping to C1, point by point:

| C1 element | Coverage (Tu 2016 / See 2017) |
|---|---|
| State = cumulative attention a token has already received | State = `c^t`, the sum of past attention distributions |
| Future attention reduced as that state grows | Coverage vector fed into attention logits so already-covered words are attended less; coverage loss penalises `min(a, c)` |
| Purpose: stop re-using the same evidence / stop repetition | Purpose stated identically: stop over-translation / repetition |
| Predicted effect: repetition falls, evidence spreads | Measured effect: repetition falls sharply |

What is genuinely different in C1: (i) the functional form is
multiplicative decay of a budget, `B·(1−λ·α)`, rather than an additive
learned coverage input `w_c·c` plus a loss term; (ii) it is applied
per-layer/per-head inside a decoder-only Transformer at inference time
on a frozen pretrained LLM, with no training; (iii) it never evicts.
Those are a re-parameterisation and a port to a new setting, not a new
principle. A reviewer at any venue would cite Tu/See and reject a
novelty claim for "future attention depends on cumulative past
attention". The discovery brief's claim that "no exact match" was found
is true only in the narrow sense of the exact formula; the principle
was missed because the search did not include the word "coverage".

Supporting (not killing on their own) neighbours:

- **Repetition / frequency / presence penalties** — Keskar et al.
  (2019), *CTRL: A Conditional Transformer Language Model for
  Controllable Generation*, arXiv:1909.05858, §4.1 "penalized sampling":
  discount the scores of tokens already used, θ≈1.2. Shipped as
  `repetition_penalty` in Hugging Face Transformers, vLLM, llama.cpp.
  Different locus (output-vocabulary logits, not attention over context)
  and binary rather than graded by attention mass, but it is the same
  "use-it-and-lose-it" idea as a one-line decoding baseline, and it
  captures much of C1's predicted repetition reduction for free.
- **H2O** — Zhang et al. (2023), *H₂O: Heavy-Hitter Oracle for
  Efficient Generative Inference of Large Language Models*, NeurIPS 2023,
  arXiv:2306.14048. Uses the same state variable (cumulative attention
  per token) but in the opposite direction: heavy hitters are *kept*.
  This does not kill C1 by itself — C1's direction is the opposite —
  but it shows cumulative-attention state is standard machinery, and it
  undermines the "spending a decisive fact hurts" prediction: H2O's
  evidence is that past attention *predicts* future importance
  (heavy hitters persist), which is evidence against C1's core bet.
- **Thermodynamic Attention** (HF discussion post, 2026,
  https://discuss.huggingface.co/t/thermodynamic-attention-entropy-based-memory-eviction-for-long-context-transformers/173211)
  — speculative, unreviewed, evicts *ignored* tokens (opposite
  direction), as the discovery brief says. But its step 8,
  `S_i *= (1 − α)` for attended tokens, is the same multiplicative
  `(1 − α)` update form as C1's budget rule, applied to an entropy
  register. Weak evidence on its own; noted for completeness.
- **RWKV / RetNet / Mamba / ALiBi** — decay by *age/position*, not by
  use. Correctly distinguished by the discovery brief; not prior art
  for C1. RWKV: Peng et al. (2023), arXiv:2305.13048. Mamba: Gu & Dao
  (2023), arXiv:2312.00752. StreamingLLM: Xiao et al. (2023),
  arXiv:2309.17453 (attention sinks + sliding window).
- **Fractional Decay KV-Cache (FD-KVC)** — Ganguly (2024/25),
  arXiv:2608.18098: dual-channel KV scoring with a cumulative-attention
  channel plus a temporally decaying recency channel; explicitly notes
  the "stale cache problem" that tokens with high early cumulative
  attention retain their scores indefinitely. Adjacent, not a kill.

### 1.4 Rubric — C1 (5 × 20 = 100)

| Criterion (20 pts) | Score | Why |
|---|---|---|
| (a) Mechanism novelty | 8 | The principle — future attention reduced by cumulative past attention, to stop re-use/repetition — is Tu 2016 / See 2017 coverage. Only the decay form (multiplicative budget, per-head, inference-time, frozen model) is new. That is a variant, not a new primitive. |
| (b) No prior art | 5 | Direct prior art exists and matches on state variable, update direction, purpose, and predicted effect (see §1.3). |
| (c) Cannot be done by a trivial baseline | 7 | Repetition/frequency penalties (HF built-in, one line) capture much of the repetition prediction; a coverage-style logit bias captures the attention version. The multi-evidence "spread" prediction is the only part not trivially replicable, and it is the part H2O's heavy-hitter persistence argues against. |
| (d) Testable on public data | 18 | LongBench + GSM8K + frozen Qwen2.5-7B-Instruct, pre-registered kill threshold, cheap inference-only test. −2 for the eager-attention hook (FlashAttention/SDPA do not expose per-head logits; silent-corruption risk, as the implementation agent notes). |
| (e) Falsifiable | 16 | The crossover prediction (hurts on single-decisive-fact GSM8K) plus the +1.0 F1 kill threshold is a genuine falsifiable signature. −4 because a failure can always be blamed on the untrained intervention distorting a calibrated distribution (the implementation agent's own §7 failure mode), rather than on the principle — so a negative result does not cleanly falsify "coverage-style decay", which is already known to work when trained. |
| **Total** | **54** | **Below 80. KILL.** |

### 1.5 Verdict — C1

**KILL. Not novel, not fundamental.** C1 is coverage (Tu et al. 2016;
See et al. 2017) re-parameterised as a multiplicative per-head budget
and ported to inference-time use on a frozen decoder-only LLM. The
port is a legitimate engineering experiment, but it is not a new
mechanism, and it should not be presented as one. The honest framing,
if anyone still wants the experiment, is: "does untrained,
inference-time coverage-style decay help a frozen LLM?" — a question
whose answer is likely "no, it distorts a calibrated distribution",
which is exactly the implementation agent's most likely failure mode.

**Single strongest threat to C1:** Coverage — Tu et al. (ACL 2016) and
See, Liu & Manning (ACL 2017) already maintain a cumulative-attention
state per token and use it to reduce future attention to already-attended
tokens to stop repetition; C1 changes the decay formula, not the idea.

**Confidence in the kill: high (~85%).** The coverage mapping is
exact on state, direction, purpose, and effect. The only room for
rescue would be an argument that "multiplicative per-head budget at
inference time on a frozen model" is itself the mechanism — but that
is a choice of functional form and deployment, and it is the same
argument that would make every coverage variant a new paper.

---

## 2. C2 — Gradient-Space Debate (fallback after C1)

### 2.1 The claim, as stated

Three seed-diverse LoRA agents never exchange text. Each generates a
candidate answer, treats it as its own pseudo-label, and computes the
gradient of its own loss on the shared prompt. A shared adapter is
updated once by averaging only the gradient coordinates on which a
majority of agents agree in sign, discarding the rest. Final answer
from the updated adapter.

### 2.2 Prior-art search (5 angles)

1. "signSGD majority vote sign gradient agreement federated learning"
2. "TextGrad textual gradients multi-agent debate Du 2023"
3. "RecursiveMAS latent space multi-agent collaboration hidden state"
4. "gradient debate multi-agent language models share gradients pseudo-label self-training"
5. "TextGrad backpropagating text feedback Yuksekgonul 2024"

### 2.3 Closest prior art

C2 is a combination of three published legs, each of which is one of
its claimed novelties:

- **The sign-agreement filter is signSGD.** Bernstein et al. (2018),
  *signSGD: Compressed Optimisation for Non-Convex Problems*, ICML 2018,
  arXiv:1802.04434: each worker sends only `sign(g_i)` per coordinate;
  the server aggregates by **element-wise majority vote** on signs.
  That is C2's filter, verbatim, with "workers" renamed "agents" and
  the loss changed to a pseudo-label loss. C2 keeps the majority mean
  rather than the majority sign, a minor variant of the same rule.
- **The debate framing is Du et al. (2023).** Du, Li, Torralba,
  Tenenbaum & Mordatch, *Improving Factuality and Reasoning in Language
  Models through Multiagent Debate*, arXiv:2305.14325: multiple model
  instances propose answers and debate to a common final answer.
  C2 changes the medium from text to gradients.
- **The non-text collaboration + shared gradients leg is RecursiveMAS.**
  Yang et al. (2026), *Recursive Multi-Agent Systems*,
  arXiv:2604.25917: agents collaborate through latent states, not text,
  with "shared gradient-based credit assignment across recursion
  rounds". C2's "collaboration moves from language to a numeric medium
  with gradients" is already the stated contribution of RecursiveMAS
  (latent states rather than gradients, but the same move away from text).
- **The pseudo-label leg is standard self-training**, and the
  multi-model variant is already published: Feng, Zhang & Nie (2026),
  *Peer-Predictive Self-Training for Language Model Reasoning*,
  arXiv:2604.13356 — multiple LMs improve collaboratively using a
  cross-model aggregated response as an internal (label-free) training
  signal. TextGrad (Yuksekgonul et al., 2024, arXiv:2406.07496) is the
  other named neighbour: gradients as feedback for compound AI systems,
  but textual, not numeric.
- **FedAvg** (McMahan et al., 2017, AISTATS, arXiv:1602.05629) is the
  plain-averaging baseline C2 must beat; it is also one of C2's legs
  (average gradients across agents, one step).

No single paper does all three legs together (sign-vote + debate +
pseudo-label LoRA update per problem). That is the only sense in which
C2 is "new" — and it is a combination, which the brief explicitly
excludes. The combination is also not a happy one (see §2.4).

### 2.4 The vacuous-sign-filter problem — judged

**The implementation note is correct, and it changes the claim.**

As originally stated ("average only the coordinates on which a majority
agree in sign, discarding the rest"), with 3 agents and binary signs a
2–1 majority exists on *every* coordinate. No coordinate is ever
discarded entirely; the filter can only drop the minority agent's value
on each coordinate (mean of the agreeing 2 instead of the mean of 3).
The "discarding the rest" language implies some coordinates are removed
— that never happens. The filter as stated is therefore vacuous *as a
zeroing filter*, and what remains is signSGD's majority vote with
magnitudes retained, which is already published (Bernstein et al. 2018).

The implementation agent's repair — add a magnitude gate (keep a
coordinate only if the majority-sign agents' mean magnitude exceeds the
minority's) — does real work, but it **changes the idea**: the claim
becomes "sign agreement *and* magnitude dominance", i.e. a
magnitude-weighted sign vote, which collapses further toward plain
averaging / trimmed-mean territory and is no longer the clean
sign-agreement rule the discovery brief sold. If the gate is removed,
C2 as stated is untestable as a filter; if the gate is kept, C2 is a
different (and weaker) idea than stated. Either way the original claim
does not survive. This is recorded, not papered over, as the
implementation file itself requests.

A second, independent conceptual flaw (implementation agent §7, agreed):
the pseudo-label gradients are circular. Each agent's gradient points
toward reinforcing its *own* candidate, including when that candidate
is wrong. The sign filter then removes exactly the coordinates where
agents disagree — the coordinates carrying the information that one
agent is wrong — and keeps the coordinates where they already agree,
which carry no new information. The update is near-null or amplifies
the majority's wrong answer. Text debate and self-consistency have a
real mechanism for overturning a wrong majority (reading the other
answer / voting); C2 does not.

### 2.5 Rubric — C2 (5 × 20 = 100)

| Criterion (20 pts) | Score | Why |
|---|---|---|
| (a) Mechanism novelty | 7 | No new primitive. Sign filter = signSGD (2018); debate = Du et al. (2023); non-text collaboration with shared gradients = RecursiveMAS (2026); pseudo-label = self-training. The medium change (text → numeric gradients) is the only new-ish element, and RecursiveMAS already makes the same move in latent space. |
| (b) No prior art | 6 | No exact triple-combination paper, but every leg is published and the combination is the obvious conjunction of named legs. |
| (c) Cannot be done by a trivial baseline | 5 | FedAvg, majority vote, self-consistency@3, and signSGD itself are trivial baselines that plausibly match or beat C2, at far lower cost (C2 needs 3 backward passes through a 7B model per problem). The filter's only distinctive operation (dropping the minority value per coordinate) is a small perturbation of FedAvg. |
| (d) Testable on public data | 15 | GSM8K + MATH-500 + Qwen2.5-7B + LoRA are public and well specified. −5 for the disclosed tuning-split contamination (tuning split drawn from GSM8K train, on which the agents were trained) and the per-problem gradient plumbing (adapter-reset leak risk). |
| (e) Falsifiable | 14 | The +1.0 pp kill threshold vs the best of four baselines is clear. −6 because a failure can be blamed on the pseudo-label choice or on the magnitude-gate variant rather than the core, so the test does not cleanly falsify a single stated mechanism. |
| **Total** | **47** | **Below 80. KILL.** |

### 2.6 Verdict — C2

**KILL. A combination, not a fundamental mechanism — and its one
distinctive rule is vacuous as stated.** C2 = signSGD's majority-vote
(2018) + Du et al.'s debate (2023) + pseudo-label self-training,
with the non-text-collaboration move already made by RecursiveMAS
(2026). The magnitude gate required to make the filter do any work
changes the idea into a sign-and-magnitude vote, and the pseudo-label
circularity means the filter deletes the informative (disagreeing)
coordinates and keeps the uninformative (agreeing) ones.

**Single strongest threat to C2:** signSGD (Bernstein et al., ICML
2018) already aggregates gradients by element-wise majority vote on
signs; C2's filter is that rule applied to debate agents, and with
3 agents it cannot discard any coordinate without the added
magnitude gate that changes the claim.

**Confidence in the kill: high (~85%).** The signSGD mapping is
verbatim, and the vacuity argument is arithmetic (3 agents, 2 signs),
not a judgement call.

---

## 3. C3 — Lookback Repair (fallback after C2)

### 3.1 The claim, as stated

Greedy decoding, frozen model. After sampling token t+1, re-score
token t given t+1 and replace t if another token in the top-5 at
position t gives higher joint likelihood `P(t, t+1 | prefix)`,
before continuing. One backward repair step, greedy, no beam/tree
search, no retraining, no re-sampling of t+1.

### 3.2 Prior-art search (4 angles)

1. "Latent Lookahead Noci Apple revise early predictions look ahead latent space"
2. "deliberation network second pass decoder revise first draft Xia 2017"
3. "lookahead decoding Fu 2024 Jacobi parallel decoding n-gram lookahead"
4. "backplay look-back correction diffusion language model LED lookahead editing 2026"

### 3.3 Closest prior art

The *principle* — revise a committed token using future context — is
published repeatedly, in both trained and decoding-only forms:

- **Deliberation Networks** — Xia, Tian, Wu, Lin, Qin, Yu & Liu
  (2017), *Deliberation Networks: Sequence Generation Beyond One-Pass
  Decoding*, NeurIPS 2017. A second-pass decoder "polishes and refines"
  a first-pass draft, explicitly "by looking into future words in the
  raw sentence". This is the original "revise with future context"
  paper. Difference: trained two-pass architecture, whole-sequence
  revision, not a frozen one-step decode rule.
- **Latent Lookahead** — Noci, Bachmann, Moosavi-Dezfooli & Nabi
  (Apple, 2026), *Thinking into the Future: Latent Lookahead Training
  for Transformers*, arXiv:2603.20219. Before committing to a token,
  the model looks ahead in latent space and "revise[s] its early
  predictions using information from later ones before producing the
  next visible token". Difference: training strategy, latent rather than
  discrete tokens, revision *before* committing rather than after.
- **BackPlay** — Liu, Huang, Zhang, Liu, Yin & Zhao (2026),
  *BackPlay: Head-Only Look-Back Self-Correction for Diffusion Language
  Models*, arXiv:2601.06428. "Look-back Correction … enabl[es] the head
  to leverage later context to detect mistakes made in earlier
  generation steps"; at inference it "periodically revisits previously
  generated tokens through selective remasking and regeneration".
  Difference: diffusion LMs, trained correction head, not frozen
  autoregressive decoding — but the closest in spirit to "revisit an
  earlier token with later context at inference time".
- **LED (Lookahead Editing)** — Zhou et al. (2026), *LED: Improving
  Masked Diffusion Language Models by Lookahead Editing*,
  arXiv:2610.23122. A rewritable proposal state refined by lookahead
  updates before tokens are committed. Diffusion setting, trained.
- **Lookahead Decoding** — Fu et al. (2024), *Break the Sequential
  Dependency of LLM Inference Using Lookahead Decoding*, ICML 2024,
  arXiv:2402.02057. Uses future n-grams / Jacobi iteration, but for
  speed with an *exact* (unchanged) output distribution — it does not
  revise tokens for quality. Adjacent, not a kill on its own.

The exact instantiation — frozen model, decoding-only, discrete-token,
one-step, joint-likelihood re-scoring of the immediately preceding
token, k=5, δ=0 — was not found as a published paper. That is the
only thing C3 has that C1 and C2 do not: a genuinely unclaimed
*narrow* instantiation. It is not enough, for two reasons. First,
the kill baseline already does the computation: beam search with
width 4 keeps alternative tokens at position t alive and scores them
jointly with their continuations — C3's `J(c)` is exactly the joint
score beam search implicitly compares when two hypotheses differ at
t. C3 is beam search restricted to a one-token lookahead and applied
after committing, i.e. a strictly weaker, post-hoc version of the
baseline it must beat by +1.0 pp. Second, the implementation agent's
own failure mode (§7) is decisive: the next token was generated
*conditioned on* the wrong token and adapts to it, so the joint
likelihood `P(wrong t, fluent t+1)` is usually higher than
`P(right t, t+1)` — the repair either never fires or fires on
fluent-but-wrong alternatives. The mechanism's signal is
self-defeating in the autoregressive setting.

### 3.4 Rubric — C3 (5 × 20 = 100)

| Criterion (20 pts) | Score | Why |
|---|---|---|
| (a) Mechanism novelty | 9 | The narrow instantiation (frozen, discrete, one-step, decoding-only) is unclaimed, but the principle (revise a committed token using future context) is Deliberation Networks (2017), Latent Lookahead (2026), BackPlay (2026), and LED (2026). A one-step restriction of a known principle is a variant, not a new mechanism. |
| (b) No prior art | 7 | No exact-same-rule paper found, but the idea family is crowded and the computation is subsumed by beam search. Highest sub-score in the set, and still far from a pass. |
| (c) Cannot be done by a trivial baseline | 6 | Beam-4 does strictly more: it keeps alternatives alive and scores them over a longer horizon. C3 must beat beam-4 by +1.0 pp to survive its own kill threshold, and its only difference from beam search is committing first and patching after — an implementation detail, not a capability. |
| (d) Testable on public data | 19 | GSM8K + MATH-500, frozen Qwen2.5-7B-Instruct, greedy vs beam-4 vs C3. The clearest test of the three. −1 for KV-cache surgery (recomputing the repaired position's KV, stale-cache risk). |
| (e) Falsifiable | 17 | Repair rate + fix-vs-break oracle analysis + beam-4 kill threshold make this the most falsifiable of the three. −3 because a low repair rate can be read as "the signal is absent" rather than "the mechanism is wrong", softening the falsification slightly. |
| **Total** | **58** | **Below 80. KILL.** |

### 3.5 Verdict — C3

**KILL. A narrow decoding variant in a crowded family, strictly
weaker than its own kill baseline.** The frozen/discrete/one-step
instantiation is unclaimed, but Deliberation Networks (2017) already
established revising with future context, Latent Lookahead / BackPlay /
LED (2026) already do look-back/lookahead revision, and beam search
already performs the joint re-scoring C3 proposes, over a longer
horizon. C3's distinctive bet — that one token of future context
disambiguates the previous token — is undermined by its own failure
mode: the future token was generated under the wrong token and adapts
to it.

**Single strongest threat to C3:** Beam search already re-scores
alternative tokens at position t jointly with their continuations;
C3 is a one-step, post-commit restriction of that computation, and
Deliberation Networks (Xia et al., NeurIPS 2017) already published
the "revise a draft using future words" principle.

**Confidence in the kill: medium-high (~75%).** The "no exact paper"
point is real and is why C3 scores highest; but the beam-search
subsumption argument and the self-defeating-signal argument are both
strong, and the crowded 2017–2026 family leaves little room for a
fundamental claim.

---

## 4. Summary for the parent agent

- **C1 (54/100) — KILL.** Coverage, Tu et al. 2016 / See et al. 2017.
  Strongest threat: cumulative-attention state used to reduce future
  attention to already-attended tokens is a decade old.
- **C2 (47/100) — KILL.** signSGD (2018) + Du debate (2023) +
  pseudo-label self-training; non-text collaboration already in
  RecursiveMAS (2026). Strongest threat: the sign filter is signSGD's
  majority vote, vacuous as a zeroing filter with 3 agents; the
  magnitude gate that would fix it changes the idea.
- **C3 (58/100) — KILL.** Best of the three, still 22 points short.
  Strongest threat: beam search subsumes the joint re-scoring, and
  Deliberation Networks (2017) already published revision with future
  context.

**Recommendation: do not implement any of C1–C3.** The honest
position is that this brainstorm round produced no candidate above
the bar. The next step, if Mark wants one, is a new brainstorm round
— not a rewording of these three, and not an implementation run
whose most likely outcome is a pre-registered kill on all three.
No new mechanism is proposed here, per the brief.

## 5. Search log (for audit)

C1 angles (11): attention-budget decay; attention-mass consumption;
H2O / attention sink / sliding window; RWKV / Mamba position decay;
coverage (Tu 2016); thermodynamic / entropy KV eviction; refractory /
habituation / fatigue; arXiv cumulative-attention decay; pointer-
generator coverage loss (See 2017); repetition penalty (CTRL 2019);
neighbours (StreamingLLM, SnapKV, ALiBi, NoHairCache, FD-KVC).
C2 angles (5): signSGD majority vote; TextGrad / Du debate;
RecursiveMAS; gradient debate / pseudo-label self-training;
TextGrad (Yuksekgonul 2024).
C3 angles (4): Latent Lookahead (Noci); Deliberation Networks
(Xia 2017); Lookahead Decoding (Fu 2024); BackPlay / LED (2026).
Total: 20 browser.search calls, 2026-11-29. All citations above were
taken from the returned search results (arXiv / ACL Anthology /
NeurIPS / HF discussion), not from memory; arXiv IDs and URLs are
as returned.

# Adversarial review — round 2 candidate: Provenance Channel (R2-3)

Date: 2026-11-29
Agent: reviewer-agent (round 2)
Scope: R2-3 ONLY. Sources reviewed: `discovery-agent/candidates-round2.md`
(section R2-3).
Prior-art search: web/arXiv, 2026-11-29, ten queries — knowledge-attribution
probing, provenance/source tags trained into generation, context–parametric
conflict and counterfactual RAG, conflict-aware fine-tuning and decoding,
source-aware citation training, hallucination detection via internal states,
and confidence conditioned on source. This is a real literature search, not
a re-read of the discovery agent's quick check.

## Verdict: KILL — 50 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 7 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 6 |
| 4 | Testable on public data | 17 |
| 5 | Falsifiable | 15 |
| **Total** | | **50 / 100** |

Pass requires ≥ 80. This is not close. It scores below round-1 C1 (54, KILL)
and round-2 R2-2 (54, KILL), and for a worse reason than either: the
discovery agent's entire claim rests on one distinction — "the signal is
decodable by a probe, but no one has made the model *use* it causally
during generation" — and that distinction has already been crossed, from
three directions at once, in 2025–2026.

## What R2-3 actually is

A small provenance vector carried in every hidden state; trained on
synthetic data where the source is known by construction to classify each
forming claim as prompt/context, parametric memory, or derivation; the
decoder is trained to emit different confidence behaviour per source, so a
memorised claim and a derived claim are never represented identically. Test:
AttriWiki-style synthetic conflict data + SQuAD / WebQuestions +
counterfactual-value-substitution RAG sets, Qwen2.5-7B-Instruct, LoRA +
provenance head vs a probe-only baseline.

## 1. It is a combination, not a single fundamental mechanism

The proposal is four published ingredients assembled:

1. **A provenance signal in the hidden state** — Brink et al. (below)
   show it is linearly decodable at up to 0.96 Macro-F1; Afendulev et al.
   (below) show it is causally effective in frozen models; the NeurIPS
   2025 entity-flow paper shows contextual and parametric knowledge are
   already routed through distinct attention heads.
2. **Synthetic source-labelled training data** — AttriWiki *is* this:
   a self-supervised pipeline that generates labelled examples with the
   source known by construction. R2-3's training set is AttriWiki with a
   third label added.
3. **Training a source signal into generation** — DebugLM (below) trains
   an auxiliary objective that binds generation to source tags; CLEAR
   (below) trains a probe-localised conflict signal into the model with a
   conflict-aware fine-tuning loss; CARE (below) trains a context assessor
   whose guidance signal directs reasoning toward the reliable source.
4. **Per-source confidence / decoding behaviour** — context-aware
   decoding (below) is exactly "different output behaviour depending on
   whether the claim came from context or memory", implemented as a
   contrastive decoding rule; AdaCAD and conflict-aware decoding make
   the per-step weighting depend on a measured conflict signal.

The round-2 brief is explicit: "A combination claim (A+B+C) does not
count even if that exact triple is unpublished." No search found the
exact assembly (continuous provenance vector + LoRA + provenance head +
per-source confidence conditioning) published as one paper. That is the
only thing that is new, and under the brief's own rule it does not count.

The one element with no direct published counterpart is the third source
class, "derivation". But that is a *label taxonomy*, not a mechanism —
and it is a badly defined one. In real QA a claim is routinely both
derived *and* from context (multi-hop reasoning over retrieved passages)
or both derived and parametric (mental arithmetic from memorised facts).
The three classes are not mutually exclusive, so "the source is known by
construction" holds only for the synthetic cases the proposer constructs,
not for the transfer sets (SQuAD, WebQuestions) the test depends on.
Adding a label to AttriWiki does not make a new primitive.

## 2. Closest prior art (full citations)

### (a) The signal exists and is causal in frozen models — Afendulev et al. (2026)

Afendulev, Kirill, Alexey Dontsov, Alla Chepurova, Elena Tutubalina, and
Anton Korznikov. "Context or Knowledge: How LLMs Attribute Their Own
Answers." arXiv:2610.32109 (2026).

This is the single most damaging item, and it postdates the discovery
agent's quick check by about a month. The paper intervenes on the model's
KV cache after the answer is generated: changing or removing the document
never changes the source report, but transplanting the question-and-answer
(Q+A) cache between runs transfers the report — every eligible report
follows the donor. Steering Q+A values along fitted directions reverses
98.9–100% of source reports on the two smaller models (OLMo-3-7B,
Qwen3-8B), while random directions flip at most 1.1%. And, crucially for
R2-3: "Applied during answer generation, the same value directions also
change which source supplies the answer." A source trace that is causally
effective *during generation*, that flips before the answer flips, in a
frozen model, with no training and no provenance head — that is R2-3's
distinct prediction, already demonstrated. The paper is careful that the
trace may encode evidence availability rather than actual source use, but
that caveat cuts against R2-3 too: nothing in R2-3's design separates
"the model used the context" from "the context was available", either.

### (b) The probe — Brink, Boer & Ulmer (2026)

Brink, Ivo, Alexander Boer, and Dennis Ulmer. "Probing for Knowledge
Attribution in Large Language Models." arXiv:2602.22787 (submitted
26 Feb 2026, v3 10 Sep 2026).

Introduces AttriWiki, the self-supervised pipeline that generates
source-labelled data by prompting models to recall withheld entities
from memory or read them from context — the exact training-data recipe
R2-3 proposes. A linear probe on hidden states reaches up to 0.96
Macro-F1 on Llama-3.1-8B, Mistral-7B and Qwen-7B, and transfers to
SQuAD and WebQuestions at 0.94–0.99 Macro-F1 without retraining.
Attribution mismatches raise error rates by up to 70%. Two consequences:
first, the "provenance vector" is not a new representation to be built —
it is a linear readout of a signal that is already there at 0.96 F1, so
the head adds almost nothing over the probe it is meant to replace;
second, the paper's own caveat — "correct attribution does not guarantee
correct answers" — is the first warning that making the signal *used*
need not make the answers better.

Related probe work: "Identifying the Source of Generation for Large
Language Models," arXiv:2407.12846 (2024) — token-level source
identification with an MLP on hidden states, i.e. a per-token source tag
read out of the representation, two years before R2-3. And
"Understanding Parametric and Contextual Knowledge Reconciliation within
Large Language Models," *NeurIPS 2025* — entity-aware probing (special
tokens + rank-8 LoRA) traces entity flows across layers and finds
contextual and parametric knowledge routed through distinct attention
heads, with conflicting knowledge persisting in the residual stream. The
routing R2-3 wants to impose is, in substance, already the model's
organisation.

### (c) Trained source tags that condition generation — DebugLM (2026)

Mo, Wenjie Jacky, Qin Liu, Xiaofei Wen, Wenxuan Zhou, Zhe Zhao, and
Muhao Chen. "DebugLM: Learning Traceable Training Data Provenance for
LLMs." arXiv:2603.17884 (18 Mar 2026, v2 18 Oct 2026), *EMNLP 2026*.

DebugLM equips LLMs with built-in provenance by training: each data
source gets a discrete tag, and "an auxiliary objective … encourages
the model to associate behaviors in generation with these source tags,
thereby inducing a stable correspondence between response patterns and
the training sources that shaped them." The tags are emitted during
generation, tracing succeeds at >95% in a single forward pass, and the
tags can be used at test time to trigger targeted refusal for a chosen
source. The taxonomy differs from R2-3's (training-dataset source, not
context/parametric/derivation), but the mechanism shape — auxiliary
source objective + source tag carried through generation + test-time use
of the tag — is R2-3's mechanism shape, published, with the causal-use
property R2-3 claims as its novelty. The honest difference is only the
label set, and a label set is not a mechanism.

### (d) Probe signal trained back into the model — CLEAR (2025) and CARE (2025)

Gao, Linfeng, Baolong Bi, Zheng Yuan, Le Wang, Zerui Chen, Zhimin Wei,
Shenghua Liu, Qinggang Zhang, and Jinsong Su. "Probing Latent Knowledge
Conflict for Faithful Retrieval-Augmented Generation." arXiv:2510.12460
(14 Oct 2025, v3 15 Apr 2026).

CLEAR does the probe-to-training move R2-3 proposes, end to end: it
probes hidden states to localise sentence-level knowledge conflicts,
tags conflicting items with special tokens, and applies conflict-aware
fine-tuning with an attention-guidance loss "to guide the model to
accurately integrate retrieved evidence" — i.e. the detected
context-vs-memory signal is trained into the model's generation
behaviour, and accuracy and contextual faithfulness improve across three
benchmarks. If the reviewer accepts that a probe signal feeding a
fine-tuning loss counts as "using" the signal during generation, CLEAR
already did it a year before R2-3 was proposed. R2-3's only reply is
that its signal is a continuous vector rather than a special token plus
a loss — a choice of encoding, not a new principle.

Choi, Eunseong, June Park, Hyeri Lee, and Jongwuk Lee. "Conflict-Aware
Soft Prompting for Retrieval-Augmented Generation." *EMNLP 2025*,
pages 26981–26995.

CARE trains a context assessor to discern unreliable context and emit a
guidance signal "that directs reasoning toward the more reliable
knowledge source", with an average gain of 5.0% on QA and fact-checking
benchmarks. A trained source-reliability signal conditioning generation
is the paper's contribution, not its baseline.

### (e) Source-aware citation training — Khalifa et al. (2024), Huang et al. (2025)

Khalifa, Muhammad, David Wadden, Emma Strubell, Honglak Lee, Lu Wang,
Iz Beltagy, and Hao Peng. "Source-Aware Training Enables Knowledge
Attribution in Language Models." arXiv:2404.01019 (2024).

Trains an off-the-shelf LLM to associate unique source-document
identifiers with the knowledge in each document, then instruction-tunes
it to cite a supporting pretraining source — training the model to
represent *and use* the source of a claim during generation, with
faithful attribution and no substantial quality loss. Huang, Yukun,
Sanxing Chen, Jian Pei, Manzil Zaheer, and Bhuwan Dhingra. "Cite
Pretrain: Retrieval-Free Knowledge Attribution for Large Language
Models." arXiv:2506.17585 (21 Jun 2025, v4 11 Oct 2026) does the same
at continual-pretraining scale (Qwen2.5-7B/3B, citation precision gains
up to 30.2%): bind facts to persistent document identifiers, then
instruction-tune to elicit citation. Again the source taxonomy differs
(document identity vs context/parametric/derivation), but "train the
model so that source information conditions generation" is the shared
principle, published twice.

### (f) The problem, measured — Abbas, Zia & Windridge (2026)

Abbas, Tanzeel, Tehseen Zia, and David Windridge. "Cited but Unused:
Parametric Provenance in Retrieval-Augmented Generation."
arXiv:2611.17161 (12 Nov 2026).

Counterfactual value substitution shows 1.2–15.7% of citable claims
derive from parametric memory rather than retrieved context, NLI
verification is indistinguishable from chance, and — the point that
matters here — of ten attribution methods compared on identical claims,
"the contrast between the model's distribution with and without context
best separates provenance. Acting on that signal does not improve
provenance honesty at these base rates." The best available provenance
signal, acted on, does not fix the problem R2-3 exists to fix. That is
direct empirical evidence against the payoff of R2-3's central move,
from the paper that defines the benchmark R2-3 proposes to be tested
on. R2-3's reply would have to be that a *trained* signal succeeds
where the best *detected* signal fails — but CLEAR and CARE already
trained detected signals into generation, and neither claims a
provenance-honesty gain of the kind R2-3 needs.

### (g) The decoding baseline — Shi et al. (2024) and successors

Shi, Weijia, Xiaochuang Han, Mike Lewis, Yulia Tsvetkov, Luke
Zettlemoyer, and Wen-tau Yih. "Trusting Your Evidence: Hallucinate
Less with Context-aware Decoding." *NAACL 2024*, pages 783–791.

Context-aware decoding (CAD) samples from a distribution that amplifies
the difference between output probabilities with and without context —
downweighting parametric prior knowledge exactly when context is
present. No training, no architecture change, and a 2.9× improvement on
LLaMA-30B on a knowledge-conflicts QA dataset (Longpre et al. 2021).
Successors generalise it: AdaCAD (arXiv:2409.07394, 2024) infers the
per-instance conflict level from Jensen–Shannon divergence between the
contextual and parametric distributions and adapts the decoding weight
accordingly (+14.21% absolute accuracy over static contrastive
decoding); Jiang et al., "From Context-Aware to Conflict-Aware:
Generalizing Contrastive Decoding for Knowledge Conflict in LLMs"
(arXiv:2606.10298, 2026), route per step between regimes based on a
conflict signal, lifting resistance EM from below 6 to 16–33. The
"different behaviour per source" half of R2-3 is a solved decoding
problem; the "know which source" half is what the probe already does.

## 3. A trivial / established baseline can do the same

Four separate established routes cover R2-3's claimed effects without
any new architecture:

1. **Probe + contrastive decoding (Brink + Shi).** Train Brink et al.'s
   linear probe on AttriWiki (0.96 Macro-F1, off the shelf), and use its
   output — or, more simply, the with/without-context distribution
   contrast that Abbas et al. found best separates provenance — to gate
   CAD/AdaCAD per token. This reproduces "follow the context when the
   claim is contextual, hedge when it is parametric" with zero new
   parameters in the generator.
2. **Context-aware decoding (Shi et al. 2024; AdaCAD 2024).** No
   training at all, 2.9× on knowledge-conflict QA. R2-3's headline
   behavioural prediction — follow the context under conflict — is
   CAD's headline result from 2024.
3. **DebugLM-style discrete source tags via SFT.** If a trained tag is
   wanted, a discrete token is simpler than a continuous vector, is
   already published, and reaches >95% tracing success. The continuous
   vector's only advantage is that it is continuous — and nothing in
   the proposal shows a continuous tag doing anything a discrete tag
   cannot, since the downstream use is a three-way classification
   feeding a confidence rule.
4. **CLEAR / CARE conflict-aware fine-tuning.** Both already train a
   detected conflict/source signal into generation and report accuracy
   gains on the same conflict benchmarks R2-3 would use.

The one signature no baseline can trivially fake — "swapping the context
flips the provenance tag *before* it flips the answer" — is also not
actually unique to the mechanism. Afendulev et al. demonstrate the
equivalent signature in frozen models: steering source directions during
generation changes which source supplies the answer, and the source
report follows the cached Q+A state, not the document. A frozen model
plus a steering vector already produces the tag-before-answer pattern;
R2-3 would be re-implementing, by training, a causal pathway that
already exists. And the "hedge more when parametric" behaviour is not
entailed by the vector at all: it is a decoding policy (lower the
confidence / add a hedge when the head reads "parametric") that can be
bolted onto the probe baseline in one line. The vector is doing no work
the policy does not already do.

Two further honest bounds, both visible in the candidate itself: the
"derivation" class has no ground truth outside synthetic constructions,
so the head's third output is untestable on the named transfer sets;
and the proposal never says what "different confidence behaviour" means
operationally — a temperature change? a hedge token? abstention? — so
the behaviour half of the mechanism is unspecified, and any measured
gain could be attributed to the confidence policy rather than the
provenance representation.

## 4. What is genuinely good (and why it still fails)

The failure is real and well measured (Abbas et al.: up to 15.7% of
citable claims from memory, NLI verification at chance), the test plan
is concrete (AttriWiki-style data, SQuAD/WebQuestions transfer,
counterfactual RAG sets, Qwen2.5-7B-Instruct, a named probe-only
baseline), and the "tag flips before answer" prediction is a genuinely
sharp causal signature — sharper than most round-2 candidates manage.
Credit where due: as an experiment design it is well posed. But the
experiment's hypothesis — that a trained, generation-carried provenance
representation is a new mechanism — is what the literature has already
answered, and the answer came from the probe literature, the causal
steering literature, the trained-tag literature, and the conflict-aware
training literature independently. A well-posed test of a published
principle is replication, not a fundamental idea. Nothing here should be
built: the correct next step for the provenance problem, on this
evidence, is the Abbas et al. direction (why does acting on the best
provenance signal fail to improve honesty?) or the Afendulev et al.
direction (what exactly does the causal source trace encode — use, or
mere availability?), not a new channel.

## 5. Scoring rationale

- **(1) Mechanism novelty — 7/20.** The exact assembly (continuous
  vector + LoRA + provenance head + per-source confidence) is
  unpublished, and the in-model, trained, generation-carried locus is a
  real engineering difference from a post-hoc probe. But every
  ingredient is published, the "causal during generation" distinction
  collapses against Afendulev (frozen models) and DebugLM/CLEAR/CARE
  (trained use), and the brief excludes combinations. Partial credit
  only.
- **(2) No prior art — 5/20.** Brink et al. is a direct hit on the
  signal and the training data; Afendulev et al. is a direct hit on the
  causal signature; DebugLM is a direct hit on trained source tags
  conditioning generation; CLEAR and CARE are direct hits on training
  a detected source/conflict signal into generation. The only gap is
  the exact assembly plus the "derivation" label.
- **(3) Cannot be done by a trivial baseline — 6/20.** Probe +
  contrastive decoding, CAD/AdaCAD (no training, 2.9× on conflict
  QA), DebugLM-style discrete tags, and CLEAR/CARE fine-tuning each
  cover the claimed effects. Abbas et al. additionally show that acting
  on the best provenance signal does not improve provenance honesty,
  which undercuts the payoff of the whole approach.
- **(4) Testable on public data — 17/20.** AttriWiki-style synthetic
  data, SQuAD, WebQuestions, counterfactual RAG sets, Qwen2.5-7B-
  Instruct — all public and named. Loses 3 points because the
  "derivation" class has no ground truth on the named transfer sets
  (AttriWiki labels only parametric vs contextual), so a third of the
  head is untestable as specified, and the counterfactual RAG sets are
  named only by type, not by dataset.
- **(5) Falsifiable — 15/20.** The tag-before-answer prediction and
  the conflict-following prediction are sharp, and a probe-only
  baseline is named. Loses 5 points because the key signature is
  already demonstrated in frozen models by steering (Afendulev), so a
  "pass" would not distinguish the mechanism from the baseline; and
  because "different confidence behaviour per source" is never defined
  operationally, so a failure there would be ambiguous between "the
  representation is wrong" and "the confidence policy was the wrong
  one".

**Total: 50/100 — KILL.** Below round-1 C1 (54) and round-2 R2-2 (54).
Do not build, do not reword, do not re-propose the provenance-vector
variant. The attribution failure is real; this mechanism is not new.

## 6. Exact baseline + kill threshold (for the record, if ever revisited)

Baselines, all on Qwen2.5-7B-Instruct, all on the same AttriWiki-style
conflict data and Abbas et al.'s counterfactual-substitution protocol
(ASQA, GTR retrieval):
- **B1 — probe-only + CAD:** Brink et al.'s linear probe (AttriWiki,
  0.96 Macro-F1) gating Shi et al.'s context-aware decoding. No new
  parameters in the generator.
- **B2 — DebugLM-style discrete tags:** SFT with discrete source
  tokens (`<CTX>` / `<PARAM>`) on the same synthetic data.
- **B3 — CLEAR-style conflict-aware SFT:** probe-localised conflict
  tagging + attention-guidance fine-tuning (Gao et al. 2025).

Kill threshold (conjunctive — all must hold, else KILL):
1. On counterfactual conflict QA, the provenance-channel model beats
   the best of B1–B3 by ≥ 5 percentage points accuracy; **and**
2. parametric-provenance rate under Abbas et al.'s substitution protocol
   falls by ≥ 10 percentage points vs the best of B1–B3; **and**
3. on context swaps with the question fixed, the provenance vector
   flips before the answer flips in ≥ 90% of cases **where B1 does
   not already do so** (the Afendulev control — a pass that the
   steering baseline also passes is not evidence); **and**
4. no degradation > 1 point on MMLU and no degradation on
   no-conflict SQuAD/WebQuestions vs the base model.

If any condition fails, the idea is dead: conditions 1–2 test whether
the trained channel beats existing uses of the same signal, condition 3
tests whether the causal signature is actually new, and condition 4
tests inertness. Note that condition 3 is the hard one, and Afendulev
et al. already show a frozen model passing its unconditioned form.

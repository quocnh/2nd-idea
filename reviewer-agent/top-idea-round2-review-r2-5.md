# Adversarial review — round 2 candidate: Citation-Gated Attention (R2-5)

Date: 2026-11-29
Agent: reviewer-agent (round 2)
Scope: R2-5 ONLY. Sources reviewed: `discovery-agent/candidates-round2.md`
(R2-5 definition, ranking, quick-check notes), `implementation-agent/top-idea-round2.md`
(R2-5 build/evaluation plan). Prior-art search: web/arXiv, 2026-11-29, ten
queries — MFAI / attention instruction, attention masking by evidence spans,
IRCoT, citation-grounded reasoning, PASTA / AutoPASTA attention steering,
multi-hop distractor robustness, hard-distractor attention-head masking,
Self-Ask / compositionality gap, CRAFT citation-faithful traces, and
encoding-time attention masks for multi-hop QA. This is a real literature
search, not a re-read of the discovery agent's quick check, and it does not
reuse the R2-2 (54) or R2-1 (51) reviews' scores.

## Verdict: KILL — 52 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 7 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 5 |
| 4 | Testable on public data | 18 |
| 5 | Falsifiable | 17 |
| **Total** | | **52 / 100** |

Pass requires ≥ 80. This is not close. It scores in the same band as round-1
C1 (54, KILL), R2-2 (54, KILL) and R2-1 (51, KILL), and for the same structural
reason: a real failure, a well-specified test plan, and a mechanism whose
principle is already published, assembled from known parts — with, in this
case, the closest prior art being a paper whose title is the idea itself:
"Model Tells Itself Where to Attend."

## What R2-5 actually is

Each reasoning step is one generated block of the form
`<cite>S3, S7</cite> <intermediate answer or inference>`, citation before
inference. While generating step `i+1`, the attention mask over context
tokens is 1 only for tokens in spans cited in any step so far (the cited
set only grows, never shrinks) plus the question, and 0 for every other
context token — enforced as −∞ attention-logit bias at every layer and
head. Generated tokens remain fully visible. Step 1 sees the full context.
An invalid citation (none, or a non-existent ID) falls back to
question-only for the next step — no fallback to full context. The mask is
a parameter-free decoding rule; what is trained is LoRA (r=16, q/v_proj)
on Qwen2.5-7B-Instruct to emit the citation-first format, supervised by
gold supporting spans from MuSiQue and HotpotQA training decompositions.
Primary test: MuSiQue-Ans dev 3–4 hop subset under a distractor-stress
variant (~30 paragraphs/question), kill threshold +3.0 F1 over the best of
LoRA-CoT / BM25 top-4 pre-filtering, plus ≥5.0 F1 smaller stress
degradation and SQuAD drop ≤1.0.

## 1. It is a combination, not a single fundamental mechanism

The discovery file insists evidence use "stops being an emergent attention
pattern and becomes a gated resource: a step earns attention to a span by
citing it". That is a labelling choice, not a fact. The proposal is four
published ingredients assembled:

1. **Citation-first, evidence-committing reasoning traces** — CRAFT
   (§2b): the model commits to an evidence boundary before reasoning and
   must cite only within it.
2. **Attention steered to model-selected spans** — AutoPASTA (§2a): the
   model identifies the key sentences itself, maps them back to the
   context, and attention scores are manipulated toward them.
3. **Per-step interleaving of reasoning and evidence selection** — IRCoT
   (§2c) and Self-Ask (§2e): each reasoning step determines what evidence
   is available to the next step.
4. **LoRA SFT on gold supporting-span citations** — standard supervised
   citation training on MuSiQue/HotpotQA gold decompositions, which is
   also CRAFT's supervision in a different form.

The round-2 brief is explicit: "A combination claim (A+B+C) does not
count even if that exact triple is unpublished." No search found the exact
assembly (hard −∞ per-step mask, self-generated `<cite>` tokens, growing
cited set, question-only fallback on invalid citation) published as one
paper. That is the only thing that is new, and under the brief's own rule
it does not count. The novelty that remains is a *parameter* change inside
an existing method — hard masking (α = 0) instead of PASTA/AutoPASTA's soft
reweighting (α ∈ [0,1)) — plus a *locus* change (the selection that drives
the steering is emitted as generated citation tokens rather than produced
by a separate identification pass). The implementation file itself concedes
the first point in §7: "If the mask is soft … the run is attention
steering, not citation-gating. A soft mask is MFAI by another name." A
hard mask is the α = 0 endpoint of the same steering operation, not a new
principle. And the second point is exactly what AutoPASTA already does:
the model, not the user and not an oracle, selects what to attend to.

## 2. Closest prior art (full citations)

### (a) The direct hit — the model tells itself where to attend: AutoPASTA (2024)

Zhang, Qingru, Xiaodong Yu, Chandan Singh, Xiaodong Liu, Liyuan Liu,
Jianfeng Gao, Tuo Zhao, Dan Roth, and Hao Cheng. "Model Tells Itself
Where to Attend: Faithfulness Meets Automatic Attention Steering."
arXiv:2409.10790 (2024).

AutoPASTA is an inference-only approach that (i) *automatically*
identifies key contextual information — by prompting the LLM to identify
the key sentences through free-text generation — and (ii) *explicitly*
highlights it by steering the LLM's attention scores toward the selected
sentences, mapped back to the original context via semantic embeddings.
On open-book QA it improves model faithfulness and performance with no
parameter changes, e.g. an average improvement of 7.95% for
LLAMA3-70B-Instruct. This is R2-5's loop with two differences, both
against R2-5: AutoPASTA's steering is soft reweighting rather than a hard
mask, and its selection is a separate identification pass rather than
citation tokens emitted inline per reasoning step. Neither difference is
a new principle: soft-vs-hard is a coefficient, and inline-vs-separate is
a scheduling choice. The title says it plainly — the model telling itself
where to attend is the published idea, and R2-5 is a harder, per-step
instantiation of it. The discovery file's quick check never mentions
AutoPASTA; it names only MFAI (prompt steering) and RAG re-ranking,
missing the paper that does the model-driven selection.

Its parent paper is the other half of the hit: Zhang, Qingru, Chandan
Singh, Liyuan Liu, Xiaodong Liu, Bin Yu, Jianfeng Gao, and Tuo Zhao.
"Tell Your Model Where to Attend: Post-hoc Attention Steering for LLMs."
*ICLR 2024*, arXiv:2311.02262. PASTA identifies a small subset of
attention heads and applies precise attention reweighting, upweighting
user-specified tokens and downweighting all others — an average accuracy
improvement of 22% for LLAMA-7B. PASTA is user-specified emphasis;
AutoPASTA removes the user; R2-5 removes the separate identification pass
and hardens the reweighting. Each step is a small delta on the same
operation.

Related, same group: Zhang, Meiru. "Attention Instruction: Amplifying
Attention in the Middle via Prompting." arXiv:2406.17095 (2024) — prompt
instructions directing attention to a selected segment by document index;
and Zhang, Meiru, Zaiqiao Meng, and Nigel Collier. "Failure Modes in
Multi-Hop QA: The Weakest Link Effect and the Recognition Bottleneck."
*ACL 2026*, arXiv:2601.12499 — MFAI, Multi-Focus Attention Instruction,
explicitly steering attention toward selected positions on MuSiQue and
NeoQA; matched MFAI improves accuracy by up to 11.5% in low-visibility
positions and establishes the weakest-link law R2-5 cites as its
motivation. MFAI uses oracle gold positions as a probe, so it is a
diagnostic rather than a method — but it demonstrates the principle R2-5
relies on (steering attention to the right spans fixes multi-hop
recognition) on R2-5's own datasets, and it does so with no training and
no architecture change.

### (b) Cite-to-earn-attention, enforced by training: CRAFT (2026)

Liu, Yu, Wenxiao Zhang, Diandian Guo, Cong Cao, Fangfang Yuan, Qiang Sun,
Yanbing Liu, Jin B. Hong, and Zhiyuan Ma. "CRAFT: Calibrated Reasoning
with Answer-Faithful Traces for Multi-Hop Question Answering."
arXiv:2602.01348 (2026).

CRAFT trains models to produce structured reasoning traces in which
`<gold_docs>` commits to an evidence boundary *before* reasoning begins
and `<reason>` must cite *only within* this boundary — a chain of
faithfulness in which each component constrains the next. Deterministic
rewards enforce citation-set validity; a judge-based reward audits
evidence grounding. On MuSiQue, CRAFT-7B improves EM by +17.50% and
faithfulness by +22.10% over the base model, exceeding DeepSeek-V3.2 on
both metrics. This is the "cite to earn attention" rule in training form:
the citation is a commitment that gates what the reasoning may use,
enforced by reward rather than by an attention mask. R2-5's claimed
novelty is that the gate is enforced architecturally (attention cannot
read uncited spans) rather than by a reward. But that distinction cuts
both ways: CRAFT shows the citation-commitment idea already produces
large gains without any mask, which means any R2-5 win over its LoRA-CoT
baseline would be ambiguous between "the hard mask works" and "gold-
supervised citation training works" — and CRAFT's +17.5 EM on MuSiQue
already dwarfs R2-5's pre-registered kill bar of +3.0 F1. A mechanism
whose entire claimed effect size is a fraction of an existing method's
published gain on the same dataset, using the same gold supervision,
has not shown a new effect.

### (c) The hard mask itself, already tested on multi-hop QA: Beyond Evidence Coverage (2026)

Huang, Joshua, Ajit Mallavarapu, and Elliott Kalt. "Beyond Evidence
Coverage: Encoding-Time Access in Multi-Agent Systems."
arXiv:2611.29107 (2026).

Using attention masks over two logical workers in frozen Qwen3-4B/8B and
Llama-3.1-8B, the authors vary which supporting paragraphs are accessible
during encoding on 200 two-hop MuSiQue-Ans questions and 200 HotpotQA
bridge questions. Blocking access costs 5.6–6.8 F1 relative to full access;
exposing the earlier worker's supporting paragraph improves F1 over
blocked access by 7.6 and 6.7 points; and supporting-paragraph access can
outperform full access. Oracle support labels isolate access from
selection error — the study does not evaluate a deployable selector. This
is the hard-attention-mask-to-supporting-spans intervention, tested on
R2-5's own datasets, showing that restricting attention to gold spans
helps and can beat full context. R2-5's addition is exactly the part this
paper explicitly does not evaluate: a deployable selector — and that part
is AutoPASTA's job (§2a). The mask is published; the selector is
published; their combination is the assembly the brief excludes.

### (d) The per-step evidence loop, in retrieval form: IRCoT (2023) and Self-Ask (2022)

Trivedi, Harsh, Niranjan Balasubramanian, Tushar Khot, and Ashish
Sabharwal. "Interleaving Retrieval with Chain-of-Thought Reasoning for
Knowledge-Intensive Multi-Step Questions." *ACL 2023*,
arXiv:2212.10509. IRCoT interleaves retrieval with CoT steps: each CoT
sentence guides the next retrieval, and retrieved results in turn improve
the CoT. With GPT-3 it improves retrieval by up to 21 points and
downstream QA by up to 15 points on HotpotQA, 2WikiMultihopQA, MuSiQue
and IIRC, with no additional training. R2-5's per-step loop — step `i`
determines what evidence step `i+1` can use — is IRCoT's loop with the
retrieval operation replaced by an attention mask over an already-present
context. The implementation file lists IRCoT as a diagnostic baseline,
not a kill baseline, "because its compute profile differs" — but the
compute difference is not a mechanism difference. If the loop is the
mechanism, IRCoT published it in 2023 and beat R2-5's kill bar fivefold.

Press, Ofir, Muru Zhang, Sewon Min, Ludwig Schmidt, Noah A. Smith, and
Mike Lewis. "Measuring and Narrowing the Compositionality Gap in Language
Models." *Findings of EMNLP 2023*, arXiv:2210.03350. Self-Ask: the model
explicitly asks and answers follow-up questions before answering, with
each follow-up answerable by a search engine — the same step-by-step
evidence-gating structure, in prompting form. Together with IRCoT, this
shows the "each step earns the next step's evidence" structure is a
2022–2023 prompting pattern, not a 2026 architectural principle.

### (e) The diagnosis is real, but the mask's mechanism is undercut: Gao et al. (2026)

Gao, Muhan, Zih-Ching Chen, and Kuan-Hao Huang. "The First Drop of Ink:
Nonlinear Impact of Distracting Information in Long-Context Reasoning."
*ICML 2026*, PMLR 306:33019–33038, arXiv:2605.10828. Hard distractors
capture disproportionate attention (gold attention drops 76% when 10%
hard distractors are added at 128K context), and — critically — masking
a few of the attention heads that process irrelevant text recovers much
of the lost accuracy, while controlled experiments show that *filtering
gains come mainly from context-length reduction rather than distractor
removal*; substantial recovery requires reducing the hard-distractor
proportion to near zero. Two consequences for R2-5. First, the
attention-masking fix is already demonstrated in this paper, at the head
level, on Qwen2.5-7B-Instruct — R2-5's own base model. Second, if the
benefit of excluding distractors is mostly context-length reduction, then
BM25 top-4 pre-filtering (the implementation file's own baseline 3,
which shortens the context) already captures most of the gain, and the
hard-mask-vs-filter distinction R2-5 rests on collapses: the mask is a
more expensive way to shorten the effective context. The implementation
file's kill threshold compares against that baseline, which is honest —
but it means the bar is set against a method the literature already
expects to capture the effect.

The failure itself is correctly documented and is not in dispute:
Bhuiya, Neeladri, Viktor Schlegel, and Stefan Winkler. "Seemingly
Plausible Distractors in Multi-Hop Reasoning: Are Large Language Models
Attentive Readers?" arXiv:2409.05197 — up to 45% relative F1 decrease
under seemingly-plausible wrong chains. Trivedi et al., "MuSiQue:
Multihop Questions via Single-hop Question Composition," TACL 2022,
arXiv:2108.00573 — MuSiQue-Ans, the primary dataset. The problem is
real; the proposed fix's principle is already published several times
over.

## 3. A trivial / established baseline can do the same

Four separate established routes cover R2-5's claimed effects without
any new architecture:

1. **AutoPASTA (2024)** — inference-only, no training, no new
   parameters: model identifies key sentences, attention steered to
   them, +7.95% average for LLAMA3-70B-Instruct on open-book QA. R2-5's
   kill bar is +3.0 F1 over LoRA-CoT; AutoPASTA's published gain already
   exceeds it, with no LoRA training and no custom generation loop.
2. **IRCoT (2023)** — prompting only, no training: up to +15 QA points
   on MuSiQue/HotpotQA. Five times R2-5's kill bar, on R2-5's own
   datasets, by the same per-step evidence loop in retrieval form.
3. **CRAFT (2026)** — citation-commitment training with no mask: +17.50%
   EM on MuSiQue. If the gain comes from learning to cite gold evidence,
   CRAFT already has it; the mask would need to show an effect *above*
   CRAFT's, and R2-5's plan never runs CRAFT as a baseline.
4. **BM25 top-4 pre-filtering (the implementation file's baseline 3)** —
   the established way to exclude distractors, and, per Gao et al.,
   filtering's gains are mostly context-length reduction, which
   pre-filtering delivers directly. If pre-filtering matches
   citation-gating, the gate adds nothing over retrieval — which is why
   the implementation file makes it a kill baseline, and why the most
   likely outcome is that it does match.

The one signature no baseline can trivially fake — the hop-gradient
crossover (gain growing with hops, zero on single-hop) — is also not
actually delivered by the mechanism as specified. The gain depends
entirely on citation accuracy, and the implementation file concedes this
is the single most likely failure mode: "one wrong citation in step 1
gates step 2 to the wrong paragraphs, and the cited set only grows — a
wrong early citation is never corrected, because the model cannot attend
to the spans it failed to cite in order to discover its error." The
cited set's monotonic growth is a one-way ratchet with no recovery, and
step 1 — the bridge-entity recognition step, the weakest link in the
weakest-link law — is ungated by design, since it sees the full context.
So the mechanism's sharpest prediction is an empirical hope about
citation accuracy under a ratchet, not a consequence of the construction.
And the mask is evadable by design: generated tokens remain visible, so
the model can copy uncited spans verbatim into its reasoning and then
attend to the copy. The implementation file's own §7 flags this
("mask evaded by copying", >5% of generated tokens as ≥8-token verbatim
copies of uncited spans voids a clean win) — an admission that the
"hard" gate has a hole the model can walk through, and that the
experiment's clean-win condition depends on the model not finding it.

Two further honest bounds, both visible in the candidate itself: the
citations are trained on gold supporting spans from the dataset
decompositions, so the mechanism's hardest component (which spans to
cite) is trained on annotations the datasets provide, not learned from
the reasoning signal; and the LoRA is trained only on the format, so the
mask — the claimed mechanism — has no learned component at all, which
means R2-5 is a decoding rule wrapped around supervised citation
training, not a mechanism the model learns. A decoding rule plus
supervised citation data is a pipeline, and the brief excludes pipelines
dressed as principles.

## 4. What is genuinely good (and why it still fails)

The test plan is excellent and is the reason criteria 4 and 5 score
high: public datasets (MuSiQue-Ans dev, HotpotQA dev, SQuAD control),
an open model (Qwen2.5-7B-Instruct), matched LoRA-CoT and BM25
pre-filtering kill baselines, an MFAI prompt-steering control, a
distractor-stress variant that actually tests the motivating failure,
pre-registered conjunctive kill thresholds, a single-hop inertness
control, citation-accuracy diagnostics, and explicit collapse flags
(soft mask = MFAI; post-hoc citation = standard CoT; pre-filtering =
RAG; oracle citations = upper bound) plus a mandatory leakage check for
verbatim copying. Credit where due: this is a well-posed experiment,
and the stress-degradation metric is the right one for the claim.
It is simply an experiment whose hypothesis — that per-step attention
gated by self-generated citations is a new mechanism — the literature
has already answered: AutoPASTA does the self-selected steering, CRAFT
does the citation commitment, IRCoT does the per-step loop, and Huang
et al. do the hard mask to supporting spans, all on these datasets.
A well-posed test of a published principle is replication, not a
fundamental idea. Nothing here should be built: the correct next step
for the multi-hop distractor problem, on this evidence, is the
AutoPASTA/CRAFT direction (better evidence selection, enforced by
training or steering) or the Gao et al. direction (which heads process
irrelevant text, and why filtering's gains are mostly length
reduction?), not a hard mask bolted onto a citation format.

## 5. Scoring rationale

- **(1) Mechanism novelty — 7/20.** The exact assembly is unpublished,
  and the hard per-step mask driven by inline self-generated citations,
  with a growing cited set and a question-only fallback, is a coherent
  engineering design. But the principle (model-selected spans gate
  subsequent attention) is AutoPASTA (2024), the citation commitment is
  CRAFT (2026), the per-step loop is IRCoT (2023), and the hard mask to
  supporting spans is Huang et al. (2026); the brief excludes
  combinations. Partial credit only.
- **(2) No prior art — 5/20.** AutoPASTA is a direct hit on
  self-selected attention steering; CRAFT is a direct hit on
  cite-before-reason evidence gating; Huang et al. is a direct hit on
  hard attention masking to supporting spans in multi-hop QA. The only
  gap is the exact assembly.
- **(3) Cannot be done by a trivial baseline — 5/20.** AutoPASTA
  (+7.95%, inference-only), IRCoT (up to +15 QA points, prompting
  only), CRAFT (+17.50% EM on MuSiQue, no mask), and BM25 pre-filtering
  (which Gao et al. show captures most of the filtering gain via length
  reduction) each cover the claimed effects, and each exceeds R2-5's
  +3.0 F1 kill bar. The one unique signature (hop-gradient crossover)
  is not entailed by the mechanism (§3) and the mask is evadable by
  verbatim copying.
- **(4) Testable on public data — 18/20.** MuSiQue-Ans dev, HotpotQA
  dev, SQuAD control, Qwen2.5-7B-Instruct, ~14–22 GPU-hours, fully
  specified. Loses 2 points because the primary bar (+3.0 F1) sits far
  below already-published gains on the same dataset (IRCoT +15, CRAFT
  +17.5 EM), so passing it would prove nothing new, and because the
  copying-evasion check makes a clean win hard to certify.
- **(5) Falsifiable — 17/20.** Sharp conjunctive kill threshold (gain,
  stress degradation, SQuAD control), citation-accuracy diagnostics,
  and a mandatory leakage check. Loses 3 points because the
  hop-gradient prediction is presented as following from the gate when
  it in fact depends on citation accuracy under an uncorrectable
  ratchet (§3), and because the citations are trained on gold spans the
  baselines do not get, so a win would be ambiguous between "the mask
  works" and "gold-supervised citation training helped".

**Total: 52/100 — KILL.** Same band as round-1 C1 (54), R2-2 (54) and
R2-1 (51). Do not build, do not reword, do not re-propose the
citation-gated variant. The multi-hop distractor failure is real; this
mechanism is not new, and its principle is already published four times
over in different loci.

## 6. Round-2 summary (all three top candidates reviewed)

All three top candidates are killed, in the same 51–54 band, for the same
structural reason — a real failure, a good test plan, a published
principle:

| Candidate | Score | Verdict | Single most damaging prior art |
|---|---|---|---|
| R2-2 Negation Scope Register | 54 | KILL | Doan et al. (2026) — gated polarity-composition circuit already in frozen models; Kletz et al. (2025) — polarity-inversion operator |
| R2-1 CountCell | 51 | KILL | Garcia (2026) — count already decodable, LoRA already repairs readout (83.1% greedy); Weiss et al. (2018) — LSTM counter |
| R2-5 Citation-Gated Attention | 52 | KILL | AutoPASTA (2024) — model tells itself where to attend; CRAFT (2026) — cite-before-reason evidence boundary, +17.5% EM MuSiQue |

No round-2 candidate reaches 80. The round-2 angle (generate from
limitations literature and benchmark failure modes) produced well-posed
experiments, but the limitations literature of 2025–2026 is active
enough that the "obvious" mechanism for each failure is already
published — usually in the same paper that documents the failure. The
next step is not another assembly of the same parts; it is either a
genuinely different angle (round-2's R2-3 Provenance Channel and R2-8
Backward Credit Diffusion were flagged as not fully searched and remain
the least-reviewed survivors) or acceptance that the fundamental-idea
bar at 80/100 is not being met by this generation method.

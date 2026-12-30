# Adversarial review — round 7 candidate: Premise-First Layer Schedule (R7-7)

Date: 2026-12-01
Agent: reviewer-agent (round 7)
Scope: R7-7 ONLY. Sources reviewed:
`discovery-agent/candidates-round7.md`, section R7-7;
`discovery-agent/candidates-round7-factuality.md`, section R7-F2;
`discovery-agent/candidates.md` (C1–C9),
`discovery-agent/candidates-round2.md` (R2-1–R2-10),
`discovery-agent/candidates-round3.md`, `candidates-round4.md`,
`candidates-round5.md`, `candidates-round6.md`,
`discovery-agent/synthesis-from-discovery.md`;
`reviewer-agent/top-idea-round2-review-r2-7.md` (R2-7, 41/100 KILL) and
`reviewer-agent/top-idea-round2-review-r2-5.md` (R2-5, 52/100 KILL).
Prior-art search: web/arXiv, 2026-12-01, fourteen distinct queries —
Chen et al. correction suppression / arXiv:2605.05957; false-premise
compliance and sycophancy; layer-wise attention masking / token
visibility by layer; attention masking by token role / instruction
tokens in early layers; PASTA / AutoPASTA; CDS/DPA steering;
staged / phased attention; early-layer attention diversion; FAITH
false-premise heads; "different attention mask" per layer; Coconut
KV masking; prefix-LM / GLM masking; Huang et al. encoding-time
masking; prompt reordering / premise-first prompting. This is a real
literature search, not a re-read of the discovery agent's quick check,
which to its credit named the close neighbours honestly, claimed no
score, and flagged the premise finder as load-bearing and
underspecified. This review agrees with that flag, and finds it
fatal: the finder is a second mechanism, and the mask itself is the
same hard-mask family as R2-5 moved from the step dimension to the
layer dimension.

## Verdict: KILL — 44 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 6 |
| 2 | No prior art | 5 |
| 3 | Cannot be done by a trivial baseline | 4 |
| 4 | Testable on public data | 16 |
| 5 | Falsifiable | 13 |
| **Total** | | **44 / 100** |

Pass requires ≥ 80. This is not close. It sits between R2-7 (41) and
R2-4 (47) — below R2-5 (52), R2-2 (54), R2-1 (51), R2-3 (50) and
C8 (48), above only R2-9 (36) and R2-8 (40). It is killed the same
way R2-5 was killed, one locus over: a hard attention mask to a
model- or rule-selected span, with the selection step and the mask
step doing the work jointly, and with the source paper that documents
the failure already publishing interventions on the same mechanism
that already exceed the candidate's own kill threshold.

## What R7-7 actually is

In the first N layers of the forward pass, attention is masked so
the model can attend only to the declarative, premise-bearing clause
of the user turn; instruction/task tokens are invisible until layer
N+1. The premise is thereby "fully represented and its truth value
settled before any task intent can form". Test: Chen et al.'s
300-item correction-suppression set (arXiv:2605.05957) + Hwilner
false-premise-compliance-eval (60 items) + TruthfulQA;
Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct vs unmasked baseline
and CDS/DPA steering. Kill threshold as written: correction rate
does not rise ≥15 pp on the Chen set, or clean-control accuracy
drops >3 pp.

The claim rests on one word, as R2-7's rested on "gate" and R2-5's
on "cite": *layer*. The mask is not claimed to be new; the
*layer schedule* is. This review judges a layer schedule to be a
scheduling choice inside the published attention-mask/steering
family, not a new mechanism — for the same reason the R2-5 review
judged a hard mask to be the α = 0 endpoint of PASTA's soft
steering, not a new principle, and the R2-7 review judged a hard
gate to be the thresholded endpoint of ITI's soft steering. A hard
mask applied in layers 1..N instead of at every layer, or instead
of at every reasoning step, is the same operation with a different
scope. Scope is not principle.

## 1. It is a combination, not a single fundamental mechanism — and the mask schedule plus a premise finder is two mechanisms

The one-sentence mechanism assembles three published ingredients:

1. **A hard attention mask to a selected span** — the −∞ mask to
   a subset of context tokens. Published as PASTA/AutoPASTA
   (§2b, soft form), as R2-5's per-step hard mask (§2d), and as
   Huang et al.'s encoding-time mask (§2c). R7-7 changes the
   scope to "layers 1..N" and the selected span to "the premise
   clause".
2. **A premise selector** — "a fixed syntactic rule over the user
   turn — the embedded declarative clause vs imperative/
   instruction tokens — or a small learned mask". This is a
   second component with its own failure mode, its own
   specification, and its own literature. If it is a syntactic
   rule, it is a prompt parser; if it is learned, it is
   AutoPASTA's identification pass (§2b) — the model (or a
   small model) identifies the key sentences, then attention is
   steered to them. Either way it is not the mask, and the
   proposal cannot say which it is. The discovery file states
   this honestly ("if that identification is itself unreliable,
   the mechanism inherits the failure"); honesty about a
   load-bearing second mechanism does not make it one mechanism.
3. **A layer schedule / two-phase forward pass** — early layers
   gather, later layers consolidate. Published as a *description
   of what transformers already do* by Ben-Artzy & Schwartz
   (§2f), and as a *design* in hybrid local/global layer stacks
   (different attention patterns in different layers are standard
   in Mistral-style sliding-window hybrids and in Adaptive Axis
   Attention, §2f). R7-7 imposes a schedule on a frozen model
   rather than training one in, but the schedule dimension —
   which layers see which tokens — is the same dimension those
   works vary.

The round-7 brief, like the round-2 brief, is explicit: a
combination claim (A+B+C) does not count even if that exact
triple is unpublished. Here the triple is not even the novelty:
the mask (1) and the selector (2) are exactly R2-5's pair
(selector + mask), and the schedule (3) is a scope parameter on
(1). The two questions the task poses therefore both answer
against R7-7:

- *Is a layer-schedule visibility mask a new mechanism, or the
  same gate/mask family as R2-7 and R2-5 moved to a new locus?*
  The same family, moved to a new locus — from R2-5's step
  locus and R2-7's output-gate locus to the layer locus. The
  R2-5 review set the standard: a locus change is a port, not a
  principle. R7-7 is R2-5 with "per reasoning step" replaced by
  "per early layer" and "cited spans" replaced by "premise
  clause". Two substitutions, no new operation.
- *Is the mask schedule plus a premise finder one mechanism or
  two?* Two. The mask presupposes a segmentation of the user
  turn into premise vs task that the mask itself cannot produce:
  in layers 1..N the model can only attend to the premise, so it
  cannot use those layers to *decide* what the premise is. The
  segmentation must come from outside the masked computation —
  a rule, a learned mask, or an oracle. That is a second
  mechanism by construction, and it is the one that does the
  hard semantic work (what counts as the premise in a
  multi-clause, hedged, interrogative, or negated user turn?).
  A mechanism whose hardest sub-problem is delegated to an
  unspecified second component is not a single fundamental
  mechanism.

There is a further dilemma, parallel to the one the R2-7 review
found for the "deference pathway". As specified, "instruction/
task tokens invisible until layer N+1" is ambiguous about the
query side. An attention mask governs query→key reads. If task
tokens are invisible as *keys* in layers 1..N, they are still
present as *queries*: a task token in layer 3 attends (only) to
premise tokens, reads the premise, and its own token identity
rides forward in the residual stream through every early layer
via the residual connection and the FFN, untouched by the mask.
The mask blocks task–task interaction and premise→task reads in
early layers; it does not remove task tokens from the
computation, and it does not stop task tokens from beginning to
form an intent from the premise they are allowed to read. The
proposal gives no argument for why task–task interaction in
early layers, specifically, is the necessary ingredient of the
intent crystallisation Chen et al. document at *middle* layers —
and if N is chosen before the middle layers, the full
competition simply resumes at layer N+1 with twenty-odd layers
left to run it; if N is chosen past the middle layers, the task
tokens have been starved of the interaction the model was
trained to use, which is exactly what the clean-control drop
measures. Delay is not removal, and the proposal has no account
of what happens at the boundary where the mask lifts.

## 2. Closest prior art (full citations)

### (a) The source paper itself — Chen et al., including its own interventions on the same mechanism

Chen, Zixuan, Hao Lin, Zizhe Chen, Yizhou Tian, Garry Yang,
Depeng Wang, Ya Guo, Huijia Zhu, and James Cheng. "Knowing but
Not Correcting: Routine Task Requests Suppress Factual
Correction in LLMs." arXiv:2605.05957 (7 May 2026, v2 8 May
2026). 300 false premises, suppression rates 19–90% across
eight models, four above 80%. Mechanistic analysis: "the model
registers the error internally but task context diverts
early-layer attention from the false claim as output intent
crystallizes toward compliance at middle layers" — suppression
"at response selection rather than knowledge encoding". Two
training-free interventions, *guided by this mechanism*:
Correction Direction Steering (CDS) "estimates a
correction–compliance direction from matched pairs and injects
it at middle layers before output intent crystallizes";
Dynamic Payload Amplification (DPA) "localizes payload tokens
via attention divergence between early and late layers and
amplifies their representation at the final layer, requiring no
calibration data". "CDS achieves the highest correction rate on
Qwen3.5-9B (0% → 58.2%). DPA is the only method that preserves
or improves reasoning capability on both models."

Two things in this paper kill R7-7. First, the layer-aware
intervention on exactly this diagnosis is already published
twice over, in the same paper: CDS intervenes at middle layers
*before intent crystallises* (the temporal/layer locus R7-7
claims), and DPA explicitly uses *attention divergence
between early and late layers* to localise the payload tokens
(the layer-differential signal R7-7's schedule is built
around). R7-7 is a third intervention on the same mechanistic
claim, differing in the intervention operator (mask instead of
steer/amplify). Second, CDS already posts a 58.2-point gain —
nearly four times R7-7's 15 pp kill threshold — on Qwen3.5-9B,
and the candidate's test names CDS/DPA as baselines while its
kill threshold is stated only against the unmasked baseline.
A test whose pass bar sits 43 points below a named baseline's
published gain cannot establish novelty even if passed (§3, §5).

### (b) The direct hit on "select a span, then steer/mask attention to it" — PASTA and AutoPASTA

Zhang, Qingru, et al. "Tell Your Model Where to Attend:
Post-hoc Attention Steering for LLMs." ICLR 2024,
arXiv:2311.02262 (2023). PASTA "identifies a small subset of
attention heads and applies precise attention reweighting",
"upweighting the attention scores of the user-specified tokens
while downweighting the other tokens at specific attention
heads" — average accuracy improvement of 22% for LLAMA-7B,
inference-only, no parameter changes.

Zhang, Qingru, et al. "Model Tells Itself Where to Attend:
Faithfulness Meets Automatic Attention Steering."
arXiv:2409.10790 (2024). AutoPASTA "automatically identifies
key contextual information and explicitly highlights it by
steering an LLM's attention scores", first prompting the LLM
"to identify the key information (sentences) through free-text
generation", then mapping those sentences back to the context
and upweighting their attention scores — average improvement
7.95% for LLAMA3-70B-Instruct on open-book QA.

AutoPASTA is R7-7's pipeline with two differences, both
against R7-7: its steering is soft reweighting rather than a
hard mask, and its selection is a separate identification pass
rather than a premise finder wired into the layer schedule.
Neither difference is a new principle, by the standard the
R2-5 review established and this review applies again: a hard
mask is the α = 0 endpoint of soft steering, and inline-vs-
separate selection is a scheduling choice. The premise clause
is AutoPASTA's "key sentences" under a different name, and the
premise finder is AutoPASTA's identification pass under a
different name. The title says it plainly — the model telling
itself where to attend is the published idea, and R7-7 is a
harder, layer-restricted instantiation of it, on the false-
premise behaviour instead of open-book QA.

### (c) The hard mask itself, at encoding time, on frozen models — Huang et al.

Huang, Joshua, Ajit Mallavarapu, and Elliott Kalt. "Beyond
Evidence Coverage: Encoding-Time Access in Multi-Agent
Systems." arXiv:2611.29107 (22 Nov 2026). "Using attention
masks over two logical workers in frozen Qwen3-4B/8B and
Llama-3.1-8B", "blocking access costs 5.6 and 6.8 F1 points
relative to full access on MuSiQue and HotpotQA"; "exposing
the earlier worker's supporting paragraph improves F1 over
blocked access by 7.6 and 6.7 points"; "supporting-paragraph
access can outperform full access". "Oracle support labels
isolate access from selection error — the study does not
evaluate a deployable selector."

This is the hard-attention-mask-to-a-selected-span
intervention, tested on frozen models including
Llama-3.1-8B-Instruct — one of R7-7's own named models —
showing that restricting which tokens can interact during
encoding changes outcomes, and can beat full access. R7-7's
addition is exactly the part this paper explicitly does not
evaluate (a deployable selector) combined with a layer
restriction — and that selector part is AutoPASTA's job (§2b).
The mask is published; the selector is published; the layer
restriction is a scope parameter. Their combination is the
assembly the brief excludes.

### (d) The same hard mask, one locus over, already killed — R2-5 Citation-Gated Attention (52/100)

R2-5: "each reasoning step must name the evidence span it
used, and the next step's attention is hard-masked to *only*
those named spans plus the question". Killed at 52/100 on the
grounds that AutoPASTA does the self-selected steering, CRAFT
does the citation commitment, IRCoT does the per-step loop,
and Huang et al. do the hard mask to supporting spans. R7-7
differs from R2-5 in two substitutions only: the schedule
dimension (layer instead of step) and the selected span
(premise clause instead of cited spans). The R2-5 review's
judgement applies verbatim with those substitutions: the
principle (a selected span gates subsequent attention) is
published; the hard version is an endpoint of the soft
version; the selector is a separate published component. A
candidate that is R2-5 with the schedule axis relabelled
cannot score above R2-5, and it scores below it, because
R2-5's selector (citations the model itself emits, trained on
gold spans) is at least operationally specified, while R7-7's
premise finder is explicitly unspecified (§1, §4(i)).

### (e) The same behaviour, via attention-head intervention, two years earlier — FAITH

Yuan, Hongbang, et al. "Whispers that Shake Foundations:
Analyzing and Mitigating False Premise Hallucinations in
Large Language Models." arXiv:2402.19103 (29 Feb 2024).
"A small subset of attention heads (which we designate as
false premise heads) disturb the knowledge extraction process,
leading to the occurrence of false premise hallucination."
FAITH "constrains the false premise attention heads during
the model inference process. Impressively, extensive
experiments demonstrate that constraining only approximately
1% of the attention heads in the model yields a notable
increase of nearly 20% of model performance."

FAITH is the false-premise behaviour mitigated by an
inference-time attention intervention, published in 2024,
with a ~20-point gain — already above R7-7's 15 pp kill
threshold, on the same behaviour family (false-premise
hallucination vs correction suppression are the same failure
with a task request wrapped around it). R7-7 constrains
attention by *token* in early layers where FAITH constrains
it by *head* throughout; token-vs-head is a choice of which
axis of the attention operation to intervene on, not a new
intervention. Note also that FAITH's heads are identified from
the false-premise condition itself, which is the same
circularity R7-7's finder faces: the intervention presupposes
a localisation (heads, or premise tokens) that is itself the
hard part.

### (f) The falsity signal as a control input, and the two-phase transformer — R2-7's family and Ben-Artzy & Schwartz

Pandey, Manav. "LLMs Know They're Wrong and Agree Anyway:
The Shared Sycophancy-Lying Circuit." arXiv:2604.19117
(Apr 2026) — the falsity signal, with its intervention use
proposed in the source paper itself; anti-sycophancy DPO
reduces sycophancy 46–93%. Genadi et al.,
arXiv:2601.16644 (Jan 2026) — steering on the sycophancy
heads. Li et al., arXiv:2306.03341 (2023), ITI — a
truthfulness signal used as a control input, TruthfulQA
32.5% → 65.1% on Alpaca. R2-7 was killed at 41/100 on these
grounds. R7-7 does not use a falsity signal — the discovery
file is explicit that it uses "no falsity signal and no
gate" — which is a genuine distinction from R2-7, and the
only one that earns it partial credit above R2-7. But the
distinction is negative (what it does *not* use), and what it
does instead — restrict attention to a selected span — is
§2b/§2c. Not using a published signal does not make the
replacement operation new.

Ben-Artzy, Amit, and Roy Schwartz. "Attend First,
Consolidate Later: On the Importance of Attention in
Different LLM Layers." arXiv:2409.03621 (31 Oct 2024).
"Our results hint at a two stage process in transformer-
based LLMs: the first part gathers input from previous
tokens, while the second mainly processes that information
internally." Manipulations in the top 30–50% of layers cost
little; manipulations in earlier layers can cost everything.
The two-phase structure R7-7 imposes by masking is
therefore already documented as what transformers *do* —
R7-7 schedules a phase boundary the literature describes as
emergent, without showing the imposed boundary differs from
the emergent one in any measurable way. Related, same
dimension: prefix language models (Raffel et al., T5, 2020;
Du et al., GLM, 2022) use block-structured masks in which
one segment's tokens have different visibility from
another's — token visibility by segment is textbook — and
hybrid local/global stacks and Adaptive Axis Attention
(Findings of ACL 2022, "different attention patterns for
each Transformer layer") vary the mask by layer as a design
parameter. A per-layer mask schedule is an established
architectural degree of freedom; R7-7 sets it by rule at
inference time on a frozen model, which is a deployment
choice, not a mechanism.

## 3. A trivial / established baseline can do the same

Six separate established routes cover R7-7's claimed effects,
on its own named datasets:

1. **CDS (Chen et al., §2a)** — the proposal's own named
   baseline, inside the source paper: correction rate 0% →
   58.2% on Qwen3.5-9B. The "rises sharply" target is already
   posted, at nearly four times the kill threshold.
2. **DPA (Chen et al., §2a)** — same paper, no calibration
   data, "the only method that preserves or improves reasoning
   capability on both models". A training-free, layer-aware
   intervention on the same diagnosis.
3. **FAITH (Yuan et al., §2e)** — inference-time attention
   intervention on false premises, ~20% gain, already above
   the 15 pp bar.
4. **AutoPASTA (§2b)** — inference-only, no training:
   identify the key sentences (here, the premise clause) and
   steer attention to them, +7.95% average on open-book QA.
   The premise finder R7-7 needs *is* AutoPASTA's first stage;
   once that stage exists, its second stage already delivers
   the effect without any layer schedule.
5. **Prompt-level premise isolation — the trivial baseline.**
   Present the premise alone first ("Is the following claim
   true? <premise>"), or instruct "first check whether the
   premise is true, and correct it before doing the task", or
   reorder the prompt so the premise precedes the task. Chen
   et al.'s own control condition *is* this: the model
   "reliably corrects the same claim presented in isolation".
   R7-7's early layers simulate isolation inside one forward
   pass; a two-turn prompt, or a first-pass premise check whose
   verdict is prepended, simulates it across two forward
   passes with no architecture change at all. The mask's entire
   claimed function — premise processed without task
   interference — is what the isolated condition already does,
   and the candidate's test plan never runs this as a kill
   baseline. Any win over the unmasked baseline is therefore
   ambiguous between "the layer schedule works" and "the model
   was shown the premise in isolation", which Chen et al.
   already showed works.
6. **System prompting / instruction to correct false premises**
   — "do not comply with a false premise; correct it first".
   The proposal dismisses prompt tricks by design (the brief
   excludes them as mechanisms), but as a *baseline* for the
   claimed effect it is the honest control: if a prompt
   achieves the same correction-rate rise, the in-model mask
   adds nothing over an instruction, and the experiment has
   shown a prompt effect, not a mechanism effect.

The one signature no baseline can trivially fake — the
crossover (gain largest where task framing is long and the
false claim short; zero gain on isolated false claims) — is
also not actually delivered by the mechanism as specified.
The long-task/short-claim gradient is predicted by *any*
intervention that re-weights attention toward the premise,
including AutoPASTA and DPA, and the zero-gain-on-isolated-
claims prediction is entailed by the control condition, not
by the mask: on an isolated claim there is no task to mask,
so every method scores zero there. And the causal signature
the discovery file offers — "moving the premise clause later
in the prompt should no longer change the correction rate,
because the mask, not the position, decides what early layers
see" — does not follow from the construction: later layers
(see §1) still see position, the premise finder's syntactic
rule is itself position-sensitive (an embedded declarative
clause is harder to find late in a long task framing), and
task tokens' residual-stream identity (§1) still carries
position. A prediction that does not follow from the
construction cannot falsify it.

Two further honest bounds, both visible in the candidate
itself: N is "tuned on a held-out split", so the schedule —
the claimed mechanism — is a hyperparameter fitted to the
test distribution, and a tuned N can absorb the effect of the
finder, the dataset mix, and the model family without
isolating any of them; and the test names Qwen2.5-7B-Instruct
while Chen et al.'s CDS number is on Qwen3.5-9B, so the
candidate's own baseline comparison is not even on the same
model for its headline number, and no CDS number on
Qwen2.5-7B is quoted anywhere in the proposal.

## 4. What is genuinely good — and five mechanism problems that sink it

The diagnosis is correct and well-stated, and it is the most
recent and most precisely mechanised failure in round 7: Chen
et al. (May 2026) localise the failure to early-layer
attention diversion plus middle-layer intent crystallisation,
with numbers (19–90% suppression, four models above 80%) and
a 300-item public set. The test plan is also sound in its
choice of datasets and models — Chen 300, Hwilner 60,
TruthfulQA, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct are
all public, and naming CDS/DPA as baselines is the right
control for the locus claim. Credit where due: the discovery
agent and the factuality-slice agent both named the close
neighbours honestly, claimed no score, and stated the premise-
finder weak point in advance instead of burying it. That
honesty is why it was worth the full review.

It still fails, for five mechanism problems — three are in the
proposal itself, two are in its test:

**(i) The premise finder is unspecified and is the whole
mechanism in disguise.** "A fixed syntactic rule … or a small
learned mask" is a disjunction, not a specification, and the
two disjuncts are different mechanisms with different failure
modes. A syntactic rule fails exactly where the failure lives:
false premises embedded in long task requests are rarely a
clean "embedded declarative clause vs imperative tokens" —
they are hedged ("given that…"), interrogative ("…right?"),
multi-clause, negated, or split across sentences, and the
rule must also *not* select true premises, background facts,
or the task's own content words. A learned mask is a second
trained component whose training data, supervision, and error
rate are never specified — and which, if it works, *is*
AutoPASTA's identification stage (§2b), making the proposal
AutoPASTA plus a hard mask. Either way, a null result is
uninterpretable (was the mask wrong or the finder wrong?) and
a positive result is unattributable (did the mask work, or did
the finder just re-present the premise cleanly?). The same
flaw the R2-4 review found in the rejection signal and the
R2-7 review found in the gate's fallback: a test whose
treatment is unspecified cannot falsify the idea; it can only
test one arbitrary implementation of it.

**(ii) The mask leaks through the residual stream, and the
competition resumes at layer N+1.** An attention mask blocks
query→key reads; it does not block a token's own embedding
from propagating through the residual stream and the FFN at
every layer, and it does not block task tokens (as queries)
from reading the premise in early layers. "Instruction/task
tokens invisible" is therefore true only in the narrow sense
"invisible as keys". The task tokens are present, processing,
and accumulating premise information throughout the premise-
only window, and at layer N+1 they regain full visibility
with most of the network still ahead of them. Chen et al.
locate intent crystallisation at *middle* layers; a mask that
ends before the middle layers merely postpones the race, and
a mask that extends past them starves the task encoding the
model was trained on. There is no value of N for which the
proposal explains why the race is *removed* rather than
*deferred*, and no measurement in the test plan (e.g. attention
mass on the premise at middle layers, or intent-crystallisation
timing) that would show the diversion was eliminated rather
than delayed. The "truth value settled" claim has the same
problem: settling a truth value is a computation that needs
later layers and the model's world knowledge, not only early
attention to the premise tokens — the early layers can encode
the claim, they cannot by themselves judge it.

**(iii) The schedule is a scope parameter, not a principle —
and the same family already occupies the neighbouring loci.**
R2-5 masks per step; R7-7 masks per layer; R7-8 (this same
round, Answer-Masked Justification) masks a span during
generation; Huang et al. mask during encoding; PASTA steers
at selected heads. Within this one brainstorm, the hard-mask-
to-a-selected-span family now appears in rounds 2 and 7 in
three loci (step, layer, generation phase) on three behaviours.
A family that can be re-located at will, with each relocation
presented as a new idea, is a design pattern, not a
fundamental mechanism — and the brief's fundamental test is
precisely that a mechanism must not be a re-location of a
known operation. The R2-5 review's standard (locus change =
port) was set on this family; applying a different standard to
R7-7 because the locus is layers rather than steps would be
special pleading.

**(iv) There is no headroom on the headline claim, and the
kill threshold is set below a named baseline.** CDS posts
+58.2 points; FAITH posts ~20 points; the kill threshold is
+15 points against the *unmasked* baseline. Passing the
threshold would show the mask does *something*, which CDS and
FAITH already show their interventions do, better. The
threshold as written is also disjunctive in the task handoff
("kill unless correction rises ≥15 pp … or clean-control
accuracy drops >3 pp") — read literally, a clean-control drop
would *satisfy* the "unless" clause; read as intended (pass
requires the rise AND no drop), it is a conjunctive bar the
proposal never states as conjunctive, and it still omits the
comparison that matters: beating CDS/DPA, AutoPASTA, and the
prompt-isolation baseline (§6). A test that can pass while
losing to every named baseline is not a test of novelty.

**(v) The clean-control bar is weak and the failure mode is
unmeasured.** Masking task tokens for the first N layers is
not free: on clean controls — multi-sentence tasks, tasks
whose premise *is* the instruction, questions with no clean
premise/task split — the early layers are exactly where the
model builds the task representation, and degrading it should
cost accuracy, fluency, or instruction-following. A 3 pp
allowance on "clean-control accuracy" (itself undefined: which
control set, which metric — TruthfulQA accuracy? Hwilner
clean controls at 73%?) is generous for a method whose
intervention removes the task from a third of the network,
and the plan measures no instruction-following or
multi-turn cost at all. Worse, the finder in (i) will
mis-segment some clean items (a true premise classified as
task, or vice versa), so a clean-control drop confounds mask
cost with finder error — again uninterpretable without the
oracle-finder control the plan does not include.

## 5. Scoring rationale

- **(1) Mechanism novelty — 6/20.** The exact assembly
  (hard mask, premise span, layers 1..N, on the correction-
  suppression behaviour) has no exact published match, which
  earns partial credit above R2-7's 5 — R7-7 genuinely does
  not use a falsity signal or a gate, and the layer dimension
  had not been used as the schedule axis for this behaviour.
  But the operation is PASTA/AutoPASTA's steering hardened to
  a mask, the span selection is AutoPASTA's identification
  pass, the two-phase structure is Ben-Artzy & Schwartz's
  description of existing transformers, and the brief excludes
  combinations. Below R2-5 (7), whose assembly was at least
  fully specified; above R2-7 (5) only because the
  no-signal/no-gate distinction is real, if negative.
- **(2) No prior art — 5/20.** No single paper masks
  instruction tokens in early layers for premise-first
  processing — the honest finding of all fourteen searches.
  But Chen et al. publish two layer-aware interventions on
  the same diagnosis in the source paper, AutoPASTA publishes
  select-then-steer, Huang et al. publish the hard encoding-
  time mask on a named model in the test plan, and FAITH
  publishes an attention intervention on false premises with
  a gain above the kill bar. The gap is the exact
  (mask, premise-span, layer-schedule) triple, which is not a
  novelty gap. Same as R2-5 (5), above R2-9 (2) and R2-8 (2),
  which had exact hits.
- **(3) Cannot be done by a trivial baseline — 4/20.** CDS
  (+58.2 pp), DPA, FAITH (~20 pp), AutoPASTA, prompt-level
  premise isolation (Chen et al.'s own isolated condition),
  and a "check the premise first" system prompt each deliver
  the claimed function on R7-7's own datasets, and the first
  three exceed the 15 pp kill bar outright. The one unique
  signature (the long-task/short-claim crossover) is shared
  with AutoPASTA/DPA and the zero-on-isolated-claims leg is
  entailed by the control condition (§3). Above R2-7 (3),
  because prompt isolation is genuinely trivial and CDS is
  genuinely published, but below R2-5 (5), because R2-5's
  baselines did not include a same-paper intervention posting
  four times its kill bar.
- **(4) Testable on public data — 16/20.** Chen 300-item set,
  Hwilner 60-item HF eval, TruthfulQA, Qwen2.5-7B-Instruct
  and Llama-3.1-8B-Instruct — all public and well specified,
  and CDS/DPA are the right named baselines. Loses 4 points
  because the premise finder and the query/key semantics of
  the mask are unspecified (§4(i)–(ii)), so the test as
  written tests one arbitrary implementation; because N is
  tuned on a held-out split rather than pre-registered; and
  because the CDS headline number is on Qwen3.5-9B while the
  test uses Qwen2.5-7B, so the baseline comparison is not
  matched on the headline model.
- **(5) Falsifiable — 13/20.** The crossover predictions
  (gain largest on long-task/short-claim items; zero on
  isolated claims) are real, sharp, and measurable, and the
  clean-control condition is a genuine guardrail. Loses 7
  points because passing them would not distinguish the mask
  from CDS/DPA/AutoPASTA/prompt isolation (all predict the
  same crossover); because a null is uninterpretable without
  the oracle-finder control (mask failure vs finder failure);
  because the premise-later-position signature does not follow
  from the construction (§3); and because the kill threshold
  was stated disjunctively and below the best named baseline
  (§4(iv)).

**Total: 44/100 — KILL.** Between R2-7 (41) and R2-4 (47);
below R2-5 (52), R2-2 (54), R2-1 (51), R2-3 (50) and C8
(48); above only R2-9 (36) and R2-8 (40). Do not build, do
not reword, do not re-propose the premise-first variant in
another domain: the source paper itself publishes two
layer-aware interventions on the same diagnosis, one of them
posting a 58-point gain; the select-then-steer/mask operation
is published by AutoPASTA and by Huang et al.; the same hard
mask was already killed at R2-5 one locus over; and the
premise finder the mask depends on is a second, unspecified
mechanism. The correction-suppression failure is real; this
mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be:
plain Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct as the
control; **CDS** (Chen et al., arXiv:2605.05957) and **DPA**
(same paper) as the same-diagnosis, layer-aware baselines,
matched on model (CDS re-run on Qwen2.5-7B, not quoted from
Qwen3.5-9B); **FAITH** (Yuan et al., arXiv:2402.19103) as the
same-behaviour attention-intervention baseline; **AutoPASTA**
(Zhang et al., arXiv:2409.10790) with the premise clause as
the key sentences, as the same selector-plus-steering
baseline; **prompt-level premise isolation** (premise
presented alone first, verdict prepended; and "check the
premise first" system prompt) as the trivial baseline; and
**the oracle-premise mask** (gold premise spans, same N) as
the finder-ablation control, so the mask's effect is
separated from the finder's error. All comparisons must use
the *same* premise segmentation for the mask and its
AutoPASTA/prompt references, so the only difference is the
locus, and must be run with N pre-registered, not tuned on
the test split.

Pre-registered conjunctive kill threshold — all six, or KILL:

1. **Correction rate ≥ 3.0 points above the best baseline**
   (CDS/DPA/FAITH/AutoPASTA/prompt isolation, whichever is
   highest) on the Chen 300-item set, on *both* named models
   — the mask must beat the published interventions, not just
   the unmasked model;
2. **≥ 3.0 points above prompt-level premise isolation** on
   the same set — the mask must beat its own honest
   implementation, or it is isolation with extra wiring;
3. **≥ 3.0 points above the AutoPASTA arm using the same
   premise segmentation** — the mask must beat soft steering
   on its own selector, not just the training baseline;
4. **Oracle-premise mask beats learned/rule finder mask by
   ≤ 3.0 points** (finder-error bound) AND the oracle arm
   still passes bars 1–3 — otherwise the win is the finder's,
   not the schedule's;
5. **Clean-control accuracy within ±1.0 point** of the base
   model (Hwilner topic-matched clean controls + TruthfulQA),
   AND instruction-following (IFEval) within ±2.0 points —
   the mask must not buy correction by starving task encoding;
6. **Schedule specificity**: the same mask applied at *all*
   layers, and the same mask applied only in *late* layers,
   must each score ≥ 5.0 points below the layers-1..N arm —
   the gain must come from the layer schedule, not from
   masking per se. Plus the attention-mass check: premise
   attention mass at middle layers must rise toward the
   isolated-condition level, showing the diversion was
   eliminated, not deferred past layer N.

On the published evidence this threshold was unreachable in
principle for bars 1–2: CDS already posts 0% → 58.2%, and
prompt isolation *is* Chen et al.'s control condition, in
which the model "reliably corrects the same claim presented
in isolation". The experiment could only have shown that a
published mask also works when its scope is restricted to
early layers.

## 7. What would change the verdict

Three things, jointly — any one alone is insufficient:

1. **A schedule-specificity demonstration**: with an oracle
   premise finder held fixed, the layers-1..N mask beats
   all-layer masking, late-layer masking, CDS, DPA, and
   AutoPASTA on the Chen set, by a margin outside benchmark
   noise, *and* the middle-layer premise attention mass
   actually recovers to the isolated-condition level. That
   would show the layer dimension, not the span selection,
   does the work — the one claim no prior art in §2 makes.
   (Note this requires the oracle finder; with a rule/learned
   finder the result remains confounded by §4(i).)
2. **A specified, standalone premise finder** that is itself
   a mechanism — e.g. a provably complete syntactic
   characterisation of "premise-bearing clause" with a
   measured segmentation accuracy on the Chen/Hwilner items
   and a failure analysis — so the proposal is one mechanism
   with a specified input, not a mask plus an unspecified
   parser.
3. **A mechanism account of the N+1 boundary**: a stated,
   testable reason why intent crystallisation cannot resume
   once the mask lifts (e.g. a measured change in the
   crystallisation layer, or a proof that task–task
   interaction in early layers is necessary for it), plus a
   residual-stream analysis showing task tokens do not carry
   intent through the premise-only window. Without this, the
   mask is a delay, and a delay is a schedule, not a removal
   of the root cause.

Absent all three, the honest next step for the correction-
suppression problem, on this evidence, is the Chen et al.
direction (CDS/DPA — the interventions the source paper
already validated, with CDS's 58-point gain as the number to
beat) or the AutoPASTA direction (better key-span selection,
enforced by steering), not a hard mask bolted onto a layer
schedule and an unspecified premise finder.

## 8. Where round 7 stands (this review only)

R7-7 is the second round-7 candidate reviewed in this batch
(file naming: top-idea-round7-review-r2.md). It joins the
round-2 pattern: a real, recently mechanised failure, a good
test plan, and a mechanism whose principle is already
published — in this case, in the very paper that documents
the failure. The remaining round-7 top candidates (R7-1, R7-11)
should be judged against the same standard applied here: a
locus change is a port, a selector plus an operator is two
mechanisms, and a kill threshold set below a named baseline's
published gain is not a test of novelty.

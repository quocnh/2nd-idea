# Adversarial review — round 2 candidate: Intermediate-Value Register (R2-6)

Date: 2026-12-01
Agent: reviewer-agent (round 2)
Scope: R2-6 ONLY. Sources reviewed:
`discovery-agent/candidates-round2.md`, section R2-6;
`verification-agent/r2-4-r2-6-r2-7-r2-9-r2-10-quick-triage.md`, section R2-6;
`verification-agent/review-list-round2.md` (scoring rubric and prior reviews);
`reviewer-agent/top-idea-round2-review-r2-4.md`,
`reviewer-agent/top-idea-round2-review-r2-9.md`,
`reviewer-agent/top-idea-round2-review-r2-7.md` (the three most recent
reviews — same rubric, same standard; R2-4 47/100, R2-9 36/100, R2-7
41/100, all KILL).
Prior-art search: web/arXiv, 2026-12-01, thirteen queries — Coconut and
continuous latent reasoning, Khandelwal & Pavlick compositionality gap,
latent-space / continuous-thought reasoning, information-flow bottlenecks
and latent registers/slots, two-hop factual recall architectures, implicit
CoT / iCoT / CODI, register and memory tokens, auxiliary bridge-entity
supervision, Soft Thinking, Kobayashi & Schug's compositional bottleneck,
filler/pause tokens, looped transformers / DiscoLoop / Baton, and Press et
al.'s compositionality gap — plus full-text reads of the Coconut, Baton
and Khandelwal & Pavlick abstracts. This is a real literature search, not
a re-read of the discovery agent's quick check or of the 2026-11-30
triage — both of which, to their credit, named Coconut honestly, claimed
no score, and flagged R2-6 as the weakest of the top group for exactly
this reason. This review agrees with that judgement, and finds the
neighbourhood considerably more crowded than they did: Coconut is not
the only threat. Two 2026 papers build, on R2-6's own two-hop task, a
dedicated channel that carries the intermediate entity between hops —
and one of them posts near-perfect accuracy.

## Verdict: KILL — 40 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 5 |
| 2 | No prior art | 4 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 15 |
| 5 | Falsifiable | 13 |
| **Total** | | **40 / 100** |

Pass requires ≥ 80. This is not close. It ties R2-8 (40) — which was
killed by an exact hit published 24 days before the brainstorm — and
sits between R2-9 (36) and R2-7 (41), below R2-4 (47), C8 (48), R2-3
(50), R2-1 (51), R2-5 (52) and R2-2 (54). Where R2-9 was killed by an
exact hit and R2-4 by an obvious cross-product of two published
ingredients with no exact match, R2-6 is killed a fourth way: its
carrier is published in general form (Coconut), its function is
published on its own task in two near-exact 2026 forms (Baton,
DiscoLoop), and its claimed distinguishing rule — the information-flow
constraint — is published as a bottleneck principle (Kobayashi &
Schug). No single paper states R2-6's exact sentence, and that is the
only thing left standing. On the standard the R2-4, R2-5, R2-9 and
R2-7 reviews set — narrowing and locus changes judged ports, not new
mechanisms; a hard version judged the endpoint of a published soft
version, not a new principle — that sentence is a narrowing, not a
mechanism.

## What R2-6 actually is

When a task composes two functions g(f(x)), the model must write the
intermediate value f(x) into a dedicated latent register — a separate
vector slot, not a text token — and the second function g may read
*only* that register, never the original input x, so composition is
enforced by information flow, not hoped for. Test: two-hop factual
recall tasks from Khandelwal & Pavlick (2025) (e.g. book→author→birth
year) + SCAN compositional splits; Qwen2.5-1.5B, trained from scratch
on two-hop tasks with the register vs standard training.

The claim rests entirely on three words: *forced*, *single-slot* and
*only*. The latent intermediate itself is admitted to be Coconut's
territory; the compositionality gap is admitted to be Khandelwal &
Pavlick's diagnosis. What is claimed as new is the combination of a
dedicated slot for exactly one intermediate with a hard
information-flow rule: g's only input is the register. This review
judges that combination to be Coconut with c = 1 continuous thought,
plus a bottleneck, applied to two-hop recall — a parameter choice and
a task narrowing on a published paradigm, not a new mechanism. The
difference between R2-6 and R2-4 is instructive: R2-4's pairing had no
exact match and still scored 47 because both halves were published
several times over; R2-6's pairing has near-exact matches on its own
task, and scores lower for it.

## 1. It is a combination, not a single fundamental mechanism

The one-sentence mechanism assembles three published ingredients:

1. **A latent intermediate, carried as a continuous vector instead of
   a text token** — the implicit-CoT family (§2a–§2b): Deng et al.
   (2023) first proposed reasoning in continuous hidden states rather
   than text; Coconut (2024) is its canonical form, feeding the last
   hidden state back as the next input embedding; CODI (2025)
   distils CoT into the same continuous space; Soft Thinking (2025)
   carries the intermediate as a probability-weighted mixture of
   token embeddings.
2. **A dedicated channel that carries the intermediate entity between
   the two hops** — the two-hop looped-transformer family (§2c–§2d):
   Baton (Nov 2026) passes the intermediate entity to the second
   loop as a token embedding; DiscoLoop (Jul 2026) carries a discrete
   embedding channel alongside the continuous hidden state across
   loops, specifically so the second hop can consume the bridge
   entity.
3. **An information-flow bottleneck that forces composition by
   restricting what the second stage can see** — the bottleneck
   principle (§2e): Kobayashi & Schug (2024) show compositional
   generalisation becomes possible only when a bottleneck enforces an
   explicit separation between task inference and task execution.

What remains that is arguably new is the conjunction: ingredient 1,
restricted to exactly one slot, carrying exactly f(x), with ingredient
3 applied so that g sees nothing else. The round-2 brief is explicit:
"A combination claim (A+B+C) does not count even if that exact triple
is unpublished." And here the triple is barely unpublished in
substance: Baton is ingredients 1+2 on R2-6's own task with
near-perfect accuracy; DiscoLoop is ingredients 1+2 with the
misalignment diagnosis that motivates the dedicated channel;
Kobayashi & Schug is ingredient 3 with the same stated purpose
("enables compositional generalisation"). The "single-slot" and
"only" qualifiers are restrictions of published quantities, not new
quantities: Coconut already has a hyperparameter c controlling the
number of latent thoughts per language step, so a single-slot Coconut
is Coconut with c = 1; a bottleneck that separates two stages is
Kobayashi & Schug's construction with the stages named f and g.

There is a further dilemma, parallel to the one the R2-4 review found
(inference-time vs trained) and the R2-7 review found (gate vs
filter). As specified, the register is written by the model during a
forward pass over x, and g then reads only the register. There are
only two ways to implement "only": (i) as an attention mask inside a
single forward pass — the second-stage layers may not attend to the
input tokens, only to the register position — in which case the
register is one more token position in the sequence, i.e. a filler /
pause / thinking token whose hidden state carries the intermediate
(Pfau et al. 2024; Goyal et al. 2023), and the "only" is a mask, a
standard primitive the R2-5 review already judged to be an endpoint,
not a principle; or (ii) as two separate forward passes — pass one
computes f(x) and emits the register, pass two takes only the register
as input — in which case the construction is explicit decomposition
with the intermediate hidden rather than written, i.e. implicit CoT
(Deng et al. 2023) with one step, and the "only" is just the fact
that the second pass was given a different input. Either
implementation collapses into a published category. The proposal
cannot have it both ways: it cannot be a new *architectural*
constraint and also be implementable by masking or by splitting the
forward pass.

## 2. Closest prior art (full citations)

### (a) The carrier, in general form — Coconut

Hao, Shibo, Sainbayar Sukhbaatar, DiJia Su, Xian Li, Zhiting Hu,
Jason Weston, and Yuandong Tian. "Training Large Language Models to
Reason in a Continuous Latent Space." arXiv:2412.06769 (Dec 2024),
COLM 2025. "We introduce a new paradigm called Coconut (Chain of
Continuous Thought). Coconut utilizes the last hidden state of the LLM
as a representation of the reasoning state, termed 'continuous
thought.' Instead of decoding this state into words, we feed it back
to the model as the next input embedding directly in the continuous
space." A continuous thought "can encode multiple alternative next
steps, allowing the model to perform a breadth-first search (BFS)
rather than committing prematurely to a single deterministic path as
in CoT." On ProsQA, Coconut reaches 97.0% against 77.5% for explicit
CoT, with ~14 latent steps against ~49 tokens.

This is R2-6's register: a latent vector slot, not a text token,
carrying an intermediate reasoning state, fed back as the next input.
The differences R2-6 offers are that its slot holds exactly one named
intermediate (f(x), not a general reasoning state), that there is one
slot rather than a chain of them, and that g is forbidden from reading
x. None of those is a mechanism difference. A chain of continuous
thoughts with one link is a single-slot Coconut; Coconut's training
curriculum already replaces language steps with c continuous thoughts
per step, so "one slot" is the c = 1 setting of a published
hyperparameter, not a new object. And the "forbidden from reading x"
rule is not part of Coconut only because Coconut never needed it: in
Coconut the continuous thought *is* the model's state after reading
x, so the question of whether the next step may also re-read x does
not arise as a separate constraint — but nothing in Coconut forbids
adding a mask, and a mask is not a mechanism (§4(i)). Note also the
honest bound Coconut itself sets: on GSM8K it scores *below* token
CoT (34.1% vs 42.9%). The latent carrier is not a general improvement
over text; it wins on search-heavy planning (ProsQA) and loses on
math. R2-6's test tasks — two-hop factual recall — are lookup, not
search, so there is no reason from Coconut to expect the carrier to
help there, and every reason to expect the text version to win (§3).

### (b) The function, on R2-6's own task, with a dedicated intermediate channel — Baton

Zhang, Tianyi, and Feiying Chen. "Latent Fact Composition under
Next-Token Training." arXiv:2611.21921 (16 Nov 2026). "We therefore
introduce the Baton family of looped transformers. They pass the
intermediate entity to the second loop as a token embedding. When
trained to predict only the answer, two of its three variants answer
these questions almost perfectly." The paper studies exactly R2-6's
setting — latent two-hop reasoning, "questions whose intermediate
entity appears in no two-hop training example" — and its construction
is exactly R2-6's function: the intermediate entity is computed in
the first loop and handed to the second loop as a dedicated
representation, so the second hop consumes the intermediate rather
than the original input. The differences are the carrier's format (a
token embedding rather than a "separate vector slot" — but a token
embedding *is* a vector in a dedicated slot; the distinction is
terminological, not architectural) and the absence of R2-6's "only"
rule (Baton's second loop presumably still sees the sequence; the
paper's three design conditions, varied one at a time, are about what
makes the handoff succeed). Baton was submitted thirteen days before
the round-2 brainstorm, so it predates R2-6. It also contains the
result most damaging to R2-6's test plan: when Baton is trained on
every token (next-token training, as a real LM is), "its accuracy on
these questions rises and then declines" — the decline arises in the
second hop "while the model still recalls both facts." R2-6's planned
training — a Qwen2.5-1.5B trained from scratch on two-hop tasks —
is next-token training, so Baton predicts the register's benefit will
be transient under exactly the training regime R2-6 names.

### (c) The same function, with the diagnosis that motivates the dedicated channel — DiscoLoop

Fu, Hengyu, et al. "DiscoLoop: Looping Discrete Embeddings and
Continuous Hidden States for Multi-hop Reasoning."
arXiv:2607.00341 (1 Jul 2026), NeurIPS 2026. "We study this challenge
through two-hop reasoning, a representative task where the model must
compose multiple pieces of parametric knowledge within a single
forward pass." The diagnosis: "the first loop often makes the correct
bridge entity nearly perfectly decodable, yet the corresponding hidden
state remains poorly aligned with the bridge token embedding" — bridge
decodable with probability 1.000 after the first loop, cosine
similarity to its embedding only ~0.33. "Surprisingly, an easy
training-free realignment intervention nearly closes the
generalization gap." The construction: "a looping architecture whose
recurrence carries both a discrete embedding channel and a continuous
hidden-state channel. DiscoLoop achieves near-perfect accuracy with
substantially fewer training steps across symbolic and
synthetic-language multi-hop reasoning tasks."

DiscoLoop matters twice. First, it is R2-6's function — a dedicated
channel carrying the bridge entity between hops — on R2-6's task,
published five months before the brainstorm, with near-perfect
accuracy. Second, its diagnosis undercuts R2-6's premise about what
is missing: the intermediate is already *present* after the first
hop (decodable at probability 1.0); what fails is its *format* — the
hidden state is geometrically misaligned with the embedding the
second hop expects. R2-6's register does not address format: a
separate vector slot holding the same misaligned hidden state is the
same state in a different position. DiscoLoop's fix is to re-inject
the *decoded discrete embedding* — i.e. to route the intermediate
through the vocabulary, the very thing R2-6 forbids by making the
register "not a text token." The two proposals point in opposite
directions on the same diagnosis, and DiscoLoop's direction is the
one with the experiment behind it.

### (d) The information-flow constraint, as a published principle — Kobayashi & Schug

Kobayashi, Seijin, Simon Schug, et al. "When can transformers
compositionally generalize in-context?" arXiv:2407.12275 (2024),
ICML 2024 Workshop on Next Generation of Sequence Modeling
Architectures. "Compositional generalization becomes possible only
when introducing a bottleneck that enforces an explicit separation
between task inference and task execution." The vanilla transformer
"is able to correctly infer the task latent variable, and solve
in-distribution tasks," yet "fails to appropriately generalize.
Introducing a bottleneck into the architecture separating task
inference from task execution helps to overcome this failure by
enabling compositional generalization," because it encourages
"the discovery of the modular structure of the underlying task
generative model."

This is R2-6's "enforced by information flow, not hoped for," stated
as a general principle and demonstrated two years ago. R2-6's
instantiation is narrower (the bottleneck separates f from g, rather
than task inference from task execution, and the bottleneck's content
is a named intermediate value rather than a task latent variable),
but the principle — restrict information flow between stages so the
model must discover modular structure — is the same, and the
narrowing is a change of what is bottlenecked, not of the bottleneck.
The same standard the R2-9 review applied (a narrowing judged a
port) applies here, and more decisively than in R2-9's case, because
Kobayashi & Schug's bottleneck is *architectural* and *causal* in
exactly the sense R2-6 claims: it is the bottleneck, not the training
data, that enables the generalisation.

### (e) The diagnosis, and the text fix that already closes the gap — Khandelwal & Pavlick, Press et al.

Khandelwal, Apoorv, and Ellie Pavlick. "How Do Language Models
Compose Functions?" arXiv:2510.01685 (Oct 2025), NeurIPS 2025
workshop. "We first confirm that modern LLMs continue to suffer from
the 'compositionality gap', i.e. their ability to compute both
z = f(x) and y = g(z) does not entail their ability to compute the
composition y = g(f(x)). We then decode residual stream
representations and identify two processing mechanisms: one which
solves tasks *compositionally*, computing f(x) along the way to
g(f(x)), and one which solves them *directly*, without any detectable
signature of the intermediate variable f(x)." This is the diagnosis
R2-6 starts from, and it is also evidence against R2-6's premise
that nothing forces the intermediate to be computed: the
compositional mechanism already exists in frozen models on some
tasks, and which mechanism is employed "is strongly related to"
embedding-space geometry — the idiomatic mechanism dominates "when
tasks are represented by translations from x to g(f(x)) in the
embedding spaces." R2-6's register does not change the embedding
geometry that Khandelwal & Pavlick identify as the determinant; it
adds a slot downstream of it. A mechanism that does not touch the
published determinant of the failure is not a fix for the failure.

Press, Ofir, et al. "Measuring and Narrowing the Compositionality
Gap in Language Models." arXiv:2210.03350 (2022), EMNLP 2023
Findings. The compositionality gap "remains at a roughly constant
40% between different model sizes and training techniques, with no
apparent improvement from scale" — and "elicitive prompting (such as
chain of thought) narrows the compositionality gap by reasoning
explicitly," with self-ask improving further. The text version of
R2-6's intermediate — writing f(x) out before answering — already
narrows the gap, published in 2022. R2-6 must therefore beat text,
not just beat direct answering, and §3 says the published evidence
gives no reason to think the latent version beats the text version
on lookup tasks.

### (f) The rest of the latent-intermediate family — implicit CoT, CODI, Soft Thinking, filler tokens

Deng, Yuntian, et al. "Implicit Chain of Thought Reasoning via
Knowledge Distillation." arXiv:2311.01460 (Nov 2023). "Instead of
explicitly producing the chain of thought reasoning steps, we use
the language model's internal hidden states to perform implicit
reasoning," distilled from an explicit-CoT teacher; on 5×5
multiplication, implicit CoT reaches 96% against 2% for no-CoT. This
is the founding paper of the family R2-6 belongs to: intermediate
computation in hidden states, no text token. R2-6 is one step of
implicit CoT, with the step's content named f(x).

Shen, Zhenyi, et al. "CODI: Compressing Chain-of-Thought into
Continuous Space via Self-Distillation." arXiv:2502.21074 (Feb 2025).
CODI "distills CoT into a continuous space, where a shared model
acts as both teacher and student, jointly learning explicit and
implicit CoT while aligning their hidden activation on the token
generating the final answer," and is "the first implicit CoT method
to match explicit CoT's performance on GSM8k." CODI's aligned hidden
activation *is* a latent register for the reasoning so far, supervised
to match the explicit chain's — the supervised version of what R2-6
leaves unsupervised (§4(ii)).

Zhang, Zhen, et al. "Soft Thinking: Unlocking the Reasoning
Potential of LLMs in Continuous Concept Space."
arXiv:2505.15778 (May 2025), NeurIPS 2025. Soft Thinking replaces
discrete token selection with "concept tokens" formed by a
"probability-weighted mixture of token embeddings," retaining the
distribution over next steps. A single concept token is a latent
register for the next reasoning step, in a different basis. The
family now has four independent carriers for the same object
(hidden-state feedback, distilled hidden activation, embedding
mixture, looped recurrence); R2-6 adds a fifth carrier — a separate
slot — for the same object, on the same task.

Pfau, Jacob, William Merrill, and Samuel R. Bowman. "Let's Think Dot
by Dot: Hidden Computation in Transformer Language Models." COLM
2024. Transformers "can use meaningless filler tokens (e.g.
'......') in place of a chain of thought to solve two hard
algorithmic tasks they could not solve when responding without
intermediate tokens" — because "additional tokens can provide
computational benefits independent of token choice," the filler
tokens' hidden-layer representations "still provide computation
relevant to later tokens." A register position that g may read is a
filler token with a name. Goyal et al. (2023), "Think Before You
Speak" (pause tokens), is the same observation from the other side:
extra positions give extra computation, and the content of those
positions is learned, not specified. Neither paper needs the position
to hold a named intermediate; R2-6's naming of the content is a
supervision claim, not an architectural one, and the proposal names
no supervision (§4(ii)).

For completeness: Ramesh, Rahul, et al. "Compositional Capabilities
of Autoregressive Transformers." ICML 2024, show on synthetic
compositions that "composing functions by generating intermediate
outputs is more effective at generalizing to unseen compositions,
compared to generating no intermediate outputs" — the intermediate
helps, in text. And Zhang, Zili, et al. "Why Knowing Both Hops Is Not
Enough" (arXiv:2608.07261, 2026) propose "a recurrent-style training
strategy, which enables transformers to reuse their reasoning
circuitry across input forms and substantially improves
generalization on out-of-distribution two-hop queries" — a third
2026 two-hop fix, by training rather than by architecture. The
two-hop fix space is occupied from three directions at once:
architecture (Baton, DiscoLoop), training (Zhang et al., LEGIBLE —
Shi, arXiv:2611.01519, Nov 2026, whose read-equivalence loss lifts
bridge accuracy 1.8–2.6× over knowledge-editing baselines by aligning
the bridge hidden state with the model's own reading of the entity),
and prompting (Press et al.). R2-6 would have to beat all three
families on their own task.

## 3. A trivial / established baseline can do the same

Six separate established routes cover R2-6's claimed effects, on its
own named datasets:

1. **Chain-of-thought with the intermediate written in text (Wei et
   al. 2022; Press et al. 2022)** — the proposal's own named
   contrast, and the one that already narrows the gap: write f(x)
   out, then compute g on it. On two-hop factual recall this is
   exactly R2-6's mechanism with the register decoded to a token.
   Ramesh et al. (ICML 2024) confirm generating intermediate outputs
   generalises better to unseen compositions than generating none.
2. **Coconut itself (Hao et al., arXiv:2412.06769)** — the latent
   register, with c = 1 continuous thought, on the same two-hop
   tasks. Any accuracy gain R2-6 could show on two-hop recall,
   Coconut with one latent step shows first, with no new
   architecture and no masking rule.
3. **Baton (Zhang & Chen, arXiv:2611.21921)** — near-perfect
   accuracy on latent two-hop questions whose intermediate appears
   in no two-hop training example, when trained to predict only the
   answer. This is R2-6's headline prediction, already posted, on
   R2-6's task.
4. **DiscoLoop (Fu et al., arXiv:2607.00341)** — near-perfect
   accuracy on symbolic and synthetic-language two-hop tasks, plus a
   training-free intervention that "nearly closes the generalization
   gap" by itself. A single scalar interpolation does R2-6's job
   without any register.
5. **LEGIBLE / read-equivalence training (Shi, arXiv:2611.01519)**
   — 1.8–2.6× the bridge accuracy of the strongest editing baselines
   on MQuAKE two-hop questions, by aligning the bridge hidden state
   with the entity representation the second hop already reads. No
   architecture change; the fix is a loss on the representation
   R2-6 wants to isolate.
6. **Standard SFT on two-hop data (the proposal's own control)** —
   on the controlled synthetic two-hop tasks the literature uses,
   grokked / long-trained transformers already learn implicit
   two-hop composition, and the OOD failure that remains is a
   training-distribution effect, closed without any architecture
   change by position-aligned atomic-fact formatting
   (arXiv:2610.39016, 2026: "closing the observed compositionality
   gap in the controlled setting" with "no modifying the model
   architecture"). R2-6's planned test trains from scratch on
   two-hop tasks — the regime in which the gap is a training
   artefact, not an architectural one.

The one signature no text baseline can trivially fake — the
intermediate being decodable from the register on every correct
answer, with its corruption breaking the answer — is also not
actually a signature of novelty: it is true by construction of *any*
latent-intermediate method, including Coconut and CODI (whose
continuous thoughts are decodable by design), and of Baton and
DiscoLoop (whose bridge entity is decodable at probability 1.0 after
the first loop). Passing it would show the implementation is a latent
method, not that the latent method is new. And the efficiency
signature R2-6 implies — composition without writing the intermediate
in text — is already delivered by Coconut, CODI and implicit CoT,
all of which answer without emitting the intermediate.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: the compositionality gap is
the sharpest failure in the round-2 set, Khandelwal & Pavlick
document it carefully (gap 20–100% per task, barely closing with
scale up to 405B), and the two-mechanism finding (compositional vs
direct) is the right starting point for a fix. The test plan is also
sound in its choice of diagnostic dataset — Khandelwal & Pavlick's
two-hop tasks are exactly the right probe — and the proposal's
distinct prediction (register decodability + corruption breaking the
answer) is a genuine causal signature. Credit where due: the
discovery agent and the triage agent both named Coconut honestly,
claimed no score, and flagged R2-6 as the weakest of the top group
instead of claiming novelty. That honesty is why it was worth the
full review — and the full review finds the neighbourhood more
crowded than the quick check did, because Baton (Nov 2026) and
DiscoLoop (Jul 2026) are two-hop-specific, not general latent
reasoning.

It still fails, for three mechanism problems — two are in the
proposal itself, one is in its test:

**(i) "Only" is vacuous without a bottleneck, and the proposal
specifies none.** The register is a vector in R^d, written by layers
that attended to x. A d-dimensional vector can carry far more than
f(x): it can carry x itself, or a compressed copy of x, or the direct
x→y shortcut, and nothing in the proposal prevents it. The
information-flow constraint is therefore unenforceable as stated:
g "reads only the register" is true of every latent method (the next
step always reads the previous hidden state), and it does not entail
that g reads only f(x). To make "only" mean something, the register
would need a bottleneck — low dimension, a discrete code, a
variational penalty, an auxiliary loss forcing the register to decode
to f(x) and to nothing else — and the proposal names none of these.
Kobayashi & Schug's bottleneck works precisely because the bottleneck
is the mechanism; R2-6 borrows the word "bottleneck" (via
"information flow") without the bottleneck. As specified, the
register is a wide-open channel with a narrow name. This is the same
flaw the R2-4 review found in the negative dot product (the operator
as specified does not do what the sentence claims) and the R2-7
review found in the gate (the wiring is a metaphor, not a diagram).

**(ii) Nothing forces the register to contain f(x) — the supervision
is unspecified, and both ways of supplying it collapse into
published methods.** If the register is supervised to decode to f(x)
(an auxiliary loss, a probe loss, a decoding head), then R2-6 is
intermediate supervision: CoT with the token hidden, i.e. CODI's
aligned hidden activation, or LEGIBLE's read-equivalence loss, with
one step. If the register is *not* supervised, then nothing forces it
to contain f(x) at all: the model is free to put the direct x→y
mapping in the register, and the "forced composition" claim is
unfounded — the model may map x directly to y *through* the
register, which is exactly the idiomatic mechanism Khandelwal &
Pavlick document, relocated by one position. The proposal names no
loss, no decoding head, and no training signal for the register, so
the test as written cannot distinguish "the register holds f(x)" from
"the register holds a shortcut." A test whose independent variable is
unspecified cannot falsify the idea; it can only test one arbitrary
implementation of it — the same flaw the R2-4 review found in the
rejection signal and the R2-9 review found in the mention detector.

**(iii) The planned test changes the setting the diagnosis was made
in, and in the new setting the gap is a training artefact.** Khandelwal
& Pavlick diagnose the gap in *pretrained* models on real factual
tasks (book→author→birth year), where the two hops are stored facts
that may never have co-occurred. R2-6's test trains Qwen2.5-1.5B
*from scratch on two-hop tasks* — a narrow synthetic regime in which
the model is trained on the compositions themselves. In that regime
the literature shows the gap is closed by training distribution alone
(arXiv:2610.39016: position-aligned atomic facts close the gap with
no architecture change), and by grokking / long training, and Baton
shows the benefit is transient under next-token training ("rises and
then declines"). The from-scratch test therefore cannot attribute a
win to the register: a model trained from scratch on two-hop tasks
that learns them has learned the training distribution, not
composition. And the SCAN half of the test is mismatched to the
claim: SCAN's compositional splits are about systematic
generalisation over commands, not about two-hop factual recall, and
SCAN is saturated by methods that generate intermediate outputs in
text. The test has no headroom on either half: on controlled two-hop
tasks Baton and DiscoLoop already post near-perfect accuracy, and on
SCAN text intermediates already generalise.

## 5. Scoring rationale

- **(1) Mechanism novelty — 5/20.** The conjunction (one latent
  slot × one named intermediate × g-reads-only) has no exact
  published match, which earns partial credit above R2-9's 4 and
  R2-8's 4 — both killed by exact hits. But each element is
  published (Coconut's carrier, Baton/DiscoLoop's dedicated
  intermediate channel, Kobayashi & Schug's bottleneck principle),
  "single-slot" is Coconut's c = 1 setting, and "only" is a mask or
  a split forward pass (§1, §4(i)), both standard primitives. The
  brief excludes combinations even when the exact pairing is
  unpublished. Same as R2-7 (5), whose pairing also had no exact
  match and no source paper proposing the use; below R2-4 (7),
  whose pairing was at least a cross-product of two distant
  ingredients rather than three near neighbours on the same task.
- **(2) No prior art — 4/20.** No single paper states "g may read
  only the register" — the honest finding of every search so far.
  But Coconut is the same carrier in general form, Baton is the same
  function on the same task with near-perfect accuracy, DiscoLoop is
  the same function with the diagnosis that motivates it, and
  Kobayashi & Schug is the same constraint as a principle. The gap
  is the exact (single-slot, named-intermediate, only) triple,
  which is not a novelty gap. Below R2-4 (6) and R2-2 (6), above
  R2-9 (2) and R2-8 (2), which had exact hits. Same as R2-7 (4).
- **(3) Cannot be done by a trivial baseline — 3/20.** Text CoT
  already narrows the gap (Press et al. 2022); Coconut with c = 1
  is the same latent method; Baton posts near-perfect accuracy on
  the task; DiscoLoop closes the gap with a training-free scalar
  interpolation; LEGIBLE lifts bridge accuracy 1.8–2.6× with a loss
  alone; position-aligned training data closes the gap with no
  architecture change. The only claimed advantage over text is
  answering without emitting the intermediate, already delivered
  by Coconut, CODI and implicit CoT. Same as R2-9 (3) and R2-8
  (3), below R2-4 (4).
- **(4) Testable on public data — 15/20.** Khandelwal & Pavlick's
  two-hop tasks, SCAN, and Qwen2.5-1.5B are all public and well
  specified. Loses 5 points because the register's construction,
  supervision, dimensionality and masking rule are unspecified
  (§4(i)–(ii)), so the test as written tests one arbitrary
  implementation; because training "from scratch" on two-hop tasks
  changes the setting the diagnosis was made in (§4(iii)); and
  because the SCAN half is mismatched to a two-hop factual-recall
  claim.
- **(5) Falsifiable — 13/20.** The decodability and corruption
  predictions are real and measurable, and "gap shrinks toward
  zero" is a sharp target. Loses 7 points because both signatures
  are shared by Coconut, CODI, Baton and DiscoLoop (passing them
  would not distinguish R2-6 from any of them), because Baton and
  DiscoLoop already post near-perfect accuracy on the controlled
  two-hop tasks so the test has no headroom, and because no kill
  threshold was pre-registered in discovery.

**Total: 40/100 — KILL.** Ties R2-8 (40); below R2-7 (41), R2-4
(47), C8 (48), R2-3 (50), R2-1 (51), R2-5 (52) and R2-2 (54);
above only R2-9 (36). Do not build, do not reword, do not
re-propose the single-slot register in another domain: the carrier
is Coconut, the function on this task is Baton and DiscoLoop, the
constraint is Kobayashi & Schug's bottleneck, and the baselines
already post the predicted results on the named datasets. The
compositionality gap is real; this mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-1.5B fine-tuned text-only (direct answer) as the control;
**chain-of-thought with the intermediate written in text** (Wei et
al. 2022; Press et al., arXiv:2210.03350, self-ask variant) as the
same-function, text-locus baseline; **Coconut with c = 1 continuous
thought** (Hao et al., arXiv:2412.06769) as the same-carrier
baseline; **Baton** (Zhang & Chen, arXiv:2611.21921) and
**DiscoLoop** (Fu et al., arXiv:2607.00341) as the same-function,
dedicated-channel references on the two-hop task; and **LEGIBLE /
read-equivalence training** (Shi, arXiv:2611.01519) as the
loss-only reference. All comparisons must use the *same* training
data and the *same* held-out two-hop split (intermediate entities
unseen in compositional training, per Baton's setting), and the
register variant must be run with its supervision and masking rule
stated in advance, so a win cannot be attributed to hidden
intermediate supervision. The test must be run on Khandelwal &
Pavlick's real factual tasks, not only on from-scratch synthetic
two-hop data.

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **≥ +5.0 points** final accuracy over the best baseline (not
   over direct answering) on the Khandelwal & Pavlick two-hop tasks
   with held-out intermediates — the register must beat text CoT
   *and* Coconut c = 1, not just the direct baseline;
2. **compositionality gap (single-hop accuracy minus composed
   accuracy) ≤ 5.0 points**, while the best baseline's gap is
   ≥ 15.0 points on the same split — so the gap is closed by the
   register, not inherited from an easy test;
3. **register causality: corrupting the register (replacing it with
   another task's register) changes the answer ≥ 80% of the time
   AND corrupting the input tokens after the register is written
   changes the answer ≤ 5% of the time** — the "g reads only the
   register" signature, with both halves required, so the
   information-flow claim is tested rather than asserted;
4. **≥ +3.0 points over Baton** on the same held-out-intermediate
   split — the register must beat the published dedicated-channel
   method, not just text and Coconut.

On the published evidence this threshold was unreachable in
principle for the accuracy bars: Baton already answers these
questions "almost perfectly" when trained to predict only the
answer, DiscoLoop already reaches near-perfect accuracy with a
training-free interpolation, and text CoT already narrows the gap
(Press et al.). The experiment could only have shown that a
published carrier also works when restricted to one slot on a task
two published methods already solve.

## 7. Where round 2 stands

Nine of the ten round-2 candidates are now adversarially reviewed,
all KILL: R2-2 (54), R2-5 (52), R2-1 (51), R2-3 (50), R2-4 (47),
R2-7 (41), R2-8 (40), R2-6 (40), R2-9 (36). The only unreviewed
survivor is R2-10 Intervention-Consistency Training, which the
2026-11-30 triage already judged low priority (counterfactual-
consistency family) and which carries no score. The case for
stopping the brainstorm is now complete on the evidence: the round-2
angle produced well-posed experiments, but the limitations
literature of 2025–2026 — and, in R2-6's case, of 2023–2024
(Coconut's carrier, Deng's implicit CoT, Kobayashi & Schug's
bottleneck) as well as two 2026 papers on R2-6's own task — already
contains the mechanism for each failure it documents.

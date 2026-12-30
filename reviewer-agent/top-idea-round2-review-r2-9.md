# Adversarial review — round 2 candidate: Entity-State Ledger (R2-9)

Date: 2026-12-01
Agent: reviewer-agent (round 2)
Scope: R2-9 ONLY. Sources reviewed:
`discovery-agent/candidates-round2.md`, section R2-9;
`verification-agent/r2-4-r2-6-r2-7-r2-9-r2-10-quick-triage.md`, section R2-9;
`verification-agent/review-list-round2.md` (scoring rubric and prior reviews);
`reviewer-agent/top-idea-round2-review-r2-4.md` (the most recent review — same
rubric, same standard).
Prior-art search: web/arXiv, 2026-12-01, ten queries — Recurrent Entity
Networks / EntNet, dynamic entity representations in language models,
entity state tracking in transformers, ProPara per-entity state tracking,
D-MNEMELM dynamic entity memory, entity memory in transformers 2024–2025,
bAbI saturation, Kim & Schuster entity tracking in LMs, EntNet transformer
adaptations, and per-entity memory slots in LLMs. This is a real literature
search, not a re-read of the discovery agent's quick check or of the
2026-11-30 triage — both of which, to their credit, named the planning
neighbours honestly and claimed no score. The triage found no exact match;
this review finds one, and it is nine years old.

## Verdict: KILL — 36 / 100

| # | Criterion (20 pts each) | Score |
|---|-------------------------|-------|
| 1 | Mechanism novelty | 4 |
| 2 | No prior art | 2 |
| 3 | Cannot be done by a trivial baseline | 3 |
| 4 | Testable on public data | 14 |
| 5 | Falsifiable | 13 |
| **Total** | | **36 / 100** |

Pass requires ≥ 80. This is not close. It is the lowest round-2 score so
far — below R2-8 (40), which was killed by an exact hit published 24 days
before the brainstorm. R2-9 is killed by an exact hit published nine years
before it, on R2-9's own named dataset, plus the transformer-and-narrative
port of that hit published in 2022. Where R2-4 (47) was killed because the
pairing it proposed was the obvious cross-product of two published
ingredients with no exact match found, R2-9 is killed the harder way: the
pairing itself is published, twice over, in the exact domain the proposal
claims as its narrowing.

## What R2-9 actually is

Each entity mentioned in a narrative gets a dedicated state vector in a
small ledger, updated by a learned transition whenever that entity is
mentioned or acted on, and the model reads the ledger — not the raw text —
when asked what an entity currently holds, knows, or is. Test: bAbI
(state-tracking tasks) + synthetic entity-transfer narratives + HotpotQA
entity questions; Qwen2.5-1.5B, trained with the ledger vs a text-only
baseline.

The claim rests entirely on the narrowing: explicit state tracking is
admitted to be crowded in planning (EmbedPlan, STRIPS world models,
MemPlan), and the claim is that per-entity latent vectors for *narrative*
state, read at question time, with no planner, is a new mechanism. This
review judges that narrowing to be a port — and, worse than a port, a port
that has already been made, twice. The same standard the R2-4 review
applied (locus/narrowing changes judged ports, not new mechanisms) is
applied here; R2-9 fails it more decisively than R2-4 did, because
R2-4's pairing had no exact match and R2-9's does.

## 1. It is not a single fundamental mechanism — it is EntNet, re-implemented

The one-sentence mechanism decomposes into three published ingredients,
and the assembly is itself published:

1. **Per-entity memory slots, updated by a learned gate when the entity
   is mentioned** — EntNet (2017, §2a). The ledger's "dedicated state
   vector per entity, updated by a learned transition" is EntNet's memory
   cell: a vector key plus a vector value, updated by a gated recurrent
   processor that fires only for cells concerning entities mentioned in
   the input.
2. **Read the slots at question time, not the raw text** — EntNet's
   output module (2017, §2a), which takes a query vector and the memory
   cells and produces the answer; and Kg-Mrc (2018, §2d), whose MRC
   component conditions on the evolving graph at the current time step.
3. **A transformer backbone carrying the ledger for narratives** —
   D-MNEMELM (ICML 2022, §2b): a pre-trained Transformer-XL augmented
   with a dynamic entity memory, read by cross-attention at every layer,
   updated chunk by chunk as the narrative proceeds.

What remains that is arguably new is the combination "EntNet's ledger +
Qwen2.5-1.5B + a QA read-out instead of a generation read-out." The
round-2 brief is explicit: "A combination claim (A+B+C) does not count
even if that exact triple is unpublished." And here the triple is not
even unpublished in substance: D-MNEMELM is EntNet's ledger inside a
transformer for narratives, and EntNet is the ledger with a QA read-out.
Swapping the read-out's task (generation → QA) and the backbone
(Transformer-XL → Qwen2.5-1.5B) is a change of implementation, not of
mechanism. The "no planner" narrowing, which the proposal offers as its
distinguishing feature against EmbedPlan and the STRIPS world models,
does not distinguish it from EntNet at all — EntNet has no planner
either, and was demonstrated on narratives (Children's Book Test,
single-pass reading) as well as on bAbI.

There is a further dilemma, parallel to the one the R2-4 review found.
As specified, the ledger is updated "whenever that entity is mentioned
or acted on." That presupposes solved entity identification: a mention
detector, a coreference resolver (so that "he" updates John's slot and
not Mary's), a slot-allocation rule (fixed slots or dynamic creation?
what happens when entities exceed slots?), and a rule for what counts
as "acted on." The proposal names none of these. EntNet solved the
allocation problem by key-tying with a parser (one memory cell per
entity, key frozen to the entity's word embedding); EntityNLM required
gold coreference annotation. The hard part of narrative entity tracking
— deciding *which* slot a mention belongs to — is exactly the part the
ledger presupposes and does not supply. The mechanism, as specified, is
a memory with no addressing scheme.

## 2. Closest prior art (full citations)

### (a) The exact mechanism — EntNet

Henaff, Mikael, Jason Weston, Arthur Szlam, Antoine Bordes, and Yann
LeCun. "Tracking the World State with Recurrent Entity Networks."
arXiv:1612.03969 (Dec 2016), ICLR 2017. "We introduce a new model, the
Recurrent Entity Network (EntNet). It is equipped with a dynamic
long-term memory which allows it to maintain and update a representation
of the state of the world as it receives new data." The model "consists
of a fixed number of dynamic memory cells, each containing a vector key
wj and a vector value (or content) hj. Each cell is associated with its
own 'processor', a simple gated recurrent network that may update the
cell value given an input. If each cell learns to represent a concept or
entity in the world, one can imagine a gating mechanism that, based on
the key and content of the memory cells, will only modify the cells that
concern the entities mentioned in the input." The output module takes a
query vector and the memory cells and produces the answer — i.e. the
model reads the ledger, not the raw text, at question time. "The EntNet
sets a new state-of-the-art on the bAbI tasks, and is the first method
to solve all the tasks in the 10k training examples setting" (mean error
0.5%, all 20 tasks solved), and "can generalize past its training
horizon." It was also run on the Children's Book Test, "reading the
story in a single pass" — a narrative, not a planning domain.

Every element of R2-9's one-sentence mechanism is in that paragraph:
dedicated state vector per entity (memory cell value hj), updated by a
learned transition when the entity is mentioned (gated recurrent
processor, key/content-gated), read at question time (query-conditioned
output module), tested on bAbI. The only differences are the backbone
(EntNet's encoder is a bag-of-words / RNN; R2-9 proposes a transformer)
and the date. A backbone swap is not a new mechanism — and §2b shows
the transformer version is published too.

### (b) The transformer-and-narrative port — D-MNEMELM

Papalampidi, Pinelopi, Kris Cao, and Tomás Kociský. "Towards Coherent
and Consistent Use of Entities in Narrative Generation." ICML 2022,
PMLR 162:17278–17294. "We propose augmenting a pre-trained LM with a
dynamic entity memory in an end-to-end manner by using an auxiliary
entity-related loss for guiding the reads and writes to the memory."
Concretely: a pre-trained Transformer-XL augmented with a dynamic entity
memory; "at each model layer, there is a (pre-trained) self-attention
block that considers all previous context, and a new, randomly
initialized cross-attention block for attending to the entity memory";
"the representation of the current chunk is used for updating the
dynamic values of the entity memory"; cross-attention scores are
regularized during training based on gold token-level entity mentions.
The entity memory is "initialized based on the (contextualised)
embedding representations of the prompt tokens." Evaluated on narrative
generation (WikiPlots), where the dynamic memory "significantly
increases entity coherence and consistency" and "helps preserving
entity-related information especially in settings with a limited context
window."

This is R2-9's narrowing — per-entity latent vectors, inside a
transformer, for narratives, read by attention, updated as the narrative
proceeds — published in 2022 at ICML. The differences from R2-9 are the
task (generation rather than QA) and the backbone (Transformer-XL rather
than Qwen2.5-1.5B). Neither is a mechanism difference: the read is
cross-attention over entity slots in both, the write is a learned update
from the current chunk in both, and the entity slots are initialised from
contextualised embeddings in both. The same construction is also
patented: "Dynamic entity representations for sequence generation,"
US12810108B2 (Google, filed Oct 2021) — a system that "maintains the
entity memory data to include a respective representation for each of the
one or more prompt entities" and updates it as generation proceeds.

### (c) The narrative language-model version — EntityNLM

Ji, Yangfeng, Chenhao Tan, Sebastian Martschat, Yejin Choi, and Noah A.
Smith. "Dynamic Entity Representations in Neural Language Models."
arXiv:1708.00781 (Aug 2017), EMNLP 2017. "Understanding a narrative
requires keeping track of its participants over a longterm context… In
this paper, we endow a generative language model with the ability to
build up a dynamic representation of each entity mentioned in the text."
The model "associates with each entity a continuous representation that
is updated by every contextualized mention of the entity, and that in
turn affects the text that follows." This is the narrative motivation
stated in R2-9's own words — "who-has-what and who-knows-what must be
reconstructed from the whole text at question time" — addressed by a
per-entity vector updated on mention, in a language model, in 2017.
EntityNLM's limitation (it needs gold coreference annotation) is also
R2-9's limitation, unnamed: the ledger presupposes the mention-to-entity
mapping it claims to enable.

### (d) The per-entity recurrent tracker, twice more — Kg-Mrc and Gupta & Durrett

Das, Rajarshi, et al. "Building Dynamic Knowledge Graphs from Text
using Machine Reading Comprehension" (Kg-Mrc). arXiv:1810.05682 (2018).
"A neural machine-reading model that constructs dynamic knowledge graphs
from procedural text. It builds these graphs recurrently for each step
of the described procedure, and uses them to track the evolving states
of participant entities." The graphs "are parameterized by real-valued
embeddings for each node that change through time"; the update is a
gated update of the current embeddings with the previous ones, with soft
co-reference over nodes; "our model uses a machine reading comprehension
(MRC) mechanism… which queries for entities and their states at each
time step," and the MRC component "conditions on the evolving graph at
the current time step (this graph captures the instantaneous states of
entities)." Per-entity vectors, gated transition, read at question time
— the same mechanism with a graph framing, state-of-the-art on ProPara
and competitive on Recipes.

Gupta, Aditya, and Greg Durrett. "Tracking Discrete and Continuous
Entity State for Process Understanding." ACL Workshop on Structured
Prediction for NLP, 2019 (arXiv:1904.03518). "The model tracks each
entity recurrently, updating its hidden continuous representation at
each step to contain relevant state information." "For each entity, we
instantiate a sentence-level LSTM to distill continuous state
information from each of that entity's mentions." State-of-the-art on
ProPara QA. A fifth independent locus for the same mechanism.

### (e) The planning neighbours — already occupied, and not needed for the kill

EmbedPlan (arXiv:2602.04557) learns explicit transition dynamics over
frozen embeddings for planning; "From Next Token Prediction to (STRIPS)
World Models" (2025) learns state representations for planning; MemPlan
(arXiv:2610.30379) keeps graph memory for planning. These are the
neighbours the discovery file named, and the proposal's defence against
them is the narrative narrowing. That defence fails on its own terms:
§2a–§2c show the narrative version is published, and §2a shows the
no-planner version is published. The planning family is a third locus
for explicit state tracking, not the one that kills R2-9; EntNet and
D-MNEMELM do that on their own. For completeness, the triage's other
neighbours are different loci and do not bear on the kill: GSW Memory
builds a narrative network as a corpus index/workspace, not an in-model
ledger; "Ledger" for coding agents (Wang et al., arXiv:2608.00808) is a
deterministic runtime layer in text; StateWeaver tracks story-state for
video generation as a multi-agent coordination system.

### (f) The mechanism already exists inside frozen transformers — diagnostic evidence

Bogdan, Paul C., and Jack Lindsey. "Slot Machines: How LLMs Keep Track
of Multiple Entities." arXiv:2604.21139 (Apr 2026, Anthropic). Language
models "maintain several [entity-attribute] binding relationships within
a context" via "current-entity" and "prior-entity" slots encoded in
"separate and largely orthogonal" subspaces of the residual stream, and
factual questions are answered "via attention heads that query the
current-entity slot at the original entity's tokens." Tang, Zilu, et
al. "Do Language Models Track Entities Across State Changes?"
arXiv:2605.30233 (May 2026), ICML 2026. "LMs do not incrementally track
world states across tokens or query-relevant states across layers, but
simply aggregate relevant information in parallel at the last token when
the query becomes evident." These are diagnostics, not mechanisms — but
they cut against R2-9's premise in two ways. First, per-entity slots
already exist inside frozen transformers; the ledger would be adding an
explicit copy of a structure the residual stream already implements.
Second, successful entity tracking in transformers is done by parallel
aggregation at the query token, not by incremental slot updates — so
the ledger's central design choice (incremental updates as the text is
read) is not the strategy that works, and the "reads the ledger, not the
raw text" framing misstates the comparison: attention over ledger slots
at question time *is* aggregation at the query token, over a compressed
copy of the text.

## 3. A trivial / established baseline can do the same

Four separate established routes cover R2-9's claimed effects, on its
own named datasets:

1. **EntNet itself (Henaff et al., 2017)** — the mechanism, on bAbI:
   all 20 tasks solved, 0.5% mean error, generalisation past the
   training horizon. R2-9's planned bAbI test cannot distinguish the
   ledger from its own prior art, because the prior art already posts
   the predicted result on that dataset.
2. **Text-only fine-tuning (Kim & Schuster, ACL 2023).** Kim, Najoung,
   and Sebastian Schuster. "Entity Tracking in Language Models."
   arXiv:2305.02363. A fine-tuned T5 "can often perform non-trivial
   entity tracking" on state-change tasks, "even when evaluated on a
   different set of entities from training or longer operation
   sequences." The text-only baseline R2-9 names already learns entity
   tracking, including length generalisation — the flat-accuracy curve
   R2-9 predicts is a property of fine-tuning, not of the ledger.
3. **A frozen LM plus an external register (Nov 2026).** "Learning to
   Read Events for Exact State Tracking with Frozen Language Models."
   arXiv:2611.25211 (18 Nov 2026). "We train a selector on a frozen
   language model to read each transition… An external integer register
   composes them in order." A frozen 0.8B model with a trained selector
   "read every event in 299 of 299 windows of 43,687 events each," and
   "on 1,000-event room-swap documents… all seven models tested both
   ways at this length solved all five with extraction and the
   register." Exact state tracking, at 1,000-event scale, with no
   architecture change and no in-model ledger — the ledger's job, done
   by extraction plus a register. This is the most damaging baseline
   for R2-9's purpose: it shows the function is already delivered by a
   strictly simpler construction, and it post-dates the brainstorm by
   eleven days.
4. **Scratchpad state tracking.** Writing the updated entity states in
   text as the narrative proceeds (a running "who has what" list) is
   the text version of the ledger, and it is what the Kim & Schuster
   fine-tuned models effectively learn to do internally. It also has
   the property the ledger lacks: the original sentences remain
   available for re-reading, so one wrong update does not poison all
   later answers. A ledger update, once written, is the only record —
   an error compounds with no recovery, while text attention can
   re-attend to the source sentence.

The one signature no text baseline can trivially fake — corrupting a
single ledger entry changing only that entity's answers — is also not
actually a signature of novelty: it is true by construction of *any*
slot model, including EntNet (2017) and D-MNEMELM (2022). Passing it
would show the implementation is a slot model, not that the slot model
is new. And the efficiency/flatness signature is answered by (1) and
(2): EntNet already demonstrated flatness past the training horizon,
and fine-tuned text models already generalise to longer operation
sequences.

## 4. What is genuinely good — and three mechanism problems that sink it

The diagnosis is correct and well-stated: in a long narrative,
who-has-what must be reconstructed at question time, models confuse
entities and answer from the most recent mention rather than the current
state, and state tracking is the failure behind narrative and multi-hop
errors. The test plan is also sound in its choice of model —
Qwen2.5-1.5B is public and the right size for a from-scratch ledger
experiment. Credit where due: the discovery agent and the triage agent
both named the planning neighbours honestly instead of claiming
novelty, and R2-9 was worth the full review precisely because the
triage found no exact match. The triage's search was honest; it was
also too narrow — it searched the planning and agent-memory neighbours
and did not search the 2017 entity-network literature, where the exact
mechanism lives.

It still fails, for three mechanism problems no search was needed to
find — two are in the proposal itself, one is in its test:

**(i) The test has no headroom on its headline dataset.** bAbI is
saturated. EntNet solved all 20 tasks in 2017; end-to-end memory
networks reached 100% on the bAbI dialog tasks the same year. A
text-only Qwen2.5-1.5B fine-tuned on bAbI would be expected to solve it
too — the Kim & Schuster result shows fine-tuned text models learn
entity tracking, and bAbI's state-tracking tasks (single supporting
fact, two supporting facts, three supporting facts, lists/sets, etc.)
are the easiest instances of the problem. The "flat accuracy as
entities and transfers grow" prediction therefore cannot be tested on
bAbI: both the ledger and the baseline sit at ceiling. The synthetic
transfer narratives are the only slice with headroom, and they are
unspecified (how many entities, how many transfers, what counts as a
transfer, held-out entity names or not?). A test whose only
discriminating slice is unspecified cannot falsify the idea.

**(ii) The ledger presupposes the hard part.** "Updated whenever that
entity is mentioned or acted on" requires a mention detector, a
coreference resolver, and a slot-allocation rule — none named. In real
narratives, the failure is not maintaining a vector once the entity is
identified; it is deciding that "he," "the merchant," and "John" are
the same slot, and that "the apple" in sentence 12 is the apple given
away in sentence 4. EntNet avoided this with parser-based key-tying;
EntityNLM required gold coreference labels; D-MNEMELM regularised its
reads/writes with gold token-level entity mentions. Every published
ledger leans on an external entity-linking signal. R2-9 names no such
signal, so the comparison its test plans — ledger vs text-only — is
confounded: any win could come from the (unspecified) entity-linking
machinery rather than from the ledger, and any loss could come from
its absence. The independent variable is unspecified, exactly the flaw
the R2-4 review found in the rejection signal there.

**(iii) A wrong update is unrecoverable, and the proposal has no
correction mechanism.** The ledger is the model's only memory of the
world; the text is "only the log of updates to it." But if an update is
wrong — a transfer misattributed to the wrong entity, a state
overwritten by a distractor mention — there is no way back: the
original sentence is not re-read, and later updates build on the
corrupted slot. Text attention, by contrast, can re-attend to the
source sentence at question time and recover. The proposal's own
corruption signature cuts both ways: it proves the ledger is causal,
and it proves the ledger is fragile. No mechanism in the proposal
detects or repairs a bad update, and the predicted flatness curve
depends on update accuracy compounding perfectly over dozens of
transfers — the same compounding the proposal criticises in text
attention, now moved inside the ledger where it cannot be inspected.

## 5. Scoring rationale

- **(1) Mechanism novelty — 4/20.** The mechanism as specified *is*
  EntNet (2017) with a transformer encoder, and the transformer version
  for narratives *is* D-MNEMELM (2022). The only deltas are the backbone
  (Transformer-XL → Qwen2.5-1.5B) and the read-out's task (generation →
  QA). Same band as R2-8 (4), which was also killed by an exact hit;
  below R2-4 (7), whose pairing had no exact match. The brief excludes
  combinations even when the exact pairing is unpublished; here the
  pairing is published.
- **(2) No prior art — 2/20.** An exact hit (EntNet, 2017, on the
  proposal's own named dataset, bAbI) plus the transformer-narrative
  port (D-MNEMELM, 2022, plus a Google patent) plus three further
  independent loci (EntityNLM 2017, Kg-Mrc 2018, Gupta & Durrett 2019).
  Same as R2-8 (2), which had one exact hit and three near-exact hits.
  The gap is nothing: there is no element of the mechanism — per-entity
  vector, gated update on mention, query-time read, narrative domain,
  transformer backbone — that is not in the cited literature.
- **(3) Cannot be done by a trivial baseline — 3/20.** EntNet already
  posts the predicted bAbI result; fine-tuned text-only T5 already
  learns entity tracking with length generalisation (Kim & Schuster
  2023); a frozen LM plus an external register already solves exact
  state tracking at 1,000-event scale (arXiv:2611.25211, Nov 2026);
  scratchpad state tracking keeps the recoverability the ledger lacks.
  Same as R2-8 (3), below R2-4 (4).
- **(4) Testable on public data — 14/20.** bAbI, HotpotQA and
  Qwen2.5-1.5B are all public and well specified. Loses 6 points:
  bAbI is saturated so the headline test has no headroom (§4(i));
  HotpotQA entity questions are multi-hop retrieval, not state
  maintenance over transfers, so the ledger has no principled advantage
  there and the slice is mismatched to the claim; and the
  mention/coreference/slot-allocation machinery is unspecified (§4(ii)),
  so the test as written tests one arbitrary implementation.
- **(5) Falsifiable — 13/20.** The flatness prediction and the
  corruption-locality prediction are real and measurable. Loses 7
  points: both predictions are already EntNet's published results, so
  passing them would not distinguish R2-9 from EntNet; corruption
  locality is true by construction of any slot model; the only
  discriminating slice (synthetic transfers) is unspecified; and no
  kill threshold was pre-registered in discovery.

**Total: 36/100 — KILL.** The lowest round-2 score so far, below R2-8
(40), R2-4 (47), C8 (48), R2-3 (50), R2-1 (51), R2-5 (52) and R2-2
(54). Do not build, do not reword, do not re-propose the per-entity
ledger in another domain: the mechanism is published in 2017 on the
proposal's own dataset, its transformer-and-narrative port is published
in 2022, and the function is already delivered by a frozen LM plus an
external register. The entity state-tracking failure is real; this
mechanism is not new.

## 6. Exact baseline and kill threshold (for the record)

Had this been built, the required comparison set would be: plain
Qwen2.5-1.5B fine-tuned text-only as the control (Kim & Schuster style);
**scratchpad state tracking** (the model writes a running who-has-what
list in text) as the same-function, different-locus baseline; **a frozen
LM plus an external register** (arXiv:2611.25211 method) as the trivial
exact-tracking reference; **EntNet re-implemented** as the
same-mechanism reference; and **D-MNEMELM-style dynamic entity memory**
as the published transformer-ledger reference. All comparisons must use
the *same* entity-mention annotations for the ledger and its
mention-regularised variants, so a win cannot be attributed to hidden
entity-linking machinery, and must be run on the synthetic transfer
slice, not on bAbI (saturated).

Pre-registered conjunctive kill threshold — all four, or KILL:

1. **≥ +5.0 points** final accuracy over the best baseline (not over
   plain text-only) on the synthetic entity-transfer slice with ≥ 8
   entities, ≥ 20 transfers, and held-out entity names;
2. **flatness: accuracy drop from short (≤ 5 transfers) to long
   (≥ 20 transfers) ≤ 5.0 points**, while the best baseline drops
   ≥ 15.0 points on the same split — so flatness is demonstrated,
   not inherited from an easy test;
3. **corruption locality: corrupting one ledger entry changes answers
   about other entities ≤ 1% of the time AND changes the target
   entity's answer ≥ 80% of the time** — the causal signature, with
   both halves required;
4. **≥ +3.0 points over the frozen-LM + external-register baseline**
   on the same transfer slice — the ledger must beat the trivial
   external register, not just text.

On the published evidence this threshold was unreachable in principle
for the accuracy bars: EntNet already solves bAbI and generalises past
its training horizon, fine-tuned text models already generalise to
longer operation sequences, and the external-register method already
solves exact tracking at 1,000-event scale. The experiment could only
have shown that a 2017 mechanism also works when carried by a 2025
backbone.

## 7. Where round 2 stands

Seven of the ten round-2 candidates are now adversarially reviewed,
all KILL: R2-2 (54), R2-5 (52), R2-1 (51), R2-3 (50), R2-4 (47), R2-8
(40), R2-9 (36). The two triage survivors — R2-4 and R2-9, the only
ones the 2026-11-30 quick triage judged worth a full review — are now
both killed, R2-9 by the strongest prior-art hit in the round. The
remaining unreviewed survivors are R2-6, R2-7 and R2-10, which the
triage already judged low priority (Coconut; thinnest distinction;
counterfactual-consistency family) and which carry no score. The case
for stopping the brainstorm is now complete on the evidence: the
round-2 angle produced well-posed experiments, but the limitations
literature of 2025–2026 — and, in R2-9's case, of 2017 — already
contains the mechanism for each failure it documents.

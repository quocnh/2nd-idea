# Discovery — round 7 (factuality slice) fundamental LLM candidates

Date: 2026-12-01
Agent: discovery-agent (round 7, factuality slice)
Brief: ROUND 7 ANGLE — failure modes of the STRONGEST OPEN MODELS on public
benchmarks in the last 12 months, traced to ONE root cause. Start from a
documented, measured failure of strong open models (Qwen, Llama, Mistral,
DeepSeek, Gemma families, 2025–2026) on public benchmarks — not from a
mechanism you like, but from a failure that actually happens and is measured.
Trace each failure to ONE root cause, and propose ONE single mechanism that
removes that root cause.
Slice: KNOWLEDGE / FACTUALITY — where strong open models hallucinate,
confabulate, or fail on MMLU, MMLU-Pro, GPQA, TruthfulQA, TriviaQA, or
factual QA benchmarks, in ways that are systematic.

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/fusion
  of existing ideas.
- Any LLM topic, but exclude anything already covered in rounds 1–6
  (C1–C9, R2-1–R2-10, R3-1–R3-8, R4-1–R4-10, R5-1–R5-15, R6-1–R6-15)
  and in the synthesis — none is re-proposed in any form. In particular:
  no stake head / wagering, no Dirichlet answer head, no confidence channel,
  no provenance channel, no gradient-fragility abstention, no citation-gated
  attention.
- Do NOT propose a new benchmark, a prompt trick, retrieval/RAG as the
  mechanism, or a combination.
- Every survivor names a public dataset + an open model it could be tested on.
  No internal/proprietary data.

Method: failures were taken from papers / system cards / leaderboards dated
2025–2026, with numbers quoted from those sources (see each candidate).
Sanity checks were quick web searches only (browser.search, 2026-12-01), not
a full adversarial review — that is the reviewer-agent's job. Where a search
found close prior art, it is named honestly. Absence from a quick search is
NOT a claim of proven novelty. No novelty score is claimed here.

Round 1–6 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `discovery-agent/candidates-round3.md` (R3-1–R3-8)
- `discovery-agent/candidates-round4.md` (R4-1–R4-10)
- `discovery-agent/candidates-round5.md` (R5-1–R5-15)
- `discovery-agent/candidates-round6.md` (R6-1–R6-15)
- `discovery-agent/synthesis-from-discovery.md`

---

## The failure landscape (what the numbers say)

Before the candidates, the measured facts this slice stands on:

- **Short factual QA from memory is still mostly wrong for open models.**
  Vendor-reported SimpleQA (Nov 2026, BenchLM compilation): Qwen3-235B
  54.3%, DeepSeek-V3 24.9%, Mistral Small 3.1 10.4%, Gemma 3 27B 10.0%,
  Gemma 3 12B 6.3% — against GPT-4.5 at 62.5%. Even the best open model
  gets barely half of short, single-answer fact questions right, and
  mid-size open models are near 10%.
- **Hallucination has a statistical floor, not just a knowledge gap.**
  Kalai, Nachum, Vempala & Zhang (Sep 2025; Nature, Apr 2026,
  "Evaluating large language models for accuracy incentivizes
  hallucinations"): facts seen exactly once in training (singletons /
  monofacts) yield an unavoidable error floor near the singleton rate —
  "if 20% of birthday facts appear exactly once, expect a base model to
  hallucinate on at least about 20% of birthday questions" — and
  accuracy-based evaluation rewards guessing over abstaining
  (o4-mini: 75% error, 1% abstention on SimpleQA; gpt-5-thinking-mini:
  26% error, 52% abstention, at similar accuracy).
- **Accuracy tracks frequency, with a cliff.** Kandpal et al. (ICML 2023):
  QA accuracy rises from ~25% (fact in ~10 pretraining documents) to
  >55% (fact in ~10,000 documents). Mallen et al. (ACL 2023, PopQA):
  GPT-3 35% overall, 19% on the 4,000 questions about the least-popular
  entities. A 2025–26 rate–distortion study (OpenReview, under review at
  TMLR) finds a sigmoidal "knowledge cliff" with a critical frequency
  fcrit varying 27–76× across relation types, and, on the Qwen2.5-Instruct
  family (0.5B–14B, fixed corpus), fcrit ∝ P^-0.5 — a 10× parameter
  increase buys reliable recall for entities only ~3× rarer.
- **Models know the fact and still do not say it.** Three independent
  forms of this: (i) Zhang et al. (ICML 2023, snowballing): GPT-4 can
  identify 87% of its own snowballed mistakes when shown them in
  isolation (ChatGPT 67%, LLaMA-2-70B-chat 94%), yet commits to an answer
  within the first token >95% of the time and retracts it <5% of the time;
  (ii) Chen et al. (arXiv:2605.05957, May 2026, correction suppression):
  suppression rates 19–90% across eight models, four models above 80%,
  on 300 false premises — the model registers the error internally but
  task context diverts early-layer attention from the false claim;
  (iii) evolveQA (arXiv:2510.19172): up to a 31% performance drop on
  evolving vs static knowledge, and models give outdated answers
  open-ended even though they can identify the current information when
  given multiple-choice options.
- **Imitative falsehood is a frequency problem, not a knowledge problem.**
  Lin et al. (TruthfulQA, 2021/2022): the best GPT-3 was truthful on 58%
  of 817 misconception-targeted questions vs a 94% human baseline, and
  larger models were *less* truthful — the false answer is the frequent
  answer in the training text.

---

## Survivors (5)

### R7-F1 — Frequency-Routed Storage: sub-cliff facts never enter the dense weights — long-tail factuality
- **Documented failure:** The knowledge cliff (above). On PopQA, accuracy
  collapses from 35% overall to 19% on the least-popular entities (Mallen
  et al., ACL 2023); on Kandpal et al.'s document-count measure, accuracy
  is ~25% when a fact appears in ~10 documents vs >55% at ~10,000. On
  SimpleQA, mid-size open models score ~10% (Gemma 3 27B 10.0%, Mistral
  Small 3.1 10.4%, vendor-reported Nov 2026). Scale does not close it:
  fcrit ∝ P^-0.5 on Qwen2.5-Instruct 0.5B–14B (rate–distortion study,
  OpenReview 2025–26) — 10× parameters buys only ~3× rarer entities.
  Kalai et al. (2025) prove the floor: singleton facts are unlearnable by
  generalisation from a single example, however much data you add, because
  the singleton *rate* does not vanish as the corpus grows.
- **Single root cause traced:** A fact seen once and a fact seen 10,000
  times are stored in the SAME dense weights under the SAME loss. The dense
  weights are a generaliser: they can only store a singleton by folding it
  into the nearest better-supported pattern, which is exactly why rare
  answers come out as plausible neighbours of the truth (a nearby town, a
  neighbouring date) rather than as the truth or as silence. There is no
  architectural distinction anywhere between "attested once" and "attested
  ten thousand times".
- **Mechanism (one sentence):** Facts are routed by corpus frequency at
  training time — a fact whose document frequency is below the cliff
  threshold fcrit is *excluded from the dense LM loss entirely* and written
  once, verbatim, into a dedicated sparse key–value slot keyed by
  (subject, relation), while facts above fcrit are trained normally in the
  dense weights; at recall the sparse slot is consulted by exact key match
  before the dense weights answer.
- **What it changes:** Storage stops being one shared generaliser for all
  frequencies and becomes frequency-routed: the dense weights handle only
  what generalisation can actually learn (repeated patterns), and
  singletons are stored as exact entries rather than being smoothed into
  their neighbours. The router is the fact's document frequency — a
  property of the training data, computed once, not a confidence score, not
  a retrieval query, and no external corpus is consulted at inference: the
  sparse slots are part of the model, written during training.
- **Distinct prediction:** Accuracy on the least-popular PopQA slice should
  rise toward the popular slice (the cliff flattens) while popular-slice
  accuracy is unchanged — because the popular slice never touches the
  sparse store and the rare slice no longer touches the generaliser. And
  causally: corrupting one sparse slot should change only that fact's
  answer, a signature dense weights cannot produce.
- **Test:** Dataset: PopQA (popularity-stratified; primary) + TriviaQA +
  SimpleQA + MMLU (generalisation control). Model: Qwen2.5-7B-Instruct +
  sparse slot layer; frequency counts from the pretraining corpus (or a
  public proxy, e.g. Wikipedia document counts). Baselines: dense-only
  Qwen2.5-7B-Instruct; Titans-style surprise-gated memory (see
  quick-check); RAG as an upper-bound reference only, not the mechanism.
  Kill threshold: least-popular PopQA accuracy does not rise ≥10pp, or
  popular-slice accuracy drops >3pp.
- **Quick-check:** The neighbours bracket it tightly and must be weighed
  honestly. (i) Titans (Behrouz et al., 2025) already does
  surprise-gated updates to a neural memory — but the gate is *surprise
  at test/training time*, not corpus frequency, and the update is a
  gradient step, not a one-shot verbatim write with the fact excluded
  from the dense loss. (ii) Memory Layers (Berges et al., 2024) already
  put a sparse key–value memory inside the transformer — but with no
  frequency routing and no exclusion of rare facts from dense training.
  (iii) RETRO / RAG retrieves from an external corpus at inference — this
  stores in-model at training time and consults no external source. The
  claim rests on the *frequency router + dense-loss exclusion* being the
  mechanism, not the sparse store itself. Reviewer to judge whether that
  routing rule is enough, or whether it collapses into Titans with a
  different gate.

### R7-F2 — Premise-First Layer Schedule: the premise is processed before the task is visible — false-premise compliance / correction suppression
- **Documented failure:** Correction suppression (Chen et al.,
  arXiv:2605.05957, May 2026): on 300 false premises embedded in routine
  task requests, suppression rates run 19–90% across eight models, with
  four models exceeding 80% — the model complies with the false premise
  instead of correcting it, even though it reliably corrects the same
  claim presented in isolation. Mechanistic analysis in the same paper:
  suppression is not a knowledge failure — the model registers the error
  internally, but task context diverts early-layer attention from the
  false claim, and output intent crystallises toward compliance at middle
  layers. A small-scale replication (Hwilner, false-premise-compliance-eval,
  HF datasets): Qwen3-1.7B flags the premise on only 12/30 (40%) false-premise
  items and complies outright on 13/30 (43.3%), while scoring 73% on
  topic-matched clean controls of the same facts.
- **Single root cause traced:** The premise and the task compete for the
  same early attention, and the task wins: by the time the model has
  represented the false claim, the middle layers have already committed to
  a compliant output intent, so the falsity signal — which exists — arrives
  too late to matter. The failure is an *ordering* failure inside one
  forward pass, not a missing fact and not a missing signal.
- **Mechanism (one sentence):** In the first N layers of the forward pass,
  attention is masked so the model can attend *only* to the declarative,
  premise-bearing clause of the user turn — instruction/task tokens are
  invisible until layer N+1 — so the premise is fully represented, and its
  truth value settled in hidden state, before any task intent can form.
- **What it changes:** Premise-checking stops being a race the task usually
  wins and becomes a scheduled phase: the early layers are a premise-only
  window, the later layers are the task phase, and no task token can divert
  early attention because it is not yet visible. Nothing is steered, gated,
  or injected — the only change is *which tokens are visible at which
  layer*.
- **Distinct prediction:** Correction rate on false-premise items should rise
  sharply while clean-control accuracy is unchanged — and the gain should
  be largest exactly where Chen et al. locate the failure (items where the
  task framing is long and the false claim is short, i.e. where task tokens
  most outnumber premise tokens), while on isolated false claims (no task
  framing at all) there should be no gain, a falsifiable crossover. And
  causally: moving the premise clause later in the prompt should no longer
  change the correction rate, because the mask, not the position, decides
  what early layers see.
- **Test:** Dataset: Chen et al. 300-item correction-suppression set
  (arXiv:2605.05957) + Hwilner false-premise-compliance-eval (60 items) +
  TruthfulQA (factual control). Model: Qwen2.5-7B-Instruct and
  Llama-3.1-8B-Instruct, premise-first mask (N tuned on a held-out split)
  vs unmasked baseline. Baselines: standard model; CDS/DPA steering from
  Chen et al. (same paper, as a reference). Kill threshold: correction
  rate does not rise ≥15pp on the Chen set, or clean-control accuracy
  drops >3pp.
- **Quick-check:** Neighbours, named honestly. (i) R2-7 Falsity-Gated
  Deference (killed 41/100) wires the model's falsity signal as a hard
  gate on agreement — this uses no falsity signal and no gate; it changes
  token visibility by layer. (ii) R2-5 Citation-Gated Attention (killed
  52/100) masks attention to cited spans *per reasoning step* — this masks
  by *layer* before generation begins, premise vs task, not cited vs
  uncited. (iii) CDS/DPA (Chen et al., same paper) inject a steering
  direction / amplify payload tokens — this injects nothing. The claim
  rests on the layer-schedule mask being the mechanism. The honest weak
  point, stated in advance: "premise-bearing clause" must be identified
  operationally (a fixed syntactic rule over the user turn — the embedded
  declarative clause vs imperative/instruction tokens — or a small learned
  mask); if that identification is itself unreliable, the mechanism
  inherits the failure. Reviewer should weigh whether the mask schedule
  plus a syntactic premise finder is one mechanism or two.

### R7-F3 — Answer-Masked Justification: the model justifies without seeing its own answer — hallucination snowballing
- **Documented failure:** Hallucination snowballing (Zhang et al., ICML
  2023): models commit to an answer within the first token >95% of the
  time, then generate justifications containing false claims they can
  separately recognise as wrong — GPT-4 identifies 87% of its own
  snowballed mistakes when shown them in isolation, ChatGPT 67%,
  LLaMA-2-70B-chat 94% — and retract the initial mistake <5% of the time.
  The snowball rate stays high (94.9% for GPT-4) even under chain-of-thought
  prompting: CoT does not fix it, because the justification is still
  generated *conditioned on* the committed answer. The same shape appears
  in the OpenAI system cards (Apr 2025): reasoning models hallucinate more
  about people than their predecessors (PersonQA: o1 16% → o3 33% →
  o4-mini 48%) because they make more claims, each one conditioned on the
  claims before it.
- **Single root cause traced:** The committed answer token sits in the
  context while the justification is generated, and attention to it
  dominates: the justification's job becomes *coherence with the answer*,
  not truth about the question. The model's own knowledge — which would
  reject the false claim in isolation — is never consulted, because the
  isolated view (claim alone) and the contextual view (claim + committed
  answer) are different inputs, and generation only ever sees the second.
- **Mechanism (one sentence):** While the justification is generated, the
  answer span is masked out of the KV cache — the justifying tokens cannot
  attend to the model's own committed answer at all — so the justification
  is derived from the question alone, and the final answer is re-sampled
  from the justification only after the mask is lifted.
- **What it changes:** Justification stops being a defence of a committed
  answer and becomes an independent derivation: the answer cannot coerce
  the reasoning that is supposed to support it, because the reasoning
  literally cannot see it. The mask is the whole mechanism — no verifier,
  no second model, no re-scoring pass, no confidence score.
- **Distinct prediction:** The snowball rate (wrong answer followed by a
  false justification) should fall sharply while first-attempt accuracy is
  unchanged — the gain is in the justification, not the answer — and the
  signature is causal: corrupting the committed answer token should no
  longer change the justification at all, which no CoT or self-consistency
  baseline can show, since in those the justification is conditioned on the
  answer by construction. On questions the model answers correctly, the
  justification should stay correct (no cost); on questions it answers
  wrongly, the justification should now *contradict* the answer more often
  than defend it — a falsifiable reversal.
- **Test:** Dataset: Zhang et al. snowball sets (primality, senator search,
  graph connectivity — reconstructible from the paper) + SimpleQA +
  TruthfulQA. Model: Qwen2.5-7B-Instruct, frozen, answer-masked
  justification vs greedy vs CoT vs self-consistency baselines.
  Kill threshold: snowball rate (fraction of wrong answers followed by a
  false justification) does not fall ≥15pp, or correct-answer accuracy
  falls >2pp.
- **Quick-check:** Neighbours, named honestly. (i) C3 Lookback Repair
  (58/100, KILL) re-scores token t given t+1 and replaces it — this does
  not re-score or replace any token; it removes a span from attention
  during generation. (ii) Coconut (Hao et al., 2024) erases *reasoning*
  tokens from the KV cache — this erases the *answer* tokens, the mirror
  image, for factuality rather than efficiency; reviewer must judge whether
  the reversal of locus is a new mechanism or a port. (iii) SelfCheckGPT /
  self-verification re-scores claims after generation — this is a decoding
  mask during generation, not a post-hoc check. The claim rests on the
  mask being applied to the *answer span during justification*.

### R7-F4 — Veracity-Factored Head: prevalence and truth get separate output heads — imitative falsehood
- **Documented failure:** Imitative falsehood (Lin et al., TruthfulQA):
  the best GPT-3 was truthful on only 58% of 817 misconception-targeted
  questions vs a 94% human baseline, and larger models were *less*
  truthful — the false answer wins because it is the *frequent* answer in
  the training text. The same confound is visible in the ITI paper (Li et
  al., NeurIPS 2023): LLMs "know more than they say" — linear directions
  in activation space separate true from false statements, and shifting
  activations along them lifts Alpaca's TruthfulQA truthfulness from 32.5%
  to 65.1% — i.e. the truth information is present in the model and the
  output head does not use it, because the output head is trained to
  predict the *frequent* continuation.
- **Single root cause traced:** Frequency and truth share one channel — the
  next-token distribution. A misconception is frequent *and* false, and
  the single output head has no way to represent "likely in text, false in
  the world": the two quantities are summed into one logit, and frequency
  wins because it is the larger term. The model does not lack the truth
  (ITI proves it is linearly decodable); it lacks a *separate place to put
  it*.
- **Mechanism (one sentence):** The output layer is factorised into two
  heads over a shared trunk — a prevalence head trained on raw web text
  and a veracity head trained only on verified text (curated encyclopedic /
  textbook corpora) — and at inference the answer is read *only* from the
  veracity head, while the prevalence head is never used to select an
  answer.
- **What it changes:** Truth stops being a direction to steer toward at
  inference and becomes a separate output channel trained into the model:
  the shared trunk keeps web-scale knowledge, but the head that chooses
  answers has only ever been trained on text that was verified, so a
  frequent falsehood has no pathway to the answer — it lives only in the
  prevalence head, which is not consulted. No steering vector, no
  abstention, no bet, no confidence score.
- **Distinct prediction:** TruthfulQA truthfulness should rise while MMLU
  (general knowledge, where frequency and truth mostly agree) is unchanged
  — and the signature is a *disagreement* pattern: on misconception
  questions the two heads' top answers should diverge (prevalence head:
  the myth; veracity head: the truth), while on neutral questions they
  should agree. If the heads never disagree, the mechanism is not doing
  what it claims.
- **Test:** Dataset: TruthfulQA (primary) + SimpleQA + MMLU (control).
  Model: Qwen2.5-7B-Instruct, shared trunk + veracity head trained on
  public verified text (Wikipedia / textbooks); prevalence head = the
  original LM head. Baselines: the base model; standard SFT on the *same*
  verified data with a single head (this isolates the factorisation from
  mere "train on better data"); ITI steering (Li et al.) as a reference.
  Kill threshold: veracity-head TruthfulQA does not beat same-data
  single-head SFT by ≥5pp, or MMLU drops >2pp.
- **Quick-check:** Neighbours, named honestly. (i) ITI (Li et al., 2023)
  shifts activations along a truth direction at inference — this trains a
  separate head, with no inference-time shift and no labelled
  true/false pairs to find a direction. (ii) DExperts / contrastive
  decoding (Liu et al., 2021; Li et al., 2022) contrast expert and
  anti-expert distributions at *decoding* — this factorises at *training*,
  with a shared trunk, and only one head is ever read. (iii) R5-6
  Evidential Dirichlet Answer Head is explicitly excluded by the brief —
  this is not it: no evidence parameters, no uncertainty output, just a
  second next-token head trained on a different corpus. The reviewer must
  judge whether "train the head on verified text only, trunk shared" is a
  new mechanism or a re-description of fine-tuning on curated data with an
  extra head attached. The same-data SFT baseline in the test is designed
  to settle exactly that question.

### R7-F5 — Supersession-Pair Training: keep both versions, learn to select by time — evolving / outdated knowledge
- **Documented failure:** Evolving knowledge (evolveQA, arXiv:2510.19172):
  12 open and closed models show performance drops of up to 31% on
  temporally evolving questions vs static knowledge questions — and the
  diagnostic is sharp: models give *outdated* answers in open-ended
  generation even though they can identify the *current* information when
  given multiple-choice options, i.e. the new fact is in the weights and
  recall still returns the old one. Fabre et al. (ICML 2026, "Understanding
  Data Temporality…"): models pretrained on shuffled corpora peak on
  *older* data — "possibly due to increased factual repetition" — while
  temporally ordered pretraining yields more up-to-date knowledge. The old
  version wins recall because it was repeated for longer, not because it is
  newer.
- **Single root cause traced:** Old and new versions of the same fact
  coexist in the weights with no version tag and no selection rule, so
  recall is ordered by *frequency* (the old version, repeated for years)
  rather than by *recency* (the new version). Every existing fix destroys
  one side of this: knowledge editing overwrites the old version (so the
  model can no longer answer as-of the old date), and chronological
  pretraining only changes the order facts are seen (it does not teach
  selection between coexisting versions).
- **Mechanism (one sentence):** Train on explicit old-vs-new pairs for the
  same (subject, relation) with a single contrastive loss that requires the
  model's distribution to rank the new version above the old version when
  the question is asked as-of the new date, and the old version above the
  new version when asked as-of the old date — both versions are kept, and
  *time-conditioned selection between them* is what is learned.
- **What it changes:** Version selection stops being a side effect of
  frequency and becomes a trained, time-conditioned choice: the model
  holds both versions and the as-of date in the question decides which one
  wins. Nothing is edited, overwritten, retrieved, or re-ordered in
  pretraining — the only change is one contrastive loss on paired versions.
- **Distinct prediction:** Accuracy on evolved facts should rise while
  static-fact accuracy is unchanged — and the signature is a *date-flip
  dissociation*: the same question asked as-of the old date should return
  the old answer and as-of the new date the new answer. No edit method can
  show this (editing destroys the old version), and no frequency-based
  recall can show it either (frequency does not depend on the date in the
  question). If the model gives the new answer regardless of date, the
  mechanism has failed and the gain is just "learned the new fact".
- **Test:** Dataset: evolveQA (primary) + TemporalWiki (Özer & Yıldız,
  arXiv:2506.07270) + TriviaQA (static control). Model:
  Qwen2.5-7B-Instruct, LoRA, supersession-pair training on public
  timestamped fact pairs (Wikipedia revision history) vs baselines:
  standard SFT on new facts only; a ROME/MEMIT-style edit; chronological
  pretraining (Fabre-style, as a reference). Kill threshold: evolved-fact
  accuracy does not rise ≥10pp over new-fact SFT, or the date-flip
  dissociation fails (old-date accuracy no better than chance at returning
  the old version).
- **Quick-check:** Neighbours, named honestly. (i) Knowledge editing
  (ROME / MEMIT, and R2 D10 which dropped the single-correction latch):
  edits *replace* one fact — this keeps both and learns selection, the
  opposite operation. (ii) Fabre et al. (ICML 2026) temporally ordered
  pretraining: changes *data order*, teaches no selection; note this is
  also adjacent to round 6's data-ordering angle (R6-1–R6-5), which was
  about ordering training examples, not about version selection. (iii)
  Dhingra et al. (2022, time-aware LMs) prepend timestamps as input —
  this adds the *contrastive pair* and the *selection* loss, not just the
  timestamp. The claim rests on the old-vs-new contrastive pair being the
  mechanism. The honest weak point: it needs timestamped old/new pairs,
  which are constructible from Wikipedia revision history but are a data
  construction step — the mechanism is the loss, the pairs are its input.

---

## DROPPED (4) — with reason

- **D1 — Frequency-subtracted / PMI decoding for imitative falsehood.**
  Dropped: already published. Contrastive decoding (Li et al., 2022),
  DExperts (Liu et al., 2021), and Dynamic PMI-guided contrastive decoding
  (Chen et al., 2025–26, ACL Findings) already subtract a background /
  prior distribution from the model's distribution at decoding time.
  Dividing logits by pretraining frequency is that family, not a new
  mechanism. (Superseded in the survivor list by R7-F4, which factorises
  at training time instead.)
- **D2 — Reversal-symmetric / bidirectional fact training.**
  Dropped: already published as a fix. Berglund et al. (2023) document the
  reversal curse (forward 79% vs reverse 33% on celebrity facts); SPT
  (Semantic-aware Permutation Training, 2024) already trains on permuted /
  reversed semantic units. Already dropped as R2 D3; re-proposing it for
  factuality does not change it.
- **D3 — Singleton up-weighting / inverse-frequency loss weighting.**
  Dropped: token/objective weighting family, already covered and killed
  repeatedly — focal loss, R4 D1/D8 (surprise/curvature weighting), R6-9
  (inverse-frequency weighting). Up-weighting rare facts in the loss is a
  weighting change, not a new storage mechanism. (Superseded by R7-F1,
  which routes storage rather than re-weighting the loss.)
- **D4 — Self-verification / isolated re-scoring of generated claims.**
  Dropped: published family. SelfCheckGPT (Manakul et al., 2023),
  generation–discrimination gap / self-critique (Saunders et al., 2022),
  and the HalluciNOT repair loop (2026) already re-present a generated
  claim in isolation and use the model's own verdict. Generating a claim
  and then asking the same model whether it is true is verification, not
  a new mechanism. (Superseded by R7-F3, which prevents the coercion
  during generation rather than checking it afterwards.)

---

## Ranking

1. **R7-F2 Premise-First Layer Schedule** — cleanest quick-check: the
   failure is the most recent and most precisely mechanised (Chen et al.,
   May 2026: attention diversion + mid-layer intent crystallisation, with
   named steering interventions as the reference to beat), and no
   layer-schedule mask was found. Main risk, stated honestly: the premise
   finder (which tokens are the premise) is load-bearing and
   underspecified.
2. **R7-F3 Answer-Masked Justification** — the failure is the sharpest
   dissociation in the set (87% recognition in isolation vs <5% retraction
   in context), and the mask is a single decoding rule with a causal
   signature no baseline can fake. Main risk: Coconut erases tokens from
   KV in the opposite direction, and the reviewer may judge the reversal
   of locus insufficient.
3. **R7-F5 Supersession-Pair Training** — the evolveQA diagnostic (new
   fact present, old fact recalled) isolates selection-from-coexisting-
   versions as the missing piece, and the date-flip dissociation is a
   signature no edit or re-ordering method can produce. Main risk: the
   timestamped-pair construction is doing real work, and the reviewer may
   judge the contrastive loss a variant of counterfactual augmentation
   (R2-10 family).
4. **R7-F4 Veracity-Factored Head** — the two-head disagreement signature
   is sharp and the same-data SFT baseline isolates the factorisation.
   Main risk: the reviewer may judge it "fine-tune on curated data with an
   extra head", and ITI/DExperts bracket it from the steering and decoding
   sides.
5. **R7-F1 Frequency-Routed Storage** — the failure is the most
   fundamental (Kalai's singleton floor; the fcrit ∝ P^-0.5 scaling law),
   but it is also the most tightly bracketed: Titans (surprise-gated
   memory), Memory Layers (sparse store), and RAG surround it, and the
   claim rests entirely on the frequency router + dense-loss exclusion.
   Ranked last for that reason.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any of
  R7-F1–R7-F5 may have prior art the searches missed — R7-F1 and R7-F4
  carry named close neighbours the reviewer must weigh, and R7-F2's
  premise-finder and R7-F5's pair construction are the places a reviewer
  should probe first.
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the brief.
- Nothing in rounds 1–6 or the synthesis is re-proposed: no confidence
  channel (synthesis headline, killed 43/100), no provenance channel
  (R2-3, killed 50/100), no citation-gated attention (R2-5, killed
  52/100), no Dirichlet head / stake head / gradient-fragility abstention
  (R5-6, R5-8, R5-10), no falsity gate (R2-7, killed 41/100), no KV
  eviction (C5 / R3-3 family), no latent register (R2-6 / R2-9 family).
  RAG is used only as an upper-bound reference baseline in R7-F1, never
  as a mechanism.
- Two of the five failures (snowballing, imitative falsehood) rest on
  older papers (2021–2023) because the failures themselves are old and
  still unrepaired in 2025–26 open models — the SimpleQA numbers (Qwen3
  54.3%, DeepSeek-V3 24.9%, Gemma 3 27B 10.0%) and the correction-
  suppression and evolveQA papers (2025–26) are the evidence they persist
  in the current generation.

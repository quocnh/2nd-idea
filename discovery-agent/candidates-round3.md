# Discovery — round 3 fundamental LLM candidates

Date: 2026-12-01
Agent: discovery-agent (round 3)
Brief: a DIFFERENT generation angle from rounds 1 and 2 and from the
synthesis. Round 3 generates ONLY from FIRST PRINCIPLES IN OTHER FIELDS,
translated into a single LLM mechanism: control theory (feedback,
observers, controllability, disturbance rejection), information theory
(rate-distortion, channel capacity, source coding), neuroscience
(predictive coding, synaptic consolidation, working-memory gating),
economics / game theory (mechanism design, signalling, auctions,
principal-agent). For each candidate, the mechanism must be a translation
of ONE named principle from ONE named field into ONE LLM mechanism — not
a metaphor, not "inspired by", but a concrete architectural / training /
decoding change that implements that principle, with the field's own math
or structure carried over.

## Why this angle is different

- **Round 1** free-brainstormed decoding/training tricks (attention,
  KV cache, debate, lookback, sign-flips, answer-first, tool-to-weight)
  with no external source discipline. Its top three were killed as
  re-parameterisations of decade-old mechanisms (coverage, signSGD,
  deliberation networks).
- **Round 2** generated from the limitations / impossibility literature
  for transformers and next-token prediction, and from benchmark failure
  modes. Its top candidates were killed because the limitations
  literature of 2025–2026 is active enough that the "obvious" mechanism
  for each failure is already published — usually in the same paper that
  documents the failure.
- **The synthesis** gap-filled from the kill patterns (what the killed
  ideas had in common, what no candidate had tried). Its headline idea
  was killed by direct prior art (Confidence-as-Context, Apr 2025), and
  all four further attempts were killed the same way: the gaps the
  discovery identified were already filled.
- **Round 3** does none of those. It does not start from an LLM trick,
  an LLM limitation, or an LLM kill pattern. It starts from a named
  principle in a field that is NOT machine learning, states that
  principle in its own math (Koopman operator, Shapley value,
  rate-distortion, BCM rule, Kelly criterion, MDL, Schmitt trigger),
  and asks what single LLM change implements exactly that principle.
  The test of the angle is whether a principle whose home literature
  is 40–100 years old and whose variables are not tokens can still
  yield an LLM mechanism nobody has built. The honest risk, visible
  already in the quick checks below, is the opposite failure mode from
  rounds 1–2: not that the mechanism is already published in LLM
  literature, but that the translation collapses — the field's math,
  once written down for tokens, turns out to be something LLMs already
  do (softmax IS the rational-inattention solution; a Kalman filter IS
  a linear-attention layer), or the principle's home domain has already
  been ported (VCG routing, Kalman ICL, Lyapunov decoding).

Constraints (strict, per brief):
- FUNDAMENTAL: one new mechanism/principle per idea, NOT a combination/
  fusion of existing ideas. A combination claim (A+B+C) does not count
  even if that exact triple is unpublished.
- Any LLM topic, but exclude anything already covered in rounds 1–2
  (C1–C9, R2-1–R2-10) and in the synthesis (Persistent Confidence
  Channel; latent-feedback widening; origin-gated attention;
  dynamic-token intermediate; uncertainty-targeted self-perturbation
  DPO) — none is re-proposed in any form.
- Drop prompt tricks, datasets, domain applications of an existing
  method, and any candidate that is really a combination.
- Every survivor names a public dataset + an open model it could be
  tested on. No internal/proprietary data.

Method: initial pool of ~30 cross-field translations was generated,
then ruthlessly filtered. 8 survive below. 20 are listed as DROPPED
with the reason. Sanity checks were quick web searches only
(browser.search, 2026-12-01), not a full adversarial review — that is
the reviewer-agent's job. Where a search found close prior art, it is
named honestly. Absence from a quick search is NOT a claim of proven
novelty. No novelty score is claimed here.

Round 1–2 context (read first, per brief):
- `discovery-agent/candidates.md` (C1–C9)
- `discovery-agent/candidates-round2.md` (R2-1–R2-10)
- `verification-agent/review-list.md`, `verification-agent/review-list-round2.md`
- `discovery-agent/synthesis-from-discovery.md` (Persistent Confidence
  Channel 43/100 KILL, plus four further killed attempts)
- All ten round-2 candidates are now adversarially reviewed, all KILL:
  R2-2 54, R2-5 52, R2-1 51, R2-3 50, R2-4 47, R2-7 41, R2-8 40,
  R2-6 40, R2-10 39, R2-9 36. C8 was killed at 48/100.

---

## Survivors (8)

### R3-1 — Koopman Rollout Planning: a linear lift of hidden-state dynamics, rolled out in closed form — control theory / dynamical systems (Koopman operator)
- **Source principle + field:** The Koopman operator (Koopman 1931,
  control theory / dynamical systems): every nonlinear dynamical system
  x_{t+1} = f(x_t) admits an exactly linear representation in a lifted
  space of observables, φ(x_{t+1}) = K φ(x_t), with K a linear operator;
  multi-step prediction is then matrix powers K^k, not repeated
  nonlinear simulation, and prediction error grows linearly in horizon,
  not exponentially.
- **Mechanism (one sentence):** Learn an observable map φ (a small MLP)
  and a linear operator K on the frozen LLM's top-layer hidden states
  such that φ(h_{t+1}) = K φ(h_t) across decoding steps, then, at each
  decoding step, score candidate continuations by rolling K forward k
  steps in closed form and reading the predicted hidden states off
  through the LM head — planning k tokens ahead with one matrix power
  instead of k autoregressive forward passes.
- **What it changes:** Multi-step lookahead stops being repeated
  nonlinear simulation (beam search, MCTS, autoregressive rollouts) and
  becomes linear algebra in a learned lifted space: the future is a
  matrix power, computable in O(log k) by repeated squaring, with the
  Koopman error bound (linear, not exponential, accumulation) as the
  guarantee.
- **Distinct prediction:** On reasoning problems where the correct next
  step is only identifiable from its consequences 3–5 tokens out, the
  Koopman planner should beat beam search of matched compute, and its
  advantage should grow with the lookahead horizon k (beam search
  degrades as its branching compounds; the linear rollout does not) —
  while on single-step decisions (k = 1) there should be no gain, a
  falsifiable crossover. And causally: corrupting the lifted state
  φ(h_t) should degrade the k-step prediction exactly as the Koopman
  residual predicts, a signature no autoregressive rollout can produce.
- **Test:** Dataset: GSM8K + MATH-500 (multi-step reasoning where
  consequences matter) + Blocksworld planning traces. Model:
  Qwen2.5-7B-Instruct (frozen), φ + K trained on the model's own
  greedy-rollout hidden states; baseline beam search width 4 and
  MCTS at matched FLOPs.
- **Quick-check:** No exact match found for Koopman planning of LLM
  *token-time* dynamics. Closest, named honestly: (i) Kayal & Dashti,
  "Decoding Transformer Dynamics via Koopman Subspaces"
  (arXiv:2611.29113, 2026) — Koopman/DMD applied to LLM hidden states,
  but as an *analysis/probe* of layer-to-layer (depth) dynamics, not a
  planning mechanism, and it finds the depth map is already near-linear
  (R² ≈ 0.99), which cuts both ways (see ranking note); (ii) "Spectral
  World Models" / Koopman World Model (OpenReview) — Koopman lift +
  linear rollout for *video* world-model planning, the same
  construction in another domain; (iii) DeepKoopFormer (2026) —
  Koopman-enhanced transformers for time-series forecasting;
  (iv) RAP (Hao et al., 2023) and JEPA/LAGO/SALT — latent-space
  planning for LLMs, but with a learned *nonlinear* dynamics model,
  not a linear Koopman operator. Reviewer must judge whether
  "Koopman lift of an LLM's temporal dynamics, used for decoding-time
  planning" is a new mechanism or a port of (ii) to text on top of (iv).

### R3-2 — Sparse-Coding Bottleneck Layer: the hidden state as a sparse combination of dictionary atoms — neuroscience (Olshausen & Field sparse coding, 1996)
- **Source principle + field:** Sparse coding (Olshausen & Field,
  Nature 1996, computational neuroscience): a signal is represented as
  a linear combination of a small number of atoms from a learned
  *overcomplete* dictionary, x ≈ D a with ‖a‖₀ small; the sparsity
  prior, not the dimensionality, is what selects the representation,
  and the learned atoms become the meaningful units.
- **Mechanism (one sentence):** At one mid-layer of the transformer,
  the hidden state is re-coded as a sparse combination of k atoms
  (k ≈ 16) from a learned overcomplete dictionary (m ≫ d atoms),
  trained jointly with the next-token loss, and downstream layers read
  only the sparse code — the model's own representation, not a probe,
  is a sparse dictionary code.
- **What it changes:** The hidden state stops being a dense vector in
  a basis the model chose implicitly and becomes an explicit sparse
  code over learned atoms: superposition is removed by construction
  (each token activates few atoms), and the atoms — not neurons — are
  the units downstream computation reads.
- **Distinct prediction:** On tasks requiring clean feature separation
  (polysemy disambiguation, where two meanings of one word must be kept
  apart), the sparse-coded model should beat a dense baseline of the
  same size, and the gain should track measured atom monosemanticity —
  while on tasks where features must blend (analogy, metaphor) it
  should lose, a falsifiable crossover. And causally: clamping one atom
  should change only the behaviour tied to that atom, a signature a
  dense hidden state cannot produce.
- **Test:** Dataset: WiC (word-in-context polysemy) + SuperGLUE
  (WSC, RTE) + GSM8K (control: no blending needed) / metaphor
  datasets (control: blending needed). Model: Qwen2.5-1.5B trained
  from scratch with the dictionary layer vs dense baseline at matched
  parameters.
- **Quick-check:** No exact match found for a jointly-trained sparse
  dictionary *as the model's own layer*. Closest, named honestly:
  sparse autoencoders (Bricken et al. 2023; Templeton et al. 2024;
  Gao et al. 2024, 16M-latent TopK SAE on GPT-4) — dictionary learning
  on LLM activations, but strictly *post-hoc probes* trained on a
  frozen model, never the representation the model itself reads; and
  transcoders (Dunefsky et al. 2024) — a sparse module that replaces
  an MLP post-hoc, trained to approximate it, not trained jointly with
  next-token loss. Reviewer must judge whether "SAE moved from probe
  to jointly-trained layer" is a new mechanism or a port, and whether
  the sparsity bottleneck differs enough from R2-6's single-slot
  register (killed at 40/100, Coconut neighbour).

### R3-3 — Shapley-Value KV Eviction: evict by average marginal contribution over coalitions — economics / game theory (Shapley value, 1953)
- **Source principle + field:** The Shapley value (Shapley 1953,
  cooperative game theory): the unique attribution satisfying
  efficiency, symmetry, dummy, and additivity — a player's value is
  its *average marginal contribution* over all coalitions,
  φ_i = Σ_S |S|!(n−|S|−1)!/n! · [U(S∪{i}) − U(S)].
- **Mechanism (one sentence):** At eviction time, each cached token's
  value is its Shapley value — its average marginal contribution to
  the next-token distribution (KL to the full-cache distribution)
  over random coalitions of other cached tokens, estimated by Monte
  Carlo permutation sampling — and the lowest-Shapley tokens are
  evicted, so a token is kept for what it contributes *in combination
  with others*, not for its attention mass or its leave-one-out effect.
- **What it changes:** KV-cache eviction stops scoring tokens in
  isolation (attention mass, H2O; leave-one-out KL, C5) and scores
  them by their cooperative contribution: a token that is useless
  alone but decisive together with another token survives, because
  its marginal contribution is measured inside coalitions that contain
  its partner.
- **Distinct prediction:** At a fixed cache budget it should preserve
  accuracy better than H2O and better than leave-one-out eviction on
  tasks where the decisive evidence is a *pair* of tokens that are
  individually low-attention (e.g. a name and its referent, a number
  and its unit), because Shapley credits the pair and LOO credits
  neither — while on single-decisive-token tasks it should tie LOO,
  a falsifiable crossover.
- **Test:** Dataset: LongBench (multi-evidence QA slices) + a
  synthetic two-token-evidence task (name+referent pairs) + GSM8K
  control. Model: Qwen2.5-7B-Instruct, training-free eviction rule
  vs H2O and vs leave-one-out KL baselines at matched budgets.
- **Quick-check:** No exact match found for Shapley eviction of
  *tokens*. Closest, named honestly, and it is close: CoKV
  (arXiv:2502.17501) — "Optimizing KV Cache Allocation via
  Cooperative Game" — applies the Shapley value to KV cache, but
  allocates budget across *attention heads* (players = heads, Sliced
  Shapley Value), not across tokens; plus TokenShapley / TokenSHAP —
  token-level Shapley *attribution* for interpretability, not
  eviction. And C5 (leave-one-out KL eviction) was killed in round 1
  by "Behavior-Preserving KV Cache Compression"
  (arXiv:2610.06479, EMNLP 2026), which scores evictions by KL to the
  full-cache distribution — LOO is the single-coalition special case
  of Shapley. Reviewer must judge whether "Shapley over tokens"
  differs enough from CoKV's "Shapley over heads" and from C5's LOO
  to be a new mechanism, or is a change of player plus a
  generalisation of a killed criterion.

### R3-4 — Rational-Inattention Attention: attention as the solution to a rate–distortion problem — economics (Sims 2003; Matějka & McKay 2015)
- **Source principle + field:** Rational inattention (Sims, J. Monetary
  Econ. 2003; Matějka & McKay, AER 2015): an agent chooses an
  information structure to maximise expected utility minus λ·I(state;
  action), where the cost is Shannon mutual information; the optimal
  choice probabilities take the multinomial-logit form
  p(a|s) ∝ p(a)·exp(u(a,s)/λ) — attention is priced, and the price is
  mutual information.
- **Mechanism (one sentence):** Each attention head chooses its
  attention distribution as the rational-inattention solution: maximise
  the expected utility of the attended representation minus λ times
  the mutual information between the context and the attended subset,
  with λ a learned per-head price of attention — so a head pays in
  information for every token it attends to, and attends only where
  the utility exceeds the price.
- **What it changes:** Attention stops being free softmax(QK^T) and
  becomes a priced resource: the attention distribution is the
  solution to a constrained optimisation with an explicit Shannon
  information cost, and λ (not a temperature or a top-k) is the knob
  that trades accuracy against information.
- **Distinct prediction:** As λ rises, the model's attention should
  collapse onto a small set of high-utility tokens *and* its errors
  should become the specific errors rational inattention predicts
  (state-dependent, graded, largest where two states are hardest to
  distinguish) — while a temperature/top-k baseline at matched
  sparsity should show different error structure; and the learned λ
  per head should correlate with that head's measured utility, a
  signature no sparsity heuristic produces.
- **Test:** Dataset: LongBench (long-context, where attention cost
  bites) + GSM8K (control). Model: Qwen2.5-1.5B trained from scratch
  with the MI-priced attention vs softmax / entmax baselines at
  matched sparsity.
- **Quick-check:** No paper found applying rational inattention to
  transformer attention. Closest, named honestly, and it is close:
  entmax / sparsemax (2019) — attention as the solution to a
  regularised optimisation, max 〈q,k〉 − λ·Ω(p); and the information
  bottleneck (InfoBERT, 2020) — an MI penalty on representations.
  The hard question for the reviewer: the Matějka–McKay logit solution
  with a Shannon cost *is* softmax with a prior — so the mechanism as
  specified may already be what softmax attention computes, with λ as
  temperature and the prior as a bias. If so, this is a relabelling,
  not a mechanism. Ranked low for that reason.

### R3-5 — Kelly Rollout Allocation: bet the search budget by the Kelly fraction — economics / finance (Kelly 1956)
- **Source principle + field:** The Kelly criterion (Kelly, Bell Syst.
  Tech. J. 1956): the bet fraction maximising long-run log-wealth is
  f* = (bp − q)/b, where p is the win probability, b the net odds, and
  q = 1 − p — bet in proportion to edge over odds, bet nothing with no
  edge, never bet the whole bankroll.
- **Mechanism (one sentence):** In tree search / best-of-N reasoning,
  the rollout budget is allocated across candidate prefixes by the
  Kelly fraction computed from each prefix's estimated probability of
  leading to a correct answer and the payoff odds of exploring it —
  so a prefix with a small edge gets a small bet, a prefix with no
  edge gets none, and the budget compounds toward the prefixes with
  the best edge-to-odds ratio, rather than being spread uniformly or
  by UCB bonus.
- **What it changes:** Search-budget allocation stops being uniform
  (best-of-N), UCB-driven (MCTS), or uncertainty-driven, and becomes
  log-wealth maximisation: the objective is the growth rate of the
  probability of finding a correct answer, and the Kelly fraction is
  its closed-form optimum.
- **Distinct prediction:** At a fixed total rollout budget, Kelly
  allocation should beat uniform and UCB allocation specifically on
  problems with a few high-edge prefixes among many no-edge ones
  (the budget concentrates where edge exists), while tying them when
  all prefixes have similar edge — a falsifiable crossover tied to
  the edge distribution, not to problem difficulty.
- **Test:** Dataset: MATH-500 + GSM8K, best-of-N / tree search with
  Qwen2.5-7B-Instruct, frozen; baselines uniform allocation and
  MCTS-UCB at matched total rollouts.
- **Quick-check:** No paper found using the Kelly criterion for LLM
  rollout allocation. Closest, named honestly: TRACE
  (arXiv:2606.11119) — unified rollout-budget allocation for RLVR;
  Uncertainty-Aware Allocation (arXiv:2610.22858) — budget by sibling
  dispersion in tree search; MCTS/UCB generally. The reviewer must
  judge whether the Kelly formula is a new allocation principle or a
  re-parameterisation of UCB/uncertainty allocation — the same
  "different formula, same family" question that killed several
  round-1/round-2 candidates.

### R3-6 — MDL Chain Selection: pick the sampled chain with the shortest two-part code — information theory (Rissanen 1978, MDL)
- **Source principle + field:** The minimum description length
  principle (Rissanen 1978): the best hypothesis minimises
  L(H) + L(D|H) — bits to state the hypothesis plus bits to encode
  the data given it; Occam's razor as an accounting rule, not a
  preference.
- **Mechanism (one sentence):** Sample N reasoning chains, score each
  by its two-part code length — L(chain) + L(answer | chain), both
  measured in bits under a fixed code (the model's own −log p, i.e.
  the chain's self-information plus the answer's conditional
  self-information) — and return the answer of the minimum-total-
  description chain, instead of the majority-vote answer.
- **What it changes:** Answer selection stops being a vote (majority
  over chains, self-consistency) and becomes a compression contest:
  a chain wins by explaining the answer cheaply, so a short chain
  that makes the answer nearly certain beats a long chain that merely
  reaches the same answer, and a long chain is justified only if it
  buys a proportional reduction in the answer's code length.
- **Distinct prediction:** MDL selection should beat majority vote
  specifically on problems where the majority answer is reached by
  long, meandering chains and the correct answer by a short chain —
  and the gain should vanish when all chains have similar length, a
  falsifiable crossover. And causally: artificially lengthening a
  chain with filler should flip the selection away from it, a
  signature majority vote cannot produce.
- **Test:** Dataset: GSM8K + MATH-500, Qwen2.5-7B-Instruct, frozen,
  N = 16 sampled chains; baselines self-consistency majority vote and
  shortest-chain selection.
- **Quick-check:** No paper found using two-part MDL code length to
  select among sampled CoT chains. Closest, named honestly: Recursive
  Concept Evolution (arXiv:2602.15725, 2026) — uses an MDL criterion
  to select *concept subspaces*, not chains; "Bridging Kolmogorov
  Complexity and Deep Learning" (ICLR 2026) — MDL *training*
  objectives for transformers, not decoding-time selection; locally
  typical sampling (Meister et al. 2022) — information-theoretic
  decoding, different rule. The hard question for the reviewer: the
  trivial baseline "pick the shortest chain" may tie it, and the
  L(answer|chain) term is just the model's confidence — so MDL
  selection may reduce to shortest-chain × confidence, both of which
  are existing selectors. Ranked low for that reason.

### R3-7 — Schmitt-Trigger Commitment: a two-threshold latch on answer preference — control theory (Schmitt trigger / hysteresis)
- **Source principle + field:** The Schmitt trigger (control /
  electronics): a comparator with *two* thresholds — switch HIGH
  above an upper threshold, switch LOW only below a lower threshold —
  so small fluctuations between the thresholds change nothing; the
  output has memory (hysteresis), which is what gives noise immunity.
- **Mechanism (one sentence):** During reasoning, the model's
  preference between the top two candidate answers is tracked as a
  log-odds δ, and a Schmitt latch engages once δ crosses an upper
  threshold (the model is committed to that answer family) and only
  releases if δ falls below a *lower* threshold — while latched,
  decoding is biased against tokens that would flip the answer, so
  mid-chain noise cannot flip the model between hypotheses.
- **What it changes:** Commitment stops being a single-threshold event
  (the first token that tips the balance, or the final answer token)
  and becomes a hysteretic state with memory: the model can be
  "leaning" (between thresholds, still flippable) or "latched"
  (flippable only by strong contrary evidence), and the latch is a
  decoding-time state, not a prompt or a vote.
- **Distinct prediction:** On problems where the model oscillates
  between two answers mid-chain, the latch should raise final accuracy
  versus greedy decoding and versus a single-threshold commit rule,
  and the gain should grow with the measured oscillation rate — while
  on problems with no oscillation there should be no gain, a
  falsifiable crossover. And causally: widening the hysteresis band
  should monotonically reduce flip rate while first hurting accuracy
  only past a threshold, a signature a single threshold cannot produce.
- **Test:** Dataset: GSM8K + MATH-500 (oscillation measured as
  answer-preference flips along the chain) + StrategyQA (binary
  answers, clean δ). Model: Qwen2.5-7B-Instruct, frozen, latch vs
  greedy vs single-threshold commit.
- **Quick-check:** No paper found using a two-threshold hysteresis
  latch on answer preference during decoding. Closest, named honestly:
  Zhang et al., "When Does a Language Model Commit?"
  (arXiv:2605.06723, 2026) — measures pre-verbalisation commitment
  (log-odds stabilisation), a diagnostic, not a latch; the
  commit–abstain circuit literature (2026) — identifies the circuit
  that decides answering vs abstaining, also diagnostic. The hard
  question for the reviewer: "answer family" is underspecified (which
  tokens count as flipping the answer?), and the latch's bias is a
  decoding constraint — the same implementation dilemma that killed
  R2-7 (gate vs filter). Ranked low for that reason.

### R3-8 — BCM Adapter Training: a sliding-threshold local plasticity rule instead of gradient descent — neuroscience (Bienenstock–Cooper–Munro 1982; metaplasticity)
- **Source principle + field:** The BCM rule (Bienenstock, Cooper &
  Munro, J. Neurosci. 1982): synaptic change is
  Δw ∝ φ(y, θ)·x, where φ is positive when post-synaptic activity y
  exceeds a *sliding* threshold θ and negative below it, and θ itself
  tracks the time-average of y² — so the same input potentiates a
  quiet neuron and depresses an over-active one; the threshold's
  history-dependence (metaplasticity) is what stabilises learning.
- **Mechanism (one sentence):** A small adapter on a frozen LLM is
  trained *without backprop* by the BCM rule: each adapter weight
  updates from local pre- and post-synaptic activity only, with a
  per-neuron sliding threshold θ = E[y²] over recent batches, so a
  neuron that has been over-active depresses its inputs and a quiet
  neuron potentiates them.
- **What it changes:** Adapter training stops being gradient descent
  on a global loss and becomes local, history-dependent plasticity:
  there is no backward pass through the adapter, no global error
  signal, and the sliding threshold is the stabiliser that plain
  Hebbian updates lack.
- **Distinct prediction:** On continual fine-tuning (task A, then task
  B), the BCM adapter should forget task A less than an Adam-trained
  adapter of the same size, because the sliding threshold depresses
  over-active (task-B-dominated) pathways and protects quiet
  (task-A) ones — while on single-task training it should tie or lose
  to Adam, a falsifiable crossover. And causally: freezing θ (fixed
  threshold) should reintroduce catastrophic forgetting, a signature
  that isolates the sliding threshold as the active ingredient.
- **Test:** Dataset: GSM8K then MATH-500 (sequential SFT) + MMLU
  (retention control). Model: Qwen2.5-1.5B frozen + small adapter,
  BCM vs Adam LoRA at matched parameters.
- **Quick-check:** No paper found applying the BCM rule to LLM
  adapter training. Closest, named honestly: local learning rules
  generally (Krotov & Hopfield's Hebbian/Oja-style unsupervised
  feature learning; Hebbian CNNs) — none is BCM with a sliding
  threshold on an LLM adapter; and EWC (Kirkpatrick et al. 2017),
  which protects important weights by a Fisher penalty, is the
  gradient-based answer to the same forgetting problem. The hard
  question for the reviewer: the distinctive prediction is a
  *comparative* one against Adam (less forgetting), and local rules
  have a long history of losing to backprop on capability — a win on
  forgetting with a loss on capability may not be a mechanism worth
  having. Ranked last for that reason.

---

## DROPPED (20) — with reason

- **D1 — Vickrey / VCG auction routing in MoE.** Dropped: exact hit.
  "Mixture of Bidders" (arXiv:2512.10969, Dec 2025) replaces learned
  MoE gating with VCG auctions (truthful bidding, stateless routing).
  Also "Decentralized LLM Workflows via Sequential Auctions"
  (arXiv:2610.22201). The auction translation is published.
- **D2 — Kalman-filter belief tracking / ICL as filtering.** Dropped:
  exact hit. "Filtering Beats Fine-Tuning: A Bayesian Kalman View of
  In-Context Learning" (arXiv:2601.06100, Jan 2026) formulates ICL as
  a Kalman recursion over a latent adaptation state; "Kalman Linear
  Attention" repackages the filter as a linear-attention layer. The
  observer translation is published, twice.
- **D3 — Lyapunov-guided decoding / Lyapunov-stable reasoning.**
  Dropped: published. "Lyapunov Constraint-Aware Decoding (LCAD)"
  (ICLR 2026 under review) adapts Lyapunov stability theory to LLM
  decoding with constraint deviations as Lyapunov functions; LC-CoSR
  trains with a Lyapunov bound for reasoning rigidity; DeepKoopFormer
  uses Lyapunov regularisation.
- **D4 — PID / feedback control of sampling temperature on entropy.**
  Dropped: published in spirit and in form. Mirostat (Basu et al.,
  ICLR 2021) is a feedback controller targeting a perplexity setpoint;
  Entropic Online Sampling (Sima et al., Purdue) is an adaptive
  temperature-control scheme with optimality proofs; "Entropic-Time
  Inference" (arXiv:2603.03310) makes entropy a first-class control
  signal for scheduling, sparsification, and temperature jointly.
- **D5 — Predictive coding transformer (top-down predictions, only
  errors propagate up).** Dropped: published. PredNet (2016) is the
  architecture; "Predictive Coding beyond Gaussian Distributions"
  (NeurIPS 2022) trains transformers with predictive coding and
  matches backprop on conditional language models; Rao (2025) argues
  next-token loss itself is already a form of predictive coding.
- **D6 — Active inference / expected-free-energy token selection.**
  Dropped: published as a redescription. Hashash et al. (2026) prove
  test-time search minimises expected free energy; Friston et al.,
  "Active inference and artificial reasoning" (Nat. Commun. 2026),
  select policies by expected free energy (information gain + value)
  for rule discovery; Kulveit et al. (2023) frame LLMs as active
  inference agents. EFE decoding is what search already does.
- **D7 — Hebbian / fast-weight test-time update.** Dropped: the delta
  rule family. Gated DeltaNet (2024) and test-time training (Titans,
  arXiv:2501.00663) already do local outer-product / gradient updates
  to a fast memory at test time; a Hebbian update is their ancestor,
  not a new mechanism.
- **D8 — Rate–distortion KV-cache eviction.** Dropped: C5 family.
  Leave-one-out KL eviction (C5) was killed by "Behavior-Preserving
  KV Cache Compression" (arXiv:2610.06479); KVP (Apple, 2026) learns
  eviction by RL on future utility; a probabilistic-eviction paper
  proves the subset-selection problem NP-complete. A Lagrangian
  D + λR framing is the same criterion with a price attached.
- **D9 — Wyner–Ziv side-information compression (small model writes a
  sketch without the context; big model decodes with the context as
  side information).** Dropped: combination (small model + big model +
  compression), and the two-model sketch/verify split is the
  speculative-decoding / draft-model family.
- **D10 — Prediction-market (LMSR) aggregation of sampled chains.**
  Dropped: rewording of weighted self-consistency. Traders staking on
  answers with a market scoring rule is confidence-weighted majority
  voting with a price attached; the price carries no information the
  vote weights do not.
- **D11 — Elastic weight consolidation / synaptic consolidation for
  continual fine-tuning.** Dropped: already published. Kirkpatrick et
  al. (PNAS 2017) is EWC; the Fisher-weighted protection of important
  weights is the mechanism, and it is nine years old.
- **D12 — Information-bottleneck attention (MI penalty on the attended
  representation).** Dropped: published. InfoBERT (2020) applies the
  information bottleneck to robust fine-tuning; β-VAE / Alemi et al.
  (2018) is the general construction. An MI penalty is not new.
- **D13 — Turbo decoding / belief propagation between two models
  (iterative message passing until convergence).** Dropped: the
  iterative-refinement / self-correction / multi-agent debate family
  (Du et al. 2023; self-refine). Two decoders exchanging beliefs is
  debate with messages instead of text.
- **D14 — Slepian–Wolf distributed compression (two independent
  encoders of the same context, joint decoder).** Dropped: combination
  (two encoders + joint decoder), and a two-tower architecture with a
  joint head is a standard design, not a new primitive.
- **D15 — Gelfand–Pinsker / dirty-paper coding (pre-cancel known
  interference in the encoding).** Dropped: R2-5 family. Knowing the
  distractors and cancelling them in the encoding is citation-gated /
  distractor-masked attention with the interference named in advance;
  R2-5 was killed at 52/100 on the same construction.
- **D16 — Complementary learning systems (fast episodic store + slow
  parametric store + sleep consolidation).** Dropped: combination
  (episodic memory + parametric memory + offline replay), each leg
  published (RAG; fine-tuning; rehearsal buffers).
- **D17 — Dendritic computation / canonical microcircuit / grid cells /
  oscillatory phase coding.** Dropped: vague or already present.
  Phase coding is RoPE; a microcircuit is a block diagram without a
  specified computation; grid cells are a metaphor with no token-level
  translation.
- **D18 — H∞ robust control (minimise worst-case loss over a bounded
  prompt-perturbation set).** Dropped: adversarial training. The
  worst-case-over-perturbations objective is the definition of
  adversarial training, published many times over.
- **D19 — Model-predictive-control decoding (plan H tokens with a
  learned dynamics model, execute the first, replan).** Dropped:
  beam search / MCTS family. RAP (2023) is LLM-as-world-model +
  MCTS planning; MPC with a learned model is the same loop with a
  control-theory name.
- **D20 — Successive-cancellation / polar-code decoding (frozen
  positions + sequential likelihood-ratio decoding).** Dropped:
  constrained decoding. Forcing some positions and decoding the rest
  sequentially is grammar/lexically constrained decoding, published.

---

## Ranking

1. **R3-1 Koopman Rollout Planning** — cleanest quick-check: no
   mechanism hit for Koopman planning of LLM token-time dynamics,
   only an analysis probe (Kayal & Dashti 2026) and the same
   construction in video (KWM). The closed-form rollout and the
   linear-error-accumulation guarantee are the field's own math
   carried over, not a metaphor. Main risk, stated honestly: the
   probe paper finds the layer-to-layer map already near-linear
   (R² ≈ 0.99), so a learned lift may add nothing over the raw hidden
   state — and if it adds nothing, the "Koopman" part is a relabelling
   of linear latent dynamics, which JEPA/LAGO/SALT already do.
2. **R3-2 Sparse-Coding Bottleneck Layer** — no exact match for a
   jointly-trained sparse dictionary as the model's own layer; SAEs
   are post-hoc probes and transcoders are post-hoc approximations,
   so the "in-model, jointly trained" distinction is real on paper.
   Main risk: the reviewer may judge it a port (SAE moved inside) and
   a cousin of R2-6's register/bottleneck (killed at 40/100).
3. **R3-3 Shapley-Value KV Eviction** — no exact match for Shapley
   over *tokens*, but CoKV (Shapley over heads) and C5's LOO (the
   single-coalition special case, killed by published KL eviction)
   bracket it tightly from both sides. Ranked third only because the
   pair-evidence prediction is sharp and falsifiable.
4. R3-4 Rational-Inattention Attention — no LLM application found,
   but the Matějka–McKay solution *is* softmax with a prior, so the
   translation may collapse into a relabelling of what attention
   already computes.
5. R3-5 Kelly Rollout Allocation — no Kelly-specific hit, but TRACE /
   UAA / MCTS-UCB occupy the budget-allocation family; a formula swap
   is the likely verdict.
6. R3-6 MDL Chain Selection — no MDL-chain-selection hit, but the
   shortest-chain baseline likely ties it, and L(answer|chain) is just
   confidence.
7. R3-7 Schmitt-Trigger Commitment — no hysteresis-latch hit, but
   "answer family" is underspecified and the latch is a decoding
   constraint (the R2-7 dilemma).
8. R3-8 BCM Adapter Training — no BCM-on-LLM hit at all, but the
   payoff is comparative (less forgetting than Adam) with a long
   history of local rules losing to backprop on capability.

## Honest caveats

- Quick web searches (2026-12-01) are not a literature review. Any of
  R3-1–R3-8 may have prior art the searches missed — R3-4, R3-6, R3-7
  and R3-8 were searched once each, and the reviewer should check
  their neighbourhoods (entmax/IB, MDL decoding, commitment
  literature, local learning rules) carefully.
- No novelty score is claimed here. The reviewer-agent must assign one.
- All survivors use public datasets and open models only, per the brief.
- Nothing in rounds 1–2 or the synthesis is re-proposed. The three
  translations that looked most promising on first generation — VCG
  routing, Kalman filtering, Lyapunov decoding — were all killed by
  the quick check and are in the DROPPED list (D1, D2, D3), which is
  the round-3 angle working as intended: the cross-field literature
  of 2025–2026 has already ported several of these principles to LLMs,
  and the quick check caught them before a full review was spent.
- The structural worry for the whole round, stated in advance: several
  survivors may fail not because the principle is published for LLMs,
  but because the principle's math, once written down for tokens,
  *is* something LLMs already do. That is a different failure from
  rounds 1–2, and the reviewer should score it as such rather than
  hunting only for a same-name paper.

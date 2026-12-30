# Top idea — round 3: Koopman Rollout Planning (R3-1)

Date: 2026-12-01
Agent: discovery-agent (round 3)
Source: `discovery-agent/candidates-round3.md`, R3-1 (ranked #1 of 8).

## The idea in one paragraph

Control theory's Koopman operator says every nonlinear dynamical system
admits an exactly linear representation in a lifted space of observables:
φ(x_{t+1}) = K φ(x_t), with K linear, so multi-step prediction is matrix
powers K^k rather than repeated nonlinear simulation, and prediction
error grows linearly in horizon rather than exponentially. R3-1 applies
exactly that to decoding: learn an observable map φ and a linear
operator K on the frozen LLM's top-layer hidden states across decoding
steps, then score candidate continuations by rolling K forward k steps
in closed form and reading the predicted hidden states through the LM
head — planning k tokens ahead with one matrix power instead of k
autoregressive forward passes.

## Why it is the round-3 pick

- It is the only survivor whose quick check found no mechanism hit for
  the LLM instance: Koopman on LLMs exists only as an analysis probe
  (Kayal & Dashti 2026, layer-to-layer dynamics, not a planner) and the
  same construction exists only in video world models (Koopman World
  Model), not in text decoding.
- It carries the field's own math over, not a metaphor: the lifted
  linear operator, the matrix-power rollout, the linear (not
  exponential) error-accumulation guarantee, and the spectral
  (eigenvalue) diagnosis of the dynamics are all Koopman theory's
  native objects, and each has a concrete LLM counterpart (φ, K, K^k,
  eigenvalues of K).
- It is one mechanism: one learned lift + one linear operator, used at
  decode time. It is not a combination, not a prompt trick, not a
  dataset, not a domain application of an existing LLM method.

## The mechanism, precisely

1. Base model: Qwen2.5-7B-Instruct, frozen. Let h_t be the top-layer
   hidden state at decoding step t (after generating token t).
2. Observable map: φ: R^d → R^m, a small MLP (m ≈ 4d), learned.
   Lifted state z_t = φ(h_t).
3. Koopman operator: K ∈ R^{m×m}, learned, constrained to be stable
   (spectral radius ≤ 1, e.g. by parameterising K = U diag(s) V^T
   with |s| ≤ 1, or by a Lyapunov-style penalty on ‖K‖).
4. Training: on the frozen model's own greedy rollouts on GSM8K/MATH
   training problems, minimise the multi-step prediction loss
   Σ_{k=1..K_max} ‖φ(h_{t+k}) − K^k φ(h_t)‖², plus a reconstruction
   term (decode z back to h, or to the next-token distribution via the
   frozen LM head applied to a learned inverse map ψ: R^m → R^d).
   No next-token loss on the base model; the base model never changes.
5. Planning at decode time: at step t, for each candidate next token c
   in the top-n of the current distribution, form h_t(c) (one forward
   step), lift to z_t(c), roll out z_{t+k}(c) = K^k z_t(c), decode each
   rolled-out state through ψ and the LM head to get a predicted
   distribution k steps ahead, and score c by the predicted
   distribution's mass on correct-continuation tokens (or by a learned
   value head on the rolled-out states). Emit the best-scoring c.
   Cost per candidate: one matrix power (O(log k) by repeated
   squaring, or O(k) matvecs), not k transformer forward passes.

## What it is not

- Not beam search: beam search keeps k live hypotheses by repeated
  nonlinear forward passes; R3-1 keeps one linear operator and
  predicts futures by matrix powers.
- Not MCTS / RAP: RAP repurposes the LLM itself as a (nonlinear) world
  model and searches with MCTS; R3-1's dynamics model is linear by
  construction, in a lifted space.
- Not Latent Lookahead / C3 lookback: those revise a committed token
  using one step of future context; R3-1 plans k steps ahead before
  committing anything.
- Not a probe: Kayal & Dashti fit a Koopman operator to describe
  layer-to-layer dynamics; R3-1 fits one to *use* for token-time
  planning. Description vs control is the distinction — and the
  reviewer must judge whether it survives, given that the probe paper
  already shows the depth map is near-linear.

## Falsifiable predictions

1. Crossover: gain over beam-4 at matched FLOPs grows with lookahead
   horizon k (k = 1: no gain; k = 3–5: gain), on problems where the
   correct next step is identifiable only from its consequences.
2. Causal signature: corrupting z_t degrades the k-step prediction
   exactly as the Koopman residual predicts (error linear in k, with
   the slope set by ‖K‖), while corrupting h_t directly degrades it
   faster (exponentially, as in autoregressive rollout).
3. Spectral signature: the eigenvalues of the learned K cluster inside
   the unit disc with a few near-unit modes corresponding to persistent
   reasoning states; a K trained on shuffled (non-sequential) hidden
   states shows no such structure and no planning gain.

## Test (planned, not run)

- Model: Qwen2.5-7B-Instruct, frozen; φ + K + ψ trained on the model's
  own greedy rollouts (GSM8K train + MATH train).
- Datasets: GSM8K test (1,319) + MATH-500, split by "consequence
  distance" (problems where the correct first step is only identifiable
  from tokens 3–5 ahead, judged by an oracle: beam-8 vs greedy
  disagreement); Blocksworld planning traces as a second domain.
- Baselines: greedy; beam search width 4; MCTS (RAP-style) — all at
  matched FLOPs per token.
- Kill threshold (pre-registered here, to be confirmed by the
  implementation agent): R3-1 must beat the best baseline by ≥ +2.0 pp
  exact-match overall AND ≥ +4.0 pp on the long-consequence slice,
  with ≤ +0.5 pp on the k = 1 slice; otherwise KILL.

## Honest risks (for the reviewer)

- The probe paper's headline finding (depth map near-linear, R² ≈ 0.99)
  suggests the LLM's dynamics may already be near-linear in the raw
  hidden state, in which case φ adds nothing and K is a linear map the
  model already implements — the Koopman part would be a relabelling.
  Note the probe is about *depth* (layer-to-layer), while R3-1 is
  about *time* (token-to-token); the reviewer should check whether
  that distinction saves it or is itself a locus change of the kind
  rounds 1–2 killed.
- Koopman World Model (video) is the same construction (lift + linear
  rollout + planning) in another domain; the reviewer must judge
  whether "same construction, text instead of video, decoding instead
  of video generation" is a port.
- The planning score needs a value signal on rolled-out states (mass
  on correct continuations); if that signal is just the LM head's own
  distribution, the planner may add nothing over the model's own
  one-step distribution — the "trivial baseline" risk.

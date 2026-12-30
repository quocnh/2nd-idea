# Paper outline — characterization track (only if Mark chooses option A)

**Working title:** Exact Lookback Repair: Likelihood Gains Don't Buy Correctness

**Abstract draft (claims to be earned by experiments, not asserted):**
Left-to-right decoding commits to tokens before seeing their consequences. We
study the exact form of lookback repair: given a greedy draft from a frozen
autoregressive model, coordinate ascent replaces each token by the argmax of its
exact full conditional given prompt and entire suffix, iterating to a fixed
point of joint likelihood. This is the strongest training-free version of
"revise with future context." We show, compute-matched against beam search,
best-of-n likelihood reranking, and MBR decoding, that [RESULT: ΔlogP vs
Δaccuracy pattern across tasks], that flips concentrate in [surface/content]
tokens, and that fixed-point stability [does/does not] predict errors better
than entropy baselines. The suffix is self-generated, so repair adds no
information; our results map exactly where closing the greedy-vs-MAP gap helps,
hurts, or does nothing.

## Sections
1. Intro: repair intuition, no-new-information argument, pre-registered hypotheses.
2. Method: exact full conditional via Bayes from AR joint; candidate sets; sweeps;
   fixed point definition (candidate-set-relative — state honestly); cost model.
3. Setup: 2 open models (e.g. Qwen2.5-1.5B/7B class), GSM8K, MMLU-style MC,
   HumanEval, format-constrained extraction; compute-matched baselines
   (greedy, beam-4, best-of-n+rerank, MBR); metrics ΔlogP, accuracy, flip
   taxonomy, stability AUROC vs entropy/semantic entropy.
4. Results: ΔlogP–Δaccuracy dissociation; task-type crossover; flip taxonomy;
   order/candidate-set sensitivity; stability-as-detector.
5. Analysis: why (data-processing; MAP pathology Stahlberg & Byrne, Eikema &
   Aziz; adapted-suffix contamination); relation to Deoras hill-climbing,
   Deliberation Networks, diffusion remasking, REWIND/local backtracking.
6. Limitations: fixed length, candidate-set-relative optimum, scale.
7. Conclusion: when lookback repair is worth its compute (if anywhere).

## Venue fit (honest)
Insights from Negative Results in NLP (EMNLP workshop) primary, ~65–75% if
executed well; ACL/EMNLP Findings stretch ~25–35%; main track <15%.
Stop rules before writing: no >2pt win over compute-matched best-of-n anywhere
AND stability AUROC ≤ entropy + 0.03 → do not write even the workshop version.

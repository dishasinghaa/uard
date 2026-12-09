# Addendum 16 -- REAL annotator disagreement: MultiPref (written 2026-12-04, BEFORE any real-data run)

## Why
Every sigma_h so far is simulated from the true reward gap (a leak by construction). MultiPref (allenai/multipref, 10,461 pairs, ODC-BY) has 2 normal-crowdworker and 2 expert annotations per pair, with
individual 5-point overall preferences. Proxy = normal workers; gold = experts. No simulated disagreement anywhere.

## Design (fixed here)
- sigma_h(pair) = sd of the two NORMAL scores = |n1-n2|/sqrt(2), normalised to mean 1 on the training set. Only 2 annotators -> sigma_h is coarse (5 levels). This is a limitation, stated up front.
- Proxy label = sign of mean(n1,n2); pairs with mean 0 are dropped from training. Gold label = experts' direction when both are non-tie and agree (evaluation only).
- Reward model = logistic Bradley-Terry head on PCA-256 of (embedding(A) - embedding(B)), frozen Qwen2.5-1.5B-Instruct (mid-layer + last-layer, last token). No LM training.
- Arms: unweighted; uard w=1/(1+lam*sigma_h), lam in {0.3,1,3,10}; filter (drop |n1-n2|>tau, tau in {0,1,2,3}); eps_only (w=1/(1+lam*sigma_m), sigma_m = bootstrap-ensemble margin sd, 10 heads: the epistemic analogue);
  uard_shuffled (sigma_h permuted across training pairs: no information link); expert_privileged (sigma from the EXPERTS' disagreement: reference only, not deployable).
- Splits: prompt-grouped train 60 / calibration 15 / test 25. Per arm, the hyper-parameter is chosen on calibration GOLD accuracy; C (L2) is chosen once for the unweighted model and shared.
- PRIMARY: split 0, paired cluster bootstrap over prompts (5000 resamples), delta in gold accuracy vs unweighted. SECONDARY: 20 splits (overlapping -> CI optimistic).
## Gates (stop rules)
G0: unweighted RM gold accuracy on test > 0.55, else the frozen features are uninformative: STOP, no UARD claim possible.
G1: the proxy-vs-gold agreement rate on pairs where normal workers agree must exceed that where they disagree (descriptive check that disagreement marks unreliable proxy labels). If not, STOP.
## Power (stated before looking)
~25% of ~5,200 gold pairs ~ 1,250 test gold pairs per split. SE of a paired accuracy difference ~0.5-0.8 points -> minimum detectable effect ~1.5 points at the primary split; ~0.7 points over 20 splits (optimistic).
Effects from label weighting in the literature are small, so a NULL on the primary is a likely and acceptable outcome; it will be reported as "no detectable effect at this power", not as evidence of absence.
## Decision rule
UARD is supported on real annotators only if: uard - unweighted CI excludes 0 on the primary; AND uard_shuffled does not show the same gain; AND uard >= eps_only. filter is the natural competitor: if filter matches uard, say so
(the reciprocal weight has no demonstrated advantage over dropping contested pairs). All arms and the null are reported whichever way it falls.
## Limitations (to appear in the paper)
Pairwise labels, not RL rewards; "gold" is expert human judgement, not ground truth; only 2 annotators per tier; disagreement partly reflects legitimate pluralism rather than error (Zhang et al. 2024, Diverging Preferences);
linear head on frozen embeddings; observed (not predicted) sigma_h is used at training time.

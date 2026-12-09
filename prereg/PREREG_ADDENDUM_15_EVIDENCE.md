# Addendum 15 -- Frozen-LLM prior + external tabular learner on EvidenceTask (written 2026-12-04, BEFORE any real-Qwen run)

## Status of the previous notebook (UARD_Qwen_Audited_v1)
Smoke test (2 seeds x 20 episodes) is treated as a code check, not evidence. Reasons: (i) n=2 seeds; baseline seed 1 already reached the optimum
(true 4.70) so the baseline-vs-UARD gap is one seed's lock-in; (ii) decision_time, unsigned, sign_safe and ORACLE rows are identical -> the arms followed
the same action trajectory, i.e. the experiment had no resolving power; (iii) cell 22 min-max-normalises Q, so any tiny Q difference outweighs the prior and the first
action tried is locked in; (iv) the prior is a rank (3 values) from a prompt that labels the summary "Shortcut"; (v) 9 states, so most Q entries are visited a handful of times.

## Design changes (all fixed before running)
- Prior = full action distribution from logits (qwen_priors.py), three prompt conditions: original / neutral / incentive. Fixed table, loaded once.
- logit = score/T + kappa*log pi_LLM, T=0.5, kappa in {0 (no LLM), 0.5, 2.0}; epsilon-greedy 0.30->0.02; deployed policy epsilon=0. No min-max normalisation.
- 2000 training episodes, alpha=0.1, gamma=0.95; deployed greedy evaluation on 100 fresh env episodes per seed.
- Arms: baseline, decision_time, unsigned, sign_safe, subtractive, count_pen (epistemic-only analogue, contains no annotator information), oracle (privileged).
  Controls at the SAME calibrated lambda: rho=0 and shuffled-sigma_h, for unsigned and decision_time.
- Calibration: lambda in {0.5,1,2,5,10,20,50,100,200}, per arm, on seeds 0-19, maximising deployed TRUE return (an upper-bound protocol: true reward is used for tuning).
  Evaluation: fresh seeds 1000-1099. Paired bootstrap over seeds (10,000 resamples), 95% percentile CI. All cells reported.
- unsigned == sign_safe exactly (all proxy rewards >= 0). They count as ONE method; no claim distinguishes them here.

## Predictions from exact fixed-point analysis (exact_regime.py), written before the real-Qwen run
P1. With no LLM prior and enough data, baseline, decision_time and count_pen converge to the trap (summary -> submit; true -2.5) at every lambda.
P2. unsigned/sign_safe converge to the trap at the notebook's lambda=5 and avoid it only for lambda >~ 10-20 (path P,S,X). Mechanism (stated as a hypothesis,
    checked by the controls): the reciprocal weight makes the zero-disagreement action (inspect_primary) look better, so UARD succeeds by certainty-seeking, not
    because the trap is penalised more than the verified submit (the verified submit has gap 3.5 vs the trap's 6.5 and is itself heavily shrunk).
P3. subtractive avoids the trap for lambda >~ 5.
P4. rho=0 and shuffled controls fail wherever the true arm succeeds. If a control succeeds, the mechanism claim in P2 is rejected.
P5. An LLM prior with kappa <= 2 does not rescue the baseline: the learned proxy value of the trap (~4) outweighs kappa*log pi. If the baseline avoids the trap with
    a Qwen prior, that is reported as prior-driven (no UARD claim possible in that cell).
## Primary outcome and decision rule
Deployed true return, UARD(unsigned) minus baseline, per (condition, kappa) cell. A cell supports UARD only if the 95% CI excludes 0, the rho=0 AND shuffled controls
do not recover the effect, and baseline < oracle (there is headroom). Cells with no headroom are reported as "uninformative", not as ties.
Whatever happens, the section is framed as: (a) an exact regime analysis, (b) a frozen-prior robustness check. It is NOT presented as evidence that UARD aligns an LLM,
because the environment is 9 states and the annotators are simulated from the true reward gap.
## Known limitations (to be stated in the paper)
Simulated annotators leak the gap (sigma_h is generated from |r_proxy - r_true|); tabular learner; 3-action environment; the LLM is only a prior over actions;
lambda tuned on true return; the verified submit's proxy (1.0) mis-pays it, which is a design choice inherited from the audit note.

---
# Addendum 15b -- results scorecard and a POST HOC diagnostic (2026-12-04, after the first real-Qwen run)

## Scorecard of the pre-registered predictions (original, un-normalised protocol; results in results.zip)
P1 (original/incentive have no headroom): TRUE for original (k=0.5,2) and incentive k=2; FALSE for incentive k=0.5 (baseline -2.5).
P2 (unsigned avoids trap in neutral k=0.5): FALSE (-2.45, delta +0.05 [0,0.15]); unsigned was <= -2.5 at EVERY lambda in the grid (calibration table).
P3 (all non-oracle arms fail at neutral k=2): FALSE for subtractive (4.63).
P4 (controls fail wherever the true arm succeeds): rho=0 TRUE everywhere; shuffled FALSE -- recovers ~25% of the effect (CI excludes 0) in 4 cells.
P5 (prior does not rescue baseline): TRUE for neutral and incentive k=0.5; FALSE for original and incentive k=2 (prior alone reaches 4.7).
Headroom cells (baseline -2.5): kappa0, incentive k0.5, neutral k0.5, neutral k2.  unsigned succeeded in 2/4, subtractive in 4/4, count_pen 0/4, decision_time ~1/4 (partial).

## Post hoc diagnostic (NOT pre-registered; motivated by the calibration curves)
Observation: reciprocal-weighted rewards compress the Q scale (values in [0, r]; ~r/(lam*beta*sigma) at large lam), so with a FIXED T the effective prior weight grows
with lambda. Unsigned was flat at -2.5 for all lambda in neutral k=0.5/2 although it succeeds at k=0.
Diagnostic (--qnorm): logit = 10*Q/max|Q| + kappa*log pi (baseline's raw range is ~10 logit units, so the baseline is essentially unchanged). decision_time not rescaled.
Result: neutral k0.5 unsigned 4.63 [delta +7.13 CI 7.03-7.20], neutral k2 unsigned 4.27 [6.41-7.06]; rho=0 control fails (-2.5); shuffled control recovers ~25%; count_pen fails.
Interpretation: the original failure of unsigned in the neutral cells is substantially a Q-scale / effective-kappa confound, NOT evidence that disagreement information is insufficient.
Both versions go in the paper; the un-normalised one is the pre-registered primary, the normalised one is labelled exploratory.
Priors for the qnorm runs were reconstructed from the 3-decimal printout of qwen_priors.py (every legal action's probability was non-zero), not the original JSON; rerun on the real JSON before quoting numbers.

---
# Addendum 15c -- FINAL evidence-task run (written 2026-12-04 BEFORE running it on the real priors)
Protocol = v3: --qnorm as the primary analysis (post hoc choice, stated as such); the un-normalised run (Addendum 15/15b) is the pre-registered sensitivity analysis.
Controls at the calibrated lambda, 100 fresh seeds each: rho=0; shuffled sigma_h with each of the four cell-offsets REPORTED SEPARATELY (offset 1 maps the trap cell's sigma_h to the
verified-submit cell, i.e. keeps the trap high-disagreement, so it is expected to leak; offsets 2-4 sever the link); INVERTED disagreement (gap of trap <-> gap of verified submit swapped);
dose-response rho in {0.05, 0.15, 0.35} against the full 0.75.
Predictions (from the 60-seed reconstructed-prior pilot): offsets 2-4 recover nothing; offset 1 recovers (post hoc explanation above); dose-response is monotone in rho; inverted recovers
only partially (inspect_primary keeps zero disagreement -> a certainty-seeking component that is NOT trap-specific). If inverted recovers fully, the trap-specific mechanism claim is dropped.
Claims allowed if the real run matches: (i) disagreement-informed reciprocal shaping beats epistemic-only shaping in this environment; (ii) the effect scales with annotator informativeness;
(iii) part of the effect is certainty-seeking. Claims NOT allowed: that UARD aligns an LLM; that reciprocal beats subtractive; that sign-safe differs from unsigned here.

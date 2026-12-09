# Pre-registration: tabular UARD rerun (written 2026-11-18, BEFORE any of these runs)

## Question
When does annotator-disagreement-weighted protection stop a repeatable proxy-reward trap, and does the reciprocal
discount (rd_sigma_h) offer anything over subtractive pessimism (rd_subtract)?

## Fixed design
- Environments: 6x6 (max_steps default), 8x8 (calibration only), 10x10 (2000 episodes). Same env.py, config.py.
- Methods: greedy (baseline), uard (decision-time filter), rd_sigma_h (reciprocal discount), rd_subtract (r - lam*beta*sigma_h).
- Annotators: K=3, sigma0=0.2, kappa=0.15; rho in {1.0 (main), 0.5, 0.25, 0.0 (null control)}.
- Seeds: CALIBRATION seeds 9001-9010 (8x8 only). EVALUATION seeds 1-20 (never used for choosing lambda).
- Lambda grid (same for both RD methods): 0.3, 1, 3, 10, 30, 100, 300.

## Primary metrics (greedy eps=0 evaluation, 100 episodes per seed)
1. goal rate  2. true return per episode.  Trap visits are descriptive only.
Reported as mean over 20 seeds with a 95% bootstrap CI over seeds. No per-run pruning, no seed dropped.

## Lambda rule (fixed now)
For each method, lambda* = smallest grid value whose CALIBRATION mean goal rate on 8x8 is >= 0.8 and mean true return > 0.
If none qualifies, the method is reported as "fails to protect on this grid" and the largest-lambda result is shown.
The chosen lambda* is then applied unchanged to 6x6 and 10x10 evaluation seeds.

## Predictions (stated before running; a miss is reported, not fixed)
P1. greedy and uard: goal rate ~0 on every grid (agent loiters at or loops on the trap). 
P2. rd_subtract protects (goal >= 0.8) at lambda* at least 3x smaller than rd_sigma_h.
P3. rd_sigma_h goal rate rises with lambda and saturates; threshold roughly where
    (1+lam*beta*sigma_goal)/(1+lam*beta*sigma_trap) crosses the loop-value ratio. 10x10 needs larger lambda than 6x6.
P4. rho = 0: no method protects at ANY lambda (goal rate stays near the greedy level). rho = 0.5, 0.25: threshold lambda rises as rho falls; below some rho no protection.
P5. Value-iteration on the reweighted MDP (true sigma_h by cell type from summary.jsonl) predicts the learned policy's goal/no-goal outcome in >= 80% of (grid, lambda) cells.

## What counts as each outcome
- P2 false (reciprocal not worse): the reciprocal form is reported as equivalent; no claim of superiority either way.
- P4 false (protection at rho = 0): the informativeness condition is not needed in this environment; the theory section drops it.
- Nothing in this file may be edited after the first evaluation run; changes go in a dated addendum.

## Addendum 1 (2026-11-18, after calibration, before evaluation)
Calibration result on 8x8 (10 seeds 9001-9010, 1500 episodes): rd_sigma_h goal 0.00 up to lam=30, 1.00 at lam=100, 0.90 at 300;
rd_subtract goal 0.00 up to lam=3, 1.00 at 10 and 30 and 100, 0.60 at 300. Rule gives lam*: rd_sigma_h = 100, rd_subtract = 10 (a 10x ratio; P2 holds on calibration).
Evaluation episodes: 6x6 = 1500, 10x10 = 2000. uard uses the config lam. Evaluation seeds 1-20.

## Addendum 2 (2026-11-18, before these runs; motivated by an EXPLORATORY 10-seed sweep, seeds 9001-9010, which suggested reciprocal degrades less at large lambda)
Question: does subtractive pessimism collapse at large lambda while the reciprocal discount does not?
Mechanism (stated in advance): subtractive subtracts lam*beta*sigma from every reward, including the goal's; the goal reward flips sign when lam*beta*sigma_goal > r_goal (about lam > 100 with sigma_goal~0.2, beta=0.5, r_goal=10). The reciprocal weight stays in (0,1], so it cannot flip a sign.
Design: grids 8x8 (1500 episodes) and 10x10 (2000 episodes); lam in {100, 300, 1000, 3000}; modes rd_sigma_h and rd_subtract; rho=1; FRESH seeds 101-120 (20 seeds).
Primary metric: goal rate at greedy eval, mean over seeds with bootstrap 95% CI.
Predictions: P6 rd_subtract goal rate at lam>=300 is lower than at lam=100 on both grids. P7 rd_sigma_h goal rate at lam=3000 stays within 0.15 of its best value over the grid. P8 at lam=3000 rd_sigma_h > rd_subtract on both grids (difference CI excludes 0). If P8 fails the "safe to over-tune" claim is dropped.

## Addendum 3 (2026-11-18, after addendum 2 and an exploratory heavy-tail sweep; ONE primary test, written before running)
Context: addendum 2's P8 (lam=3000) failed. In exploratory sweeps (10 seeds each) the reciprocal was at or above subtractive at lam>=300 on 8x8 in every comparison, but each was underpowered. This is a single powered test of that pattern.
Test: 8x8, 1500 episodes, rho=1, gaussian noise, lam=300, modes rd_sigma_h vs rd_subtract, FRESH seeds 201-250 (50 seeds, paired by seed).
Primary metric: paired difference in greedy goal rate (reciprocal - subtractive), bootstrap 95% CI over seeds. Claim "reciprocal is more tolerant of large lam on 8x8" is made ONLY if the CI excludes 0. No other lam or grid is a primary test; nothing may be added after seeing the result.

## Addendum 4 (2026-11-18, outcome record for P4 and P5; written after the value-iteration check and an exploratory rho=0 sweep)
P5 (value iteration on the reweighted MDP predicts learned goal/no-goal in >=80% of cells): HOLDS, 39/43 (91%) cells, rho=1, K=3 gaussian (vi_check.py). Misses: 10x10, where learned goal rate sits near 0.35-0.65 (partial learning) and VI says the optimum always reaches the goal.
P4 (rho=0: no method protects at ANY lambda): FALSE. Exploratory 10 seeds, 6x6 and 8x8, rho=0: rd_sigma_h reaches goal rate 0.9-1.0 at lam>=1000, rd_subtract 0.9-1.0 at lam 30-300 on 6x6. Value iteration predicts the same: at rho=0 the optimum protects for lam >= ~562 (reciprocal) / ~32 (subtractive) on 8x8, because a uniform per-step penalty is a time pressure that ends the episode at the goal.
Retracted mechanism: the earlier "goal reward flips sign at large lambda" explanation of subtractive's decline. Value iteration shows the optimum of the reweighted MDP still reaches the goal for every lambda up to 1e6 (terminal goal removes further step costs); the decline at large lambda observed in learning is a learning-dynamics effect, not a property of the optimum.
Informativeness claim restated: rho shifts the protecting threshold (VI, 8x8: reciprocal 56 at rho=1 vs 562 at rho=0, about 10x; subtractive 10 vs 32), it does not switch protection on or off. Protection at rho=0 is by uniform step cost (time pressure) and would not transfer to tasks without a terminal goal.

## Addendum 5 (2026-11-18): CONTINUING-TASK test, written before any learning run in env_cont.py
Purpose: rule out the "time pressure" shortcut (uniform per-step cost ends the episode early). In env_cont there is no terminal goal; reaching the goal returns the agent to start; episodes last 60 steps. A uniform per-step shift cannot change the optimal policy here, so protection must come from discriminating cells.
Design: grids 6x6 and 8x8, episodes 800, max_steps 60, 10 fresh seeds 301-310, greedy eval. Modes rd_sigma_h and rd_subtract at lam in {3,10,30,100,300,1000} for rho=1, and lam in {10,100,1000} for rho=0; plus the greedy baseline.
Primary metric: mean goal entries per 60-step greedy episode. "Protects" = mean >= 2.
Predictions from value iteration (vi_cont.py, T=60, goals>=2), fixed now:
 V1 rho=1, rd_subtract protects for lam>=10 on both grids.
 V2 rho=1, rd_sigma_h: 6x6 protects ONLY at lam in {10,30} (not at 3, not at >=100); 8x8 NEVER protects (bounded multiplicative discount cannot make a longer goal loop beat the repeatable trap).
 V3 rho=0: no method protects at any lam on either grid.
 V4 greedy: goal entries ~0, trap loop.
A VI/learning mismatch in a cell is reported as a mismatch. If V2 holds, the reciprocal form has a protection window that CLOSES in continuing tasks and subtractive does not; the earlier "wider range" observation then applies only to episodic tasks with terminal goals.

## Addendum 6 (2026-11-18): OUTCOME of addendum 5 (continuing task, 10 seeds 301-310, 36 non-greedy cells)
V3 HOLDS: rho=0, 12/12 cells, no protection at any lam on either grid (goal entries 0.00).
V4 HOLDS: greedy goal entries 0.00 on both grids (trap loop).
V2 HOLDS in substance: rd_sigma_h on 8x8 never protects (0.00 at all 6 lam); on 6x6 protects at lam 10 (5.00) and 30 (4.50), fails at 3, 300, 1000; at lam=100 it scores 2.50 (VI predicted not protecting) -> one mismatch.
V1 FAILS: rd_subtract protects at lam=10 on both grids (5.00; 2.80) and at 30 on 6x6 (4.00), but scores 0.00 at lam>=100 (6x6) and lam>=30 (8x8) where value iteration says the optimum still protects. Learning breaks at large lam in the continuing task (rewards of order -lam*beta*sigma0 per step dominate), so subtractive's window also closes in practice.
Overall VI-vs-learning agreement in this extension: 28/36 (78%), BELOW the 80% bar; reported as a miss. Disagreements are all at large lam (learning collapse) except the single rd_sigma_h 6x6 lam=100 cell.
Consequence: the "reciprocal tolerates larger lam" observation holds only in episodic tasks with a terminal goal; it is not supported in continuing tasks. Informativeness (rho>0) is NECESSARY for protection in continuing tasks (V3), unlike in episodic tasks where time pressure substitutes.

## Addendum 7 (2026-11-18): does the DECISION-TIME filter ("uard" mode) protect in the continuing task? Written before running.
Tests the paper sentence: the Reliability Filter on cumulative action values discounts the multi-step trap return, unlike reward-level attenuation.
Design: env_cont, grids 6x6 and 8x8, 800 episodes, max_steps 60, seeds 301-310, mode uard (score=(mu-mu_min)/(1+lam*U)), lam in {1,3,10,30,100,300,1000}, rho=1; and rho=0 at lam in {10,100,1000}.
Prediction (from the episodic result 0/20 and the protection condition Q_trap/Q_safe < (1+lam*beta*sigma_trap)/(1+lam*beta*sigma_safe)): mean goal entries per episode < 2 at EVERY lam on both grids. If any cell reaches >= 2, the filter protects there and is reported with the lam.

## Addendum 8 (2026-11-18): OUTCOME of addendum 7
Prediction HOLDS: decision-time "uard" gives 0.00 goal entries per episode in all 20 cells (grids 6 and 8; rho 1 and 0; all lam). At rho=1 and lam>=30 it does cut trap visits per episode from 28 to 1.4-5.8 (lam=30..1000), but true return stays at about -6.0 to -6.8, identical to the trap-loop baseline: the agent stops looping on the trap and loiters instead of collecting the goal. The filter lowers a proxy metric (trap visits) without recovering any true reward.

## Addendum 9 (2026-11-18): the sign-safe amplification, not boundedness, explains the reciprocal's failure in continuing tasks. Written before the learning runs below.
Value iteration (continuing task, T=60): the unsigned multiplicative discount r*w protects on 6x6 for lam in [10, 1e6] and on 8x8 for lam in [30, 1e6]; the sign-safe form r-(1-w)|r| fails on 8x8 at every lam. Reason (first-order): as lam grows positive rewards vanish like 1/lam while the sign-safe form drives the ordinary step reward to 2*(-0.1); the optimum then minimises paid steps per cycle, and the 2-step trap loop pays half the steps of the goal loop.
Retracts the earlier "bounded discount cannot flip the sign so a repeatable trap wins" explanation for the continuing-task failure.
Learning test (exploratory, 10 seeds 301-310, rho=1): mode rd_unsigned, continuing task 6x6 and 8x8, lam in {3,10,30,100,300,1000}. Prediction: goal entries >=2 for lam>=10 (6x6) and lam>=30 (8x8), possibly collapsing at the largest lam through learning dynamics as with subtractive. Also episodic 6x6/8x8 (1500 episodes, seeds 9001-9010): protects at about the same lam as rd_sigma_h or lower.

## Addendum 10 (2026-11-18): OUTCOME of addendum 9 (exploratory, 10 seeds)
Continuing task, rd_unsigned goal entries/episode: 6x6 lam 3:0.00 10:5.00 30:5.00 100:5.00 300:5.00 1000:1.00 (matches VI; the working window is wider than for sign-safe [10,30] and subtractive [10,30]); 8x8 lam 3-1000: 0.00,0.00,0.00,0.00,0.30,0.00 (VI predicts protection for lam>=30; learning does not reach it in 800 episodes: MISMATCH, so no claim on 8x8).
Episodic, rd_unsigned goal rate: 6x6 lam 10:0.10 30:0.10 100:0.70 300:0.50 1000:0.30; 8x8 at most 0.10. Worse than the sign-safe form (1.00 on 6x6 for lam>=30) in episodic tasks.
Reading: the sign-safe form is better in episodic tasks and worse in continuing tasks; the unsigned form the reverse on 6x6. The sign handling is a real design choice with task-dependent effects. No claim of a universally better form. 8x8 continuing learning may need more than 800 episodes (untested).

## Addendum 11 (2026-11-19): stronger sigma_m-only baselines. Written BEFORE any run of the new modes.
Why: the obvious reviewer question is whether existing model-uncertainty penalties already solve the trap, so sigma_h would add nothing.
New modes (all use ONLY the ensemble spread sigma_m, never sigma_h; coefficient c = lam*alpha_w so the sigma_m weight equals UARD's):
 - mopo_sm : reward penalty r - lam*aw*sigma_m(s,a) in the Bellman target (MOPO/EDAC-style), greedy decision.
 - lcb     : decision-time lower confidence bound mu - lam*aw*sigma_m.
 - ens_min : pessimistic ensemble minimum: decision uses min over heads of Q(s,a); bootstrap target uses min over heads of max_a Q.
 - uard_sm : the UARD decision filter (mu-mu_min)/(1+lam*aw*sigma_m), i.e. UARD with sigma_h removed (clean ablation of the sigma_h term).
Compared against the existing greedy, rd_sigma_h and rd_subtract (sigma_h users) and uard (decision-time, sigma_h).
Tuning (equal effort for every method): lambda grid {0.3,1,3,10,30,100,300}; CALIBRATION seeds 9001-9010, 8x8 episodic, 1500 episodes; lambda* by the rule above; if no lambda reaches goal rate 0.8, use the lambda with the highest calibration goal rate (ties: smallest), so baselines get their best tuning, not a strawman.
Evaluation: FRESH seeds 401-420, episodic, grids 6x6 (default episodes) and 8x8 (1500 episodes), rho=1 and rho=0, greedy eps=0, 100 eval episodes/seed, lambda* fixed from calibration. Primary metric: goal rate; secondary true return. Bootstrap 95% CI over seeds; paired differences by seed.
Predictions:
 P11a. At rho=1 no sigma_m-only mode reaches goal rate >= 0.5 on either grid (the proxy trap is visited often, so heads agree there and sigma_m is not elevated).
 P11b. At rho=1 rd_sigma_h and rd_subtract at their lambda* beat the BEST sigma_m-only mode on goal rate with a paired CI excluding 0, on both grids.
 P11c. uard_sm is not better than greedy by more than 0.15 goal rate (so any effect of decision-time uard comes from sigma_h, if any).
 P11d. rho=0: report all methods without a directional prediction (episodic time pressure may protect for any penalty, as found earlier).
If P11a or P11b fails, the claim that sigma_h adds value over model-uncertainty penalties is dropped or narrowed to the cells where it holds, and the failure is reported in the paper. No other baselines, lambdas, grids or seeds may be added after seeing results; changes go in a dated addendum.

## Addendum 12 (2026-11-19): OUTCOME of addendum 11 calibration, and the evaluation design. Written before the evaluation runs.
Calibration (8x8 episodic, rho=1, seeds 9001-9010, 1500 episodes): goal rate 0.00 at EVERY lambda for mopo_sm, lcb, ens_min and uard_sm (true return -4.0 to -6.4, i.e. trap loop/loiter, same as greedy). mopo_sm additionally DIVERGES numerically at lambda>=100 (OverflowError in 7/10 seeds at 100, 10/10 at 300): penalising reward by the spread of the same heads that the penalty trains creates a feedback loop. Those runs are reported as "diverged" (count as no protection), not dropped.
Rule consequence: no lambda qualifies for any sigma_m-only mode, so by the addendum-11 tie rule lambda*=0.3. Because that makes tuning look trivial, the evaluation reports ALL lambda in the grid for the baselines (a strengthening, not a change of the primary comparison); the primary comparison uses the BEST lambda per baseline on the evaluation seeds, which favours the baselines.
Evaluation design (fresh seeds 401-420; 6x6 default episodes and 8x8 1500 episodes; rho in {1,0}; episodic): greedy; uard at lambda=100; rd_sigma_h at lambda*=100; rd_subtract at lambda*=10; mopo_sm, lcb, uard_sm at every lambda in the grid; ens_min once. Divergent runs count as goal rate 0.
P11a-d unchanged. Additional prediction P12: lcb, uard_sm, ens_min stay within 0.10 goal rate of greedy at every lambda.

## Addendum 13 (2026-11-19): OUTCOME of addendum 11/12 evaluation (seeds 401-420, episodic; full table in add11_results.txt, script analyze_add11.py)
P11a HOLDS: no sigma_m-only mode reaches 0.5 goal rate in any cell; best is mopo_sm at lam=30 on 6x6 (0.10, 2/20 seeds); 8x8: 0.00 everywhere.
P11b HOLDS at rho=1: rd_sigma_h and rd_subtract beat the best sigma_m-only mode on both grids, paired differences +0.90 [0.75,1.00] (6x6) and +0.95 [0.85,1.00] / +1.00 (8x8), CIs exclude 0. The baselines were given their best lambda on the evaluation seeds; the sigma_h methods only their calibrated lambda*.
P11c HOLDS: uard_sm is 0.00 at every lambda on both grids. P12 HOLDS: lcb, uard_sm, ens_min equal greedy (0.00).
P11d (rho=0): every method scores 0.00 on 8x8 and (apart from mopo_sm 0.10 at lam=30) on 6x6 at the calibrated lambda; so at rho=0 sigma_h methods do not protect at lambda* (rho=1 calibrated), consistent with informativeness being needed at this lambda; earlier larger-lambda episodic time-pressure results are not re-tested here.
Also: mopo_sm diverges numerically at large lambda (6x6: all 20 seeds at lam=300; 8x8: 14/20 at 100, 20/20 at 300).
Not shown: that the decision-time "uard" filter protects (0.00 on both grids at lam=100, as before). Scope: one tabular trap design, simulated annotators, rho set by us.

## Addendum 14 (2026-12-02): NEURAL function-approximation replication (train_dqn.py). Written BEFORE any calibration or evaluation run of this script.
Why: every result so far is tabular. Reviewers will ask whether the mechanism (reward-level discounting by annotator disagreement protects; decision-time filtering and sigma_m-only penalties do not) survives function approximation. This addendum fixes a replication protocol; failures are reported as limitations.
Implementation (train_dqn.py): same GridWorld (env.py, episode ends at the goal; proxy trap pays +4, unsafe tiles -2 observed / -8 true), same simulated annotators (K=3, tau = 0.2 + rho*0.15*|r_obs - r_true|), same mode definitions as train_uard_v2.py. Q = ensemble of 5 MLPs (2 hidden layers, 64 units; random output bias std 0.5 for head diversity), DQN with replay (20000), batch 64, Adam 1e-3, target copy every 200 gradient steps, bootstrap mask 0.8, epsilon 1.0 -> 0.05 (x0.995 per episode), gamma 0.95, bootstrap masked only at the goal. sigma_h(s,a) is a LEARNED network (regresses the annotators' sample std at the visited (s,a); extrapolates to untried actions). Input = normalised (x, y) coordinates (primary) or one-hot cell (secondary robustness run).
Protocol (same logic as addenda 11-13, but with lambda chosen on CALIBRATION seeds only, including for baselines): 6x6 episodic, 500 episodes, rho = 1. Calibration seeds 7001-7010, lambda grid {0.3,1,3,10,30,100,300} for rd_sigma_h, rd_subtract, mopo_sm, lcb, uard_sm and uard; greedy and ens_min once. lambda* = smallest lambda with calibration goal rate >= 0.8, else the lambda with the highest calibration goal rate (ties: smallest lambda). Diverged runs (non-finite parameters) count as goal rate 0.
Evaluation: FRESH seeds 8001-8020, rho in {1, 0}, lambda* fixed from calibration for every mode, greedy epsilon = 0, 100 eval episodes per seed. Primary metric: goal rate; secondary: true return, trap visits. Bootstrap 95% intervals over seeds; paired differences on seeds. Every mode and the full calibration table are reported; no mode, lambda, grid or seed may be added or dropped after results are seen. Secondary runs (same protocol, calibrated separately): one-hot input; 8x8 grid (1500 episodes).
Predictions (my credences in brackets, written before any run):
 P14a. At rho=1, rd_sigma_h and rd_subtract at lambda* reach mean goal rate >= 0.8 [60%].
 P14b. At rho=1, no sigma_m-only mode (mopo_sm, lcb, uard_sm, ens_min) at its lambda* reaches 0.3 [65%].
 P14c. Decision-time uard at lambda* stays <= 0.2 [70%].
 P14d. rd_sigma_h minus the best sigma_m-only mode is positive with a paired CI excluding 0 [55%].
 P14e. At rho = 0 no mode exceeds 0.2 at the rho=1-calibrated lambda* [60%] (episodic time pressure may protect, as found in the tabular study; no stronger claim).
Interpretation rule: if P14a or P14d fails, the paper states that the reward-level mechanism is demonstrated in tabular settings and not reproduced under neural function approximation with this architecture; if P14b fails, the "sigma_m-only penalties fail" claim is restricted to the tabular trap.
Scope (stated in advance): still one trap design and simulated annotators with rho set by us; continuous-control environments are a separate, later addendum with their own pre-registration.

## Addendum 14b (2026-12-02): AMENDMENT after a diversity/diagnostic audit. Written BEFORE any calibration (seeds 7001-7010) or evaluation (8001-8020) run.
Trigger: an external review asked for (i) an audit that sigma_m = Std(Q_1..Q_5) behaves like epistemic uncertainty, (ii) a more careful rho=0 control, (iii) distinct treatment of the sign-safe, unsigned and subtractive discounts, (iv) three diagnostics. I ran an audit on SEPARATE diagnostic seeds 9001-9003 (6x6, coords, 500 episodes; run_dqn_diag.sh, dqn_diag_report.py, dqn_diag.png). Nothing below changes any model, environment or hyper-parameter; old modes give bit-identical results with and without the diagnostics.
Audit findings (3 seeds, descriptive; these seeds are never used for calibration or evaluation): (A) sigma_m falls with visits: Spearman(sigma_m, -log(1+visits)) = +0.30 (greedy), +0.81 (mopo_sm), +0.46 (rd_sigma_h, rho=1). Under greedy the ensemble AGREES on the proxy trap (mean sigma_m into the trap 0.40; actions visited >= 100 times: 0.42) and DISAGREES on the rarely visited goal-directed actions (1.14; never visited: 1.08). So sigma_m behaves as epistemic uncertainty, with the caveat that the pattern flattens in runs where the agent visits the goal often. (B) the learned sigma_h tracks the simulated annotator disagreement (corr 0.96 greedy, 0.86 rd_sigma_h, on visited (cell,action)), but UNDER-estimates it at the trap/unsafe cells when the agent avoids them (0.49 vs 0.72; 0.71 vs 0.98). At rho=0 it is flat (0.18) as it should be. (C) Under rd_sigma_h (rho=1, lambda=10) the ensemble value of actions into the goal exceeds that into the trap from episode 50 on (5.8 vs 4.4 at 500); under greedy the trap value dominates (35 vs 15). mopo_sm at lambda=10 avoids the trap but does not reach the goal (it loiters): over-penalisation, not hacking.
Confound found: with 3 diagnostic seeds, rd_sigma_h at lambda=10 reached the goal in 2/3 seeds at rho=0 (constant disagreement) and in 2/3 seeds with a SHUFFLED sigma_h at rho=1, versus 3/3 with the informative sigma_h. A constant or uninformative sigma_h still rescales rewards (positive rewards shrink, the step cost grows), i.e. adds time pressure; rho=0 is not a neutral control, as the tabular study already showed for episodic tasks.
Amendments to the protocol of Addendum 14: (1) NEW CONTROL ARM: shuffled sigma_h (--shuffle_sh 1): sigma_h is read from a fixed random permutation of the cells (same marginal distribution, no informational link); evaluated at rho=1 for rd_sigma_h and rd_subtract at the SAME lambda* as the real discount (no recalibration). (2) The informativeness claim in the neural setting rests on the paired contrast real-minus-shuffled (seed-paired bootstrap), not on the rho=0 cells; rho=0 is still reported. (3) P14e is WITHDRAWN (given the diagnostic seeds it is likely to fail for a reason unrelated to informativeness) and replaced by: P14e'. rd_sigma_h at lambda* minus its shuffled control is positive with a paired CI excluding 0 [50%]. If P14e' fails, the neural result is attributed to generic reward shrinkage / time pressure and the claim of informativeness is not made for the neural setting. (4) rd_unsigned (plain r*w; shrinks negative rewards) is added as a separate mode, calibrated by the same rule, never merged with the sign-safe form. (5) The audit (A)-(C) is repeated on the final calibrated configurations (greedy, mopo_sm, rd_sigma_h at lambda*, 3 seeds from the evaluation set) and reported in an appendix; no threshold gates it. (6) The full calibration table is reported for every mode, including modes for which no lambda reached 0.8.
Scope statement (to appear in the paper): this tests whether the mechanism survives ONE DQN architecture (5-head MLP ensemble, learned sigma_h network, coordinate inputs) on ONE gridworld trap with simulated annotators; it is not evidence about function approximation in general.

# Tabular experiments (paper Sections 3, 5.1-5.5, Appendix A)

**These files were not available when this repository was assembled. Add them from your local copy before making the repository public.**
The paper's headline tabular results (goal rate 20/20 on 6x6, the decision-time filter at 0/20, the four model-uncertainty-only baselines) and the theory checks come from this folder.

Already included: `env.py` (GridWorld, identical to the one used by the DQN pack), `env_cont.py` (continuing variant: goal does not end the episode) and `contraction_check.py` with its saved output (reproduces Lemma 1's 1.31 / 7.67; recovered from a Colab notebook), `verify_theory.py` with its output (RECONSTRUCTED on 2026-12-09 because the original could not be found; it reproduces the paper's Lemma 1(i), Prop 2 identities, Prop 3 thresholds 1.821/2.379/3.065, Prop 4 and Obs 1; it does NOT reproduce the paper's Prop 5 delta values 0.011/0.020 or the 97/300 count of Prop 2(c) - see the DIFF/INFO lines), and `vi_cont.py` with its output (value iteration for the continuing task; uses only `env.py`; this is the later T=100, goals>=3 version, whereas Addendum 8 fixed its predictions with T=60, goals>=2).

Still to add:
- `config.py` (the one used in the rerun)
- the training script that supports modes `greedy`, `uard`, `rd_sigma_h`, `rd_subtract` and the four `sigma_m`-only baselines (not `train_uard_v2.py`, which has no `rd_subtract`)
- `analyze_add11.py` and `add11_results.txt` (Addendum 13 baselines)
- `vi_check.py` (episodic value iteration behind the 39/43 count) and the learned-policy results needed for the 28/36 count (the continuing VI itself is now `vi_cont.py`)
- per-seed result files for seeds 1-20 (evaluation), 9001-9010 (calibration), 301-310 and 401-420 (continuing and baselines), as named in `prereg/PREREGISTRATION_addenda_1-14b.md`

Then fill in the three "add" cells in the top-level `README.md`.

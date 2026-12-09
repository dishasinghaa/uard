# When does annotator disagreement protect against reward misspecification?

Code, pre-registrations and raw results for the paper *When Does Annotator Disagreement Protect Against Reward Misspecification? Objective-Level versus Decision-Time Uncertainty Discounting* (arXiv:2604.26360, v3).

This repository replaces the code of earlier versions (v1/v2). The MuJoCo and nine-baseline results of those versions could not be reproduced from learning-based runs and are withdrawn; nothing from them is included here.

## What the paper claims, in one paragraph

A penalty driven by annotator disagreement can help for three separable reasons: *where* it enters the learner (inside the Bellman backup versus at decision time), whether the disagreement carries *information* about the proxy/true reward gap, and whether it merely makes steps costly (*time pressure* in episodic tasks). The paper tests each, with pre-registered predictions and the misses reported. It does **not** show a gain on real annotators (MultiPref, a language-model judge): both are reported as nulls.

## Layout and how it maps to the paper

| Paper section | Folder | Entry point | Results |
|---|---|---|---|
| 3 Theory (Props 1-5, Appendix A) | `tabular/` | `verify_theory.py`, `contraction_check.py` | *add, see `tabular/README.md`* |
| 5.1-5.5 Tabular gridworlds, value-iteration prediction, model-uncertainty baselines | `tabular/` | *add, see `tabular/README.md`* | *add* |
| 5.6 Neural (DQN) replication, Appendix B-C | `neural_dqn/` | `run_dqn_calib.sh` -> `dqn_calib_pick.py` -> `run_eval.sh` -> `dqn_eval_report.py` | `neural_dqn/results/` |
| 5.6 matched-penalty diagnostic (Addendum 17), Table 12 | `neural_dqn/diagnostic/` | `run_diag.sh`, `dqn_diag_report.py`, `dqn_diag_paired.py` | `neural_dqn/diagnostic/results/` |
| 5.7 Frozen language-model prior | `evidence_task/` | `qwen_priors.py` (GPU, once) -> `run_all.sh` | `evidence_task/results/` |
| 5.8 MultiPref | `real_annotators/` | `mp_extract.py` (GPU) -> `mp_uard.py` (CPU) | *add your result CSVs* |
| 5.8 Language-model judge as annotator | `real_annotators/` | `qwen_annot.py` (GPU) -> `mp_uard_ai.py` (CPU) | `real_annotators/results/qwen_annot.npz` |
| 5.8 Code-selection test (inconclusive) | `code_selection/` | `ch_select.py`, `judge_gate.py`, `ep_dataset.py` | `code_selection/results/` |
| Appendix D Pre-registration record | `prereg/` | | |

## Pre-registrations

`prereg/` holds every pre-registration file. Each was written before the runs it covers, and the paper reports the predictions that missed.
`PREREGISTRATION_addenda_1-14b.md` (tabular, continuing task, baselines, DQN); Addenda 15 (frozen-LLM task), 16 (MultiPref), 17 (post hoc DQN diagnostic), 18 (judge as annotator); `CH_SELECT_PREREG.md` (code selection).
Addendum 17 is labelled post hoc in its own text.

## Running

Python 3.10+, `pip install -r requirements.txt`. Scripts are self-contained and take their paths from the working directory.
- **DQN** (CPU, about 2 h calibration, 1.5 h evaluation on 4 cores): `bash run_dqn_calib.sh 4`, copy the calibrated lambda into `dqn_eval_jobs.txt` (already filled with the values used), then `bash run_eval.sh 4`.
- **Diagnostic** (CPU, about 35 min on 4 cores): `cd neural_dqn/diagnostic && cp ../train_dqn.py ../env.py . && bash run_diag.sh 4`; then `python3 dqn_diag_paired.py ref_summary.jsonl results/diag_summary.jsonl`.
- **Frozen-LLM task**: `python qwen_priors.py` on a T4 (about 1 min) writes `qwen_priors.json`, then `bash run_all.sh` (CPU, 10-15 min).
- **MultiPref / judge**: GPU stage on Kaggle or Colab with internet, CPU analysis afterwards. See the docstring at the top of each script.

Everything uses fixed seeds listed in the corresponding pre-registration. Model: `Qwen/Qwen2.5-3B-Instruct` (frozen) for the language-model experiments, `Qwen/Qwen2.5-1.5B-Instruct` embeddings for MultiPref.

## Status and caveats

- The tabular code and result files are not yet in this repository (see `tabular/README.md`).
- Annotators in the gridworld and frozen-LLM experiments are **simulated**; informativeness is a parameter we set. The two real-annotator tests are nulls.
- In the neural replication a constant penalty at a matched level reaches the goal as often as the informed one (time pressure); the DQN does not establish informativeness.
- Generated code in `code_selection/` is untrusted: run it only in a disposable environment.

## License

MIT (see `LICENSE`).

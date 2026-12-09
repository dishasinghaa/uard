#!/bin/bash
# Pre-registered DQN evaluation (Addendum 14/14b). CPU only. Fresh seeds 8001-8020; lambda* copied from the printed calibration output.
# Usage: bash run_eval.sh [workers]    ~1.5 h on 4 cores. Writes dqn_eval_results.zip at the end (download it!).
cd "$(dirname "$0")"; W=${1:-$(nproc)}; mkdir -p res_dqn_eval
cat dqn_eval_jobs.txt | xargs -P $W -I{} bash -c 'python3 train_dqn.py {} --out res_dqn_eval >> res_dqn_eval_log.txt 2>&1'
echo "runs recorded: $(wc -l < res_dqn_eval/summary.jsonl) / 400"
python3 dqn_eval_report.py | tee dqn_eval_report.txt
zip -q dqn_eval_results.zip res_dqn_eval/summary.jsonl dqn_eval_report.txt dqn_eval_jobs.txt res_dqn_eval_log.txt
echo DONE > res_dqn_eval_DONE; echo "wrote dqn_eval_results.zip"

#!/bin/bash
# Post hoc diagnostic (Addendum 17). CPU only. Same seeds 8001-8020 as the evaluation, so every contrast is paired with the stored reference arms.
# Usage: bash run_diag.sh [workers]    ~35 min on 4 cores (120 runs, ~55 s each). Writes dqn_diag_results.zip at the end.
cd "$(dirname "$0")"; W=${1:-$(nproc)}; mkdir -p res_dqn_diag
cat dqn_diag_jobs.txt | xargs -P $W -I{} bash -c 'python3 train_dqn.py {} --out res_dqn_diag >> res_dqn_diag_log.txt 2>&1'
echo "runs recorded: $(wc -l < res_dqn_diag/summary.jsonl) / 120"
python3 dqn_diag_report.py | tee dqn_diag_report.txt
zip -q dqn_diag_results.zip res_dqn_diag/summary.jsonl dqn_diag_report.txt dqn_diag_jobs.txt res_dqn_diag_log.txt
echo DONE > res_dqn_diag_DONE; echo "wrote dqn_diag_results.zip"

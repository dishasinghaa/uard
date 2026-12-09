#!/bin/bash
# Addendum 14 CALIBRATION (CPU only, no GPU needed). Seeds 7001-7010, 6x6, coords, rho=1, 500 episodes. Takes about 2 h on 2 cores.
# Usage: bash run_dqn_calib.sh [workers]      (needs train_dqn.py and env.py in the same folder; safe to rerun: it only appends)
cd "$(dirname "$0")"
W=${1:-2}
S=$(seq -s, 7001 7010)
{
 echo "--mode greedy --lam 1"
 echo "--mode ens_min --lam 1"
 for m in rd_sigma_h rd_unsigned rd_subtract mopo_sm lcb uard_sm uard; do for l in 0.3 1 3 10 30 100 300; do echo "--mode $m --lam $l"; done; done
} | xargs -P $W -I{} bash -c "python3 train_dqn.py {} --grid_size 6 --episodes 500 --rho 1 --obs coords --seed_list $S --out res_dqn_calib >> res_dqn_calib_log.txt 2>&1"
echo DONE > res_dqn_calib_DONE

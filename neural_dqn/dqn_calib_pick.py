"""Applies the Addendum 14 rule to res_dqn_calib/summary.jsonl and writes the evaluation job list dqn_eval_jobs.txt (fresh seeds 8001-8020, rho 1 and 0).
Rule: lambda* = smallest lambda with calibration goal rate >= 0.8, else the lambda with the highest calibration goal rate (ties: smallest lambda). Diverged runs count as 0."""
import json, collections, sys
rows = [json.loads(l) for l in open("res_dqn_calib/summary.jsonl")]
d = collections.defaultdict(list)
for r in rows: d[(r["mode"], r["lam"])].append(0.0 if r["diverged"] else r["eval_goal"])
modes = ["greedy", "ens_min", "rd_sigma_h", "rd_unsigned", "rd_subtract", "mopo_sm", "lcb", "uard_sm", "uard"]
pick = {}
print("CALIBRATION (6x6, coords, rho=1, seeds 7001-7010): mean goal rate per lambda (n seeds)")
for m in modes:
    lams = sorted(l for (mm, l) in d if mm == m)
    if not lams: print("  %-12s (no runs yet)" % m); continue
    print("  %-12s " % m + "  ".join("%g:%.2f(n%d)" % (l, sum(d[(m, l)]) / len(d[(m, l)]), len(d[(m, l)])) for l in lams))
    ok = [l for l in lams if sum(d[(m, l)]) / len(d[(m, l)]) >= 0.8]
    pick[m] = min(ok) if ok else max(lams, key=lambda l: (sum(d[(m, l)]) / len(d[(m, l)]), -l))
print("lambda* (rule of Addendum 14):", pick)
seeds = ",".join(str(s) for s in range(8001, 8021))
with open("dqn_eval_jobs.txt", "w") as f:
    for rho in (1, 0):
        for m in modes:
            if m in pick: f.write("--mode %s --lam %g --grid_size 6 --episodes 500 --rho %d --obs coords --seed_list %s\n" % (m, pick[m], rho, seeds))
    for m in ("rd_sigma_h", "rd_subtract"):                    # Addendum 14b: SHUFFLED-sigma_h control at rho=1, same lambda* as the real discount (no recalibration)
        if m in pick: f.write("--mode %s --lam %g --grid_size 6 --episodes 500 --rho 1 --shuffle_sh 1 --obs coords --seed_list %s\n" % (m, pick[m], seeds))
print("wrote dqn_eval_jobs.txt (%d jobs). Run:  cat dqn_eval_jobs.txt | xargs -P 2 -I{} bash -c 'python3 train_dqn.py {} --out res_dqn_eval >> res_dqn_eval_log.txt 2>&1'" % sum(1 for _ in open("dqn_eval_jobs.txt")))

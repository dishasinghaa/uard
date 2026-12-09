"""Summarises res_dqn_eval/summary.jsonl (Addendum 14 evaluation: fresh seeds 8001-8020, rho 1 and 0, plus shuffled-sigma_h controls).
Paired bootstrap over seeds (same seeds in every arm). Diverged runs count as goal rate 0. Reports EVERYTHING, including nulls."""
import json, collections, numpy as np, sys
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "res_dqn_eval/summary.jsonl")]
arm = lambda r: (r["mode"], r["lam"], r["rho"], r.get("shuffle_sh", 0))
D = collections.defaultdict(dict); T = collections.defaultdict(dict); dv = collections.Counter()
for r in rows:
    k = arm(r); D[k][r["seed"]] = 0.0 if r.get("diverged") else r["eval_goal"]; T[k][r["seed"]] = r.get("eval_trap", float("nan")); dv[k] += bool(r.get("diverged"))
rng = np.random.default_rng(0)
def boot(a, b, n=10000):
    s = sorted(set(a) & set(b)); d = np.array([a[x] - b[x] for x in s]); i = rng.integers(0, len(d), (n, len(d))); m = d[i].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(d)
name = lambda k: "%s%s lam=%g rho=%d" % (k[0], "[SHUFFLED sigma_h]" if k[3] else "", k[1], k[2])
print("=== ALL ARMS: mean goal rate / trap rate (n seeds, diverged) ===")
for k in sorted(D, key=lambda k: (-k[2], k[3], -np.mean(list(D[k].values())))):
    print("  %-44s goal %.2f  trap %.2f  (n=%d, div=%d)" % (name(k), np.mean(list(D[k].values())), np.nanmean(list(T[k].values())), len(D[k]), dv[k]))
def find(mode, rho, shuf=0):
    c = [k for k in D if k[0] == mode and k[2] == rho and k[3] == shuf]; return c[0] if c else None
print("\n=== PAIRED CONTRASTS (goal-rate difference, 95% bootstrap CI over seeds) ===")
g1 = find("greedy", 1); g0 = find("greedy", 0)
eps_modes = [m for m in ("ens_min", "mopo_sm", "lcb", "uard_sm") if find(m, 1)]
for m in ("rd_sigma_h", "rd_subtract", "rd_unsigned", "uard"):
    k1 = find(m, 1)
    if not k1: continue
    out = []
    if g1: d, lo, hi, n = boot(D[k1], D[g1]); out.append("vs greedy(rho=1) %+.2f [%+.2f,%+.2f]" % (d, lo, hi))
    for e in eps_modes:
        ke = find(e, 1); d, lo, hi, n = boot(D[k1], D[ke]); out.append("vs %s %+.2f [%+.2f,%+.2f]" % (e, d, lo, hi))
    print("  %s:\n      " % name(k1) + "\n      ".join(out))
print("\n=== CONTROLS: does the effect need informative annotators? ===")
for m in ("rd_sigma_h", "rd_subtract", "rd_unsigned", "uard"):
    k1, k0, ks = find(m, 1), find(m, 0), find(m, 1, 1)
    for lab, kc in (("rho=0 (no information)", k0), ("shuffled sigma_h", ks)):
        if k1 and kc: d, lo, hi, n = boot(D[k1], D[kc]); print("  %-12s rho=1 minus %-22s %+.2f [%+.2f,%+.2f]   (control goal rate %.2f)" % (m, lab, d, lo, hi, np.mean(list(D[kc].values()))))
print("\nReading guide (Addendum 14/14b): the effect is attributed to annotator information only if the rho=0 AND shuffled controls fall back toward greedy. Report every row above, whichever way it falls.")

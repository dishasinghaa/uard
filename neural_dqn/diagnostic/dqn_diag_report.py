"""Addendum 17 report. Reads ref_summary.jsonl (stored evaluation arms) + res_dqn_diag/summary.jsonl (new arms). Dedups by seed. Paired bootstrap over seeds."""
import json, collections, numpy as np, os
rng = np.random.default_rng(17)
def load(p):
    D = collections.defaultdict(dict)
    if not os.path.exists(p): return D
    for l in open(p):
        if l.strip():
            r = json.loads(l); D[(r['mode'], r['lam'], r['rho'], r.get('shuffle_sh', 0))][r['seed']] = r
    return D
D = load('ref_summary.jsonl'); N = load('res_dqn_diag/summary.jsonl')
for k, v in N.items(): D[k].update(v)
def m(k, f): v = D[k]; return np.mean([f(r) for r in v.values()]) if v else float('nan')
def boot(a, b, f):
    s = sorted(set(D[a]) & set(D[b]))
    if not s: return (float('nan'),) * 3
    d = np.array([f(D[a][x]) - f(D[b][x]) for x in s]); i = rng.integers(0, len(d), (10000, len(d))); mm = d[i].mean(1)
    return d.mean(), np.percentile(mm, 2.5), np.percentile(mm, 97.5)
G = lambda r: r['eval_goal']; T = lambda r: r['eval_trap']; R = lambda r: r['eval_true']
def row(nm, k): print("  %-46s n=%2d  goal %.2f  trap/ep %5.2f  true return %6.2f" % (nm, len(D[k]), m(k, G), m(k, T), m(k, R)))
print("sigma_h level (all 144 cell-action pairs, from the annotator model): rho=1 mean 0.259 (16 pairs ~0.97, rest 0.177); rho=0 mean 0.177 everywhere -> mean-matched lambda for rho=0 is 10*0.259/0.177 = 14.6\n")
print("=== SUBTRACTIVE (r - lam*0.5*sigma_h) ===")
row("informed rho=1, lam=10", ('rd_subtract', 10, 1, 0)); row("shuffled sigma_h rho=1, lam=10", ('rd_subtract', 10, 1, 1))
for lam in (10, 15, 20, 30, 50): row("CONSTANT penalty rho=0, lam=%d" % lam, ('rd_subtract', lam, 0, 0))
print("\n  paired contrasts on goal rate (CI over seeds):")
for lam in (10, 15, 20, 30, 50):
    k = ('rd_subtract', lam, 0, 0)
    if D[k]:
        a = boot(('rd_subtract', 10, 1, 1), k, G); b = boot(('rd_subtract', 10, 1, 0), k, G)
        print("    rho=0 lam=%-2d : shuffled minus constant %+.2f [%+.2f,%+.2f]   informed minus constant %+.2f [%+.2f,%+.2f]" % ((lam,) + a + b))
print("\n=== SIGN-SAFE RECIPROCAL (r - (1-w)|r|) ===")
row("informed rho=1, lam=10", ('rd_sigma_h', 10, 1, 0)); row("shuffled sigma_h rho=1, lam=10", ('rd_sigma_h', 10, 1, 1))
for lam in (10, 30, 100): row("CONSTANT penalty rho=0, lam=%d" % lam, ('rd_sigma_h', lam, 0, 0))
print("\n=== PRE-REGISTERED VERDICT (decision rule written before the run) ===")
missing=[k for k in [("rd_subtract",l,0,0) for l in (15,20,30,50)]+[("rd_sigma_h",l,0,0) for l in (30,100)] if len(D[k])<20]
if missing:
    print("INCOMPLETE: arms with <20 seeds:", missing, "-> no verdict yet; rerun the report when all runs are done."); raise SystemExit
sub = {lam: m(('rd_subtract', lam, 0, 0), G) for lam in (15, 20, 30, 50)}
best = max(sub[l] for l in (15, 20, 30)); anyhi = max(sub.values())
if best >= 0.80: v = "E1 SUPPORTED: a constant penalty at the mean-matched level reproduces the shuffled result (goal >= 0.80 at lam in 15-30). The shuffled recovery is explained by the penalty LEVEL (time pressure), and the rho=0 control at lam=10 was not mean-matched. Informativeness then rests on trap visits / true return / the tabular dose-response, not on goal rate."
elif anyhi <= 0.30: v = "E1 NOT SUPPORTED: constant penalties up to lam=50 stay <= 0.30 while shuffled reaches 0.95. The level of the penalty is not the explanation; the recovery stays UNEXPLAINED (report as such)."
else: v = "E1 PARTIAL: constant penalties recover partially (between 0.30 and 0.80). Report as partial: level explains part, not all."
print(v)
ss = {lam: m(('rd_sigma_h', lam, 0, 0), G) for lam in (10, 30, 100)}
print("Sign-safe rho=0 by lam:", {k: round(x, 2) for k, x in ss.items()}, "-> time-pressure reading (Prop 3) %s" % ("supported: goal rate changes with lam at rho=0" if max(ss.values()) - min(ss.values()) >= 0.20 else "not supported: flat in lam"))
print("\nThis is POST HOC (same seeds as the evaluation, used for pairing). It explains a control result; it does not add a new headline claim.")

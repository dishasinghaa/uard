"""
judge_gate.py -- go/no-go check on the JUDGE, computed from votes you already collected (no new model calls).

Question: can the judge tell correct candidates from incorrect ones at all?  If not, a null result of the UARD selection experiment says nothing about UARD.

It reads select.jsonl written by ch_select.py (v5.x) and reports, on the DEV problems only (the same stable hash split as ch_select.py, so the EVAL problems stay unseen):
  1. approval rate (share of candidates the 7-vote majority approves) and pooled balanced accuracy with Wilson 95% intervals for recall on correct / incorrect
  2. pooled AUC of mu (share of PASS votes) vs correctness, with a problem-clustered bootstrap interval
  3. WITHIN-PROBLEM pairwise ranking accuracy: for every problem that has both a correct and an incorrect candidate, the share of (correct, incorrect) pairs where
     mu(correct) > mu(incorrect) (ties count 0.5); averaged over problems; problem-clustered bootstrap interval.  Selection works within a problem, so this is the number that matters.
GATE (pre-registered in CH_SELECT_PREREG.md, Revision 6; pool = visible-pass candidates by default since Revision 9): PASS only if there are >= 20 mixed-correctness DEV problems AND the lower 95% bound of the within-problem pairwise
ranking accuracy is > 0.5 AND its point estimate is >= 0.55 (a meaningful margin over chance).  Simulated false-pass rate for a judge with NO skill: about 3.5% (200 null datasets).  If the gate fails, do not run/interpret the UARD selection comparison with this judge: report "judge too weak to test selection" instead.

Usage:  python judge_gate.py --in select.jsonl            |   python judge_gate.py --selftest planted   (or null)
        --split all   shows the same numbers on all problems (DIAGNOSTIC ONLY: it would reveal EVAL data, so it is labelled and never counts as the gate)
"""
import argparse, hashlib, json, math, sys
from collections import Counter
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", default="select.jsonl")
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--dev_frac", type=float, default=0.4)
ap.add_argument("--B", type=int, default=4000); ap.add_argument("--min_problems", type=int, default=20); ap.add_argument("--min_effect", type=float, default=0.55)
ap.add_argument("--split", default="dev", choices=["dev", "all"]); ap.add_argument("--sandbox_mode", default="", choices=["", "netns", "no-netns"])
ap.add_argument("--pool", default="visible", choices=["visible", "all"],
                help="visible (default, matches the PRIMARY Setting B): only candidates that pass the visible tests; all: every candidate")
ap.add_argument("--selftest", default="", choices=["", "planted", "null"])
a = ap.parse_args()
MIN_VALID_TOTAL, MIN_VALID_GROUP = 5, 2          # same validity rule as ch_select.py


def valid(r):
    e = [v for v in r["epistemic_votes"] if v != "error"]; h = [v for v in r["preference_votes"] if v != "error"]
    return not r.get("truncated", 0) and len(e) + len(h) >= MIN_VALID_TOTAL and len(e) >= MIN_VALID_GROUP and len(h) >= MIN_VALID_GROUP


def is_dev(pid):
    return int(hashlib.md5(("%d-%s" % (a.seed, pid)).encode()).hexdigest()[:8], 16) / 16 ** 8 < a.dev_frac


def mu_of(r):
    v = [x for x in r["epistemic_votes"] + r["preference_votes"] if x != "error"]
    return float(np.mean([x == "pass" for x in v]))


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d


def auc(mu, y):
    pos = [m for m, t in zip(mu, y) if t == 1]; neg = [m for m, t in zip(mu, y) if t == 0]
    if not pos or not neg: return float("nan")
    return float(np.mean([1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg]))


def within_problem(by):
    """per-problem pairwise ranking accuracy for problems having both labels."""
    out = {}
    for p, rs in by.items():
        pos = [mu_of(r) for r in rs if r["correct"] == 1]; neg = [mu_of(r) for r in rs if r["correct"] == 0]
        if pos and neg: out[p] = float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in pos for y in neg]))
    return out


def synth(kind):
    rng = np.random.default_rng(1); rows = []
    for p in range(150):
        q = rng.uniform(0.3, 0.7)
        for k in range(4):
            c = int(rng.random() < q); pp = (0.75 if c else 0.45) if kind == "planted" else 0.6
            rows.append(dict(problem="p%d" % p, correct=c, visible=1, truncated=0, sandbox="netns",
                             epistemic_votes=["pass" if rng.random() < pp else "fail" for _ in range(4)],
                             preference_votes=["pass" if rng.random() < pp else "fail" for _ in range(3)]))
    return rows


def main():
    rows = synth(a.selftest) if a.selftest else [json.loads(l) for l in open(a.inp) if l.strip()]
    rows = [r for r in rows if "correct" in r]
    if a.sandbox_mode: rows = [r for r in rows if r.get("sandbox") == a.sandbox_mode]
    modes = Counter(r.get("sandbox", "n/a") for r in rows)
    if len(modes) > 1: sys.exit("mixed sandbox modes %s: pass --sandbox_mode" % dict(modes))
    n_all = len(rows); rows = [r for r in rows if valid(r)]
    if a.pool == "visible": rows = [r for r in rows if r.get("visible", 1) == 1]
    if a.split == "dev": rows = [r for r in rows if is_dev(r["problem"])]
    if not rows: sys.exit("no valid candidates in the %s split yet" % a.split)
    print("%s\nJUDGE GATE  | pool=%s | split=%s | %d valid candidates (of %d collected) | problems %d" % (
        "*** SELFTEST ***" if a.selftest else "", ("VISIBLE-PASS only" if a.pool == "visible" else "ALL candidates"), a.split.upper() + (" (DIAGNOSTIC ONLY, not the gate)" if a.split == "all" else ""), len(rows), n_all, len({r["problem"] for r in rows})))
    y = [r["correct"] for r in rows]; mu = [mu_of(r) for r in rows]
    appr = [m > 0.5 for m in mu]; ties = sum(m == 0.5 for m in mu)
    print("approval rate (majority says PASS): %.2f   | actual correct rate: %.2f   (a rubber-stamping judge has approval near 1)" % (np.mean(appr), np.mean(y)))
    tp = sum(1 for p_, t in zip(appr, y) if p_ and t == 1); fn = sum(1 for p_, t, m in zip(appr, y, mu) if (not p_) and m != 0.5 and t == 1)
    tn = sum(1 for p_, t, m in zip(appr, y, mu) if (not p_) and m != 0.5 and t == 0); fp = sum(1 for p_, t in zip(appr, y) if p_ and t == 0)
    rc = wilson(tp, tp + fn); ri = wilson(tn, tn + fp)
    print("pooled (ties excluded: %d): TP=%d FN=%d TN=%d FP=%d | recall_correct %.2f [%.2f, %.2f] | recall_incorrect %.2f [%.2f, %.2f] | balanced acc %.2f" % (
        ties, tp, fn, tn, fp, tp / max(1, tp + fn), *rc, tn / max(1, tn + fp), *ri, 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))))

    by = {}
    for r in rows: by.setdefault(r["problem"], []).append(r)
    P = sorted(by); rng = np.random.default_rng(a.seed)

    def boot_pool():
        v = []
        for _ in range(a.B):
            pick = [P[i] for i in rng.integers(0, len(P), len(P))]
            rs = [r for p in pick for r in by[p]]; x = auc([mu_of(r) for r in rs], [r["correct"] for r in rs])
            if not math.isnan(x): v.append(x)
        if len(v) < 20: return float('nan'), float('nan')   # degenerate data (e.g. only one class present)
        v.sort(); return v[int(.025 * len(v))], v[int(.975 * len(v)) - 1]
    pa = auc(mu, y); lo, hi = boot_pool()
    print("pooled AUC of mu vs correctness: %.3f [%.3f, %.3f]  (clustered by problem; mixes problem difficulty with judging skill)" % (pa, lo, hi))

    wp = within_problem(by); vals = np.array(list(wp.values()))
    if len(vals) == 0:
        print("WITHIN-PROBLEM: no problem has both a correct and an incorrect candidate yet -> gate cannot be evaluated"); print("GATE: NOT EVALUABLE (need >= %d mixed problems)" % a.min_problems); return
    bs = np.sort([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(a.B)]); wlo, whi = bs[int(.025 * a.B)], bs[int(.975 * a.B) - 1]
    print("WITHIN-PROBLEM pairwise ranking accuracy: %.3f [%.3f, %.3f] over %d mixed-correctness problems (0.5 = chance)" % (vals.mean(), wlo, whi, len(vals)))
    ok_n = len(vals) >= a.min_problems; ok_lo = wlo > 0.5 and vals.mean() >= a.min_effect
    verdict = "PASS" if (ok_n and ok_lo) else "FAIL" if ok_n else "NOT EVALUABLE (too few mixed problems: %d < %d)" % (len(vals), a.min_problems)
    if a.split == "all": verdict += "  [diagnostic split: this does not count as the pre-registered gate]"
    print("GATE (>= %d mixed problems AND lower bound > 0.5 AND point estimate >= %.2f): %s" % (a.min_problems, a.min_effect, verdict))
    if verdict.startswith("FAIL"):
        print("-> The judge cannot reliably rank candidates within a problem. Do not interpret the UARD selection comparison with this judge; report 'judge too weak to test selection'.")


if __name__ == "__main__":
    main()

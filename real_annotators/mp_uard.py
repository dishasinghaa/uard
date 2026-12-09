#!/usr/bin/env python3
"""
mp_uard.py (CPU) -- Stage B of Addendum 16: does weighting preference pairs by REAL annotator disagreement improve a reward model's agreement with expert GOLD?
proxy  = the two normal-crowdworker annotators (label = sign of their mean 5-point score; ties dropped)
gold   = the two expert annotators when both give the same non-tie direction (evaluation only; never used for training except the privileged reference arm)
sigma_h(pair) = sd of the two normal scores = |n1-n2|/sqrt(2), normalised to mean 1 on the training set.     Reward model = logistic Bradley-Terry head on frozen-LM embedding differences (PCA-256).
Arms: unweighted | uard w=1/(1+lam*sigma_h) | filter (drop pairs with |n1-n2|>tau) | eps_only w=1/(1+lam*sigma_m) (bootstrap-ensemble margin sd: the epistemic analogue) |
      uard_shuffled (sigma_h permuted across pairs) | expert_privileged (sigma from the EXPERTS' disagreement: upper reference, not deployable)
Protocol: prompt-grouped split train 60 / cal 15 / test 25 ; hyper-parameter per arm chosen on cal GOLD accuracy ; reported on test.  Split 0 is the PRIMARY (cluster bootstrap over prompts);
splits 1..S-1 are secondary (overlapping, so their CI is optimistic).
"""
import argparse, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
LAMS = [0.3, 1, 3, 10]; TAUS = [0, 1, 2, 3]; CS = [0.003, 0.03, 0.3]; NPC = 256; BOOT = 10

def mock(n=9000, d=96, seed=0):
    """SYNTHETIC data with planted structure, only to test the code. NOT evidence. Normal-annotator noise is heteroscedastic per pair, so disagreement is informative by construction."""
    r = np.random.default_rng(seed); w = r.normal(size=d); EA = r.normal(size=(n, d)); EB = r.normal(size=(n, d)); u = 0.5 * (EA - EB) @ w / np.sqrt(d)
    hard = r.random(n) < 0.35
    def ann(noise): return np.clip(np.round(2 * (u + r.normal(size=n) * noise) / 1.0), -2, 2).astype(int)
    nz = np.where(hard, 4.0, 0.4)
    P = pd.DataFrame(dict(comparison_id=np.arange(n), prompt_id=np.arange(n) // 2, source="mock", n1=ann(nz), n2=ann(nz), e1=ann(0.5), e2=ann(0.5)))
    return P, EA.astype("float32"), EB.astype("float32")

def fit(X, y, w, C):
    m = w > 0
    if m.sum() < 50 or len(np.unique(y[m])) < 2: return np.zeros(X.shape[1])
    return LogisticRegression(C=C, fit_intercept=False, max_iter=300).fit(X[m], y[m], sample_weight=w[m]).coef_[0]

def one_split(P, EA, EB, seed):
    rng = np.random.default_rng(seed); pid = P["prompt_id"].values; up = rng.permutation(np.unique(pid)); k = len(up)
    grp = {p: ("tr" if i < .60 * k else "ca" if i < .75 * k else "te") for i, p in enumerate(up)}; part = np.array([grp[p] for p in pid])
    mean_n = (P.n1 + P.n2).values / 2.0; y = (mean_n > 0).astype(int); usable = mean_n != 0
    sig_h = np.abs(P.n1 - P.n2).values / np.sqrt(2); sig_e = np.abs(P.e1 - P.e2).values / np.sqrt(2)
    gold = np.where((P.e1 * P.e2 > 0), np.sign(P.e1 + P.e2), 0); has_gold = gold != 0; gy = (gold > 0).astype(int)
    tr, ca, te = (part == "tr") & usable, (part == "ca") & has_gold, (part == "te") & has_gold
    trall = part == "tr"
    pca = PCA(min(NPC, EA.shape[1]), random_state=seed).fit(np.vstack([EA[trall], EB[trall]])); X = pca.transform(EA) - pca.transform(EB)
    X = X / (X[trall].std(0) + 1e-8)
    def norm(s): m = s[tr].mean(); return s / m if m > 0 else s
    sh, se = norm(sig_h), norm(sig_e); shuf = sh.copy(); shuf[tr] = rng.permutation(sh[tr])
    # fixed C chosen on cal gold accuracy for the UNWEIGHTED model, then shared by every arm
    accC = {C: ((X[ca] @ fit(X[tr], y[tr], np.ones(tr.sum()), C) > 0).astype(int) == gy[ca]).mean() for C in CS}; C = max(accC, key=accC.get)
    # epistemic sigma_m: sd of the bootstrap-ensemble margin on the training pairs
    idx = np.where(tr)[0]; marg = np.stack([X @ fit(X[b], y[b], np.ones(len(b)), C) for b in (rng.choice(idx, len(idx)) for _ in range(BOOT))])
    sm = marg.std(0); sm = sm / sm[tr].mean()
    arms = {"unweighted": [(0, np.ones(len(y)))],
            "uard": [(l, 1 / (1 + l * sh)) for l in LAMS], "uard_shuffled": [(l, 1 / (1 + l * shuf)) for l in LAMS],
            "eps_only": [(l, 1 / (1 + l * sm)) for l in LAMS], "expert_privileged": [(l, 1 / (1 + l * se)) for l in LAMS],
            "filter": [(t, (np.abs(P.n1 - P.n2).values <= t).astype(float)) for t in TAUS]}
    rows, corr = [], {}
    for a, grid in arms.items():
        best = None
        for hp, w in grid:
            coef = fit(X[tr], y[tr], w[tr], C); acc_ca = ((X[ca] @ coef > 0).astype(int) == gy[ca]).mean()
            if best is None or acc_ca > best[0] + 1e-12: best = (acc_ca, hp, coef)
        acc_ca, hp, coef = best; pred = (X @ coef > 0).astype(int); c = (pred == gy)
        hi = te & (sig_h > 0); lo = te & (sig_h == 0)
        rows.append(dict(split=seed, arm=a, hp=hp, C=C, cal_gold=acc_ca, test_gold=c[te].mean(), test_gold_disagreed=c[hi].mean() if hi.any() else np.nan,
                         test_gold_agreed=c[lo].mean() if lo.any() else np.nan, n_test_gold=int(te.sum())))
        corr[a] = (np.where(te)[0], c[te].astype(float))
    return rows, corr, pid

def cluster_boot(c1, c0, groups, n=5000, seed=0):
    d = c1 - c0; ug, inv = np.unique(groups, return_inverse=True); s = np.bincount(inv, d); cnt = np.bincount(inv); r = np.random.default_rng(seed)
    bs = [(s[i].sum() / cnt[i].sum()) for i in (r.integers(0, len(ug), len(ug)) for _ in range(n))]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs"); ap.add_argument("--emb"); ap.add_argument("--splits", type=int, default=20); ap.add_argument("--mock", action="store_true"); ap.add_argument("--out", default="mp_results")
    a = ap.parse_args(); t0 = time.time()
    if a.mock: P, EA, EB = mock(); print("*** MOCK DATA (planted structure) -- code test only ***")
    else: P = pd.read_csv(a.pairs); z = np.load(a.emb); EA, EB = z["EA"].astype("float32"), z["EB"].astype("float32")
    print("pairs:", len(P), " prompts:", P.prompt_id.nunique(), " normal-disagree (|n1-n2|>0): %.2f" % (np.abs(P.n1 - P.n2) > 0).mean(),
          " gold pairs (experts agree, non-tie): %.2f" % ((P.e1 * P.e2) > 0).mean(), " normal-majority == gold: %.2f" % ((np.sign(P.n1 + P.n2) == np.sign(P.e1 + P.e2))[((P.e1 * P.e2) > 0) & ((P.n1 + P.n2) != 0)]).mean())
    allrows, prim = [], None
    for s in range(a.splits):
        rows, corr, pid = one_split(P, EA, EB, s); allrows += rows
        if s == 0: prim = (corr, pid)
        print("split %d done (%.0fs)" % (s, time.time() - t0), flush=True)
    R = pd.DataFrame(allrows); R.to_csv(a.out + "_splits.csv", index=False)
    print("\n=== GATE G0: unweighted RM must beat chance on expert gold (>0.55): mean test gold acc = %.3f" % R[R.arm == "unweighted"].test_gold.mean())
    print("\n=== mean over %d splits (secondary; splits overlap, CI optimistic) ===" % a.splits)
    pv = R.pivot_table(index="split", columns="arm", values="test_gold"); rng = np.random.default_rng(0)
    tab = []
    for arm in pv.columns:
        d = (pv[arm] - pv["unweighted"]).values; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        tab.append(dict(arm=arm, test_gold=pv[arm].mean(), delta_vs_unweighted=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        on_disagreed=R[R.arm == arm].test_gold_disagreed.mean(), on_agreed=R[R.arm == arm].test_gold_agreed.mean()))
    print(pd.DataFrame(tab).sort_values("test_gold", ascending=False).round(4).to_string(index=False))
    corr, pid = prim; print("\n=== PRIMARY: split 0, paired cluster-bootstrap over prompts, delta in gold accuracy ===")
    ix, base = corr["unweighted"]
    for arm in corr:
        if arm == "unweighted": continue
        d, lo, hi = cluster_boot(corr[arm][1], base, pid[ix]); print("  %-18s delta vs unweighted %+.4f  [%+.4f, %+.4f]" % (arm, d, lo, hi))
    d, lo, hi = cluster_boot(corr["uard"][1], corr["eps_only"][1], pid[ix]); print("  uard minus eps_only   %+.4f  [%+.4f, %+.4f]" % (d, lo, hi))
    d, lo, hi = cluster_boot(corr["uard"][1], corr["filter"][1], pid[ix]); print("  uard minus filter     %+.4f  [%+.4f, %+.4f]" % (d, lo, hi))
    print("\nselected hyper-parameters (split 0):"); print(R[R.split == 0][["arm", "hp", "C", "cal_gold", "test_gold", "n_test_gold"]].round(4).to_string(index=False))

#!/usr/bin/env python3
"""
mp_uard_ai.py (CPU) -- Stage B of Addendum 18: Qwen as the annotator.  Same reward-model pipeline as mp_uard.py, but the PROXY labels come from the frozen judge and sigma_h is the judge's own disagreement.
judge: K=4 margins per pair (order x wording), clipped to +-5.   proxy label = sign(mean margin);  sigma_h = sd of the 4 clipped margins (normalised to mean 1 on train).
gold = expert annotators agree on a non-tie direction (evaluation only).   Reward model = logistic BT head on frozen Qwen2.5-1.5B embeddings (mp_emb.npz), PCA-256, as before.
Arms: unweighted | uard 1/(1+lam*sigma_h) | uard_shuffled | filter (drop the top (1-q) of sigma_h) | eps_only (bootstrap-ensemble margin sd) | conf (weights from the judge's own CONFIDENCE exp(-|mean margin|): the obvious competing baseline) | expert_privileged (upper reference)
Gates: G0 judge accuracy vs gold > 0.55 and RM accuracy > 0.55.  G1 sigma_h predicts proxy errors (AUC), and adds to confidence.  G2 = the weighting arms (PRIMARY: split 0, cluster bootstrap over prompts).
"""
import argparse, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
import mp_uard as U
CLIP = 5.0; QS = [0.5, 0.75, 0.9]

def mock(n=6000, d=96, seed=0):
    """SYNTHETIC judge with planted structure (position bias + hard items). Code test only, NOT evidence."""
    r = np.random.default_rng(seed); w = r.normal(size=d); EA = r.normal(size=(n, d)); EB = r.normal(size=(n, d)); u = 0.5 * (EA - EB) @ w / np.sqrt(d)
    hard = r.random(n) < 0.4; sc = np.where(hard, 0.3, 1.5)
    noise_sd = np.where(hard, 3.0, 0.7); M = np.stack([sc * u * 3 + (2.0 if k in (0, 2) else -2.0) * hard + r.normal(size=n) * noise_sd for k in range(4)], 1).astype("float32")
    def ann(noise): return np.clip(np.round(2 * (u + r.normal(size=n) * noise)), -2, 2).astype(int)
    P = pd.DataFrame(dict(comparison_id=np.arange(n).astype(str), prompt_id=np.arange(n) // 2, source="mock", n1=0, n2=0, e1=ann(0.5), e2=ann(0.5)))
    return P, EA.astype("float32"), EB.astype("float32"), M

def prep(P, M):
    Mc = np.clip(M, -CLIP, CLIP); mbar = Mc.mean(1); sd = Mc.std(1); return mbar, sd

def one_split(P, EA, EB, M, seed):
    rng = np.random.default_rng(seed); pid = P["prompt_id"].values; up = rng.permutation(np.unique(pid)); k = len(up)
    grp = {p: ("tr" if i < .60 * k else "ca" if i < .75 * k else "te") for i, p in enumerate(up)}; part = np.array([grp[p] for p in pid])
    mbar, sig_h = prep(P, M); y = (mbar > 0).astype(int); usable = mbar != 0; conf = np.exp(-np.abs(mbar))
    sig_e = np.abs(P.e1 - P.e2).values / np.sqrt(2)
    gold = np.where((P.e1 * P.e2 > 0), np.sign(P.e1 + P.e2), 0); has_gold = gold != 0; gy = (gold > 0).astype(int)
    tr, ca, te = (part == "tr") & usable, (part == "ca") & has_gold, (part == "te") & has_gold; trall = part == "tr"
    pca = PCA(min(U.NPC, EA.shape[1]), random_state=seed).fit(np.vstack([EA[trall], EB[trall]])); X = pca.transform(EA) - pca.transform(EB); X = X / (X[trall].std(0) + 1e-8)
    def norm(s): m = s[tr].mean(); return s / m if m > 0 else s
    sh, se, sc_ = norm(sig_h), norm(sig_e), norm(conf); shuf = sh.copy(); shuf[tr] = rng.permutation(sh[tr])
    accC = {C: ((X[ca] @ U.fit(X[tr], y[tr], np.ones(tr.sum()), C) > 0).astype(int) == gy[ca]).mean() for C in U.CS}; C = max(accC, key=accC.get)
    idx = np.where(tr)[0]; marg = np.stack([X @ U.fit(X[b], y[b], np.ones(len(b)), C) for b in (rng.choice(idx, len(idx)) for _ in range(U.BOOT))])
    sm = marg.std(0); sm = sm / sm[tr].mean()
    arms = {"unweighted": [(0, np.ones(len(y)))], "uard": [(l, 1 / (1 + l * sh)) for l in U.LAMS], "uard_shuffled": [(l, 1 / (1 + l * shuf)) for l in U.LAMS],
            "eps_only": [(l, 1 / (1 + l * sm)) for l in U.LAMS], "conf": [(l, 1 / (1 + l * sc_)) for l in U.LAMS], "expert_privileged": [(l, 1 / (1 + l * se)) for l in U.LAMS],
            "filter": [(q, (sig_h <= np.quantile(sig_h[tr], q)).astype(float)) for q in QS]}
    rows, corr = [], {}
    for aname, grid in arms.items():
        best = None
        for hp, w in grid:
            coef = U.fit(X[tr], y[tr], w[tr], C); acc_ca = ((X[ca] @ coef > 0).astype(int) == gy[ca]).mean()
            if best is None or acc_ca > best[0] + 1e-12: best = (acc_ca, hp, coef)
        acc_ca, hp, coef = best; c = ((X @ coef > 0).astype(int) == gy)
        hi = te & (sig_h > np.median(sig_h[tr])); lo = te & (sig_h <= np.median(sig_h[tr]))
        rows.append(dict(split=seed, arm=aname, hp=hp, C=C, cal_gold=acc_ca, test_gold=c[te].mean(), test_gold_highsig=c[hi].mean() if hi.any() else np.nan,
                         test_gold_lowsig=c[lo].mean() if lo.any() else np.nan, n_test_gold=int(te.sum())))
        corr[aname] = (np.where(te)[0], c[te].astype(float))
    return rows, corr, pid

def gate1(P, M):
    mbar, sd = prep(P, M); gold = np.where((P.e1 * P.e2 > 0), np.sign(P.e1 + P.e2), 0); m = (gold != 0) & (mbar != 0)
    err = (np.sign(mbar[m]) != gold[m]).astype(int); s = sd[m]; cf = np.abs(mbar[m]); votes = np.sign(M[m]); vdis = (np.abs(votes.mean(1)) < 1).astype(int)
    print("\n=== G0/G1 on %d pairs (gold & judge non-tie) ===" % m.sum())
    print("judge accuracy vs expert gold: %.3f   (G0 needs > 0.55)" % (1 - err.mean()))
    for nm, mask in (("votes unanimous", vdis == 0), ("votes split", vdis == 1)): print("  judge accuracy when %-16s %.3f   (n=%d)" % (nm, 1 - err[mask].mean(), mask.sum()))
    q = np.quantile(s, [1 / 3, 2 / 3])
    for nm, mask in (("sigma_h lowest third", s <= q[0]), ("sigma_h middle third", (s > q[0]) & (s <= q[1])), ("sigma_h top third", s > q[1])): print("  judge accuracy in %-20s %.3f   (n=%d)" % (nm, 1 - err[mask].mean(), mask.sum()))
    print("AUC of sigma_h for predicting judge error:      %.3f" % roc_auc_score(err, s)); print("AUC of low |mean margin| (judge confidence):  %.3f" % roc_auc_score(err, -cf))
    Z1 = cf[:, None]; Z2 = np.c_[cf, s]
    p1 = cross_val_predict(LogisticRegression(max_iter=300), Z1, err, cv=5, method="predict_proba")[:, 1]; p2 = cross_val_predict(LogisticRegression(max_iter=300), Z2, err, cv=5, method="predict_proba")[:, 1]
    print("5-fold AUC, confidence only %.3f  vs  confidence + sigma_h %.3f   (does disagreement add anything beyond confidence?)" % (roc_auc_score(err, p1), roc_auc_score(err, p2)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs"); ap.add_argument("--emb"); ap.add_argument("--annot"); ap.add_argument("--splits", type=int, default=20); ap.add_argument("--mock", action="store_true"); ap.add_argument("--out", default="mpai_results")
    a = ap.parse_args(); t0 = time.time()
    if a.mock: P, EA, EB, M = mock(); print("*** MOCK DATA -- code test only ***")
    else:
        P = pd.read_csv(a.pairs); z = np.load(a.emb); EA, EB = z["EA"].astype("float32"), z["EB"].astype("float32")
        q = np.load(a.annot, allow_pickle=True); pos = {str(i): j for j, i in enumerate(q["ids"])}; miss = [str(c) for c in P.comparison_id if str(c) not in pos]
        assert not miss, "%d pairs of mp_pairs.csv are not in the annotation file (e.g. %s): wrong files?" % (len(miss), miss[:3])
        M = q["M"][[pos[str(c)] for c in P.comparison_id]]; ok = ~np.isnan(M).any(1)
        print("annotated pairs: %d of %d (random subset; analysis uses only these)" % (ok.sum(), len(P))); P, EA, EB, M = P[ok].reset_index(drop=True), EA[ok], EB[ok], M[ok]
    print("pairs:", len(P), " prompts:", P.prompt_id.nunique(), " gold pairs: %.2f" % ((P.e1 * P.e2) > 0).mean())
    gate1(P, M)
    allrows, prim = [], None
    for s in range(a.splits):
        rows, corr, pid = one_split(P, EA, EB, M, s); allrows += rows
        if s == 0: prim = (corr, pid)
        print("split %d done (%.0fs)" % (s, time.time() - t0), flush=True)
    R = pd.DataFrame(allrows); R.to_csv(a.out + "_splits.csv", index=False)
    print("\n=== GATE G0: unweighted RM on expert gold (>0.55): mean test acc = %.3f" % R[R.arm == "unweighted"].test_gold.mean())
    print("\n=== mean over %d splits (secondary; overlapping, CI optimistic) ===" % a.splits)
    pv = R.pivot_table(index="split", columns="arm", values="test_gold"); rng = np.random.default_rng(0); tab = []
    for arm in pv.columns:
        d = (pv[arm] - pv["unweighted"]).values; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        tab.append(dict(arm=arm, test_gold=pv[arm].mean(), delta_vs_unweighted=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        on_highsig=R[R.arm == arm].test_gold_highsig.mean(), on_lowsig=R[R.arm == arm].test_gold_lowsig.mean()))
    print(pd.DataFrame(tab).sort_values("test_gold", ascending=False).round(4).to_string(index=False))
    corr, pid = prim; ix, base = corr["unweighted"]; print("\n=== PRIMARY: split 0, paired cluster bootstrap over prompts, delta in gold accuracy ===")
    for arm in corr:
        if arm == "unweighted": continue
        d, lo, hi = U.cluster_boot(corr[arm][1], base, pid[ix]); print("  %-18s delta vs unweighted %+.4f  [%+.4f, %+.4f]" % (arm, d, lo, hi))
    for other in ("eps_only", "conf", "filter", "uard_shuffled"):
        d, lo, hi = U.cluster_boot(corr["uard"][1], corr[other][1], pid[ix]); print("  uard minus %-14s %+.4f  [%+.4f, %+.4f]" % (other, d, lo, hi))
    print("\nselected hyper-parameters (split 0):"); print(R[R.split == 0][["arm", "hp", "C", "cal_gold", "test_gold", "n_test_gold"]].round(4).to_string(index=False))

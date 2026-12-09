"""Paired bootstrap (over seeds) of informed minus constant-penalty arms: goal, trap visits, true return.
Usage: python3 dqn_diag_paired.py ref_summary.jsonl res_dqn_diag/summary.jsonl   (10,000 resamples, seed 0)"""
import json, sys, numpy as np
ref=[json.loads(l) for l in open(sys.argv[1])]; dg=[json.loads(l) for l in open(sys.argv[2])]; allr=ref+dg
def arm(mode,lam,rho,sh=0):
    rows=sorted([r for r in allr if r['mode']==mode and r['lam']==lam and r['rho']==rho and r.get('shuffle_sh',0)==sh],key=lambda r:r['seed'])
    assert len(rows)==20 and not any(r['diverged'] for r in rows); return rows
rng=np.random.default_rng(0)
def ci(a,b,f):
    assert [r['seed'] for r in a]==[r['seed'] for r in b]
    x=np.array([r[f] for r in a])-np.array([r[f] for r in b]); m=x[rng.integers(0,20,(10000,20))].mean(1)
    lo,hi=np.percentile(m,[2.5,97.5]); return f"{x.mean():+.2f} [{lo:+.2f},{hi:+.2f}]"
def row(a,b,name): print(name," | ".join(ci(a,b,f) for f in ['eval_goal','eval_trap','eval_true']))
print("informed minus control: goal | trap visits | true return")
subI=arm('rd_subtract',10.0,1.0); sgI=arm('rd_sigma_h',10.0,1.0)
for lam in [15.0,20.0,30.0,50.0]: row(subI,arm('rd_subtract',lam,0.0),f"subtractive - const lam={lam:g}: ")
row(subI,arm('rd_subtract',10.0,1.0,1),"subtractive - shuffled: ")
for lam in [30.0,100.0]: row(sgI,arm('rd_sigma_h',lam,0.0),f"sign-safe - const lam={lam:g}: ")
row(sgI,arm('rd_sigma_h',10.0,1.0,1),"sign-safe - shuffled: ")

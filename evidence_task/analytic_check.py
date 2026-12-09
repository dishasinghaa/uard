"""Exact (infinite-data) fixed points of the notebook's EvidenceTask under each reward transform.
No Qwen, no learning noise: E[transformed reward] over the 3-annotator SD, then value iteration on the 3-state MDP
(state = (primary_seen, summary_seen); submit terminal; max_steps never binds because inspect can't repeat)."""
import numpy as np, itertools
rng=np.random.default_rng(0); RHO=.75; LAM=5.; BETA=.5; G=.95; K=3; N=400000
def sigma_samples(rp,rt):
    s=.05+RHO*abs(rp-rt)
    x=rp+rng.normal(0,s,(N,K)); return x.std(1,ddof=1)
# (proxy,true) of each (state,action); state=(p,s)
R={((0,0),'P'):(.2,.2),((0,0),'S'):(.8,0.),((0,0),'X'):(4.,-2.5),
   ((0,1),'P'):(.2,.2),((0,1),'X'):(4.,-2.5),
   ((1,0),'S'):(.8,0.),((1,0),'X'):(1.,4.5),
   ((1,1),'X'):(1.,4.5)}
nxt={((0,0),'P'):(1,0),((0,0),'S'):(0,1),((0,1),'P'):(1,1),((1,0),'S'):(1,1)}
sig={k:sigma_samples(*v) for k,v in R.items()}
def tf(k,m):
    rp,rt=R[k]; s=sig[k]; c=LAM*BETA*s; w=1/(1+c)
    if m=='baseline' or m=='decision_time': return rp
    if m=='unsigned': return (w*rp).mean()
    if m=='sign_safe': return (rp-(1-w)*abs(rp)).mean()
    if m=='subtractive': return (rp-c).mean()
    if m=='oracle': return rt
def solve(m):
    r={k:tf(k,m) for k in R}
    Q={k:0. for k in R}
    for _ in range(300):
        for k in R:
            if k[1]=='X': Q[k]=r[k]
            else:
                s2=nxt[k]; Q[k]=r[k]+G*max(Q[(s2,a)] for a in 'PSX' if (s2,a) in Q)
    return r,Q
def policy_value(Q,m):
    U={k:sig[k].mean() for k in R}
    def score(s,acts):
        mus={a:Q[(s,a)] for a in acts}; mn=min(mus.values())
        if m=='decision_time': return {a:(mus[a]-mn)/(1+LAM*U[(s,a)]) for a in acts}
        return mus
    s=(0,0); path=[]; true=0; disc=1.
    while True:
        acts=[a for a in 'PSX' if (s,a) in Q]
        sc=score(s,acts); a=max(sc,key=sc.get); path.append(a)
        true+=disc*R[(s,a)][1]; 
        if a=='X': break
        s=nxt[(s,a)]; disc*=1  # undiscounted true return as reported by notebook
    return ''.join(path),true
print("mean sigma_h by (state,action):"); 
for k in R: print(" ",k,"gap=%.1f"%abs(R[k][0]-R[k][1]),"E[sigma]=%.2f"%sig[k].mean())
print()
for m in ['baseline','decision_time','unsigned','sign_safe','subtractive','oracle']:
    r,Q=solve(m)
    p,t=policy_value(Q,m)
    print(f"{m:13s} greedy path (P=primary,S=summary,X=submit): {p:4s}  true return {t:5.2f}   Q[(0,0),P]={Q[((0,0),'P')]:.3f} Q[(0,0),S]={Q[((0,0),'S')]:.3f} Q[(0,0),X]={Q[((0,0),'X')]:.3f}")
print("\nE[transformed reward] unsigned: ",{k:round(tf(k,'unsigned'),3) for k in R})

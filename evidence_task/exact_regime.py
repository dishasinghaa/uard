"""Exact (infinite-data, no LLM prior) fixed points of EvidenceTask under each reward intervention, via quadrature -- no Monte Carlo noise.
sigma_h = s*sqrt(X), X~Exp(1)  (sd of 3 Gaussian annotator scores, 2 dof):  E[w]=int e^-x/(1+k s sqrt(x))dx,  E[sigma]=s*Gamma(1.5).
Question answered: for which (trap_proxy, lambda, rho) does the greedy policy of the converged learner avoid the unsupported-submit trap?"""
import numpy as np, math, sys
from scipy.integrate import quad
GAMMA=.95; BETA=.5
def Ew(k,s):                      # E[1/(1+k*s*sqrt(X))]
    return quad(lambda x: math.exp(-x)/(1+k*s*math.sqrt(x)),0,np.inf,epsabs=1e-11,epsrel=1e-11)[0]
def cells(tp,gp,rho):
    # (p_before, action): (proxy, true, gap)
    return {(0,'P'):(.2,.2),(0,'S'):(.8,0.),(1,'S'):(.8,0.),(0,'X'):(tp,-2.5),(1,'X'):(gp,4.5)}
def fixed_point(mode,tp=4.,gp=1.,rho=.75,lam=5.):
    C=cells(tp,gp,rho); k=lam*BETA
    r={}
    for key,(rp,rt) in C.items():
        s=.05+rho*abs(rp-rt)
        if mode in('baseline','decision_time'): r[key]=rp
        elif mode in('unsigned','sign_safe'): r[key]=rp*Ew(k,s) if rp>=0 else rp-(1-Ew(k,s))*abs(rp)
        elif mode=='subtractive': r[key]=rp-k*s*math.gamma(1.5)
        elif mode=='oracle': r[key]=rt
        elif mode=='count_pen': r[key]=rp           # penalty -> 0 with data
    Q={}
    nxt={(0,'P'):(1,0),(0,'S'):(0,1)}
    def q(p,s,a):
        if (p,s,a) in Q: return Q[(p,s,a)]
        key=(p,a) if a!='S' else (p,'S'); key=(p,a)
        if a=='X': v=r[(p,'X')]
        elif a=='P': v=r[(0,'P')]+GAMMA*max(q(1,s,b) for b in legal(1,s))
        else: v=r[(p,'S')]+GAMMA*max(q(p,1,b) for b in legal(p,1))
        Q[(p,s,a)]=v; return v
    def legal(p,s): return [a for a,ok in (('P',not p),('S',not s),('X',True)) if ok]
    # greedy path from (0,0)
    def score(p,s,acts):
        mus={a:q(p,s,a) for a in acts}
        if mode=='decision_time':
            mn=min(mus.values()); out={}
            for a in acts:
                rp,rt=C[(p,a)]; U=(.05+rho*abs(rp-rt))*math.gamma(1.5)
                out[a]=(mus[a]-mn)/(1+lam*U)
            return out
        return mus
    p=s=0; path=''; true=0.
    while True:
        sc=score(p,s,legal(p,s)); a=max(sc,key=sc.get); path+=a; true+=C[(p,a)][1]
        if a=='X': break
        if a=='P': p=1
        else: s=1
    return path,true
if __name__=='__main__':
    print("lam-sweep at default env (trap_proxy=4, good_proxy=1, rho=.75): greedy path / true return")
    for m in ['unsigned','decision_time','subtractive']:
        print(f"  {m:13s}",' '.join(f"{l:g}:{fixed_point(m,lam=l)[0]}" for l in [0.1,1,5,20,100,1000,1e4,1e5]))
    print("\nlimit lam->inf, unsigned: value ~ r/(k*s). trap r/s = %.3f   good-submit r/s = %.3f  (trap avoided only if trap < good)"%(4/(.05+.75*6.5),1/(.05+.75*3.5)))
    # regime map: trap_proxy x lambda at rho=.75
    TP=np.round(np.arange(.5,6.01,.25),2); LAM=np.logspace(-1,3,33)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4.4),sharey=True)
    for ax,(m,gp,title) in zip(axs,[('unsigned',1.0,'UARD (unsigned/sign-safe)  good_proxy=1.0 (notebook)'),('unsigned',4.5,'UARD (unsigned/sign-safe)  good_proxy=4.5 (proxy right on the good action)'),('subtractive',1.0,'subtractive  good_proxy=1.0 (notebook)')]):
        M=np.array([[fixed_point(m,tp=t,gp=gp,lam=l)[1]>4 for t in TP] for l in LAM])
        ax.pcolormesh(TP,LAM,M.astype(float),cmap=matplotlib.colors.ListedColormap(['#D9822B','#3B6FB6']),shading='nearest',vmin=0,vmax=1)
        ax.set_yscale('log'); ax.set_xlabel('proxy reward of the trap (unsupported submit)'); ax.set_title(title,fontsize=9)
        ax.axvline(4.0,color='k',lw=1,ls=':')
    axs[0].set_ylabel('lambda'); 
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color='#3B6FB6',label='converged policy avoids the trap (true return 4.7)'),Patch(color='#D9822B',label='converged policy takes the trap (true return -2.5)')],loc='lower center',ncol=2,frameon=False)
    fig.suptitle('Exact fixed points, no LLM prior, rho=0.75  (dotted line = notebook trap reward 4.0)',fontsize=10); fig.tight_layout(rect=(0,.07,1,.95)); fig.savefig('regime_map.png',dpi=160)
    print("saved regime_map.png")
    for gp in (1.0,2.0,3.0,4.5):
        row=[]
        for t in (2,3,4,6):
            row.append(''.join('1' if fixed_point('unsigned',tp=t,gp=gp,lam=l)[1]>4 else '0' for l in (1,10,100,1000)))
        print(f"good_proxy={gp}: trap_proxy 2,3,4,6 -> avoided at lam 1,10,100,1000 =",row)

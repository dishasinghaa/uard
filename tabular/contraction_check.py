import numpy as np
rng = np.random.default_rng(0)
S, A, N, gam = 8, 3, 5, 0.95
lam, al, be = 2.0, 0.5, 0.5
P = rng.dirichlet(np.ones(S), size=(S, A))            # P[s,a,s']
R = rng.uniform(-0.1, 10, size=(S, A))                # reward estimate, max about 10 as in the 10x10 grid
sig_h = rng.uniform(0, 1, size=(S, A))                # Q-independent annotator std

def w(Q):                                              # Q: (N,S,A)  ->  w(s,a)=1/(1+lam(al*sigma_m+be*sigma_h))
    return 1.0 / (1.0 + lam * (al * Q.std(0, ddof=1) + be * sig_h))

def T(Q, fixed_w=None):
    ww = w(Q) if fixed_w is None else fixed_w
    V = Q.max(2)                                       # (N,S)
    return ww[None] * R[None] + gam * np.einsum("sat,nt->nsa", P, V)

def ratio(Q1, Q2, **kw):
    return np.abs(T(Q1, **kw) - T(Q2, **kw)).max() / np.abs(Q1 - Q2).max()

# 1) Lipschitz constant of sigma_m in sup-norm over heads: bound sqrt(N/(N-1))
worst = 0
for _ in range(20000):
    q = rng.normal(size=N) * rng.uniform(0.1, 10); d = rng.normal(size=N); d /= np.abs(d).max()
    worst = max(worst, abs(np.std(q + 1e-3 * d, ddof=1) - np.std(q, ddof=1)) / 1e-3)
print("sigma_m sup-norm Lipschitz: empirical max %.3f  vs bound sqrt(N/(N-1)) = %.3f" % (worst, np.sqrt(N / (N - 1))))

# 2) contraction ratio of the Q-dependent operator: random pairs and local adversarial search
Lw = lam * al * np.sqrt(N / (N - 1)); Rmax = np.abs(R).max()
print("sufficient condition  gamma + lam*alpha*sqrt(N/(N-1))*||R|| = %.2f + %.2f = %.2f   (needs < 1)" % (gam, Lw * Rmax, gam + Lw * Rmax))
best = 0
for _ in range(2000):
    Q1 = rng.normal(size=(N, S, A)) * rng.uniform(0.01, 20)
    Q2 = Q1 + rng.normal(size=(N, S, A)) * rng.uniform(1e-4, 5)
    best = max(best, ratio(Q1, Q2))
print("random pairs: largest observed ratio ||TQ1-TQ2||/||Q1-Q2|| = %.3f" % best)
for _ in range(300):                                    # hill-climb on the perturbation
    Q1 = rng.normal(size=(N, S, A)) * rng.uniform(0.01, 5); D = rng.normal(size=(N, S, A)) * 1e-2
    r0 = ratio(Q1, Q1 + D)
    for _ in range(200):
        D2 = D + rng.normal(size=D.shape) * 3e-3
        r2 = ratio(Q1, Q1 + D2)
        if r2 > r0: D, r0 = D2, r2
    best = max(best, r0)
print("after adversarial local search: largest ratio = %.3f   (%s 1)" % (best, ">" if best > 1 else "<="))
Qs = rng.normal(size=(N, S, A)); wf = w(Qs)
print("frozen-weight operator, ratio on random pairs (should be <= gamma=%.2f): %.3f" % (gam, max(ratio(Qs + rng.normal(size=Qs.shape), Qs + rng.normal(size=Qs.shape) * 2, fixed_w=wf) for _ in range(2000))))

# 3) the J = mu/(1+lam U) discount when mu < 0 (gridworld has a -0.1 step penalty)
for mu in (4.0, -4.0):
    for U in (0.0, 0.5, 2.0):
        print("mu=%+.1f  U=%.1f  J=%+.3f" % (mu, U, mu / (1 + lam * U)))

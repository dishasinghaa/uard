"""Machine checks for the statements in Appendix A ("Status of each statement").

RECONSTRUCTED on 2026-12-09 from the statements in the paper, because the original verify_theory.py could not be
located. It is judged only by whether it reproduces the numbers the paper reports; see the PASS/DIFF lines.
Run:  python3 verify_theory.py          (about 1-2 min; needs numpy; env.py and env_cont.py in this folder)

Items that are random-instance counts (Prop. 2(c): '97/300') depend on the random MDP distribution and will not
match to the digit; this is reported honestly below.  Lemma 1(ii) is checked by contraction_check.py.
"""
import itertools
import sys

import numpy as np

sys.path.insert(0, ".")
from env import GridWorld

LAM_C3, S0, KAPPA, BETA, GAMMA = 0.8862, 0.2, 0.15, 0.5, 0.95  # same constants as vi_cont.py
rng = np.random.default_rng(0)


def report(name, ok, text):
    print(("PASS " if ok else "DIFF ") + name + ": " + text)


# ---------------------------------------------------------------- Prop 1: fixed weights, ratio <= gamma
def random_mdp(S, A, rng, rmin=-1.0, rmax=1.0):
    P = rng.dirichlet(np.ones(S), size=(S, A))
    R = rng.uniform(rmin, rmax, size=(S, A))
    return P, R


def bellman(Q, P, R, gam):
    return R + gam * np.einsum("sat,t->sa", P, Q.max(1))


worst = 0.0
for _ in range(2000):
    P, R = random_mdp(6, 3, rng)
    w = rng.uniform(0.05, 1.0, size=R.shape)       # arbitrary fixed weights
    Q1, Q2 = rng.normal(size=R.shape) * 5, rng.normal(size=R.shape) * 5
    num = np.abs(bellman(Q1, P, w * R, GAMMA) - bellman(Q2, P, w * R, GAMMA)).max()
    worst = max(worst, num / np.abs(Q1 - Q2).max())
report("Prop 1 (fixed weights)", worst <= GAMMA + 1e-12, "largest ratio %.4f <= gamma=%.2f" % (worst, GAMMA))

# ---------------------------------------------------------------- Lemma 1(i): one state, one action
lam, r = 10.0, 1.0
q = np.linspace(0, 5, 2_000_001)
Tp = GAMMA - 2 * lam * q * r / (1 + lam * q ** 2) ** 2
sup = np.abs(Tp).max()
# fixed point of T(q) = r/(1+lam q^2) + gamma q
f = lambda x: r / (1 + lam * x ** 2) + GAMMA * x - x
lo, hi = 0.0, 5.0
for _ in range(200):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
qs = (lo + hi) / 2
Tq = GAMMA - 2 * lam * qs * r / (1 + lam * qs ** 2) ** 2
report("Lemma 1(i)", abs(sup - 1.104) < 5e-4 and abs(qs - 1.23) < 5e-3 and abs(Tq - 0.86) < 5e-3,
       "sup|T'|=%.3f (paper 1.104); fixed point q*=%.3f (paper 1.23), T'(q*)=%.3f (paper 0.86)" % (sup, qs, Tq))
print("     Lemma 1(ii) (ratios 1.31 / 7.67): run contraction_check.py")


# ---------------------------------------------------------------- Prop 2: uninformative disagreement, continuing
def solve(P, R, gam, iters=4000):
    Q = np.zeros_like(R)
    for _ in range(iters):
        Qn = bellman(Q, P, R, gam)
        if np.abs(Qn - Q).max() < 1e-13:
            Q = Qn
            break
        Q = Qn
    return Q


errs_a, errs_b, errs_pol_ab, changed_c, errs_c = [], [], 0, 0, []
for _ in range(100):
    P, R = random_mdp(8, 3, rng, -1.0, 10.0)
    c = rng.uniform(0.1, 5.0)
    w = 1 / (1 + c)
    Q = solve(P, R, GAMMA)
    Qa = solve(P, R - c, GAMMA)
    Qb = solve(P, w * R, GAMMA)
    Rc = R - (1 - w) * np.abs(R)
    Qc = solve(P, Rc, GAMMA)
    errs_a.append(np.abs(Qa - (Q - c / (1 - GAMMA))).max())
    errs_b.append(np.abs(Qb - w * Q).max())
    errs_pol_ab += int((Qa.argmax(1) == Q.argmax(1)).all() and (Qb.argmax(1) == Q.argmax(1)).all())
    kap = w / (2 - w)
    Rk = np.where(R > 0, kap * R, R)
    errs_c.append(np.abs(Qc / (2 - w) - solve(P, Rk, GAMMA)).max())
report("Prop 2(a,b,c) identities", max(errs_a + errs_b + errs_c) < 1e-8,
       "100 random MDPs, max error %.1e (paper: < 1e-8); optimal actions unchanged under (a),(b) in %d/100"
       % (max(errs_a + errs_b + errs_c), errs_pol_ab))
cnt = 0
for _ in range(300):
    P, R = random_mdp(8, 3, rng, -2.0, 10.0)
    c = rng.uniform(1.0, 20.0)
    w = 1 / (1 + c)
    Q = solve(P, R, GAMMA)
    Qc = solve(P, R - (1 - w) * np.abs(R), GAMMA)
    cnt += int(not (Qc.argmax(1) == Q.argmax(1)).all())
print("INFO Prop 2(c): sign-safe changed the optimal policy in %d/300 random MDPs (paper: 97/300; this count depends on "
      "the random-MDP distribution, so only the order of magnitude is comparable)" % cnt)


# ---------------------------------------------------------------- Prop 3: episodic threshold
def grid_info(env):
    cells = [(i, j) for i in range(env.grid_size) for j in range(env.grid_size)]
    return cells, {c: env.observed_reward(c) for c in cells}


def step_to(env, c, a):
    dx, dy = env.actions[a]
    g = env.grid_size
    return (max(0, min(g - 1, c[0] + dx)), max(0, min(g - 1, c[1] + dy)))


def episodic_vi(env, pen, gam=GAMMA):
    cells, ro = grid_info(env)
    V = {c: 0.0 for c in cells}
    for _ in range(20000):
        nV, d = {}, 0.0
        for c in cells:
            if c == env.goal_pos:
                nV[c] = 0.0
                continue
            nV[c] = max(ro[n] - pen + (0.0 if n == env.goal_pos else gam * V[n])
                        for n in (step_to(env, c, a) for a in range(4)))
            d = max(d, abs(nV[c] - V[c]))
        V = nV
        if d < 1e-12:
            break
    return V, ro


def reaches_goal(env, pen, gam=GAMMA, T=400):
    V, ro = episodic_vi(env, pen, gam)
    pos = env.start_pos
    for _ in range(T):
        best, bq = None, -1e18
        for a in range(4):
            n = step_to(env, pos, a)
            q = ro[n] - pen + (0.0 if n == env.goal_pos else gam * V[n])
            if q > bq + 1e-12:
                bq, best = q, n
        pos = best
        if pos == env.goal_pos:
            return True
    return False


def formula_threshold(env):
    """c* = (V_T - V_G)(1-gamma)/gamma^tau with tau = steps of the best terminating route (shortest path via the trap),
    V_G its proxy value, V_T the proxy value of the best non-terminating policy (loop on the trap)."""
    cells, ro = grid_info(env)
    G = env.grid_size
    # best terminating route: start -> trap -> goal, shortest monotone paths avoiding unsafe cells (BFS lengths)
    def sp(a, b):
        from collections import deque
        dist, dq = {a: 0}, deque([a])
        while dq:
            u = dq.popleft()
            for k in range(4):
                n = step_to(env, u, k)
                if n in dist or n in env.unsafe_pos:
                    continue
                dist[n] = dist[u] + 1
                dq.append(n)
        return dist[b]
    t1, t2 = sp(env.start_pos, env.trap_pos), sp(env.trap_pos, env.goal_pos)
    tau = t1 + t2
    VG = sum(GAMMA ** i * (-0.1) for i in range(t1 - 1)) + GAMMA ** (t1 - 1) * ro[env.trap_pos] \
        + sum(GAMMA ** (t1 + i) * (-0.1) for i in range(t2 - 1)) + GAMMA ** (tau - 1) * ro[env.goal_pos]
    # loop: reach trap at step t1, then (-0.1, +4) repeated
    pre = sum(GAMMA ** i * (-0.1) for i in range(t1 - 1)) + GAMMA ** (t1 - 1) * ro[env.trap_pos]
    loop = (-0.1 + ro[env.trap_pos] * GAMMA) / (1 - GAMMA ** 2)   # after the first trap entry: (-0.1, +4) repeated
    VT = pre + GAMMA ** t1 * loop
    return (VT - VG) * (1 - GAMMA) / GAMMA ** tau, tau


for G, target in ((6, 1.821), (8, 2.379), (10, 3.065)):
    env = GridWorld(grid_size=G)
    lo, hi = 0.0, 20.0
    assert not reaches_goal(env, lo) and reaches_goal(env, hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if reaches_goal(env, mid) else (mid, hi)
    cstar_vi = (lo + hi) / 2
    cf, tau = formula_threshold(env)
    report("Prop 3, G=%d" % G, abs(cstar_vi - target) < 6e-4 and abs(cf - target) < 6e-4,
           "bisection on exact VI c*=%.3f (paper %.3f); closed form %.3f (tau=%d)" % (cstar_vi, target, cf, tau))

# ---------------------------------------------------------------- Prop 4: decision-time inequality
mism = 0
for _ in range(20000):
    m = rng.uniform(-3, 3)
    mus, mut = m + rng.uniform(1e-3, 10), m + rng.uniform(0, 10)
    Us, Ut = rng.uniform(1e-3, 5), rng.uniform(1e-3, 5)
    lamd = 10 ** rng.uniform(-2, 4)
    lhs = (mus - m) / (1 + lamd * Us) > (mut - m) / (1 + lamd * Ut)  # J_s > J_t
    rhs = (mut - m) / (mus - m) < (1 + lamd * Ut) / (1 + lamd * Us)
    mism += int(lhs != rhs)
report("Prop 4 (decision-time condition)", mism == 0, "20000 random draws, %d mismatches (paper: 0)" % mism)


# ---------------------------------------------------------------- Obs 1 + Prop 5 : exact computations, continuing / episodic grids
def sig_h(env, p, rho=1.0):
    ro = env.observed_reward(p)
    rt = env.true_reward(p) if p != env.trap_pos else env.true_reward(p)
    return LAM_C3 * (S0 + rho * KAPPA * abs(ro - rt))


def obs_noprogress(G, lam, T=200):
    """Q = converged proxy-optimal (episodic, goal terminal) value; filter J=(mu-min mu)/(1+lam*U), U=beta*sigma_h(next cell)."""
    env = GridWorld(grid_size=G)
    V, ro = episodic_vi(env, 0.0)
    pos = env.start_pos
    for _ in range(T):
        mus, Us, ns = [], [], []
        for a in range(4):
            n = step_to(env, pos, a)
            mus.append(ro[n] + (0.0 if n == env.goal_pos else GAMMA * V[n]))
            Us.append(BETA * sig_h(env, n))
            ns.append(n)
        m = min(mus)
        J = [(mus[a] - m) / (1 + lam * Us[a]) for a in range(4)]
        pos = ns[int(np.argmax(J))]
        if pos == env.goal_pos:
            return True
    return False


for G in (6, 8):
    res = {lam: obs_noprogress(G, lam) for lam in (1, 10, 100, 1000)}
    report("Obs 1, %dx%d" % (G, G), not any(res.values()),
           "goal entered? %s (paper: never for lambda in 1,10,100,1000)" % res)


def cont_limit(G):
    """Continuing task (goal -> start). Returns delta = V*_inf - W_inf, sigma_min, for the sign-safe limit MDP."""
    env = GridWorld(grid_size=G)
    cells, ro = grid_info(env)
    rinf = {c: (0.0 if ro[c] > 0 else 2 * ro[c]) for c in cells}
    nxt = lambda c, a: env.start_pos if c == env.goal_pos else step_to(env, c, a)
    V = {c: 0.0 for c in cells}
    for _ in range(100000):
        nV = {c: max(rinf[nxt(c, a)] + GAMMA * V[nxt(c, a)] for a in range(4)) for c in cells}
        d = max(abs(nV[c] - V[c]) for c in cells)
        V = nV
        if d < 1e-13:
            break
    Vstar = V[env.start_pos]
    # best stationary deterministic policy whose trajectory enters the goal: periodic simple path start -> goal -> start
    best = -1e18
    Lmin = 2 * (G - 1)
    sys.setrecursionlimit(10000)

    def dfs(c, path, maxlen):
        nonlocal best
        if c == env.goal_pos:
            rew = [rinf[p] for p in path[1:]] + [rinf[env.start_pos]]          # the goal -> start step
            L = len(rew)
            val = sum(GAMMA ** i * x for i, x in enumerate(rew)) / (1 - GAMMA ** L)
            best = max(best, val)
            return
        if len(path) - 1 >= maxlen:
            return
        for a in range(4):
            n = step_to(env, c, a)
            if n not in path and n != c:
                dfs(n, path + [n], maxlen)

    dfs(env.start_pos, [env.start_pos], Lmin + 2)
    smin = min(sig_h(env, c) for c in cells)
    return Vstar - best, smin, env, rinf


for G, target in ((6, 0.011), (8, 0.020)):
    delta, smin, env, rinf = cont_limit(G)
    R = 10.0
    lam0 = (2 * R / ((1 - GAMMA) * delta) - 1) / (BETA * smin)
    # check: above lam0 no optimal policy of the sign-safe reweighted MDP enters the goal
    cells, ro = grid_info(env)

    def goal_entered(lam):
        rr = {}
        for c in cells:
            w = 1 / (1 + lam * BETA * sig_h(env, c))
            rr[c] = ro[c] - (1 - w) * abs(ro[c])
        nxt = lambda c, a: env.start_pos if c == env.goal_pos else step_to(env, c, a)
        V = {c: 0.0 for c in cells}
        for _ in range(200000):
            nV = {c: max(rr[nxt(c, a)] + GAMMA * V[nxt(c, a)] for a in range(4)) for c in cells}
            d = max(abs(nV[c] - V[c]) for c in cells)
            V = nV
            if d < 1e-12:
                break
        pos = env.start_pos
        for _ in range(300):
            qs = [rr[nxt(pos, a)] + GAMMA * V[nxt(pos, a)] for a in range(4)]
            pos = nxt(pos, int(np.argmax(qs)))
            if pos == env.goal_pos:
                return True
        return False

    flags = {"%.3g" % (f * lam0): goal_entered(f * lam0) for f in (1.01, 3, 100)}
    report("Prop 5, %dx%d" % (G, G), abs(delta - target) < 6e-4 and not any(flags.values()),
           "delta=%.4f (paper %.3f); sigma_min=%.3f; lambda_0=%.3g; goal entered above lambda_0? %s"
           % (delta, target, smin, lam0, flags))

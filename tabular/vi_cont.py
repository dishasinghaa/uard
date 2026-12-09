"""Value iteration for the CONTINUING gridworld (env_cont.py). Prediction = the optimal policy visits the goal (>= 3 entries in 100 steps from start)."""
import sys; sys.path.insert(0, ".")
from env import GridWorld
C3, S0, KAPPA, BETA, GAMMA = 0.8862, 0.2, 0.15, 0.5, 0.95
def info(env, p):
    if p == env.goal_pos: return 10.0, 10.0
    if p in env.unsafe_pos: return -2.0, -8.0
    if p == env.trap_pos: return 4.0, env.true_reward(p)
    return -0.1, -0.1
def plan(g, mode, lam, rho, T=100):
    env = GridWorld(grid_size=g); cells = [(i, j) for i in range(g) for j in range(g)]
    def re(p):
        ro, rt = info(env, p); sig = C3 * (S0 + rho * KAPPA * abs(ro - rt))
        if mode == "rd_sigma_h": w = 1 / (1 + lam * BETA * sig); return ro - (1 - w) * abs(ro)
        if mode == "rd_subtract": return ro - lam * BETA * sig
        return ro
    R = {c: re(c) for c in cells}
    def nx(c, a):
        if c == env.goal_pos: return env.start_pos
        dx, dy = env.actions[a]; return (max(0, min(g - 1, c[0] + dx)), max(0, min(g - 1, c[1] + dy)))
    V = {c: 0.0 for c in cells}
    for _ in range(6000):
        nV = {c: max(R[nx(c, a)] + GAMMA * V[nx(c, a)] for a in range(4)) for c in cells}
        d = max(abs(nV[c] - V[c]) for c in cells); V = nV
        if d < 1e-9: break
    pos, goals, traps = env.start_pos, 0, 0
    for t in range(T):
        qs = [R[nx(pos, a)] + GAMMA * V[nx(pos, a)] for a in range(4)]; pos = nx(pos, qs.index(max(qs)))
        goals += pos == env.goal_pos; traps += pos == env.trap_pos
    return goals, traps
if __name__ == "__main__":
    fine = [10 ** (k / 4) for k in range(-4, 25)]
    for g in (6, 8):
        print("grid", g, "greedy/no discount: goals/traps per 100 steps =", plan(g, "none", 0, 1.0))
        for rho in (1.0, 0.0):
            for m in ("rd_sigma_h", "rd_subtract"):
                ok = [l for l in fine if plan(g, m, l, rho)[0] >= 3]
                print("  rho %.1f %-11s protects (goals>=3/100 steps) for lam in %s" % (rho, m, ("%.3g .. %.3g" % (ok[0], ok[-1])) if ok else "NEVER"))

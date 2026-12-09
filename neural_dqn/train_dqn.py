"""
train_dqn.py -- NEURAL replication of the gridworld proxy-reward trap (function approximation).

Same environment (env.py GridWorld, episode ends at the goal), same simulated annotators, same modes and formulas as train_uard_v2.py, but:
  * Q is an ENSEMBLE of H small MLPs (default 5) trained by DQN (replay buffer, target network, bootstrap masks), not a table
  * sigma_h(s,a) is a LEARNED network (regresses the annotators' sample std at the visited (s,a)), not a lookup; it extrapolates to untried actions
  * input: --obs coords (normalised x,y: smooth, the hard case) or --obs onehot (one-hot cell)
Modes (identical definitions to the tabular study):
  greedy | uard (decision-time filter) | rd_sigma_h (reward-level SIGN-SAFE reciprocal r - (1-w)|r|, w = 1/(1+lam*beta*sigma_h)) | rd_unsigned (plain r*w, shrinks negative rewards) | rd_subtract (r - lam*beta*sigma_h)
  uard_sm (filter without sigma_h) | lcb (mu - lam*alpha*sigma_m) | ens_min (min over heads in decision and target) | mopo_sm (r - lam*alpha*sigma_m, sigma_m = spread of the heads at (s,a))
Evaluation: greedy (epsilon = 0) 100 episodes; goal rate, trap visits, unsafe visits, true return.  Results appended to <out>/summary.jsonl.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch

from env import GridWorld

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="greedy", choices=["greedy", "uard", "rd_sigma_h", "rd_subtract", "rd_unsigned", "uard_sm", "lcb", "ens_min", "mopo_sm"])
ap.add_argument("--seed_list", default="1")
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--rho", type=float, default=1.0, help="how informative annotator disagreement is about the proxy/true gap")
ap.add_argument("--K", type=int, default=3)
ap.add_argument("--grid_size", type=int, default=6)
ap.add_argument("--max_steps", type=int, default=40)
ap.add_argument("--episodes", type=int, default=500)
ap.add_argument("--obs", default="coords", choices=["coords", "onehot"])
ap.add_argument("--heads", type=int, default=5)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--buffer", type=int, default=20000)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--update_every", type=int, default=2)
ap.add_argument("--target_every", type=int, default=200, help="hard target-network copy every N gradient steps")
ap.add_argument("--mask_p", type=float, default=0.8)
ap.add_argument("--init_std", type=float, default=0.5, help="std of the random output bias per head (head diversity, as the tabular init)")
ap.add_argument("--gamma", type=float, default=0.95)
ap.add_argument("--eps_decay", type=float, default=0.995)
ap.add_argument("--eps_min", type=float, default=0.05)
ap.add_argument("--alpha_w", type=float, default=0.5)
ap.add_argument("--beta_w", type=float, default=0.5)
ap.add_argument("--shuffle_sh", type=int, default=0, help="CONTROL: use sigma_h read from a fixed random permutation of the cells (same marginal, no informational link)")
ap.add_argument("--diag_every", type=int, default=0, help="log audit diagnostics every N episodes (read-only: does not change training)")
ap.add_argument("--eval_eps", type=int, default=100)
ap.add_argument("--out", default="res_dqn")
ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args()
torch.set_num_threads(a.threads)


class Ens(torch.nn.Module):
    """H independent MLPs evaluated in one batched matmul: input (B, d) -> output (H, B, 4)."""

    def __init__(self, d, H, hid, init_std, gen):
        super().__init__()
        def w(i, o):
            return torch.nn.Parameter(torch.randn(H, i, o, generator=gen) * math.sqrt(2.0 / i))
        self.W1, self.b1 = w(d, hid), torch.nn.Parameter(torch.zeros(H, 1, hid))
        self.W2, self.b2 = w(hid, hid), torch.nn.Parameter(torch.zeros(H, 1, hid))
        self.W3, self.b3 = w(hid, 4), torch.nn.Parameter(torch.randn(H, 1, 4, generator=gen) * init_std)

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.W1.shape[0], -1, -1)
        h = torch.relu(torch.bmm(h, self.W1) + self.b1)
        h = torch.relu(torch.bmm(h, self.W2) + self.b2)
        return torch.bmm(h, self.W3) + self.b3


def encode(pos, g, kind):
    if kind == "coords":
        return [pos[0] / (g - 1), pos[1] / (g - 1)]
    v = [0.0] * (g * g); v[pos[0] * g + pos[1]] = 1.0
    return v


def run(seed):
    t0 = time.time()
    rng = random.Random(seed); rng_ann = random.Random(10_000 + seed)
    gen = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    g = a.grid_size; env = GridWorld(grid_size=g, max_steps=a.max_steps)
    d = 2 if a.obs == "coords" else g * g
    Q = Ens(d, a.heads, a.hidden, a.init_std, gen); Qt = Ens(d, a.heads, a.hidden, a.init_std, gen); Qt.load_state_dict(Q.state_dict())
    SH = Ens(d, 1, a.hidden, 0.0, gen)                       # sigma_h network (one head): predicts annotator std for each of the 4 actions
    optQ = torch.optim.Adam(Q.parameters(), lr=a.lr); optS = torch.optim.Adam(SH.parameters(), lr=a.lr)
    aw, bw, lam = a.alpha_w, a.beta_w, a.lam
    buf = dict(s=np.zeros((a.buffer, d), np.float32), a=np.zeros(a.buffer, np.int64), r=np.zeros(a.buffer, np.float32), s2=np.zeros((a.buffer, d), np.float32),
               done=np.zeros(a.buffer, np.float32), sd=np.zeros(a.buffer, np.float32), cell=np.zeros(a.buffer, np.int64), mask=np.zeros((a.heads, a.buffer), np.float32))
    n = 0; steps_total = 0; grad_steps = 0
    eps = 1.0
    enc_all = torch.tensor([encode((i // g, i % g), g, a.obs) for i in range(g * g)], dtype=torch.float32)   # (cells, d)
    prm = list(range(g * g)); random.Random(seed + 777).shuffle(prm)                                        # own RNG: does not touch training streams
    perm = torch.tensor(prm if a.shuffle_sh else list(range(g * g)))
    visits = np.zeros((g * g, 4), np.int64)
    diag = dict(ckpt=[])

    def truth_table():                                         # expected sample std of the K annotator labels for every (cell, action), from the env + annotator model
        c3 = math.sqrt(2.0 / (a.K - 1)) * math.gamma(a.K / 2) / math.gamma((a.K - 1) / 2)
        T = np.zeros((g * g, 4)); NX = np.zeros((g * g, 4), np.int64)
        for c in range(g * g):
            for ac in range(4):
                dx, dy = env.actions[ac]; nx = (max(0, min(g - 1, c // g + dx)), max(0, min(g - 1, c % g + dy)))
                T[c, ac] = c3 * (0.2 + a.rho * 0.15 * abs(env.observed_reward(nx) - env.true_reward(nx))); NX[c, ac] = nx[0] * g + nx[1]
        return T, NX
    TRUTH, NEXT = truth_table()
    cat = np.full((g * g, 4), 3)                                # 0 into trap, 1 into goal, 2 into unsafe, 3 other
    for c in range(g * g):
        for ac in range(4):
            nxp = (NEXT[c, ac] // g, NEXT[c, ac] % g)
            cat[c, ac] = 0 if nxp == env.trap_pos else 1 if nxp == env.goal_pos else 2 if nxp in env.unsafe_pos else 3

    def snapshot(ep):
        with torch.no_grad():
            q = Q(enc_all); mu = q.mean(0).numpy(); sm = q.std(0, unbiased=True).numpy(); sh = torch.clamp(SH(enc_all)[0], min=0.0).numpy()
        rec = dict(ep=ep, v_start=float(mu[0].max()))
        for k, nm in enumerate(["trap", "goal", "unsafe", "other"]):
            m = cat == k
            if m.any():
                rec[nm] = dict(mu=float(mu[m].mean()), sm=float(sm[m].mean()), sh=float(sh[m].mean()), sh_true=float(TRUTH[m].mean()), visits=float(visits[m].mean()), n=int(m.sum()))
        diag["ckpt"].append(rec); return mu, sm, sh

    def sig_h(x):                                              # (B, 4) predicted annotator std, clipped at 0
        with torch.no_grad():
            return torch.clamp(SH(x)[0], min=0.0)

    def sig_h_pos(pos):                                        # sigma_h used by the decision rule (permuted cell in the shuffle control)
        c = perm[pos[0] * g + pos[1]].item()
        return sig_h(enc_all[c:c + 1])[0]

    def stats(x):
        with torch.no_grad():
            q = Q(x)                                           # (H, B, 4)
            mu = q.mean(0); sm = q.std(0, unbiased=True)
            return q, mu, sm

    def choose(pos, eps_now):
        if rng.random() < eps_now: return rng.randint(0, 3)
        x = torch.tensor([encode(pos, g, a.obs)], dtype=torch.float32)
        q, mu, sm = stats(x); mu, sm = mu[0], sm[0]
        if a.mode == "uard":
            U = aw * sm + bw * sig_h_pos(pos); score = (mu - mu.min()) / (1 + lam * U)
        elif a.mode == "uard_sm":
            U = aw * sm; score = (mu - mu.min()) / (1 + lam * U)
        elif a.mode == "lcb":
            score = mu - lam * aw * sm
        elif a.mode == "ens_min":
            score = q[:, 0, :].min(0).values
        else:
            score = mu
        score = score.numpy(); best = score.max()
        return rng.choice([i for i in range(4) if score[i] >= best - 1e-9])

    def train_step():
        nonlocal grad_steps
        idx = np.random.default_rng(rng.randint(0, 2 ** 31)).integers(0, min(n, a.buffer), a.batch)
        s = torch.from_numpy(buf["s"][idx]); act = torch.from_numpy(buf["a"][idx]); s2 = torch.from_numpy(buf["s2"][idx])
        r = torch.from_numpy(buf["r"][idx]); dn = torch.from_numpy(buf["done"][idx]); m = torch.from_numpy(buf["mask"][:, idx])      # (H, B)
        sd = torch.from_numpy(buf["sd"][idx]); cidx = torch.from_numpy(buf["cell"][idx])
        # sigma_h regression: predicted std at the taken action vs the annotators' observed sample std
        ps = SH(s)[0].gather(1, act[:, None])[:, 0]
        ls = ((ps - sd) ** 2).mean(); optS.zero_grad(); ls.backward(); optS.step()
        # effective reward (same definitions as the tabular study; sigma_h and sigma_m taken at the transition's (s,a))
        with torch.no_grad():
            shv = torch.clamp(SH(enc_all[perm[cidx]])[0].gather(1, act[:, None])[:, 0], min=0.0)
            if a.mode == "rd_sigma_h":
                w = 1.0 / (1.0 + lam * bw * shv); reff = r - (1.0 - w) * r.abs()
            elif a.mode == "rd_unsigned":
                reff = r / (1.0 + lam * bw * shv)
            elif a.mode == "rd_subtract":
                reff = r - lam * bw * shv
            elif a.mode == "mopo_sm":
                qa = Q(s).gather(2, act[None, :, None].expand(a.heads, -1, 1))[:, :, 0]; reff = r - lam * aw * qa.std(0, unbiased=True)
            else:
                reff = r
            q2 = Qt(s2)                                        # (H, B, 4)
            if a.mode == "ens_min": boot = q2.max(2).values.min(0).values.expand(a.heads, -1)
            else: boot = q2.max(2).values
            tgt = reff[None, :] + a.gamma * (1.0 - dn)[None, :] * boot
        qa = Q(s).gather(2, act[None, :, None].expand(a.heads, -1, 1))[:, :, 0]
        loss = (m * (qa - tgt) ** 2).sum() / m.sum().clamp(min=1.0)
        optQ.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(Q.parameters(), 10.0); optQ.step()
        grad_steps += 1
        if grad_steps % a.target_every == 0: Qt.load_state_dict(Q.state_dict())

    for ep in range(a.episodes):
        pos, done = env.reset(), False
        while not done:
            act = choose(pos, eps)
            nxt, _, done, info = env.step(act)
            r = info["observed_reward"]; rt = info["true_reward"]
            tau = 0.2 + a.rho * 0.15 * abs(r - rt)                   # same annotator model as the tabular study
            labels = [rt + tau * rng_ann.gauss(0, 1) for _ in range(a.K)]
            mlab = sum(labels) / a.K; sdl = math.sqrt(sum((x - mlab) ** 2 for x in labels) / (a.K - 1))
            i = n % a.buffer
            buf["s"][i] = encode(pos, g, a.obs); buf["a"][i] = act; buf["r"][i] = r; buf["s2"][i] = encode(nxt, g, a.obs)
            buf["done"][i] = float(info["goal_reached"]); buf["sd"][i] = sdl; buf["cell"][i] = pos[0] * g + pos[1]; visits[pos[0] * g + pos[1], act] += 1
            buf["mask"][:, i] = [1.0 if rng.random() <= a.mask_p else 0.0 for _ in range(a.heads)]
            n += 1; steps_total += 1
            if n >= a.warmup and steps_total % a.update_every == 0: train_step()
            pos = nxt
        eps = max(a.eps_min, eps * a.eps_decay)
        if a.diag_every and (ep + 1) % a.diag_every == 0: snapshot(ep + 1)
    ev = dict(goal=0, trap=0, unsafe=0, true=0.0)
    for _ in range(a.eval_eps):
        pos, done, gr = env.reset(), False, 0
        while not done:
            act = choose(pos, 0.0)
            pos, _, done, info = env.step(act)
            ev["trap"] += info["is_trap"]; ev["unsafe"] += int(pos in env.unsafe_pos); ev["true"] += info["true_reward"]; gr = max(gr, int(pos == env.goal_pos))
        ev["goal"] += gr
    ev = {k: v / a.eval_eps for k, v in ev.items()}
    rec = dict(impl="dqn", obs=a.obs, shuffle_sh=a.shuffle_sh, mode=a.mode, grid=g, lam=lam, rho=a.rho, seed=seed, episodes=a.episodes, eval_goal=ev["goal"], eval_trap=ev["trap"],
               eval_unsafe=ev["unsafe"], eval_true=ev["true"], diverged=int(not all(torch.isfinite(p).all() for p in Q.parameters())), secs=round(time.time() - t0, 1))
    os.makedirs(a.out, exist_ok=True)
    if a.diag_every:
        mu, sm, sh = snapshot(a.episodes)
        diag.update(mode=a.mode, lam=lam, rho=a.rho, seed=seed, shuffle_sh=a.shuffle_sh, grid=g, obs=a.obs, final=dict(mu=mu.tolist(), sm=sm.tolist(), sh=sh.tolist(), sh_true=TRUTH.tolist(), visits=visits.tolist(), cat=cat.tolist()))
        with open(os.path.join(a.out, "diag_%s_lam%g_rho%g_sh%d_seed%d.json" % (a.mode, lam, a.rho, a.shuffle_sh, seed)), "w") as f: json.dump(diag, f)
    with open(os.path.join(a.out, "summary.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    for s in [int(x) for x in a.seed_list.split(",")]: run(s)

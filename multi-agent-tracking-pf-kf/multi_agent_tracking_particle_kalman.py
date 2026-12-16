"""
Anonymous multi-agent tracking on a variable-size grid:  PARTICLE FILTER  vs  KALMAN FILTER (ensemble).   -- v2

WHAT IS NEW IN v2 (after the instructor's review)
    1. PROOF THAT DATA ASSOCIATION IS WORKING
         * Both trackers call the Hungarian algorithm every step (linear_sum_assignment) - see run_pf / run_enkf.
         * New ablation: the "Compare" button also runs both filters with association switched OFF
           (detection j is simply given to track j, i.e. the random order is trusted).
           If association works, accuracy with it is far above accuracy without it.
         * Hypothesis accuracy (right panel + Results) = fraction of steps where the WHOLE permutation W_t is right.
    2. WHO IS THE WINNER  (Particle or Kalman)
         * Live: the accuracy panel shows the current leader and its margin (tie if < 1 percentage point).
         * Results window: WINNER banner.
         * Stress test: winner counted at every sweep point.
         * Compare button: N paired scenarios (same truth for both filters), mean +- std, win count,
           and a verdict that says "no clear winner" when the difference is inside the noise.
    3. BIGGER GRIDS: Rows / Cols sliders go up to 100, and a new "Stress max grid" slider (20-100) sets how far
       the grid sweep goes. Stress test also reports in how many generated scenarios the
       overlap/intersection constraint was really satisfied.

ACCURACY (same as last lab)
    Estimated tracks are aligned to the true agents with the single best global permutation
    (min total Manhattan distance over all steps).  Per step, accuracy = fraction of agents whose estimated cell is
    EXACTLY the true cell.  Path accuracy = mean over steps.

Needs: numpy, scipy, matplotlib (>= 3.5).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from collections import deque, Counter
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.ndimage import label

# ----------------------------------------------------------------- theme (same as last lab)
BG, CARD, CARD2, EDGE = "#0b0f19", "#131a2a", "#1b2438", "#2a3550"
TXT, MUTED = "#e6edf7", "#8b98b5"
CA, CB, ACC, GOOD, WARN = "#38bdf8", "#fb7185", "#a78bfa", "#34d399", "#fbbf24"
CELL, CELL2, WALL = "#18223a", "#1d2845", "#070a12"
WALL_FACE, WALL_EDGE, WALL_TOP = "#3b4670", "#7f8fc0", "#2a3354"   # obstacle: bevelled block

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD, "savefig.facecolor": BG,
    "text.color": TXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": EDGE, "font.size": 9,
})

DIRS = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])        # N, E, S, W
TRAIL = 14                                                 # length of the bright "recent trail" behind each agent
TARGET = 90.0                                              # required path accuracy (%)
TIE = 1.0                                                  # two filters closer than this (percentage points) = tie
COMPARE_RUNS = 8                                           # paired scenarios used by the Compare button
GRID_MAX = 100                                             # largest grid the sliders allow
LETTERS = "0123456789abcdefghijklmnopqrstuvwxyz"           # compact agent labels for the hypothesis log
PF_STAY, PF_TURN = 0.15, 0.08                              # PF motion model: P(stay) and extra P(turn) on top of eps_m
KF_QP, KF_QV, KF_INFL = 0.15, 0.30, 1.05                   # EnKF: process noise (pos, vel base) and covariance inflation
N_SHOW = 40                                                # particles drawn per agent
BIG = 10 ** 6
AVOID_SHARED_CELL = True       # True: two agents never share a cell / swap places (physical agents). False: they may overlap in time
NAME = {"pf": "Particle filter", "kf": "Kalman filter (ensemble)",
        "pf0": "Particle (no association)", "kf0": "Kalman (no association)"}
SHORT = {"pf": "Particle", "kf": "Kalman"}
COL = {"pf": CA, "kf": CB}


# ================================================================= environment
class Env:
    """Grid with random obstacles. Only the largest connected free region is kept,
    so every free cell can reach every other free cell."""

    def __init__(self, H, W, density, rng):
        self.H, self.W = H, W
        free = rng.random((H, W)) >= density
        lab, n = label(free)                                # 4-connected regions
        if n == 0:
            free[:] = True
        else:
            sizes = np.bincount(lab.ravel())[1:]
            free = lab == (1 + sizes.argmax())
        self.free = free
        self.grid = (~free).astype(np.int8)                 # 1 = blocked
        self.free_list = free.ravel().tolist()
        self.fp = np.zeros((H + 2, W + 2), bool)            # padded copy: neighbours may lie 1 cell outside
        self.fp[1:-1, 1:-1] = free
        self.cells = np.argwhere(free)                      # (F, 2) free cells
        self._dist = {}

    def is_free(self, rc):
        return self.fp[rc[..., 0] + 1, rc[..., 1] + 1]

    def dist(self, src):
        """BFS shortest-path length from src to every cell (cached)."""
        key = (int(src[0]), int(src[1]))
        if key not in self._dist:
            H, W, fr = self.H, self.W, self.free_list
            d = [BIG] * (H * W)
            s = key[0] * W + key[1]
            d[s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                r, c = divmod(u, W)
                nd = d[u] + 1
                if r > 0 and fr[u - W] and d[u - W] > nd:
                    d[u - W] = nd; q.append(u - W)
                if r < H - 1 and fr[u + W] and d[u + W] > nd:
                    d[u + W] = nd; q.append(u + W)
                if c > 0 and fr[u - 1] and d[u - 1] > nd:
                    d[u - 1] = nd; q.append(u - 1)
                if c < W - 1 and fr[u + 1] and d[u + 1] > nd:
                    d[u + 1] = nd; q.append(u + 1)
            self._dist[key] = np.array(d).reshape(H, W)
        return self._dist[key]


# ================================================================= ground truth
def make_plans(env, A, rng, widen):
    """Each agent: start -> via -> goal. All 'via' points lie in a hub region near the map centre and the
    goal is on the OPPOSITE side of the via point, so the straight-through routes cross and overlap there."""
    H, W, cells = env.H, env.W, env.cells
    centre = np.array([(H - 1) / 2, (W - 1) / 2])
    hub = cells[np.abs(cells - centre).sum(1).argmin()]
    rad = max(2, int(round(0.35 * (H + W) / 2 * widen)))
    near = cells[np.abs(cells - hub).sum(1) <= rad]
    far = max(3, int(0.30 * max(H, W)))                     # start/goal are about this many steps from the hub
    spread = max(3, far)                                    # ... up to +spread, so arrivals are staggered
    plans, used_s, used_g = [], set(), set()
    for _ in range(A):
        via = near[rng.integers(len(near))]
        dv = env.dist(via)
        dc = dv[cells[:, 0], cells[:, 1]]
        lo = far
        ok = (dc >= lo) & (dc <= lo + spread)
        while ok.sum() < 2 and lo > 2:                      # relax on small / cluttered maps
            lo -= 1
            ok = (dc >= lo) & (dc <= lo + spread)
        if ok.sum() < 1:
            ok = dc >= max(1, dc.max() // 2)
        cs = cells[ok][rng.permutation(ok.sum())]
        fresh = [c for c in cs if tuple(c) not in used_s]
        start = (fresh or list(cs))[0]
        used_s.add(tuple(start))
        vs, vg = start - via, cells - via
        cosang = (vg @ vs) / (np.linalg.norm(vg, axis=1) * np.linalg.norm(vs) + 1e-9)
        okg = ok & (cosang < -0.4)
        if not okg.any():
            okg = ok & (cosang < 0)
        if not okg.any():
            okg = ok
        cg = cells[okg][rng.permutation(okg.sum())]
        fresh = [c for c in cg if tuple(c) not in used_g]
        goal = (fresh or list(cg))[0]
        used_g.add(tuple(goal))
        plans.append((tuple(start), tuple(via), tuple(goal)))
    return plans


def simulate(env, plans, eps_m, T, patrol, rng):
    """Agents follow shortest paths to their waypoints. Movement noise: with prob eps_m the agent takes a
    random OTHER free neighbour instead of the intended one (then re-plans).
    With AVOID_SHARED_CELL the agents are physical: nobody enters a cell that is occupied / claimed this step,
    so no two agents ever share a cell or swap places. A blocked agent waits or side-steps."""
    A = len(plans)
    order = [(0, 2, 1, 3), (1, 3, 0, 2)]                    # per-agent tie-break: vertical-first / horizontal-first
    pref = rng.integers(0, 2, A)
    wp = [[tuple(v), tuple(g), tuple(v), tuple(s)] if patrol else [tuple(v), tuple(g)] for s, v, g in plans]
    cur = [tuple(p[0]) for p in plans]
    ptr = [0] * A
    X = np.zeros((T, A, 2), int)
    X[0] = cur
    for t in range(1, T):
        held, claimed = set(cur), set()                     # cells of agents not yet moved / already moved this step
        for k in rng.permutation(A):
            held.discard(cur[k])
            tgt = wp[k][ptr[k]]
            if cur[k] == tgt:
                if not patrol and ptr[k] == len(wp[k]) - 1:  # stop at goal
                    claimed.add(cur[k])
                    continue
                ptr[k] = (ptr[k] + 1) % len(wp[k])
                tgt = wp[k][ptr[k]]
            r, c = cur[k]
            d = env.dist(tgt)
            nei = []
            for di in order[pref[k]]:
                v = (r + DIRS[di][0], c + DIRS[di][1])
                if 0 <= v[0] < env.H and 0 <= v[1] < env.W and env.free[v]:
                    if not AVOID_SHARED_CELL or (v not in held and v not in claimed):
                        nei.append(v)
            new = cur[k]
            if nei:
                best = min(nei, key=lambda v: d[v])
                if d[best] < d[r, c] or rng.random() < 0.5:   # progress, or side-step half of the time
                    others = [v for v in nei if v != best]
                    new = others[rng.integers(len(others))] if others and rng.random() < eps_m else best
            claimed.add(new)
            cur[k] = new
        X[t] = cur
    return X


def scenario_stats(X, W):
    """Constraint check on the REAL ground truth: intersecting + overlapping + meeting in time."""
    T, A, _ = X.shape
    ids = X[..., 0] * W + X[..., 1]
    sets = [set(ids[:, k].tolist()) for k in range(A)]
    inter = np.zeros((A, A), int)
    for i in range(A):
        for j in range(i + 1, A):
            inter[i, j] = inter[j, i] = len(sets[i] & sets[j])
    iu = np.triu_indices(A, 1)
    cheb = np.abs(X[:, :, None, :] - X[:, None, :, :]).max(-1)       # (T, A, A)
    enc = int((cheb[:, iu[0], iu[1]] <= 1).sum())                    # (pair, time) meetings within 1 cell
    every = bool((inter.sum(1) > 0).all())                           # every agent crosses somebody
    ok = bool(every and inter.max() >= 3 and enc >= 1)
    return dict(ok=ok, pairs=int((inter[iu] > 0).sum()), overlap=int(inter.max()), enc=enc)


def make_truth(env, A, T, eps_m, sig_s, patrol, rng):
    best = None
    for attempt in range(80):                               # regenerate until the constraint holds
        plans = make_plans(env, A, rng, 1 + attempt / 15)
        X = simulate(env, plans, eps_m, T, patrol, rng)
        stt = scenario_stats(X, env.W)
        if best is None or (stt["ok"], stt["enc"]) > (best[2]["ok"], best[2]["enc"]):
            best = (plans, X, stt)
        if stt["ok"]:
            break
    plans, X, stt = best
    PERM = np.array([rng.permutation(A) for _ in range(T)])           # PERM[t][j] = agent that produced detection j
    Z = X[np.arange(T)[:, None], PERM] + rng.normal(0, sig_s, (T, A, 2))
    return plans, X, Z, PERM, stt


# ================================================================= trackers
def run_pf(env, Z, P, eps_m, sig_s, rng, assoc=True):
    """One particle cloud per track. Particle = (cell, heading). Motion: keep heading, turn with prob
    q_turn (or when blocked by a wall), stay with prob q_stay.
    DATA ASSOCIATION (assoc=True): Hungarian algorithm on the particle-averaged likelihood of every detection
    under every track.  assoc=False is the ablation: detection j is simply given to track j."""
    T, A, _ = Z.shape
    H, W = env.H, env.W
    s = max(sig_s, 0.25)
    q_stay, q_turn = PF_STAY, min(0.5, eps_m + PF_TURN)
    ns = min(N_SHOW, P)

    def init_cloud(z):
        r0, c0 = np.rint(z).astype(int)
        rad = int(np.ceil(3 * s)) + 1
        cand = env.cells[np.abs(env.cells - [r0, c0]).max(1) <= rad]
        if len(cand) == 0:
            cand = env.cells[np.abs(env.cells - z).sum(1).argmin()][None]
        w = np.exp(-((cand - z) ** 2).sum(1) / (2 * s * s))
        w = w / w.sum() if w.sum() > 0 else np.full(len(cand), 1 / len(cand))
        return cand[rng.choice(len(cand), P, p=w)], rng.integers(0, 4, P)

    def predict(pos, hd):
        u = rng.random(hd.shape)
        blocked = ~env.is_free(pos + DIRS[hd])
        stay = u < q_stay
        turn = ((u >= q_stay) & (u < q_stay + q_turn)) | blocked
        wgt = env.is_free(pos[:, :, None, :] + DIRS[None, None]).astype(float)   # free neighbours (A,P,4)
        cs = np.cumsum(wgt, -1)
        tot = cs[..., -1]
        nd = np.minimum((cs < ((1.0 - rng.random(hd.shape)) * tot)[..., None]).sum(-1), 3)
        hd = np.where(turn, nd, hd)
        stay = stay | (tot == 0)
        return pos + DIRS[hd] * (~stay)[..., None], hd

    pos = np.zeros((A, P, 2), int)
    hd = np.zeros((A, P), int)
    for i in range(A):                                       # track i starts on detection i (identity unknown anyway)
        pos[i], hd[i] = init_cloud(Z[0, i])
    EST = np.zeros((T, A, 2), int)
    ASSIGN = np.tile(np.arange(A), (T, 1))
    CONF = np.ones(T)
    SNAP = np.zeros((T, A, ns, 2), np.int16)
    SCORE = np.zeros((T, A, A), np.float32)                  # association score (track, detection) = log-likelihood
    stride = max(1, P // ns)

    for t in range(T):
        if t > 0:
            pos, hd = predict(pos, hd)
            d2 = ((pos[:, :, None, :] - Z[t][None, None, :, :]) ** 2).sum(-1)      # (track, particle, detection)
            logL = logsumexp(-d2 / (2 * s * s), axis=1) - np.log(P)                # (track, detection)
            if assoc:
                r, c = linear_sum_assignment(-logL)                                # DATA ASSOCIATION (Hungarian)
            else:
                r = c = np.arange(A)                                               # ablation: trust the given order
            SCORE[t] = logL
            ASSIGN[t, c] = r
            CONF[t] = np.exp(logL[r, c] - logsumexp(logL, axis=1)[r]).mean()
            mt = np.empty(A, int)
            mt[r] = c
        else:
            mt = np.arange(A)
            d2 = ((pos[:, :, None, :] - Z[0][None, None, :, :]) ** 2).sum(-1)
        for i in range(A):
            dm = d2[i, :, mt[i]]
            if t > 0 and dm.min() > (3 * s + 1.5) ** 2:                            # track lost -> re-seed
                pos[i], hd[i] = init_cloud(Z[t, mt[i]])
                w = np.full(P, 1.0 / P)
            else:
                lw = -dm / (2 * s * s)
                w = np.exp(lw - lw.max())
                w /= w.sum()
            ids = pos[i, :, 0] * W + pos[i, :, 1]
            EST[t, i] = divmod(int(np.bincount(ids, weights=w).argmax()), W)       # posterior mode cell (MAP)
            idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(P)) / P), P - 1)
            pos[i], hd[i] = pos[i][idx], hd[i][idx]                                # systematic resampling
            SNAP[t, i] = pos[i][::stride][:ns]
    return dict(EST=EST, ASSIGN=ASSIGN, CONF=CONF, SNAP=SNAP, SCORE=SCORE)


def run_enkf(env, Z, P, eps_m, sig_s, rng, assoc=True):
    """Ensemble Kalman filter. State per track = [row, col, v_row, v_col] (constant-velocity model),
    covariance carried by P ensemble members.
    DATA ASSOCIATION (assoc=True): Hungarian on the Gaussian innovation likelihood.  assoc=False = ablation."""
    T, A, _ = Z.shape
    H, W = env.H, env.W
    s = max(sig_s, 0.25)
    R = s * s * np.eye(2)
    q_p, q_v, infl = KF_QP, KF_QV + 0.5 * eps_m, KF_INFL    # process noise (pos, vel), covariance inflation
    X = np.zeros((A, P, 4))
    X[:, :, :2] = Z[0][:, None, :] + rng.normal(0, s, (A, P, 2))
    X[:, :, 2:] = rng.normal(0, 0.5, (A, P, 2))
    EST = np.zeros((T, A, 2), int)
    ASSIGN = np.tile(np.arange(A), (T, 1))
    CONF = np.ones(T)
    SCORE = np.zeros((T, A, A), np.float32)                  # association score (track, detection) = -cost

    for t in range(T):
        if t > 0:
            X[:, :, :2] += X[:, :, 2:]                                            # predict: x += v
            X[:, :, :2] += rng.normal(0, q_p, (A, P, 2))
            X[:, :, 2:] += rng.normal(0, q_v, (A, P, 2))
            mu = X[:, :, :2].mean(1)
            Xc = X[:, :, :2] - mu[:, None, :]
            S = np.einsum("apk,apl->akl", Xc, Xc) / (P - 1) + R + 1e-6 * np.eye(2)
            Sinv, logdet = np.linalg.inv(S), np.log(np.linalg.det(S))
            dz = Z[t][None, :, :] - mu[:, None, :]                                # (track, detection, 2)
            m2 = np.einsum("ijk,ikl,ijl->ij", dz, Sinv, dz)
            cost = 0.5 * m2 + 0.5 * logdet[:, None]                               # -log N(z; mu, S) up to a constant
            if assoc:
                r, c = linear_sum_assignment(cost)                                # DATA ASSOCIATION (Hungarian)
            else:
                r = c = np.arange(A)                                              # ablation: trust the given order
            SCORE[t] = -cost
            ASSIGN[t, c] = r
            CONF[t] = np.exp(-cost[r, c] - logsumexp(-cost, axis=1)[r]).mean()          # P(chosen detection | track)
            za = np.empty((A, 2))
            za[r] = Z[t][c]
            mean = X.mean(1, keepdims=True)
            X = mean + np.sqrt(infl) * (X - mean)                                 # inflation
            Xm = X - X.mean(1, keepdims=True)
            Pxx = np.einsum("apk,apl->akl", Xm, Xm) / (P - 1)
            K = Pxx[:, :, :2] @ np.linalg.inv(Pxx[:, :2, :2] + R)                 # Kalman gain (A,4,2)
            innov = za[:, None, :] + rng.normal(0, s, (A, P, 2)) - X[:, :, :2]    # perturbed observations
            X += np.einsum("akl,apl->apk", K, innov)
        m = X[:, :, :2].mean(1)
        e = np.rint(m).astype(int)
        e[:, 0] = np.clip(e[:, 0], 0, H - 1)
        e[:, 1] = np.clip(e[:, 1], 0, W - 1)
        for i in np.where(~env.free[e[:, 0], e[:, 1]])[0]:                        # KF does not know walls: snap to nearest free cell
            e[i] = env.cells[((env.cells - m[i]) ** 2).sum(1).argmin()]
        EST[t] = e
    return dict(EST=EST, ASSIGN=ASSIGN, CONF=CONF, SNAP=None, SCORE=SCORE)


def unordered_acc(EST, X, W):
    ie = (EST[..., 0] * W + EST[..., 1]).tolist()
    it = (X[..., 0] * W + X[..., 1]).tolist()
    return np.array([sum((Counter(a) & Counter(b)).values()) for a, b in zip(ie, it)]) / X.shape[1]


def build_sim(H, W, A, P, T, eps_m, sig_s, dens, patrol, seed, noassoc=False):
    """noassoc=True additionally runs both filters WITHOUT data association on the SAME scenario (ablation)."""
    rng = np.random.default_rng(seed)
    env = Env(H, W, dens, rng)
    plans, X, Z, PERM, stt = make_truth(env, A, T, eps_m, sig_s, patrol, rng)
    F = {"pf": run_pf(env, Z, P, eps_m, sig_s, np.random.default_rng(rng.integers(2 ** 31))),
         "kf": run_enkf(env, Z, P, eps_m, sig_s, np.random.default_rng(rng.integers(2 ** 31)))}
    if noassoc:
        F["pf0"] = run_pf(env, Z, P, eps_m, sig_s, np.random.default_rng(rng.integers(2 ** 31)), assoc=False)
        F["kf0"] = run_enkf(env, Z, P, eps_m, sig_s, np.random.default_rng(rng.integers(2 ** 31)), assoc=False)
    for f in F.values():
        f["UNORD"] = unordered_acc(f["EST"], X, W)
    return dict(env=env, X=X, Z=Z, PERM=PERM, plans=plans, stats=stt, F=F, n=T, A=A, P=P,
                eps_m=eps_m, sig_s=sig_s, dens=dens, seed=seed, patrol=patrol)


# ================================================================= evaluation (same definition as last lab)
def evaluate(s, key, t):
    X, F = s["X"][:t + 1], s["F"][key]
    E = F["EST"][:t + 1]
    A = X.shape[1]
    C = np.abs(E[:, :, None, :] - X[:, None, :, :]).sum(-1).sum(0)       # (est track, true agent), summed over time
    ri, ci = linear_sum_assignment(C)                                    # best GLOBAL identity permutation
    sig = np.empty(A, int)
    sig[ri] = ci
    al = np.empty_like(E)
    al[:, sig] = E                                                       # aligned: column j <-> true agent j
    hit = (al == X).all(-1)
    dist = np.abs(al - X).sum(-1)
    hyp = (sig[F["ASSIGN"][:t + 1]] == s["PERM"][:t + 1]).mean(1)       # fraction of detections associated correctly
    return dict(aligned=al, sig=sig, match=hit.mean(1), err=dist.mean(1), unordered=F["UNORD"][:t + 1],
                hyp_frac=hyp, hyp_ok=hyp == 1, agent_acc=hit.mean(0), agent_err=dist.mean(0))


def winner(evs, tie=TIE):
    """Who is ahead? Primary criterion = path accuracy (the lab's metric). Closer than `tie` points -> tie
    (lower mean error is reported as the tiebreaker). Returns (key or None, colour, text)."""
    a, b = 100 * evs["pf"]["match"].mean(), 100 * evs["kf"]["match"].mean()
    if abs(a - b) < tie:
        e1, e2 = evs["pf"]["err"].mean(), evs["kf"]["err"].mean()
        if abs(e1 - e2) < 0.02:
            return None, WARN, f"TIE  (< {tie:.0f} pt apart)"
        w = "pf" if e1 < e2 else "kf"
        return None, WARN, f"TIE on accuracy (< {tie:.0f} pt), lower error: {SHORT[w]}"
    w = "pf" if a > b else "kf"
    return w, COL[w], f"{SHORT[w]} leads by {abs(a - b):.1f} pts"


# ================================================================= GUI helpers (same look as last lab)
def card(fig, x, y, w, h, fc=CARD, ec=EDGE, lw=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                       transform=fig.transFigure, fc=fc, ec=ec, lw=lw, zorder=-5)
    fig.add_artist(p)
    return p


def style_axes(ax, title=None):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:
        ax.set_title(title, color=TXT, fontsize=10, fontweight="bold", loc="left", pad=8)


def style_slider(s, color):
    s.ax.set_facecolor(CARD2)
    for sp in s.ax.spines.values():
        sp.set_color(EDGE)
    s.poly.set_facecolor(color)
    try:
        s.track.set_facecolor("#2a3550")
        s.track.set_edgecolor("none")
        s._handle.set_markerfacecolor(TXT)
        s._handle.set_markeredgecolor(color)
        s._handle.set_markersize(10)
    except Exception:
        pass
    s.label.set_color(TXT)
    s.label.set_fontsize(8.5)
    s.valtext.set_color(color)
    s.valtext.set_fontweight("bold")
    s.valtext.set_fontsize(8.5)
    try:
        s.vline.set_color(BG)
    except Exception:
        pass


def style_radio(r, ax, title):
    ax.set_facecolor(CARD2)
    for sp in ax.spines.values():
        sp.set_color(EDGE)
    ax.set_title(title, color=MUTED, fontsize=8, loc="left", pad=4)
    for lbl in r.labels:
        lbl.set_color(TXT)
        lbl.set_fontsize(8.3)
    try:
        r.set_radio_props({"edgecolor": TXT, "linewidth": 1.4, "s": 60})
        r._active_colors = [ACC] * len(r.labels)
        r.set_active(r.index_selected)
    except Exception:
        pass


def style_button(b, color, hover):
    b.ax.set_facecolor(color)
    for sp in b.ax.spines.values():
        sp.set_color(EDGE)
    b.color, b.hovercolor = color, hover
    b.label.set_color("#0b0f19")
    b.label.set_fontsize(9)
    b.label.set_fontweight("bold")


def perm_str(p, n=12):
    return "".join(LETTERS[i] for i in p[:n]) + ("…" if len(p) > n else "")


# ================================================================= results / stress / compare windows
def show_results(s, sel, t=None):
    t = s["n"] - 1 if t is None else t
    A = s["A"]
    evs = {k: evaluate(s, k, t) for k in ("pf", "kf")}
    f2 = plt.figure(figsize=(14.5, 9))
    f2.patch.set_facecolor(BG)
    try:
        f2.canvas.manager.set_window_title("Results - Particle filter vs Kalman filter")
    except Exception:
        pass
    f2.text(0.03, 0.955, "Tracking results", fontsize=18, fontweight="bold", color=TXT, va="center")
    wk, wc, wt = winner(evs)
    f2.text(0.97, 0.955, ("WINNER:  " if wk else "RESULT:  ") + wt, fontsize=13, fontweight="bold", color=wc,
            va="center", ha="right")
    f2.text(0.03, 0.918, f"{A} agents  ·  grid {s['env'].H}×{s['env'].W}  ·  N = {s['P']} particles / ensemble members  ·  "
            f"ε_motion = {s['eps_m']:.2f}  ·  σ_sensor = {s['sig_s']:.2f}  ·  {t + 1} steps",
            fontsize=9.5, color=MUTED, va="center")
    kp = []
    for k, nm in (("pf", "PARTICLE"), ("kf", "KALMAN")):
        acc = 100 * evs[k]["match"].mean()
        kp.append((f"{nm} · PATH ACCURACY", f"{acc:.1f}%", GOOD if acc >= TARGET else CB,
                   f"target ≥ {TARGET:.0f}%  {'met' if acc >= TARGET else 'NOT met'}"))
    for k, nm in (("pf", "PARTICLE"), ("kf", "KALMAN")):
        kp.append((f"{nm} · HYPOTHESIS ACC.", f"{100 * evs[k]['hyp_ok'].mean():.1f}%", ACC, "all associations right"))
    for k, nm in (("pf", "PARTICLE"), ("kf", "KALMAN")):
        kp.append((f"{nm} · MEAN ERROR", f"{evs[k]['err'].mean():.2f}", WARN, "Manhattan distance, cells"))
    for i, (lab, val, col, sub) in enumerate(kp):
        x0 = 0.03 + i * 0.1625
        card(f2, x0, 0.80, 0.152, 0.082)
        f2.text(x0 + 0.01, 0.866, lab, fontsize=7, color=MUTED, fontweight="bold", va="center")
        f2.text(x0 + 0.01, 0.834, val, fontsize=18, color=col, fontweight="bold", va="center")
        f2.text(x0 + 0.01, 0.809, sub, fontsize=6.5, color=MUTED, va="center")

    card(f2, 0.02, 0.10, 0.47, 0.68)
    card(f2, 0.51, 0.10, 0.47, 0.68)
    axl = f2.add_axes([0.065, 0.16, 0.405, 0.56])
    style_axes(axl, "Running path accuracy")
    st_ = np.arange(t + 1)
    for k, c in (("pf", CA), ("kf", CB)):
        axl.plot(st_, 100 * np.cumsum(evs[k]["match"]) / (st_ + 1), color=c, lw=2.2, label=NAME[k])
    axl.axhline(TARGET, color=WARN, ls="--", lw=1.4, label=f"target {TARGET:.0f}%")
    axl.set_ylim(0, 100)
    axl.set_xlim(0, max(1, t))
    axl.set_xlabel("step")
    axl.set_ylabel("accuracy (%)")
    axl.grid(alpha=.15, color=MUTED)
    lg = axl.legend(loc="lower right", fontsize=8.5, frameon=False)
    for tx in lg.get_texts():
        tx.set_color(TXT)

    axr = f2.add_axes([0.52, 0.11, 0.45, 0.62])
    PAGE, page = 15, [0]
    npages = max(1, (A + PAGE - 1) // PAGE)
    rows = [[f"#{LETTERS[k] if k < 36 else k}", f"{100 * evs['pf']['agent_acc'][k]:.0f}%", f"{100 * evs['kf']['agent_acc'][k]:.0f}%",
             f"{evs['pf']['agent_err'][k]:.2f}", f"{evs['kf']['agent_err'][k]:.2f}"] for k in range(A)]

    def draw():
        lo, hi = page[0] * PAGE, min((page[0] + 1) * PAGE, A)
        axr.clear()
        axr.axis("off")
        axr.set_title(f"PER-AGENT RESULT      page {page[0] + 1}/{npages}", fontsize=11, fontweight="bold",
                      color=ACC, loc="left", pad=6)
        tb = axr.table(cellText=rows[lo:hi], colLabels=["Agent", "PF acc", "KF acc", "PF err", "KF err"],
                       loc="upper center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        tb.scale(1, 1.55)
        for (i, j), c in tb.get_celld().items():
            c.set_edgecolor(BG)
            c.set_linewidth(1.2)
            if i == 0:
                c.set_facecolor(CARD2)
                c.set_text_props(color=ACC, fontweight="bold")
            else:
                c.set_facecolor(CARD if i % 2 else "#16203a")
                c.set_text_props(color=TXT)
        f2.canvas.draw_idle()

    bp = Button(f2.add_axes([0.62, 0.025, 0.1, 0.05]), "◀  Prev", color=CARD2, hovercolor=EDGE)
    bn = Button(f2.add_axes([0.76, 0.025, 0.1, 0.05]), "Next  ▶", color=CARD2, hovercolor=EDGE)
    for b in (bp, bn):
        b.label.set_color(TXT)
        b.label.set_fontweight("bold")
        for sp in b.ax.spines.values():
            sp.set_color(EDGE)
    bp.on_clicked(lambda _: (page.__setitem__(0, max(0, page[0] - 1)), draw()))
    bn.on_clicked(lambda _: (page.__setitem__(0, min(npages - 1, page[0] + 1)), draw()))
    f2._btns = (bp, bn)
    draw()
    plt.show(block=False)


def show_sweep(kind, vals, acc, info):
    """acc = {'pf': [...], 'kf': [...]} in %, one value per entry of vals."""
    f3 = plt.figure(figsize=(10, 6.6))
    f3.patch.set_facecolor(BG)
    try:
        f3.canvas.manager.set_window_title("Stress test")
    except Exception:
        pass
    ax = f3.add_axes([0.09, 0.26, 0.86, 0.57])
    style_axes(ax)
    xl = "number of agents" if kind == "agents" else "grid size  (N × N cells)"
    f3.text(0.09, 0.945, f"Stress test: accuracy vs {xl}", fontsize=15, fontweight="bold", color=TXT)
    f3.text(0.09, 0.90, info, fontsize=8.8, color=MUTED)
    res = []
    for k, c in (("pf", CA), ("kf", CB)):
        a = np.array(acc[k])
        ax.plot(vals, a, "o-", color=c, lw=2.2, ms=6, label=NAME[k])
        if kind == "agents":                                 # more agents = harder: largest count that holds from the start
            okn = [v for i, v in enumerate(vals) if (a[:i + 1] >= TARGET).all()]
            res.append(f"{NAME[k]}: largest agent count that still gives ≥ {TARGET:.0f}%  =  "
                       f"{max(okn) if okn else 'none (already fails at ' + str(vals[0]) + ')'}")
        else:                                                # bigger grid = sparser agents: smallest grid that holds up to the maximum
            okn = [v for i, v in enumerate(vals) if (a[i:] >= TARGET).all()]
            res.append(f"{NAME[k]}: smallest grid that gives ≥ {TARGET:.0f}% up to {vals[-1]}×{vals[-1]}  =  "
                       f"{str(min(okn)) + '×' + str(min(okn)) if okn else 'not reached at ' + str(vals[-1]) + '×' + str(vals[-1])}")
    d = np.array(acc["pf"]) - np.array(acc["kf"])            # winner at every sweep point
    npf, nkf, nti = int((d >= TIE).sum()), int((d <= -TIE).sum()), int((np.abs(d) < TIE).sum())
    mean_d = float(d.mean())
    if abs(mean_d) < TIE:
        wtxt, wcol = f"Overall: TIE  (PF better at {npf}, KF at {nkf}, tie at {nti} of {len(vals)} points)", WARN
    else:
        w = "pf" if mean_d > 0 else "kf"
        wtxt, wcol = (f"Overall winner: {SHORT[w]}  (mean {abs(mean_d):.1f} pts ahead; PF better at {npf}, "
                      f"KF at {nkf}, tie at {nti} of {len(vals)} points)"), COL[w]
    ax.axhline(TARGET, color=WARN, ls="--", lw=1.4, label=f"target {TARGET:.0f}%")
    ax.set_ylim(0, 102)
    ax.set_xlabel(xl)
    ax.set_ylabel("path accuracy (%)")
    ax.grid(alpha=.15, color=MUTED)
    lg = ax.legend(loc="lower left", fontsize=9, frameon=False)
    for tx in lg.get_texts():
        tx.set_color(TXT)
    f3.text(0.09, 0.125, res[0], fontsize=9.5, color=CA, fontweight="bold")
    f3.text(0.09, 0.085, res[1], fontsize=9.5, color=CB, fontweight="bold")
    f3.text(0.09, 0.040, wtxt, fontsize=10.5, color=wcol, fontweight="bold")
    print("\n".join(res + [wtxt]))
    plt.show(block=False)


def show_compare(res, info):
    """res[key] = dict(acc=[..], hyp=[..], err=[..]) per paired trial, for keys pf, kf, pf0, kf0."""
    f4 = plt.figure(figsize=(14, 7.6))
    f4.patch.set_facecolor(BG)
    try:
        f4.canvas.manager.set_window_title("Compare - who wins, and does data association matter?")
    except Exception:
        pass
    K = len(res["pf"]["acc"])
    f4.text(0.03, 0.955, "Head-to-head:  Particle vs Kalman", fontsize=18, fontweight="bold", color=TXT, va="center")
    f4.text(0.03, 0.915, info, fontsize=9, color=MUTED, va="center")
    a = {k: np.array(res[k]["acc"]) for k in res}
    d = a["pf"] - a["kf"]                                    # paired difference (same scenario for both filters)
    mean_d = d.mean()
    se = d.std(ddof=1) / np.sqrt(K) if K > 1 else 0.0
    wins_pf, wins_kf, ties = int((d >= TIE).sum()), int((d <= -TIE).sum()), int((np.abs(d) < TIE).sum())
    if abs(mean_d) < max(TIE, 2 * se):
        verdict, vcol = "NO CLEAR WINNER - the difference is inside the run-to-run noise", WARN
    else:
        w = "pf" if mean_d > 0 else "kf"
        verdict, vcol = f"WINNER: {SHORT[w]} filter  (+{abs(mean_d):.1f} pts on average, > 2 standard errors)", COL[w]

    card(f4, 0.02, 0.20, 0.47, 0.66)
    card(f4, 0.51, 0.20, 0.47, 0.66)
    ax1 = f4.add_axes([0.07, 0.27, 0.40, 0.54])
    style_axes(ax1, "Mean path accuracy (± std over scenarios)")
    order = ["pf", "pf0", "kf", "kf0"]
    labs = ["Particle\nwith assoc.", "Particle\nNO assoc.", "Kalman\nwith assoc.", "Kalman\nNO assoc."]
    for i, k in enumerate(order):
        base = COL["pf" if k.startswith("pf") else "kf"]
        solid = not k.endswith("0")
        ax1.bar(i, a[k].mean(), yerr=a[k].std(), color=base, alpha=0.95 if solid else 0.30,
                edgecolor=base, hatch=None if solid else "//", capsize=5, error_kw=dict(ecolor=TXT, lw=1.2))
        ax1.text(i, a[k].mean() + 2 + a[k].std(), f"{a[k].mean():.1f}%", ha="center", color=TXT, fontsize=9, fontweight="bold")
    ax1.axhline(TARGET, color=WARN, ls="--", lw=1.4)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(labs, fontsize=8.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("path accuracy (%)")
    ax1.grid(alpha=.15, color=MUTED, axis="y")

    ax2 = f4.add_axes([0.56, 0.27, 0.40, 0.54])
    style_axes(ax2, "Per scenario (same scenario for both filters)")
    x = np.arange(1, K + 1)
    ax2.plot(x, a["pf"], "o-", color=CA, lw=2, label=NAME["pf"])
    ax2.plot(x, a["kf"], "o-", color=CB, lw=2, label=NAME["kf"])
    ax2.axhline(TARGET, color=WARN, ls="--", lw=1.4, label=f"target {TARGET:.0f}%")
    ax2.set_ylim(0, 102)
    ax2.set_xticks(x)
    ax2.set_xlabel("scenario #")
    ax2.set_ylabel("path accuracy (%)")
    ax2.grid(alpha=.15, color=MUTED)
    lg = ax2.legend(loc="lower right", fontsize=8.5, frameon=False)
    for tx in lg.get_texts():
        tx.set_color(TXT)

    f4.text(0.03, 0.145, verdict, fontsize=13, fontweight="bold", color=vcol)
    f4.text(0.03, 0.105, f"Scenarios won:  Particle {wins_pf}   ·   Kalman {wins_kf}   ·   ties {ties}   "
            f"(tie = closer than {TIE:.0f} pt)      mean difference PF-KF = {mean_d:+.1f} ± {se:.1f} pts (std. error)",
            fontsize=9.5, color=TXT)
    hy = {k: np.mean(res[k]["hyp"]) for k in res}
    f4.text(0.03, 0.065,
            f"Data-association check  (path accuracy gain from the Hungarian step):  "
            f"Particle {a['pf'].mean() - a['pf0'].mean():+.1f} pts   ·   Kalman {a['kf'].mean() - a['kf0'].mean():+.1f} pts",
            fontsize=9.5, color=GOOD, fontweight="bold")
    f4.text(0.03, 0.028,
            f"Hypothesis accuracy (whole permutation right):  Particle {hy['pf']:.1f}% vs {hy['pf0']:.1f}% without assoc.   ·   "
            f"Kalman {hy['kf']:.1f}% vs {hy['kf0']:.1f}% without assoc.",
            fontsize=9.5, color=ACC, fontweight="bold")
    print(verdict)
    plt.show(block=False)


# ================================================================= main window
def main():
    st = dict(sim=None, t=-1, show="pf", paused=False, patrol=True, sweep="agents", art=None, busy=False)
    vis_rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(17, 9.6))
    try:
        fig.canvas.manager.set_window_title("Multi-agent tracking - Particle filter vs Kalman filter")
    except Exception:
        pass
    fig.patch.set_facecolor(BG)

    fig.text(0.025, 0.978, "Multi-Agent Tracking", fontsize=18, fontweight="bold", color=TXT, va="center")
    fig.text(0.285, 0.978, "particle filter  ·  ensemble Kalman  ·  Hungarian association  ·  hypothesis",
             fontsize=8.5, color=MUTED, va="center")
    info = fig.text(0.025, 0.941, "Set the controls below and press  ▶ Run", fontsize=8.5, color=MUTED, va="center", fontweight="bold")

    # ---------- run progress bar (header, right)
    axp = fig.add_axes([0.70, 0.962, 0.235, 0.012])
    axp.set_xlim(0, 1); axp.set_ylim(0, 1); axp.axis("off")
    axp.add_patch(Rectangle((0, 0), 1, 1, fc=CARD2, ec=EDGE, lw=0.8))
    prog = Rectangle((0, 0), 0, 1, fc=ACC, ec="none")
    axp.add_patch(prog)
    prog_txt = fig.text(0.942, 0.968, "ready", fontsize=8.5, color=MUTED, fontweight="bold", va="center")

    # ---------- map card
    card(fig, 0.015, 0.30, 0.625, 0.635)
    ax = fig.add_axes([0.03, 0.372, 0.595, 0.515])
    AX_W_PT, AX_H_PT = 17 * 0.595 * 72, 9.6 * 0.515 * 72
    map_title = fig.text(0.026, 0.922, "", fontsize=10, fontweight="bold", color=TXT, va="center", ha="left")

    def set_map_title(txt, color=TXT):
        map_title.set_text(txt)
        map_title.set_color(color)

    def blank_map():
        ax.set_facecolor("none")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.5, 0.5, "Press  ▶ Run  to generate a scenario", transform=ax.transAxes, color=MUTED,
                fontsize=12, ha="center", va="center")

    blank_map()

    def setup_map(s):
        ax.cla()
        ax.set_axis_on()
        env, X, A = s["env"], s["X"], s["A"]
        H, W = env.H, env.W
        ax.set_facecolor("none")
        # floor: subtle checkerboard (free cells only), obstacles are drawn as bevelled blocks on top
        chk = (np.add.outer(np.arange(H), np.arange(W)) % 2).astype(int)
        floor = np.where(chk == 0, 0, 1)
        floor = np.where(env.free, floor, 2)
        ax.imshow(floor, cmap=ListedColormap([CELL, CELL2, WALL]), vmin=0, vmax=2, interpolation="nearest", zorder=1)
        wr, wc = np.where(~env.free)
        if len(wr) and max(H, W) <= 70:
            def sq(r, c, half):
                return [(c - half, r - half), (c + half, r - half), (c + half, r + half), (c - half, r + half)]
            ax.add_collection(PolyCollection([sq(r, c, 0.46) for r, c in zip(wr, wc)], facecolors=WALL_FACE,
                                             edgecolors=WALL_EDGE, linewidths=0.9, zorder=3))
            ax.add_collection(PolyCollection([sq(r, c, 0.26) for r, c in zip(wr, wc)], facecolors=WALL_TOP,
                                             edgecolors="none", zorder=3.1))
        elif len(wr):
            ax.add_collection(PolyCollection([[(c - .5, r - .5), (c + .5, r - .5), (c + .5, r + .5), (c - .5, r + .5)]
                                              for r, c in zip(wr, wc)], facecolors=WALL_FACE, edgecolors="none", zorder=3))
        ax.add_patch(Rectangle((-0.5, -0.5), W, H, fill=False, ec=ACC, lw=1.6, zorder=12))      # arena border
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        ax.set_aspect("equal")
        m = max(H, W)
        step = 1 if m <= 20 else (2 if m <= 40 else (5 if m <= 70 else 10))
        ax.set_xticks(range(0, W, step))
        ax.set_yticks(range(0, H, step))
        g = 1 if max(H, W) <= 60 else 5                       # grid lines: every cell on normal maps, every 5th on huge maps
        ax.vlines(np.arange(-0.5, W, g), -0.5, H - 0.5, colors="#33426a", linewidths=0.55, alpha=0.8, zorder=2)
        ax.hlines(np.arange(-0.5, H, g), -0.5, W - 0.5, colors="#33426a", linewidths=0.55, alpha=0.8, zorder=2)
        if max(H, W) > 12:                                    # stronger line every 5 cells = easy to count / read positions
            ax.vlines(np.arange(-0.5, W, 5), -0.5, H - 0.5, colors="#4a5a8a", linewidths=0.9, alpha=0.8, zorder=2)
            ax.hlines(np.arange(-0.5, H, 5), -0.5, W - 0.5, colors="#4a5a8a", linewidths=0.9, alpha=0.8, zorder=2)
        ax.tick_params(length=0, labelsize=8, colors=MUTED, top=True, labeltop=True,
                       bottom=False, labelbottom=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cols = plt.get_cmap("turbo")(np.linspace(0.04, 0.96, A))
        cell_pt = min(AX_W_PT / W, AX_H_PT / H)
        dot = float(np.clip(0.80 * cell_pt, 8, 24))           # agents are drawn BIG so they are always visible
        lw = float(np.clip(0.20 * cell_pt, 1.0, 3.5))
        art = dict(cols=cols, dot=dot)
        S, G = np.array([p[0] for p in s["plans"]]), np.array([p[2] for p in s["plans"]])
        ax.scatter(S[:, 1], S[:, 0], s=(dot * 0.7) ** 2, facecolors="none", edgecolors=cols, linewidths=1.2, alpha=0.7, zorder=3)
        ax.scatter(G[:, 1], G[:, 0], s=(dot * 1.3) ** 2, marker="*", c=cols, edgecolors="white", linewidths=0.5, alpha=0.9, zorder=3)
        art["tl"] = [ax.plot([], [], "-", color=cols[k], lw=lw * 0.7, alpha=0.30, solid_capstyle="round", zorder=4)[0] for k in range(A)]   # full path, faint
        art["rt"] = [ax.plot([], [], "-", color=cols[k], lw=lw * 1.5, alpha=0.95, solid_capstyle="round", zorder=5)[0] for k in range(A)]   # recent trail, bright
        art["el"] = [ax.plot([], [], "--", color=cols[k], lw=lw * 0.7, alpha=0.9, zorder=5)[0] for k in range(A)]
        art["pp"] = ax.scatter([], [], s=max(3.0, (dot * 0.28) ** 2), zorder=6, alpha=0.55)
        art["det"] = ax.scatter([], [], s=(dot * 1.45) ** 2, marker="D", linewidths=2.2, zorder=7.8)    # fill = agent it was GIVEN to
        art["lc"] = LineCollection([], linewidths=max(1.2, lw * 0.9), zorder=6, alpha=0.95)         # track(t-1) -> detection(t)
        ax.add_collection(art["lc"])
        art["glow"] = ax.scatter(X[0, :, 1], X[0, :, 0], s=(dot * 2.2) ** 2, c=cols, alpha=0.22, linewidths=0, zorder=7.5)
        art["tp"] = ax.scatter(X[0, :, 1], X[0, :, 0], s=dot ** 2, c=cols, edgecolors="#0b0f19", linewidths=2.0, zorder=8)
        art["bad"] = ax.scatter([], [], s=(dot * 2.7) ** 2, facecolors="none", edgecolors="#ef4444", linewidths=2.2,
                                linestyle="--", zorder=7.6)                  # ring = this agent's detection was mis-associated
        art["lab"] = []
        for k in range(A):                                    # agent id printed inside every agent
            lum = 0.299 * cols[k][0] + 0.587 * cols[k][1] + 0.114 * cols[k][2]
            art["lab"].append(ax.text(X[0, k, 1], X[0, k, 0], LETTERS[k] if k < 36 else str(k), ha="center", va="center",
                                      fontsize=float(np.clip(dot * 0.62, 6, 13)), fontweight="bold",
                                      color="#0b0f19" if lum > 0.45 else "white", zorder=10))
        art["ep"] = ax.scatter(X[0, :, 1], X[0, :, 0], s=(dot * 1.75) ** 2, marker="s", facecolors="none",
                               edgecolors=cols, linewidths=2.0, zorder=7)
        hs = [Line2D([], [], color=TXT, marker="o", ls="", ms=9, mec="white", label="Agent (id inside)"),
              Patch(fc=WALL_FACE, ec=WALL_EDGE, label="Obstacle"),
              Line2D([], [], color=TXT, lw=2.5, label="Truth trail"),
              Line2D([], [], color=TXT, marker="s", ls="", ms=9, mfc="none", label="Estimate (aligned)"),
              Line2D([], [], color="white", marker="D", ls="", ms=7, mfc="none", label="Detection (fill=assigned, edge=true)"),
              Line2D([], [], color=GOOD, lw=2, label="Association correct"),
              Line2D([], [], color="#ef4444", lw=2, label="Association WRONG"),
              Line2D([], [], color=TXT, marker="o", ls="", ms=3, alpha=0.6, label="Particles (PF only)"),
              Line2D([], [], color=TXT, marker="*", ls="", ms=9, label="Goal"),
              Line2D([], [], color=TXT, marker="o", ls="", ms=7, mfc="none", label="Start"),
              Line2D([], [], color="#ef4444", marker="o", ls="", ms=9, mfc="none", label="Mis-associated")]
        leg = ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=6, fontsize=7, frameon=False, columnspacing=0.9, handletextpad=0.3)
        for tx in leg.get_texts():
            tx.set_color(TXT)
        st["art"] = art
        sa = s["stats"]
        nfree = len(env.cells)
        info.set_text(f"{A} agents  ·  grid {H}×{W}  ·  {nfree} free cells  ·  seed {s['seed']}      |      paths: "
                      f"{sa['pairs']} intersecting pairs  ·  longest shared stretch {sa['overlap']} cells  ·  "
                      f"{sa['enc']} close encounters   {'✓ constraint met' if sa['ok'] else '✗ constraint NOT met (raise Steps)'}")
        info.set_color(GOOD if sa["ok"] else WARN)
        axm.cla()
        style_axes(axm)
        art["im"] = axm.imshow(np.zeros((A, A)), cmap=HM, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        axm.plot([-0.5, A - 0.5], [-0.5, A - 0.5], color=GOOD, lw=0.7, alpha=0.5)            # diagonal = TRUE association
        cs_h = max(4.0, (0.8 * 0.16 * 9.6 * 72 / A) ** 2)
        art["ch"] = axm.scatter([], [], s=cs_h, marker="s", facecolors="none", linewidths=1.4, zorder=5)
        axm.set_xlim(-0.5, A - 0.5)
        axm.set_ylim(A - 0.5, -0.5)
        if A <= 15:
            axm.set_xticks(range(A))
            axm.set_yticks(range(A))
            axm.set_xticklabels([LETTERS[k] for k in range(A)], fontsize=6.5)
            axm.set_yticklabels([LETTERS[k] for k in range(A)], fontsize=6.5)
        else:
            axm.set_xticks([])
            axm.set_yticks([])
        axm.set_xlabel("track (agent it follows)", fontsize=7, labelpad=2)
        axm.set_ylabel("detection (true source)", fontsize=7, labelpad=2)

    # ---------- accuracy card
    card(fig, 0.655, 0.585, 0.33, 0.34)
    axe = fig.add_axes([0.69, 0.645, 0.275, 0.225])
    style_axes(axe, "Running accuracy")
    axe.axhspan(TARGET, 100, color=GOOD, alpha=0.07, lw=0)                    # target zone
    (dot_pf,) = axe.plot([], [], "o", color=CA, ms=6, mec=BG, mew=1.2, zorder=6)
    (dot_kf,) = axe.plot([], [], "o", color=CB, ms=6, mec=BG, mew=1.2, zorder=6)
    fills = []
    (la_pf,) = axe.plot([], [], color=CA, lw=2.2, label="Particle")
    (la_kf,) = axe.plot([], [], color=CB, lw=2.2, label="Kalman")
    axe.axhline(TARGET, color=WARN, ls="--", lw=1.3)
    axe.text(0.01, TARGET + 1.5, f"target {TARGET:.0f}%", color=WARN, fontsize=7.5, transform=axe.get_yaxis_transform())
    axe.set_ylim(0, 100)
    axe.set_xlim(0, 100)
    axe.set_xlabel("step", fontsize=8, labelpad=1)
    axe.set_ylabel("accuracy (%)", fontsize=8.5)
    axe.grid(alpha=.15, color=MUTED)
    lg = axe.legend(loc="lower right", fontsize=8, frameon=False)
    for tx in lg.get_texts():
        tx.set_color(TXT)
    tiles = {}
    for k, x0 in (("pf", 0.815), ("kf", 0.895)):                              # live score tiles
        tiles[k] = (card(fig, x0, 0.880, 0.075, 0.040, fc=CARD2), fig.text(x0 + 0.0375, 0.900, "", fontsize=9.5,
                    fontweight="bold", ha="center", va="center", color=COL[k]))
    win_txt = fig.text(0.672, 0.599, "", color=TXT, fontsize=9, ha="left", va="center", fontweight="bold")

    # ---------- hypothesis log card
    card(fig, 0.655, 0.03, 0.33, 0.535)
    axh = fig.add_axes([0.665, 0.30, 0.31, 0.25])
    axh.axis("off")
    axh.set_title("Hypothesis per step  (latest 10)", fontsize=10, fontweight="bold", color=TXT, loc="left", pad=6)
    HEAD = f"{'t':>3s}  {'W true':<13s} {'W est':<13s} {'P(W)':<5s} match"
    for i in range(10):                                                         # zebra rows behind the log
        axh.add_patch(Rectangle((-0.02, 0.92 - (i + 1) * 0.075 + 0.003), 1.04, 0.072, transform=axh.transAxes,
                                fc=CARD2 if i % 2 == 0 else CARD, ec="none", alpha=0.65, zorder=0, clip_on=False))
    axh.text(0, 1.0, HEAD, va="top", family="monospace", fontsize=7.6, color=ACC, fontweight="bold")
    logl = [axh.text(0, 0.92 - i * 0.075, "", va="top", family="monospace", fontsize=7.6, color=TXT) for i in range(10)]
    axh.text(0, -0.005, "W[j] = which agent produced detection j  (0-9,a-z = agent id)\n"
             "amber row = at least one detection mis-associated", va="bottom", fontsize=7.3, color=WARN)
    axm = fig.add_axes([0.70, 0.085, 0.265, 0.16])                      # ASSOCIATION MATRIX (heat-map)
    HM = LinearSegmentedColormap.from_list("hm", [CARD2, CA, "#ffffff"])

    # ---------- controls card
    card(fig, 0.015, 0.03, 0.625, 0.255)
    fig.add_artist(Rectangle((0.024, 0.258), 0.004, 0.022, transform=fig.transFigure, fc=ACC, ec="none"))
    fig.text(0.032, 0.269, "SIMULATION CONTROLS", fontsize=8.5, color=TXT, fontweight="bold", va="center")
    fig.text(0.215, 0.269, "WORLD  ·  AGENTS  ·  FILTER", fontsize=7.5, color=MUTED, fontweight="bold", va="center")
    fig.text(0.405, 0.269, "NOISE  ·  DISPLAY  ·  STRESS TEST", fontsize=7.5, color=MUTED, fontweight="bold", va="center")
    ys = [0.240, 0.213, 0.186, 0.159, 0.132]
    LX, RX, SW = 0.100, 0.405, 0.145
    s_rows = Slider(fig.add_axes([LX, ys[0], SW, 0.017]), "Rows", 8, GRID_MAX, valinit=30, valstep=1)
    s_cols = Slider(fig.add_axes([LX, ys[1], SW, 0.017]), "Cols", 8, GRID_MAX, valinit=30, valstep=1)
    s_ag = Slider(fig.add_axes([LX, ys[2], SW, 0.017]), "Agents", 2, 30, valinit=5, valstep=1)
    s_np = Slider(fig.add_axes([LX, ys[3], SW, 0.017]), "Particles N", 10, 2000, valinit=300, valstep=10)
    s_n = Slider(fig.add_axes([LX, ys[4], SW, 0.017]), "Steps", 30, 400, valinit=100, valstep=1)
    s_em = Slider(fig.add_axes([RX, ys[0], SW, 0.017]), "Motion noise  ε_m", 0.0, 0.5, valinit=0.10, valstep=0.01)
    s_es = Slider(fig.add_axes([RX, ys[1], SW, 0.017]), "Sensor noise  σ_s", 0.05, 1.5, valinit=0.20, valstep=0.01)
    s_ob = Slider(fig.add_axes([RX, ys[2], SW, 0.017]), "Obstacles %", 0, 25, valinit=8, valstep=1)
    s_sp = Slider(fig.add_axes([RX, ys[3], SW, 0.017]), "Speed (ms/step)", 20, 500, valinit=80, valstep=10)
    s_gm = Slider(fig.add_axes([RX, ys[4], SW, 0.017]), "Stress max grid", 20, GRID_MAX, valinit=60, valstep=5)
    for s_, c_ in ((s_rows, ACC), (s_cols, ACC), (s_ag, GOOD), (s_np, CA), (s_n, ACC),
                   (s_em, CB), (s_es, CA), (s_ob, WARN), (s_sp, GOOD), (s_gm, ACC)):
        style_slider(s_, c_)
    ax_gb = fig.add_axes([0.03, 0.034, 0.12, 0.052])
    ax_sh = fig.add_axes([0.165, 0.034, 0.14, 0.052])
    ax_sw = fig.add_axes([0.32, 0.034, 0.10, 0.052])
    r_gb = RadioButtons(ax_gb, ["Patrol (keep moving)", "Stop at goal"], activecolor=ACC)
    r_sh = RadioButtons(ax_sh, ["Particle filter", "Kalman (ensemble)"], activecolor=ACC)
    r_sw = RadioButtons(ax_sw, ["Sweep agents", "Sweep grid size"], activecolor=ACC)
    style_radio(r_gb, ax_gb, "GOAL BEHAVIOUR")
    style_radio(r_sh, ax_sh, "SHOW ON MAP / LOG")
    style_radio(r_sw, ax_sw, "STRESS TEST")
    b_run = Button(fig.add_axes([0.435, 0.072, 0.063, 0.033]), "▶  Run", color=GOOD, hovercolor="#6ee7b7")
    b_pause = Button(fig.add_axes([0.502, 0.072, 0.063, 0.033]), "❚❚  Pause", color=WARN, hovercolor="#fcd34d")
    b_cmp = Button(fig.add_axes([0.569, 0.072, 0.063, 0.033]), "Compare", color=CB, hovercolor="#fda4af")
    b_res = Button(fig.add_axes([0.435, 0.034, 0.063, 0.033]), "Results", color=ACC, hovercolor="#c4b5fd")
    b_str = Button(fig.add_axes([0.502, 0.034, 0.063, 0.033]), "Stress test", color=CA, hovercolor="#7dd3fc")
    style_button(b_run, GOOD, "#6ee7b7")
    style_button(b_pause, WARN, "#fcd34d")
    style_button(b_cmp, CB, "#fda4af")
    style_button(b_res, ACC, "#c4b5fd")
    style_button(b_str, CA, "#7dd3fc")
    timer = fig.canvas.new_timer(interval=80)

    # ---------- logic
    def params():
        return dict(H=int(s_rows.val), W=int(s_cols.val), A=int(s_ag.val), P=int(s_np.val), T=int(s_n.val),
                    eps_m=float(s_em.val), sig_s=float(s_es.val), dens=s_ob.val / 100.0, patrol=st["patrol"],
                    gmax=int(s_gm.val))

    def update(t):
        s = st["sim"]
        art = st["art"]
        A, n = s["A"], s["n"]
        sel = st["show"]
        evs = {k: evaluate(s, k, t) for k in ("pf", "kf")}
        ev, F = evs[sel], s["F"][sel]
        al, X = ev["aligned"], s["X"]
        off = 0.12
        for k in range(A):
            art["tl"][k].set_data(X[:t + 1, k, 1], X[:t + 1, k, 0])
            lo_ = max(0, t - TRAIL)
            art["rt"][k].set_data(X[lo_:t + 1, k, 1], X[lo_:t + 1, k, 0])
            art["lab"][k].set_position((X[t, k, 1], X[t, k, 0]))
            art["el"][k].set_data(al[:, k, 1] + off, al[:, k, 0] + off)
        art["tp"].set_offsets(X[t][:, ::-1])
        art["glow"].set_offsets(X[t][:, ::-1])
        art["ep"].set_offsets(al[t][:, ::-1] + off)
        A_t, P_t = F["ASSIGN"][t], s["PERM"][t]
        trk_ag = ev["sig"][A_t]                                              # agent each detection was GIVEN to
        okv = trk_ag == P_t                                                  # was the association right?
        art["det"].set_offsets(s["Z"][t][:, ::-1])
        art["det"].set_facecolors(art["cols"][trk_ag])
        art["det"].set_edgecolors(art["cols"][P_t])
        if t > 0:                                                            # link: where the track was -> detection it took
            p0 = F["EST"][t - 1][A_t]
            segs = np.stack([p0[:, ::-1], s["Z"][t][:, ::-1]], axis=1)
            art["lc"].set_segments(segs)
            art["lc"].set_color([GOOD if o else "#ef4444" for o in okv])
        else:
            art["lc"].set_segments([])
        if t > 0:                                                            # association matrix, rows = detections, cols = tracks
            S = F["SCORE"][t].astype(float)                                  # (track, detection)
            Pm = np.exp(S - logsumexp(S, axis=0, keepdims=True))             # P(track | detection)
            trk_of, det_of = np.argsort(ev["sig"]), np.argsort(P_t)         # reorder by true agent id -> truth is the diagonal
            art["im"].set_data(Pm[trk_of[None, :], det_of[:, None]])
            art["ch"].set_offsets(np.c_[trk_ag, P_t])                        # white/red boxes = Hungarian choice
            art["ch"].set_edgecolors([GOOD if o else "#ef4444" for o in okv])
            axm.set_title(f"Association matrix  t={t + 1}:  {int(okv.sum())}/{A} detections matched correctly",
                          color=GOOD if okv.all() else WARN, fontsize=8, fontweight="bold", loc="left", pad=3)
        else:
            art["im"].set_data(np.zeros((A, A)))
            art["ch"].set_offsets(np.empty((0, 2)))
            axm.set_title("Association matrix  t=1: initialisation (no association yet)", color=MUTED,
                          fontsize=8, fontweight="bold", loc="left", pad=3)
        if sel == "pf":
            sn = F["SNAP"][t].astype(float)                                   # (A, ns, 2) one cloud per TRACK
            pts = sn.reshape(-1, 2)[:, ::-1] + vis_rng.uniform(-0.3, 0.3, (sn.shape[0] * sn.shape[1], 2))
            art["pp"].set_offsets(pts)
            art["pp"].set_facecolors(art["cols"][np.repeat(ev["sig"], sn.shape[1])])
        else:
            art["pp"].set_offsets(np.empty((0, 2)))
        steps = np.arange(t + 1)
        for k, ln in (("pf", la_pf), ("kf", la_kf)):
            ln.set_data(steps, 100 * np.cumsum(evs[k]["match"]) / (steps + 1))
        axe.set_xlim(0, n)
        for k in ("pf", "kf"):
            v = 100 * evs[k]["match"].mean()
            tiles[k][1].set_text(f"{SHORT[k][0]}F  {v:.1f}%" + (" ✓" if v >= TARGET else ""))
            tiles[k][0].set_edgecolor(GOOD if v >= TARGET else COL[k])
            tiles[k][0].set_linewidth(1.8 if v >= TARGET else 1.0)
        for f_ in fills:
            f_.remove()
        fills.clear()
        for k, c_, d_ in (("pf", CA, dot_pf), ("kf", CB, dot_kf)):
            y_ = 100 * np.cumsum(evs[k]["match"]) / (steps + 1)
            fills.append(axe.fill_between(steps, 0, y_, color=c_, alpha=0.10, lw=0))
            d_.set_data([t], [y_[-1]])
        prog.set_width((t + 1) / n)
        prog.set_facecolor(GOOD if t + 1 >= n else ACC)
        prog_txt.set_text(f"step {t + 1}/{n}")
        prog_txt.set_color(TXT)
        bad_ag = P_t[~okv] if t > 0 else np.array([], int)
        art["bad"].set_offsets(X[t][bad_ag][:, ::-1] if len(bad_ag) else np.empty((0, 2)))
        wk, wc, wt = winner(evs)
        win_txt.set_text(("▶ " if wk else "") + wt)
        win_txt.set_color(wc)
        set_map_title(f"t = {t + 1}/{n}   ·   {NAME[sel]}   ·   accuracy so far {100 * ev['match'].mean():.1f}%   ·   "
                      f"hypothesis acc. {100 * ev['hyp_ok'].mean():.1f}%")
        lo = max(0, t - 9)
        for i, tx in enumerate(logl):
            k = lo + i
            if k > t:
                tx.set_text("")
                continue
            nok = int(round(ev["hyp_frac"][k] * A))
            tx.set_text(f"{k:3d}  {perm_str(s['PERM'][k]):<13s} {perm_str(ev['sig'][F['ASSIGN'][k]]):<13s} "
                        f"{F['CONF'][k]:<5.2f} {'✓' if nok == A else '✗'} {nok:2d}/{A}")
            tx.set_color(TXT if nok == A else WARN)
        fig.canvas.draw_idle()

    def tick():
        s = st["sim"]
        if s is None:
            return True
        st["t"] += 1
        update(st["t"])
        if st["t"] >= s["n"] - 1:
            timer.stop()
            b_pause.label.set_text("❚❚  Pause")
            show_results(s, st["show"])
        return True

    timer.add_callback(tick)

    def busy_msg(msg):
        set_map_title(msg, WARN)
        fig.canvas.draw()
        fig.canvas.flush_events()

    def run(_):
        if st["busy"]:
            return
        st["busy"] = True
        try:
            timer.stop()
            st["paused"] = False
            b_pause.label.set_text("❚❚  Pause")
            p = params()
            busy_msg("Generating scenario and running both filters ...")
            seed = int(np.random.default_rng().integers(1, 10 ** 6))
            s = build_sim(p["H"], p["W"], p["A"], p["P"], p["T"], p["eps_m"], p["sig_s"], p["dens"], p["patrol"], seed)
            st["sim"], st["t"] = s, -1
            setup_map(s)
            timer.interval = int(s_sp.val)
            timer.start()
        finally:
            st["busy"] = False

    def toggle_pause(_):
        s = st["sim"]
        if s is None or st["t"] >= s["n"] - 1:
            return
        if st["paused"]:
            timer.start()
            st["paused"] = False
            b_pause.label.set_text("❚❚  Pause")
        else:
            timer.stop()
            st["paused"] = True
            b_pause.label.set_text("▶  Resume")
        fig.canvas.draw_idle()

    def stress(_):
        if st["busy"]:
            return
        st["busy"] = True
        try:
            timer.stop()
            p = params()
            kind = st["sweep"]
            if kind == "agents":
                vals = [2, 4, 6, 8, 10, 14, 18, 22, 26, 30]
            else:
                base = [8, 12, 16, 20, 28, 36, 44, 52, 60, 70, 80, 90, 100]
                vals = [v for v in base if v < p["gmax"]] + [p["gmax"]]
            TR = 2
            acc = {"pf": [], "kf": []}
            n_ok, n_all = 0, 0
            for i, v in enumerate(vals):
                busy_msg(f"Stress test ({kind}): {v}   [{i + 1}/{len(vals)}]  ...")
                r = {"pf": [], "kf": []}
                for _tr in range(TR):
                    q = dict(p)
                    if kind == "agents":
                        q["A"] = v
                    else:
                        q["H"] = q["W"] = v
                    s = build_sim(q["H"], q["W"], q["A"], q["P"], q["T"], q["eps_m"], q["sig_s"], q["dens"], q["patrol"],
                                  int(np.random.default_rng().integers(1, 10 ** 6)))
                    n_ok += int(s["stats"]["ok"])
                    n_all += 1
                    for k in r:
                        r[k].append(100 * evaluate(s, k, s["n"] - 1)["match"].mean())
                for k in acc:
                    acc[k].append(float(np.mean(r[k])))
            set_map_title("Stress test finished", GOOD)
            fig.canvas.draw_idle()
            base_txt = (f"{p['H']}×{p['W']} grid" if kind == "agents" else f"{p['A']} agents") + \
                       f"  ·  N = {p['P']}  ·  ε_m = {p['eps_m']:.2f}  ·  σ_s = {p['sig_s']:.2f}  ·  {p['T']} steps  ·  " \
                       f"{TR} runs per point  ·  overlap constraint met in {n_ok}/{n_all} scenarios"
            show_sweep(kind, vals, acc, base_txt)
        finally:
            st["busy"] = False

    def compare(_):
        """Paired head-to-head: COMPARE_RUNS scenarios, each tracked by PF and KF (with and without association)."""
        if st["busy"]:
            return
        st["busy"] = True
        try:
            timer.stop()
            p = params()
            res = {k: dict(acc=[], hyp=[], err=[]) for k in ("pf", "kf", "pf0", "kf0")}
            for i in range(COMPARE_RUNS):
                busy_msg(f"Compare: scenario {i + 1}/{COMPARE_RUNS}  (PF, KF, and both without association) ...")
                s = build_sim(p["H"], p["W"], p["A"], p["P"], p["T"], p["eps_m"], p["sig_s"], p["dens"], p["patrol"],
                              int(np.random.default_rng().integers(1, 10 ** 6)), noassoc=True)
                for k in res:
                    e = evaluate(s, k, s["n"] - 1)
                    res[k]["acc"].append(100 * e["match"].mean())
                    res[k]["hyp"].append(100 * e["hyp_ok"].mean())
                    res[k]["err"].append(e["err"].mean())
            set_map_title("Compare finished", GOOD)
            fig.canvas.draw_idle()
            show_compare(res, f"{p['A']} agents  ·  grid {p['H']}×{p['W']}  ·  N = {p['P']}  ·  ε_m = {p['eps_m']:.2f}  ·  "
                              f"σ_s = {p['sig_s']:.2f}  ·  {p['T']} steps  ·  {COMPARE_RUNS} paired scenarios")
        finally:
            st["busy"] = False

    def on_goal(label):
        st["patrol"] = label.startswith("Patrol")

    def on_show(label):
        st["show"] = "pf" if label.startswith("Particle") else "kf"
        if st["sim"] is not None and st["t"] >= 0:
            update(st["t"])

    r_gb.on_clicked(on_goal)
    r_sh.on_clicked(on_show)
    r_sw.on_clicked(lambda lab: st.__setitem__("sweep", "agents" if "agents" in lab else "grid"))
    b_run.on_clicked(run)
    b_pause.on_clicked(toggle_pause)
    b_cmp.on_clicked(compare)
    b_str.on_clicked(stress)
    b_res.on_clicked(lambda _: st["sim"] is not None and st["t"] >= 0 and show_results(st["sim"], st["show"], st["t"]))
    s_sp.on_changed(lambda v: setattr(timer, "interval", int(v)))
    fig._keep = (s_rows, s_cols, s_ag, s_np, s_n, s_em, s_es, s_ob, s_sp, s_gm, r_gb, r_sh, r_sw,
                 b_run, b_pause, b_cmp, b_res, b_str, timer)
    fig._api = dict(run=run, tick=tick, stress=stress, compare=compare, state=st,
                    sliders=dict(rows=s_rows, cols=s_cols, agents=s_ag, N=s_np, steps=s_n,
                                 em=s_em, es=s_es, obs=s_ob, gmax=s_gm))
    plt.show()


if __name__ == "__main__":
    main()

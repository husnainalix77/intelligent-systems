"""
Anonymous multi-agent tracking on a 16x4 grid.

Joint HMM over (x_A, x_B) with a per-step hypothesis W_t:
    Wx : e_t(1) <- A , e_t(2) <- B
    Wy : e_t(1) <- B , e_t(2) <- A
Sensor model  : P(e1,e2 | xA,xB) = 0.5*P(e1|xA)P(e2|xB) + 0.5*P(e1|xB)P(e2|xA)
                (W_t marginalised for filtering/smoothing; W_t reported per step)
Inference     : forward filtering (always) + forward-backward smoothing (always)
Path decoding : "Data association" (smoothed posterior, constrained to legal moves)
                or Viterbi (selectable).

NEW in this version
    * Every agent's START and GOAL are guaranteed to be FAR apart
      (shortest-path distance >= MIN_FAR steps, checked by an assertion).
    * A 4th scenario generates a random far-apart start/goal pair on every Run.
    * GOAL BEHAVIOUR switch: agents either STOP when they reach their goal (default)
      or PATROL back and forth (start/goal swapped on arrival).
    * Fully redesigned dark GUI: card layout, glow trails, styled widgets,
      Pause/Resume button, colour-coded hypothesis log, KPI cards in Results.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from matplotlib.patches import FancyBboxPatch
from collections import deque

# ----------------------------------------------------------------- theme
BG = "#0b0f19"        # window background
CARD = "#131a2a"      # panel / card background
CARD2 = "#1b2438"     # widget background
EDGE = "#2a3550"      # thin borders
TXT = "#e6edf7"       # main text
MUTED = "#8b98b5"     # secondary text
CA = "#38bdf8"        # agent A  (sky blue)
CB = "#fb7185"        # agent B  (rose)
ACC = "#a78bfa"       # accent   (violet)
GOOD = "#34d399"      # success  (green)
WARN = "#fbbf24"      # warning  (amber)
CELL = "#1c2740"      # free cell
WALL = "#070a12"      # blocked cell

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD, "savefig.facecolor": BG,
    "text.color": TXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": EDGE, "font.size": 9,
})

# ----------------------------------------------------------------- environment
GRID = np.array([
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1],
    [1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0],
    [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
], dtype=np.int8)
H, W = GRID.shape
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]            # N, E, S, W
FREE = [(r, c) for r in range(H) for c in range(W) if GRID[r, c] == 0]
IDX = {rc: i for i, rc in enumerate(FREE)}
NS = len(FREE)
assert NS == 42, NS
RC = np.array(FREE)                                   # state index -> (row, col)


def _blocked(r, c):
    return not (0 <= r < H and 0 <= c < W) or GRID[r, c] == 1


NEI = []                                              # free 4-neighbours per state
BITS = np.zeros(NS, int)                              # true 4-bit reading (N,E,S,W blocked)
for i, (r, c) in enumerate(FREE):
    NEI.append([IDX[(r + dr, c + dc)] for dr, dc in DIRS if not _blocked(r + dr, c + dc)])
    BITS[i] = sum(int(_blocked(r + dr, c + dc)) << (3 - k) for k, (dr, dc) in enumerate(DIRS))


def _bfs(src):
    d = np.full(NS, 10 ** 6)
    d[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in NEI[u]:
            if d[v] > d[u] + 1:
                d[v] = d[u] + 1
                q.append(v)
    return d


DIST = np.array([_bfs(s) for s in range(NS)])         # shortest-path lengths
VALID = np.array([len(NEI[s]) > 0 for s in range(NS)], float)   # cells with no free neighbour (e.g. (0,15)) are unreachable

# ---- "far apart" rule -------------------------------------------------------
# The longest possible route in this maze is 25 steps. Requiring >= 15 steps means
# each agent must cross well over half of the map between its start and its goal.
MIN_FAR = 15
STAY_P = 0.10     # model's 'stay in place' probability, used only when agents stop at their goal

# (start, goal) in (row, col) for agent A and agent B.  Distances in steps:
SCENARIOS = {
    "1 Long haul (same way)":   [((0, 0), (3, 15)), ((3, 0), (0, 13))],    # A 24, B 22
    "2 Head-on (opposite)":     [((0, 0), (2, 15)), ((3, 15), (3, 0))],    # A 25, B 23
    "3 Mid-map crossing":       [((3, 5), (2, 15)), ((2, 12), (0, 0))],    # A 17, B 20
    "4 Random (far apart)":     None,                                      # generated on Run
}
RANDOM_KEY = "4 Random (far apart)"

for _name, _sc in SCENARIOS.items():                   # guard: refuse to start if a scenario is "near"
    if _sc is not None:
        for _s, _g in _sc:
            assert DIST[IDX[_s]][IDX[_g]] >= MIN_FAR, (_name, _s, _g, DIST[IDX[_s]][IDX[_g]])

_MAIN = [s for s in range(NS) if DIST[0][s] < 10 ** 6]     # the big connected component
_FAR_PAIRS = [(s, g) for s in _MAIN for g in _MAIN if DIST[s][g] >= MIN_FAR]


def random_far_scenario(rng):
    """Random start/goal for A and B; each agent's start->goal distance >= MIN_FAR,
    and the two agents never share a start cell or a goal cell."""
    while True:
        sa, ga = _FAR_PAIRS[rng.integers(len(_FAR_PAIRS))]
        sb, gb = _FAR_PAIRS[rng.integers(len(_FAR_PAIRS))]
        if sa != sb and ga != gb and sa != gb and sb != ga:
            return [(tuple(RC[sa]), tuple(RC[ga])), (tuple(RC[sb]), tuple(RC[gb]))]


def plan_dist(s, g):
    return int(DIST[IDX[tuple(s)]][IDX[tuple(g)]])


def build_T(eps_m, p_stay=0.0):
    """System motion model. The system does NOT know the agent's intended direction,
    so it marginalises it (uniform over free neighbours); noise eps_m spreads the
    remaining mass uniformly over the other free neighbours."""
    T = np.zeros((NS, NS))
    for s in range(NS):
        nei = NEI[s]
        n = len(nei)
        if n == 0:
            T[s, s] = 1.0
        elif n == 1:
            T[s, nei[0]] = 1.0
        else:
            for i in nei:
                for j in nei:
                    T[s, j] += (1.0 / n) * ((1 - eps_m) if j == i else eps_m / (n - 1))
    if p_stay > 0:                                         # allow 'stay put' so a halted agent is representable
        T = (1 - p_stay) * T + p_stay * np.eye(NS)
    return T


# ----------------------------------------------------------------- simulator
class Sim:
    def __init__(self, scen, eps_m, eps_s, n, seed=None, stop_at_goal=True):
        self.rng = np.random.default_rng(seed)
        self.n, self.eps_m, self.eps_s = n, eps_m, eps_s
        self.stop_at_goal = stop_at_goal                 # True: agent halts on its goal; False: patrols back
        self.T = build_T(eps_m, p_stay=STAY_P if stop_at_goal else 0.0)
        self.R = self.T > 0
        es = eps_s
        self.LK = np.array([[(1 - es) ** (4 - h) * es ** h
                             for h in [bin(e ^ int(BITS[s])).count("1") for s in range(NS)]]
                            for e in range(16)])               # LK[e, s] = P(e | s)
        self._simulate(scen)
        self._forward()
        self._viterbi_forward()

    # ---- ground truth ----
    def _noisy(self, s):
        v = int(BITS[s])
        for k in range(4):
            if self.rng.random() < self.eps_s:
                v ^= 1 << k
        return v

    def _simulate(self, scen):
        rng, n = self.rng, self.n
        starts = [IDX[a] for a, _ in scen]
        goals = [IDX[b] for _, b in scen]
        cur, tgt, home = starts[:], goals[:], starts[:]
        X = np.zeros((n, 2), int)
        X[0] = cur
        for t in range(1, n):
            for k in range(2):
                if cur[k] == tgt[k]:
                    if self.stop_at_goal:                  # stop: stay on the goal cell
                        continue
                    tgt[k], home[k] = home[k], tgt[k]      # patrol: swap start/goal
                nei = NEI[cur[k]]
                intended = min(nei, key=lambda v: DIST[tgt[k]][v])
                others = [v for v in nei if v != intended]
                if others and rng.random() < self.eps_m:
                    cur[k] = others[rng.integers(len(others))]
                else:
                    cur[k] = intended
            X[t] = cur
        self.X = X
        self.Wt = rng.integers(0, 2, n)                    # 0 = Wx, 1 = Wy
        E = np.zeros((n, 2), int)
        for t in range(n):
            a, b = X[t]
            first, second = (a, b) if self.Wt[t] == 0 else (b, a)
            E[t] = self._noisy(first), self._noisy(second)
        self.E = E

    # ---- inference ----
    def _emis(self, e1, e2):
        M = np.outer(self.LK[e1], self.LK[e2])
        return 0.5 * (M + M.T) * np.outer(VALID, VALID)    # W_t marginalised; dead cells excluded

    def _forward(self):
        n, T = self.n, self.T
        self.EM = np.array([self._emis(*self.E[t]) for t in range(n)])
        a = self.EM[0] / self.EM[0].sum()
        A = [a]
        for t in range(1, n):
            a = self.EM[t] * (T.T @ A[-1] @ T)
            A.append(a / a.sum())
        self.alpha = np.array(A)
        f = np.zeros((n, 2), int)                          # filter-only legal path
        f[0] = np.unravel_index(self.alpha[0].argmax(), (NS, NS))
        for t in range(1, n):
            pa, pb = f[t - 1]
            mask = self.R[pa][:, None] & self.R[pb][None, :]
            sc = self.alpha[t] * mask
            if not sc.max() > 0:
                sc = mask * 1.0
            f[t] = np.unravel_index(sc.argmax(), sc.shape)
        self.filt = f

    def smooth(self, t):
        """Forward-backward over data[0..t]; path = greedy MAP of
        p(x_k | x_{k-1}, e_{k:t}) so it is always a legal 4-neighbour path."""
        T = self.T
        betas = [None] * (t + 1)
        beta = np.ones((NS, NS))
        betas[t] = beta
        for k in range(t - 1, -1, -1):
            beta = T @ (self.EM[k + 1] * beta) @ T.T
            beta = beta / beta.sum()
            betas[k] = beta
        path = np.zeros((t + 1, 2), int)
        g = self.alpha[0] * betas[0]
        path[0] = np.unravel_index(g.argmax(), g.shape)
        for k in range(1, t + 1):
            pa, pb = path[k - 1]
            trans = np.outer(T[pa], T[pb])
            sc = trans * self.EM[k] * betas[k]
            if not sc.max() > 0:
                sc = trans
            path[k] = np.unravel_index(sc.argmax(), sc.shape)
        return path

    def _viterbi_forward(self):
        n, T = self.n, self.T
        delta = self.EM[0] / self.EM[0].max()
        self.bp1, self.bp2 = [None], [None]
        self.vend = np.zeros((n, 2), int)
        self.vend[0] = np.unravel_index(delta.argmax(), delta.shape)
        for k in range(1, n):
            tmp = delta[:, :, None] * T[:, None, :]         # (a, b, a')
            bpa = tmp.argmax(0)                              # (b, a')
            m1 = tmp.max(0).T                                # (a', b)
            tmp2 = m1[:, :, None] * T[None, :, :]            # (a', b, b')
            bpb = tmp2.argmax(1)                             # (a', b')
            delta = self.EM[k] * tmp2.max(1)
            delta = delta / delta.max()
            self.bp1.append(bpa.T)
            self.bp2.append(bpb)
            self.vend[k] = np.unravel_index(delta.argmax(), delta.shape)

    def viterbi(self, t):
        path = np.zeros((t + 1, 2), int)
        a, b = self.vend[t]
        path[t] = a, b
        for k in range(t, 0, -1):
            pb = self.bp2[k][a, b]
            pa = self.bp1[k][a, pb]
            a, b = pa, pb
            path[k - 1] = a, b
        return path

    def estimate(self, method, t):
        return self.smooth(t) if method == "assoc" else self.viterbi(t)

    # ---- evaluation (identities are unknown -> align tracks with best global permutation) ----
    def evaluate(self, est, t):
        X, E = self.X[:t + 1], self.E[:t + 1]
        d = lambda p, q: np.abs(RC[p] - RC[q]).sum(-1)
        d_same = d(est[:, 0], X[:, 0]) + d(est[:, 1], X[:, 1])
        d_swap = d(est[:, 0], X[:, 1]) + d(est[:, 1], X[:, 0])
        swap = bool(d_swap.sum() < d_same.sum())
        al = est[:, ::-1] if swap else est
        m_same = (est[:, 0] == X[:, 0]).astype(int) + (est[:, 1] == X[:, 1])
        m_swap = (est[:, 0] == X[:, 1]).astype(int) + (est[:, 1] == X[:, 0])
        match = (m_swap if swap else m_same) / 2
        a, b = est[:, 0], est[:, 1]
        Lx = self.LK[E[:, 0], a] * self.LK[E[:, 1], b]
        Ly = self.LK[E[:, 0], b] * self.LK[E[:, 1], a]
        pwx = Lx / (Lx + Ly)                                  # P(Wx | chosen states, e_t)
        if swap:
            pwx = 1 - pwx
        west = (pwx < 0.5).astype(int)
        return dict(aligned=al, swap=swap,
                    err=(d_swap if swap else d_same) / 2,
                    match=match, unordered=np.maximum(m_same, m_swap) / 2,
                    pwx=pwx, west=west, hyp_ok=(west == self.Wt[:t + 1]))


# ----------------------------------------------------------------- GUI helpers
def cell(i):
    return f"({RC[i][0]},{RC[i][1]})"


def card(fig, x, y, w, h, fc=CARD, ec=EDGE, lw=1.0):
    """Rounded 'card' drawn behind the axes, in figure coordinates."""
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                       transform=fig.transFigure, fc=fc, ec=ec, lw=lw, zorder=-5)
    fig.add_artist(p)
    return p


def style_axes(ax, title=None):
    ax.set_facecolor(CARD)
    for s in ax.spines.values():
        s.set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:
        ax.set_title(title, color=TXT, fontsize=10, fontweight="bold", loc="left", pad=8)


def style_slider(s, color):
    s.ax.set_facecolor(CARD2)
    for sp in s.ax.spines.values():
        sp.set_color(EDGE)
    s.poly.set_facecolor(color)
    try:                                              # slider track + handle (matplotlib >= 3.5)
        s.track.set_facecolor("#2a3550")
        s.track.set_edgecolor("none")
        s._handle.set_markerfacecolor(TXT)
        s._handle.set_markeredgecolor(color)
        s._handle.set_markersize(11)
    except Exception:
        pass
    s.label.set_color(TXT)
    s.label.set_fontsize(9)
    s.valtext.set_color(color)
    s.valtext.set_fontweight("bold")
    try:
        s.vline.set_color(BG)
    except Exception:
        pass


def style_radio(r, ax, title):
    ax.set_facecolor(CARD2)
    for sp in ax.spines.values():
        sp.set_color(EDGE)
    ax.set_title(title, color=MUTED, fontsize=8.5, loc="left", pad=5)
    for lbl in r.labels:
        lbl.set_color(TXT)
        lbl.set_fontsize(8.5)
    try:                                              # matplotlib >= 3.7
        r.set_radio_props({"edgecolor": TXT, "linewidth": 1.4, "s": 70})
        r._active_colors = [ACC] * len(r.labels)      # set_radio_props overwrites these; restore them
        r.set_active(r.index_selected)                # re-apply the 'selected' fill colour
    except Exception:
        pass


def style_button(b, color, hover):
    b.ax.set_facecolor(color)
    for sp in b.ax.spines.values():
        sp.set_color(EDGE)
    b.color, b.hovercolor = color, hover
    b.label.set_color("#0b0f19")
    b.label.set_fontsize(10)
    b.label.set_fontweight("bold")


# ----------------------------------------------------------------- results window
def show_results(sim, method, t=None):
    t = sim.n - 1 if t is None else t
    est = sim.estimate(method, t)
    ev = sim.evaluate(est, t)
    al = ev["aligned"]
    wl = lambda w: "Wx" if w == 0 else "Wy"
    act = [[k, cell(sim.X[k, 0]), cell(sim.X[k, 1]), wl(sim.Wt[k]),
            f"{sim.E[k, 0]:04b}", f"{sim.E[k, 1]:04b}"] for k in range(t + 1)]
    est_rows = [[k, cell(al[k, 0]), cell(al[k, 1]), wl(ev["west"][k]), f"{ev['pwx'][k]:.2f}",
                 "yes" if ev["hyp_ok"][k] else "no", "yes" if ev["match"][k] == 1 else "no"]
                for k in range(t + 1)]
    name = "Data association (smoothing)" if method == "assoc" else "Viterbi"

    f2 = plt.figure(figsize=(14.5, 9))
    f2.patch.set_facecolor(BG)
    try:
        f2.canvas.manager.set_window_title("Results")
    except Exception:
        pass
    f2.text(0.03, 0.955, "Tracking results", fontsize=18, fontweight="bold", color=TXT, va="center")
    f2.text(0.03, 0.918,
            f"{name}   ·   ε_motion = {sim.eps_m:.2f}   ·   ε_sensor = {sim.eps_s:.2f}   ·   {t + 1} steps   ·   "
            f"estimated tracks {'swapped to match A/B' if ev['swap'] else 'kept as is'}",
            fontsize=9.5, color=MUTED, va="center")

    kpis = [("PATH ACCURACY", f"{100 * ev['match'].mean():.1f}%", ACC, "exact cell, identity-consistent"),
            ("UNORDERED / STEP", f"{100 * ev['unordered'].mean():.1f}%", CA, "ignores which agent is which"),
            ("MEAN ERROR", f"{ev['err'].mean():.2f}", WARN, "Manhattan distance, cells"),
            ("HYPOTHESIS ACC.", f"{100 * ev['hyp_ok'].mean():.1f}%", GOOD, "chance level = 50%")]
    for i, (lab, val, col, sub) in enumerate(kpis):
        x0 = 0.03 + i * 0.2425
        card(f2, x0, 0.80, 0.225, 0.082)
        f2.text(x0 + 0.012, 0.866, lab, fontsize=8, color=MUTED, fontweight="bold", va="center")
        f2.text(x0 + 0.012, 0.837, val, fontsize=19, color=col, fontweight="bold", va="center")
        f2.text(x0 + 0.212, 0.812, sub, fontsize=6.8, color=MUTED, va="center", ha="right")

    card(f2, 0.02, 0.10, 0.47, 0.68)
    card(f2, 0.51, 0.10, 0.47, 0.68)
    axl = f2.add_axes([0.03, 0.11, 0.45, 0.62])
    axr = f2.add_axes([0.52, 0.11, 0.45, 0.62])
    PAGE, page = 20, [0]
    npages = (t + 1 + PAGE - 1) // PAGE

    def draw():
        lo, hi = page[0] * PAGE, min((page[0] + 1) * PAGE, t + 1)
        for ax_, cols, rows, title, tint in (
                (axl, ["t", "A", "B", "W true", "e1", "e2"], act, "ACTUAL path  (ground truth)", CA),
                (axr, ["t", "Est A", "Est B", "W est", "P(Wx)", "Hyp ok", "Pos ok"], est_rows, "ESTIMATED path", ACC)):
            ax_.clear()
            ax_.axis("off")
            ax_.set_facecolor("none")
            ax_.set_title(f"{title}      page {page[0] + 1}/{npages}", fontsize=11, fontweight="bold",
                          color=tint, loc="left", pad=6)
            tb = ax_.table(cellText=rows[lo:hi], colLabels=cols, loc="upper center", cellLoc="center")
            tb.auto_set_font_size(False)
            tb.set_fontsize(9)
            tb.scale(1, 1.42)
            for (i, j), c in tb.get_celld().items():
                c.set_edgecolor(BG)
                c.set_linewidth(1.2)
                if i == 0:
                    c.set_facecolor(CARD2)
                    c.set_text_props(color=tint, fontweight="bold")
                else:
                    c.set_facecolor(CARD if i % 2 else "#16203a")
                    c.set_text_props(color=TXT)
                    txt = c.get_text().get_text()
                    if txt in ("yes", "no") and cols[j] in ("Hyp ok", "Pos ok"):
                        c.set_text_props(color=GOOD if txt == "yes" else CB, fontweight="bold")
        f2.canvas.draw_idle()

    bp = Button(f2.add_axes([0.38, 0.025, 0.1, 0.05]), "◀  Prev", color=CARD2, hovercolor=EDGE)
    bn = Button(f2.add_axes([0.52, 0.025, 0.1, 0.05]), "Next  ▶", color=CARD2, hovercolor=EDGE)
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


# ----------------------------------------------------------------- main window
def main():
    st = dict(sim=None, t=-1, scen="1 Long haul (same way)", method="assoc",
              paused=False, rand=None, stop=True)
    fig = plt.figure(figsize=(16, 9.5))
    try:
        fig.canvas.manager.set_window_title("Anonymous multi-agent tracking - HMM filtering + smoothing")
    except Exception:
        pass
    fig.patch.set_facecolor(BG)
    cols = (CA, CB)

    # ---------- header
    fig.text(0.025, 0.972, "Anonymous Multi-Agent Tracking", fontsize=19, fontweight="bold", color=TXT, va="center")
    fig.text(0.40, 0.972, "HMM  ·  forward filtering  ·  forward-backward smoothing  ·  Viterbi",
             fontsize=9.5, color=MUTED, va="center")
    plan_a = fig.text(0.025, 0.937, "", fontsize=10, color=CA, va="center", fontweight="bold")
    plan_b = fig.text(0.33, 0.937, "", fontsize=10, color=CB, va="center", fontweight="bold")

    # ---------- map card
    card(fig, 0.015, 0.455, 0.625, 0.455)
    ax = fig.add_axes([0.03, 0.49, 0.595, 0.37])
    ax.set_facecolor("none")
    for r in range(H):
        for c in range(W):
            blocked = GRID[r, c] == 1
            dead = (r, c) in IDX and not NEI[IDX[(r, c)]]
            ax.add_patch(FancyBboxPatch((c - 0.46, r - 0.46), 0.92, 0.92,
                                        boxstyle="round,pad=0,rounding_size=0.13",
                                        fc=WALL if (blocked or dead) else CELL,
                                        ec="#232e48" if not (blocked or dead) else "#10141f", lw=1.0, zorder=1))
            if dead:
                ax.text(c, r, "✕", color="#2f3a55", ha="center", va="center", fontsize=11, zorder=2)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(W))
    ax.set_yticks(range(H))
    ax.tick_params(length=0, labelsize=8, colors=MUTED, top=True, labeltop=True, bottom=False, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)

    OFF = 0.12
    tg = [ax.plot([], [], "-", color=c, lw=11, alpha=0.18, solid_capstyle="round", zorder=3)[0] for c in cols]
    tl = [ax.plot([], [], "-", color=c, lw=3.2, alpha=0.95, solid_capstyle="round", zorder=4,
                  label=f"Truth {n}")[0] for c, n in zip(cols, "AB")]
    el = [ax.plot([], [], "--", color=c, lw=2, alpha=0.9, dash_capstyle="round", zorder=5,
                  label=f"Estimate {n}")[0] for c, n in zip(cols, "AB")]
    tgl = [ax.plot([], [], "o", color=c, ms=30, alpha=0.20, zorder=6)[0] for c in cols]
    tp = [ax.plot([], [], "o", color=c, ms=15, mec="white", mew=1.6, zorder=8)[0] for c in cols]
    ep = [ax.plot([], [], "s", mfc="none", mec=c, mew=2.4, ms=23, zorder=7)[0] for c in cols]
    corr = ax.scatter([], [], s=300, facecolors="none", edgecolors=WARN, linewidths=2.0,
                      label="Revised vs filter", zorder=9)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=8.5, frameon=False)
    for t_ in leg.get_texts():
        t_.set_color(TXT)
    plan_art = []

    def current_scen():
        if st["scen"] == RANDOM_KEY:
            return st["rand"]
        return SCENARIOS[st["scen"]]

    def draw_plan():
        for a_ in plan_art:
            a_.remove()
        plan_art.clear()
        sc = current_scen()
        if sc is None:
            plan_a.set_text("Random far-apart start / goal will be generated when you press Run")
            plan_b.set_text("")
        else:
            for k, ((s, g), c, dx) in enumerate(zip(sc, cols, (-0.27, 0.27))):
                nm = "AB"[k]
                plan_art.extend(ax.plot([s[1] + dx * 0.2], [s[0] + dx * 0.2], "o", ms=11, mfc=c, mec="white",
                                        mew=1.2, alpha=0.55, zorder=10))
                plan_art.extend(ax.plot([g[1] + dx * 0.2], [g[0] + dx * 0.2], "*", ms=21, mfc=c, mec="white",
                                        mew=0.9, zorder=10))
                plan_art.append(ax.text(s[1] + dx, s[0] + dx, f"S{nm}", color="white", fontsize=7.5, ha="center",
                                        va="center", weight="bold", zorder=11))
                plan_art.append(ax.text(g[1] + dx, g[0] + dx, f"G{nm}", color="white", fontsize=7.5, ha="center",
                                        va="center", weight="bold", zorder=11))
            fmt = lambda n, s, g: (f"Agent {n}:  start ({s[0]},{s[1]})  →  goal ({g[0]},{g[1]})   "
                                   f"·  {plan_dist(s, g)} steps apart")
            plan_a.set_text("● " + fmt("A", *sc[0]))
            plan_b.set_text("● " + fmt("B", *sc[1]))
        fig.canvas.draw_idle()

    ax.set_title("Press  ▶ Run  to start the simulation", color=MUTED, fontsize=10, loc="left", pad=22)

    # ---------- error / accuracy card
    card(fig, 0.655, 0.585, 0.33, 0.325)
    axe = fig.add_axes([0.69, 0.645, 0.275, 0.205])
    style_axes(axe, "Path error vs ground truth")
    (le,) = axe.plot([], [], color=ACC, lw=2.2)
    axe.set_xlabel("step", fontsize=8.5)
    axe.set_ylabel("mean Manhattan error", color=ACC, fontsize=8.5)
    axe.grid(alpha=.15, color=MUTED)
    axe2 = axe.twinx()
    for s in axe2.spines.values():
        s.set_color(EDGE)
    axe2.tick_params(colors=MUTED, labelsize=8)
    (la,) = axe2.plot([], [], color=GOOD, lw=2.2)
    axe2.set_ylim(0, 100)
    axe2.set_ylabel("running accuracy (%)", color=GOOD, fontsize=8.5)

    # ---------- hypothesis log card
    card(fig, 0.655, 0.03, 0.33, 0.54)
    axh = fig.add_axes([0.665, 0.04, 0.31, 0.52])
    axh.axis("off")
    axh.set_title("Hypothesis per step  (latest 24)", fontsize=10, fontweight="bold", color=TXT, loc="left", pad=6)
    LOGHEAD = " t   Wt  We  P(Wx)   e1    e2     trueA   trueB    estA    estB"
    axh.text(0, 1.0, LOGHEAD, va="top", family="monospace", fontsize=7.3, color=ACC, fontweight="bold")
    logl = [axh.text(0, 0.955 - i * 0.0385, "", va="top", family="monospace", fontsize=7.3, color=TXT)
            for i in range(24)]
    axh.text(0, -0.005, "amber row = estimated hypothesis differs from truth", va="bottom",
             fontsize=7.5, color=WARN)

    # ---------- controls card
    card(fig, 0.015, 0.03, 0.625, 0.405)
    fig.text(0.03, 0.41, "SIMULATION CONTROLS", fontsize=8.5, color=MUTED, fontweight="bold", va="center")
    s_em = Slider(fig.add_axes([0.17, 0.355, 0.36, 0.024]), "Motion noise  ε_m", 0.01, 0.50, valinit=0.10, valstep=0.01)
    s_es = Slider(fig.add_axes([0.17, 0.315, 0.36, 0.024]), "Sensor noise  ε_s", 0.01, 0.50, valinit=0.10, valstep=0.01)
    s_n = Slider(fig.add_axes([0.17, 0.275, 0.36, 0.024]), "Steps", 10, 400, valinit=60, valstep=1)
    s_sp = Slider(fig.add_axes([0.17, 0.235, 0.36, 0.024]), "Speed  (ms/step)", 20, 500, valinit=150, valstep=10)
    for s_, c_ in ((s_em, CB), (s_es, CA), (s_n, ACC), (s_sp, GOOD)):
        style_slider(s_, c_)
    ax_sc = fig.add_axes([0.03, 0.05, 0.22, 0.155])
    ax_me = fig.add_axes([0.275, 0.125, 0.25, 0.08])
    ax_gb = fig.add_axes([0.275, 0.045, 0.25, 0.07])
    r_sc = RadioButtons(ax_sc, list(SCENARIOS), activecolor=ACC)
    r_me = RadioButtons(ax_me, ["Data association (smoothing)", "Viterbi"], activecolor=ACC)
    style_radio(r_sc, ax_sc, "SCENARIO  (start ↔ goal far apart)")
    style_radio(r_me, ax_me, "DECODER")
    r_gb = RadioButtons(ax_gb, ["Stop at goal", "Patrol (turn back)"], activecolor=ACC)
    style_radio(r_gb, ax_gb, "GOAL BEHAVIOUR")
    b_run = Button(fig.add_axes([0.555, 0.205, 0.07, 0.065]), "▶  Run", color=GOOD, hovercolor="#6ee7b7")
    b_pause = Button(fig.add_axes([0.555, 0.125, 0.07, 0.065]), "❚❚  Pause", color=WARN, hovercolor="#fcd34d")
    b_res = Button(fig.add_axes([0.555, 0.045, 0.07, 0.065]), "Results", color=ACC, hovercolor="#c4b5fd")
    style_button(b_run, GOOD, "#6ee7b7")
    style_button(b_pause, WARN, "#fcd34d")
    style_button(b_res, ACC, "#c4b5fd")
    timer = fig.canvas.new_timer(interval=150)

    # ---------- logic
    def update(t):
        sim = st["sim"]
        est = sim.estimate(st["method"], t)
        ev = sim.evaluate(est, t)
        al, filt = ev["aligned"], sim.filt[:t + 1]
        for k in range(2):
            xs, ys = RC[sim.X[:t + 1, k], 1], RC[sim.X[:t + 1, k], 0]
            tg[k].set_data(xs, ys)
            tl[k].set_data(xs, ys)
            el[k].set_data(RC[al[:, k], 1] + OFF, RC[al[:, k], 0] + OFF)
            tp[k].set_data([xs[-1]], [ys[-1]])
            tgl[k].set_data([xs[-1]], [ys[-1]])
            ep[k].set_data([RC[al[t, k], 1]], [RC[al[t, k], 0]])
        pts, nrev = [], 0
        for k in range(t + 1):
            if set(est[k]) != set(filt[k]):
                nrev += 1
                pts += [(RC[c, 1], RC[c, 0]) for c in set(est[k]) - set(filt[k])]
        corr.set_offsets(np.array(pts, float) if pts else np.empty((0, 2)))
        steps = np.arange(t + 1)
        le.set_data(steps, ev["err"])
        la.set_data(steps, 100 * np.cumsum(ev["match"]) / (steps + 1))
        axe.set_xlim(0, sim.n)
        axe2.set_xlim(0, sim.n)
        axe.set_ylim(0, max(1.0, ev["err"].max() * 1.15))
        name = "Data association" if st["method"] == "assoc" else "Viterbi"
        ax.set_title(f"t = {t + 1}/{sim.n}   ·   {name}   ·   accuracy so far {100 * ev['match'].mean():.1f}%   ·   "
                     f"steps revised by smoothing: {nrev}", color=TXT, fontsize=10, loc="left", pad=22)
        lo = max(0, t - 23)
        for i, tx in enumerate(logl):
            k = lo + i
            if k > t:
                tx.set_text("")
                continue
            tx.set_text(f"{k:3d}  {'xy'[sim.Wt[k]]}   {'xy'[ev['west'][k]]}   {ev['pwx'][k]:.2f}  "
                        f"{sim.E[k, 0]:04b}  {sim.E[k, 1]:04b}   {cell(sim.X[k, 0]):7s} {cell(sim.X[k, 1]):7s}  "
                        f"{cell(al[k, 0]):7s} {cell(al[k, 1]):7s}")
            tx.set_color(TXT if ev["hyp_ok"][k] else WARN)
        fig.canvas.draw_idle()

    def tick():
        sim = st["sim"]
        if sim is None:
            return True
        st["t"] += 1
        update(st["t"])
        if st["t"] >= sim.n - 1:
            timer.stop()
            b_pause.label.set_text("❚❚  Pause")
            show_results(sim, st["method"])
        return True

    timer.add_callback(tick)

    def run(_):
        timer.stop()
        if st["scen"] == RANDOM_KEY:
            st["rand"] = random_far_scenario(np.random.default_rng())
            draw_plan()
        st["paused"] = False
        b_pause.label.set_text("❚❚  Pause")
        st["sim"] = Sim(current_scen(), s_em.val, s_es.val, int(s_n.val), stop_at_goal=st["stop"])
        st["t"] = -1
        timer.interval = int(s_sp.val)
        timer.start()

    def toggle_pause(_):
        sim = st["sim"]
        if sim is None or st["t"] >= sim.n - 1:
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

    def on_scen(label):
        st["scen"] = label
        draw_plan()

    def on_method(label):
        st["method"] = "assoc" if label.startswith("Data") else "viterbi"
        if st["sim"] is not None and st["t"] >= 0:
            update(st["t"])

    def on_goal(label):
        st["stop"] = label.startswith("Stop")             # applies from the next Run

    r_gb.on_clicked(on_goal)
    b_run.on_clicked(run)
    b_pause.on_clicked(toggle_pause)
    b_res.on_clicked(lambda _: st["sim"] is not None and st["t"] >= 0 and
                     show_results(st["sim"], st["method"], st["t"]))
    r_sc.on_clicked(on_scen)
    r_me.on_clicked(on_method)
    s_sp.on_changed(lambda v: setattr(timer, "interval", int(v)))
    fig._keep = (s_em, s_es, s_n, s_sp, r_sc, r_me, r_gb, b_run, b_pause, b_res, timer)
    fig._api = dict(run=run, tick=tick, pause=toggle_pause, state=st)    # handy for testing
    draw_plan()
    plt.show()


if __name__ == "__main__":
    main()

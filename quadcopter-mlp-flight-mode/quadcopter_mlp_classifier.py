"""
Supervised Learning Experiment
MLP Classification for Quadcopter Flight-Mode Recognition  (STRAIGHT vs GENTLE TURN)

Single-file GUI (Tkinter + Matplotlib, NumPy only - no PyTorch / scikit-learn needed).

What this program does (everything the handout asks for):
  * Same problem and data as Labs 07(a)/(b): 12 state variables, label 0 = STRAIGHT, 1 = GENTLE TURN
  * Flight-level split 35 / 7 / 8 (70/15/15), disjointness check, scaling fitted on TRAIN only
  * Part (a) logistic regression and Part (b) linear SVM are re-trained here on the SAME split,
    so they are always consistent baselines (or you can load your own CSV with the same split)
  * MLP 0 (no hidden layer, control), MLP 1 (12-16-1), MLP 2 (12-16-16-1), MLP 3 (optional)
  * ReLU, binary cross-entropy on logits, Adam, lr 1e-3, batch 64, max 300 epochs, weight decay 1e-4,
    early stopping on validation loss (patience 20), best-validation checkpoint restored
  * Figure 1 learning curves, Figure 2 validation comparison, Figure 3 test confusion matrices,
    Figure 4 test metrics, Figure 5 decision-region slice (phi, r)
  * Combined results table, 12 interpretation answers (filled with your numbers), conclusion,
    submission checklist, optional extension (logistic regression + |r| feature)
  * Custom network: you choose the NUMBER of hidden layers and the NEURONS per layer (one number, or a list like 32,16,8)
  * Fig 6 "cost of depth" (parameters, time, overfitting gap, epochs) and Fig 7 "layer inspector"
    (layer-1 weights, % active neurons, dead neurons) + a plain-English guide on how to read layers
  * Test set is evaluated ONCE, after all choices are frozen (button is locked afterwards)

Run:   python lab08_quadcopter_mlp_classifier.py
Needs: numpy, matplotlib  (tkinter ships with Python)
"""

import os
import csv
import json
import time
import queue
import threading
import traceback
from collections import OrderedDict

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# =====================================================================================
# 1. CONSTANTS
# =====================================================================================
FEATURES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
IDX_PHI, IDX_R = FEATURES.index("phi"), FEATURES.index("r")
CLASS_NAMES = ["STRAIGHT", "GENTLE TURN"]

THEMES = {
    "Dark": dict(bg="#1b1f27", panel="#252b36", fg="#eceff4", sub="#aab3c2", entry="#323a49",
                 accent="#4fc3f7", btn="#2f6fed", btnfg="#ffffff", grid="#3d4656", good="#6ee7a0",
                 c0="#4fa3ff", c1="#ffa94d",
                 pal=dict(LR="#60a5fa", SVM="#fbbf24", MLP0="#9ca3af", MLP1="#34d399",
                          MLP2="#f472b6", MLP3="#c084fc", CUSTOM="#22d3ee", LRABS="#fb923c")),
    "Light": dict(bg="#f2f4f7", panel="#ffffff", fg="#111827", sub="#4b5563", entry="#ffffff",
                  accent="#1d4ed8", btn="#1d4ed8", btnfg="#ffffff", grid="#d1d5db", good="#047857",
                  c0="#1d4ed8", c1="#ea580c",
                  pal=dict(LR="#2563eb", SVM="#b45309", MLP0="#6b7280", MLP1="#059669",
                           MLP2="#db2777", MLP3="#7c3aed", CUSTOM="#0891b2", LRABS="#ea580c")),
}

MODEL_INFO = OrderedDict([
    ("LR",    ("Logistic regression (a)", "LR")),
    ("SVM",   ("Linear SVM (b)", "SVM")),
    ("MLP0",  ("MLP: 1 layer (no hidden)", "MLP-0")),
    ("MLP1",  ("MLP: 1 hidden", "MLP-1")),
    ("MLP2",  ("MLP: 2 hidden", "MLP-2")),
    ("MLP3",  ("MLP: 3 hidden*", "MLP-3")),
    ("CUSTOM", ("MLP: custom", "Custom")),
    ("LRABS",("LR + |r| feature (ext.)", "LR+|r|")),
])


# =====================================================================================
# 2. DATA GENERATION / DATASET
# =====================================================================================
def generate_flights(n_flights=50, n_samples=120, noise=1.0, seed=7):
    """Synthetic quadcopter flights. Each flight = random segments of STRAIGHT / LEFT / RIGHT turn.
    Left and right turns both get label 1 (GENTLE TURN). One row = one noisy 12-variable snapshot."""
    rng = np.random.default_rng(seed)
    dt, alpha = 0.1, 0.5
    sd = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.08, 0.02, 0.03, 0.05, 0.03, 0.015]) * noise
    FID, T, X, Y = [], [], [], []
    for fid in range(n_flights):
        v = rng.uniform(3.0, 6.0)
        x, y, z = rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(8, 15)
        psi = rng.uniform(-np.pi, np.pi)
        mode = np.zeros(n_samples, int)
        rate = np.zeros(n_samples)
        t0 = 0
        while t0 < n_samples:
            L = int(rng.integers(15, 40))
            m = int(rng.choice([0, 1, -1], p=[0.4, 0.3, 0.3]))
            rt = rng.uniform(0.06, 0.16) if m != 0 else 0.0
            mode[t0:t0 + L] = m
            rate[t0:t0 + L] = m * rt
            t0 += L
        phi = r = theta = 0.0
        for k in range(n_samples):
            r_new = r + alpha * (rate[k] - r)
            phi_new = phi + alpha * (6.0 * rate[k] * (1 + rng.normal(0, 0.1)) - phi)
            theta_new = 0.9 * theta + rng.normal(0, 0.01)
            p, q = (phi_new - phi) / dt, (theta_new - theta) / dt
            phi, r, theta = phi_new, r_new, theta_new
            psi += r * dt
            vx, vy, vz = v * np.cos(psi), v * np.sin(psi), rng.normal(0, 0.05)
            x += vx * dt
            y += vy * dt
            z += vz * dt
            true = np.array([x, y, z, vx, vy, vz, phi, theta, psi, p, q, r])
            X.append(true + rng.normal(0, 1, 12) * sd)
            Y.append(1 if mode[k] != 0 else 0)
            FID.append(fid)
            T.append(k * dt)
    return np.array(FID), np.array(T), np.array(X), np.array(Y)


def split_flight_ids(flight_ids, seed):
    ids = np.unique(flight_ids)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(ids)
    n = len(ids)
    ntr, nva = int(0.7 * n), int(0.15 * n)
    return {"train": np.sort(perm[:ntr]), "val": np.sort(perm[ntr:ntr + nva]), "test": np.sort(perm[ntr + nva:])}


class Dataset:
    """Holds raw + standardised arrays. Scaling statistics come from TRAINING rows only."""

    def __init__(self, fid, t, X, y, split_ids, source):
        self.fid, self.t, self.X, self.y, self.source = fid, t, X, y, source
        self.ids = split_ids
        self.mask = {k: np.isin(fid, v) for k, v in split_ids.items()}
        tr = self.mask["train"]
        self.mean = X[tr].mean(axis=0)
        self.std = X[tr].std(axis=0)
        self.std[self.std == 0] = 1.0                      # zero-variance feature -> scale = 1
        self.Xraw = {k: X[m] for k, m in self.mask.items()}
        self.Xs = {k: (X[m] - self.mean) / self.std for k, m in self.mask.items()}
        self.ys = {k: y[m] for k, m in self.mask.items()}
        self.fids = {k: fid[m] for k, m in self.mask.items()}

    def disjoint(self):
        a, b, c = (set(self.ids[k].tolist()) for k in ("train", "val", "test"))
        return not (a & b or a & c or b & c)


# =====================================================================================
# 3. NUMPY NEURAL NETWORK, OPTIMISER, BASELINES
# =====================================================================================
def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def bce_logits(z, y):
    """Numerically stable binary cross-entropy computed from logits."""
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


class MLP:
    """Fully connected net: 12 -> hidden_sizes (ReLU) -> 1 logit. hidden_sizes=[] is plain logistic regression.
    hidden_sizes is a list, e.g. [16, 16, 8] = 3 hidden layers with 16, 16 and 8 neurons."""

    def __init__(self, hidden_sizes, seed, n_in=12):
        rng = np.random.default_rng(seed)
        self.hidden_sizes = list(hidden_sizes)
        self.sizes = [n_in] + self.hidden_sizes + [1]
        self.W, self.b = [], []
        for i in range(len(self.sizes) - 1):
            scale = np.sqrt((2.0 if i < len(self.sizes) - 2 else 1.0) / self.sizes[i])   # He / Xavier-like
            self.W.append(rng.normal(0, scale, (self.sizes[i], self.sizes[i + 1])))
            self.b.append(np.zeros(self.sizes[i + 1]))
        self.params = [a for pair in zip(self.W, self.b) for a in pair]       # W0,b0,W1,b1,...

    def forward(self, X):
        acts, a = [X], X
        L = len(self.W)
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            a = np.maximum(z, 0) if i < L - 1 else z
            acts.append(a)
        return a.ravel(), acts

    def logits(self, X):
        return self.forward(X)[0]

    def loss_grad(self, X, y, wd):
        z, acts = self.forward(X)
        n = len(y)
        loss = bce_logits(z, y)
        dz = ((sigmoid(z) - y) / n)[:, None]
        grads = [None] * len(self.params)
        for i in reversed(range(len(self.W))):
            grads[2 * i] = acts[i].T @ dz + wd * self.W[i]       # L2 weight decay on weights
            grads[2 * i + 1] = dz.sum(axis=0)
            if i > 0:
                dz = (dz @ self.W[i].T) * (acts[i] > 0)           # ReLU derivative
        return loss, grads

    def get(self):
        return [p.copy() for p in self.params]

    def set(self, saved):
        for p, s in zip(self.params, saved):
            p[...] = s

    def n_params(self):
        return int(sum(p.size for p in self.params))


def arch_string(hidden_sizes):
    return " -> ".join(["12"] + [f"{w} ReLU" for w in hidden_sizes] + ["1 logit"])


def parse_custom_layers(n_layers, neurons_text):
    """Custom network from two GUI boxes.
    neurons_text = '16'        -> n_layers layers, 16 neurons each
    neurons_text = '32,16,8'   -> exactly these layers (list overrides n_layers)"""
    vals = [int(float(s)) for s in neurons_text.replace(";", ",").replace(" ", ",").split(",") if s.strip()]
    if not vals:
        raise ValueError("Enter neurons per layer, e.g. 16 or 32,16,8")
    sizes = vals if len(vals) > 1 else vals * int(n_layers)
    if not 1 <= len(sizes) <= 20:
        raise ValueError("Hidden layers must be between 1 and 20.")
    if min(sizes) < 1 or max(sizes) > 512:
        raise ValueError("Neurons per layer must be between 1 and 512.")
    return sizes


def train_mlp(Xtr, ytr, Xva, yva, hidden_sizes, hp, seed, progress=None, stop=None):
    net = MLP(hidden_sizes, seed)                        # fresh random init for every architecture
    opt = Adam(net.params, hp["lr"])
    rng = np.random.default_rng(seed + 100)
    n = len(Xtr)
    bs = min(hp["batch"], n)
    best, best_ep, best_p, wait = np.inf, 0, net.get(), 0
    tl, vl, ep = [], [], 0
    for ep in range(1, hp["epochs"] + 1):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            _, g = net.loss_grad(Xtr[idx], ytr[idx], hp["wd"])
            opt.step(g)
        tr_loss, va_loss = bce_logits(net.logits(Xtr), ytr), bce_logits(net.logits(Xva), yva)
        tl.append(tr_loss)
        vl.append(va_loss)
        if va_loss < best - 1e-12:
            best, best_ep, best_p, wait = va_loss, ep, net.get(), 0
        else:
            wait += 1
        if progress:
            progress(ep, tr_loss, va_loss)
        if wait >= hp["patience"] or (stop is not None and stop.is_set()):
            break
    net.set(best_p)                                      # restore lowest-validation-loss weights
    return net, dict(train=tl, val=vl, best_epoch=best_ep, stopped=ep)


def fit_logreg(X, y, iters=800, lr=0.05, l2=1e-4):
    """Part (a) baseline: full-batch logistic regression (Adam on cross-entropy + small L2)."""
    w, b = np.zeros(X.shape[1]), np.zeros(1)
    opt = Adam([w, b], lr)
    for _ in range(iters):
        e = sigmoid(X @ w + b[0]) - y
        opt.step([X.T @ e / len(y) + l2 * w, np.array([e.mean()])])
    return w, b[0]


def fit_linear_svm(X, y, C=1.0, iters=1500, lr=0.05):
    """Part (b) baseline: linear SVM, 0.5||w||^2 + C*sum(hinge) solved by sub-gradient + Adam."""
    ys = 2.0 * y - 1.0
    n = len(y)
    w, b = np.zeros(X.shape[1]), np.zeros(1)
    opt = Adam([w, b], lr)
    for k in range(iters):
        act = (ys * (X @ w + b[0])) < 1.0
        gw = w / (C * n) - (X[act] * ys[act, None]).sum(axis=0) / n
        gb = -ys[act].sum() / n
        opt.step([gw, np.array([gb])], lr=0.001 + 0.5 * (lr - 0.001) * (1 + np.cos(np.pi * k / iters)))
    return w, b[0]


# =====================================================================================
# 4. METRICS
# =====================================================================================
def roc_auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    ranks = ((cum - cnt + 1 + cum) / 2.0)[inv]          # average rank for ties
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics_from_scores(y, score, thr):
    pred = (score >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    p1, r1, f1 = prf(tp, fp, fn)
    p0, r0, f0 = prf(tn, fn, fp)
    return dict(acc=(tp + tn) / len(y), p0=p0, r0=r0, f0=f0, p1=p1, r1=r1, f1=f1,
                f1_macro=(f0 + f1) / 2, auc=roc_auc(y, score), cm=np.array([[tn, fp], [fn, tp]]))


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


# =====================================================================================
# 5. THE GUI
# =====================================================================================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MLP Flight-Mode Recognition")
        self.geometry("1560x940")
        self.minsize(1200, 760)
        self.theme_name = "Dark"
        self.T = THEMES[self.theme_name]
        self.style = ttk.Style(self)
        self.ds = None
        self.models = OrderedDict()
        self.selected = None
        self.test_done = False
        self.hp_used = None
        self.worker = None
        self.stop_evt = threading.Event()
        self.q = queue.Queue()
        self.text_widgets, self.figs, self.canvases = [], {}, {}
        self._vars()
        self._build()
        self.apply_theme()
        self.generate_data()
        self.after(100, self._poll)

    # ---------------------------------------------------------------- variables
    def _vars(self):
        sv = tk.StringVar
        self.v_seed, self.v_flights, self.v_samples, self.v_noise = sv(value="7"), sv(value="50"), sv(value="120"), sv(value="1.0")
        self.v_width, self.v_lr, self.v_batch, self.v_epochs = sv(value="16"), sv(value="0.001"), sv(value="64"), sv(value="300")
        self.v_wd, self.v_pat, self.v_thr, self.v_init = sv(value="1e-4"), sv(value="20"), sv(value="0.5"), sv(value="42")
        self.v_mlp3, self.v_ext = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        self.v_usecustom = tk.BooleanVar(value=True)
        self.v_clayers, self.v_cneurons = sv(value="5"), sv(value="16")
        self.v_overlay = tk.BooleanVar(value=True)
        self.v_slice = sv(value="")
        self.v_insp = sv(value="")
        self.v_theme = sv(value="Dark")
        self.v_status = sv(value="Ready.")
        self.v_prog = tk.DoubleVar(value=0.0)

    # ---------------------------------------------------------------- layout
    def _build(self):
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True)
        left = ttk.Frame(outer)
        left.pack(side="left", fill="y")
        right = ttk.Frame(outer)
        right.pack(side="left", fill="both", expand=True)
        self._build_left(left)

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True, padx=(0, 6), pady=6)
        self.tab_data = self._fig_tab("1  Data & split", "data", (9, 5.5), extra_text=True)
        self._fig_tab("Fig 1  Learning curves", "curves", (9, 6))
        self._fig_tab("Fig 2  Validation", "val", (9, 5.5))
        self._fig_tab("Fig 3  Confusion (test)", "conf", (9, 5.5))
        self._fig_tab("Fig 4  Test metrics", "test", (10, 5.5))
        self._fig_tab("Fig 5  Decision slice", "slice", (8, 5.5), slice_controls=True)
        self._fig_tab("Fig 6  Cost of depth", "depth", (10, 6))
        self._fig_tab("Fig 7  Layer inspector", "layers", (10, 6), inspector=True)
        self._table_tab()
        self.txt_interp = self._text_tab("Interpretation")
        self.txt_log = self._text_tab("Log")

    def _build_left(self, parent):
        canvas = tk.Canvas(parent, width=318, highlightthickness=0)
        sb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="y")
        sb.pack(side="left", fill="y")
        self.left_canvas = canvas

        def wheel(e):
            canvas.yview_scroll(-1 * (e.delta // 120) if e.delta else (1 if e.num == 5 else -1), "units")
        canvas.bind("<Enter>", lambda e: (canvas.bind_all("<MouseWheel>", wheel), canvas.bind_all("<Button-4>", wheel),
                                          canvas.bind_all("<Button-5>", wheel)))
        canvas.bind("<Leave>", lambda e: (canvas.unbind_all("<MouseWheel>"), canvas.unbind_all("<Button-4>"),
                                          canvas.unbind_all("<Button-5>")))

        ttk.Label(inner, text="Lab 08 - MLP Flight Modes", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=10, pady=(10, 0))
        ttk.Label(inner, text="Part (c): linear baselines vs MLP", style="Sub.TLabel").pack(anchor="w", padx=10, pady=(0, 6))

        def box(title):
            f = ttk.LabelFrame(inner, text=title)
            f.pack(fill="x", padx=8, pady=5)
            f.columnconfigure(1, weight=1)
            return f

        def row(f, r, text, var, w=9):
            ttk.Label(f, text=text).grid(row=r, column=0, sticky="w", padx=6, pady=2)
            ttk.Entry(f, textvariable=var, width=w).grid(row=r, column=1, sticky="e", padx=6, pady=2)

        f = box("Look")
        ttk.Label(f, text="Theme").grid(row=0, column=0, sticky="w", padx=6, pady=3)
        cb = ttk.Combobox(f, textvariable=self.v_theme, values=list(THEMES), state="readonly", width=9)
        cb.grid(row=0, column=1, sticky="e", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.change_theme())

        f = box("1. Data (same problem as Lab 07)")
        row(f, 0, "Data seed", self.v_seed)
        row(f, 1, "Number of flights", self.v_flights)
        row(f, 2, "Samples per flight", self.v_samples)
        row(f, 3, "Measurement-noise scale", self.v_noise)
        ttk.Button(f, text="Generate data + split", style="Accent.TButton", command=self.generate_data).grid(
            row=4, column=0, columnspan=2, sticky="ew", padx=6, pady=(6, 2))
        ttk.Button(f, text="Load dataset CSV...", command=self.load_csv).grid(row=5, column=0, columnspan=2, sticky="ew", padx=6, pady=2)
        ttk.Button(f, text="Export dataset CSV...", command=self.export_csv).grid(row=6, column=0, columnspan=2, sticky="ew", padx=6, pady=(2, 6))

        f = box("2. Network")
        row(f, 0, "Neurons per layer (MLP 1/2/3)", self.v_width)
        ttk.Checkbutton(f, text="Include MLP 3 (3 hidden, optional)", variable=self.v_mlp3).grid(row=1, column=0, columnspan=2, sticky="w", padx=6)
        ttk.Checkbutton(f, text="Include extension: LR + |r| feature", variable=self.v_ext).grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        f = box("2b. Custom network (your own depth)")
        ttk.Checkbutton(f, text="Train the custom network", variable=self.v_usecustom).grid(row=0, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        row(f, 1, "Number of hidden layers", self.v_clayers)
        row(f, 2, "Neurons per layer", self.v_cneurons, w=12)
        ttk.Label(f, style="Sub.TLabel", wraplength=275, justify="left",
                  text="One number (e.g. 16) = every layer gets 16 neurons. "
                       "A list (e.g. 32,16,8) = exactly those layers; the layer count box is then ignored.").grid(
            row=3, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 6))

        f = box("3. Training settings")
        row(f, 0, "Learning rate (Adam)", self.v_lr)
        row(f, 1, "Mini-batch size", self.v_batch)
        row(f, 2, "Max epochs", self.v_epochs)
        row(f, 3, "Weight decay", self.v_wd)
        row(f, 4, "Early-stop patience", self.v_pat)
        row(f, 5, "Decision threshold", self.v_thr)
        row(f, 6, "Init random seed", self.v_init)

        f = box("4. Run")
        ttk.Button(f, text="Train all models", style="Accent.TButton", command=self.start_training).grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(6, 2))
        ttk.Button(f, text="Stop training", command=self.stop_training).grid(row=1, column=0, columnspan=2, sticky="ew", padx=6, pady=2)
        self.btn_test = ttk.Button(f, text="Evaluate on TEST (once)", style="Accent.TButton", command=self.evaluate_test, state="disabled")
        self.btn_test.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6, pady=2)
        ttk.Button(f, text="Export results + figures...", command=self.export_all).grid(row=3, column=0, columnspan=2, sticky="ew", padx=6, pady=(2, 6))
        ttk.Progressbar(f, variable=self.v_prog, maximum=1.0).grid(row=4, column=0, columnspan=2, sticky="ew", padx=6, pady=2)
        ttk.Label(f, textvariable=self.v_status, wraplength=270, style="Sub.TLabel").grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 6))

        f = box("How to zoom")
        ttk.Label(f, style="Sub.TLabel", wraplength=275, justify="left",
                  text="Mouse wheel over any plot = zoom in/out at the cursor.\nToolbar: magnifier + drag box = zoom, "
                       "cross arrows = pan, house = reset view, disk = save PNG.").pack(anchor="w", padx=6, pady=4)

    # ---- tab builders
    def _fig_tab(self, title, key, size, extra_text=False, slice_controls=False, inspector=False):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        if inspector:
            bar = ttk.Frame(frame)
            bar.pack(fill="x", padx=6, pady=4)
            ttk.Label(bar, text="Network to inspect:").pack(side="left")
            self.cmb_insp = ttk.Combobox(bar, textvariable=self.v_insp, state="readonly", width=28)
            self.cmb_insp.pack(side="left", padx=6)
            self.cmb_insp.bind("<<ComboboxSelected>>", lambda e: self.draw_layers())
        if slice_controls:
            bar = ttk.Frame(frame)
            bar.pack(fill="x", padx=6, pady=4)
            ttk.Label(bar, text="MLP shown:").pack(side="left")
            self.cmb_slice = ttk.Combobox(bar, textvariable=self.v_slice, state="readonly", width=26)
            self.cmb_slice.pack(side="left", padx=6)
            self.cmb_slice.bind("<<ComboboxSelected>>", lambda e: self.draw_slice())
            ttk.Checkbutton(bar, text="Overlay validation samples", variable=self.v_overlay, command=self.draw_slice).pack(side="left", padx=10)
        fig = Figure(figsize=size, dpi=100, constrained_layout=True)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        tb = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="top", fill="x")
        if extra_text:
            txt = self._make_text(frame, height=9)
            txt.pack(side="bottom", fill="x", padx=6, pady=6)
            self.txt_split = txt
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        canvas.mpl_connect("scroll_event", self._scroll_zoom)
        self.figs[key], self.canvases[key] = fig, canvas
        return frame

    def _scroll_zoom(self, ev):
        ax = ev.inaxes
        if ax is None or ev.xdata is None:
            return
        k = 0.8 if ev.button == "up" else 1.25
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(ev.xdata - (ev.xdata - x0) * k, ev.xdata + (x1 - ev.xdata) * k)
        ax.set_ylim(ev.ydata - (ev.ydata - y0) * k, ev.ydata + (y1 - ev.ydata) * k)
        ev.canvas.draw_idle()

    def _make_text(self, parent, height=10):
        wrap = ttk.Frame(parent)
        t = tk.Text(wrap, height=height, wrap="word", relief="flat", font=("Consolas", 10), padx=8, pady=6)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(side="left", fill="both", expand=True)
        self.text_widgets.append(t)
        t._wrap = wrap
        t.pack_wrap = wrap.pack
        return _TextProxy(t, wrap)

    def _text_tab(self, title):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        t = self._make_text(frame, height=30)
        t.pack(fill="both", expand=True, padx=6, pady=6)
        return t

    def _table_tab(self):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text="Results table")
        ttk.Label(frame, text="Combined results table (Section 5.3) - test columns fill after 'Evaluate on TEST'",
                  style="Head.TLabel").pack(anchor="w", padx=8, pady=(8, 2))
        self.tree_test = ttk.Treeview(frame, show="headings", height=8)
        self.tree_test.pack(fill="x", padx=8, pady=4)
        ttk.Label(frame, text="Training / validation summary (used to choose depth and epoch - no test data involved)",
                  style="Head.TLabel").pack(anchor="w", padx=8, pady=(14, 2))
        self.tree_val = ttk.Treeview(frame, show="headings", height=9)
        self.tree_val.pack(fill="x", padx=8, pady=4)
        self.lbl_selected = ttk.Label(frame, text="", style="Head.TLabel")
        self.lbl_selected.pack(anchor="w", padx=8, pady=10)

    # ---------------------------------------------------------------- theme
    def change_theme(self):
        self.theme_name = self.v_theme.get()
        self.T = THEMES[self.theme_name]
        self.apply_theme()
        self.redraw_all()

    def apply_theme(self):
        t, s = self.T, self.style
        s.theme_use("clam")
        self.configure(bg=t["bg"])
        self.left_canvas.configure(bg=t["bg"])
        s.configure(".", background=t["bg"], foreground=t["fg"], fieldbackground=t["entry"], font=("Segoe UI", 10))
        s.configure("TFrame", background=t["bg"])
        s.configure("TLabel", background=t["bg"], foreground=t["fg"])
        s.configure("Sub.TLabel", background=t["bg"], foreground=t["sub"])
        s.configure("Head.TLabel", background=t["bg"], foreground=t["accent"], font=("Segoe UI", 11, "bold"))
        s.configure("TLabelframe", background=t["bg"], bordercolor=t["grid"])
        s.configure("TLabelframe.Label", background=t["bg"], foreground=t["accent"], font=("Segoe UI", 10, "bold"))
        s.configure("TButton", background=t["entry"], foreground=t["fg"], bordercolor=t["grid"], padding=5)
        s.map("TButton", background=[("active", t["grid"]), ("disabled", t["bg"])], foreground=[("disabled", t["sub"])])
        s.configure("Accent.TButton", background=t["btn"], foreground=t["btnfg"], padding=6, font=("Segoe UI", 10, "bold"))
        s.map("Accent.TButton", background=[("active", t["accent"]), ("disabled", t["grid"])], foreground=[("disabled", t["sub"])])
        s.configure("TCheckbutton", background=t["bg"], foreground=t["fg"])
        s.map("TCheckbutton", background=[("active", t["bg"])])
        s.configure("TEntry", fieldbackground=t["entry"], foreground=t["fg"], insertcolor=t["fg"])
        s.configure("TCombobox", fieldbackground=t["entry"], foreground=t["fg"], background=t["entry"], arrowcolor=t["fg"])
        s.map("TCombobox", fieldbackground=[("readonly", t["entry"])], foreground=[("readonly", t["fg"])])
        s.configure("TNotebook", background=t["bg"], bordercolor=t["grid"])
        s.configure("TNotebook.Tab", background=t["entry"], foreground=t["sub"], padding=(10, 5))
        s.map("TNotebook.Tab", background=[("selected", t["panel"])], foreground=[("selected", t["accent"])])
        s.configure("Treeview", background=t["panel"], fieldbackground=t["panel"], foreground=t["fg"], rowheight=26, bordercolor=t["grid"])
        s.configure("Treeview.Heading", background=t["entry"], foreground=t["accent"], font=("Segoe UI", 10, "bold"))
        s.map("Treeview", background=[("selected", t["btn"])], foreground=[("selected", t["btnfg"])])
        s.configure("Horizontal.TProgressbar", background=t["accent"], troughcolor=t["entry"])
        s.configure("Vertical.TScrollbar", background=t["entry"], troughcolor=t["bg"], arrowcolor=t["fg"])
        for w in self.text_widgets:
            w.configure(bg=t["panel"], fg=t["fg"], insertbackground=t["fg"], selectbackground=t["btn"])

    # ---------------------------------------------------------------- matplotlib helpers
    def _fig(self, key):
        fig = self.figs[key]
        fig.clear()
        fig.patch.set_facecolor(self.T["panel"])
        return fig

    def _ax(self, ax, title=None, xlabel=None, ylabel=None):
        t = self.T
        ax.set_facecolor(t["panel"])
        for sp in ax.spines.values():
            sp.set_color(t["sub"])
        ax.tick_params(colors=t["fg"], labelsize=9)
        ax.grid(True, color=t["grid"], alpha=0.6, linewidth=0.7)
        if title:
            ax.set_title(title, color=t["fg"], fontsize=10.5, fontweight="bold")
        if xlabel:
            ax.set_xlabel(xlabel, color=t["fg"], fontsize=9.5)
        if ylabel:
            ax.set_ylabel(ylabel, color=t["fg"], fontsize=9.5)
        return ax

    def _legend(self, ax, **kw):
        leg = ax.legend(fontsize=8.5, **kw)
        leg.get_frame().set_facecolor(self.T["panel"])
        leg.get_frame().set_edgecolor(self.T["grid"])
        for tx in leg.get_texts():
            tx.set_color(self.T["fg"])

    def _placeholder(self, key, msg):
        fig = self._fig(key)
        fig.text(0.5, 0.5, msg, ha="center", va="center", color=self.T["sub"], fontsize=13)
        self.canvases[key].draw_idle()

    def _color(self, key):
        return self.T["pal"][key]

    def redraw_all(self):
        self.draw_data()
        self.draw_curves()
        self.draw_val()
        self.draw_conf()
        self.draw_test()
        self.draw_slice()
        self.draw_depth()
        self.draw_layers()
        self.refresh_tables()
        self.refresh_interpretation()

    # ---------------------------------------------------------------- logging / status
    def log(self, msg):
        self.txt_log.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        self.txt_log.see("end")

    def status(self, msg):
        self.v_status.set(msg)

    # ---------------------------------------------------------------- data
    def generate_data(self):
        try:
            seed, nf, ns, noise = int(self.v_seed.get()), int(self.v_flights.get()), int(self.v_samples.get()), float(self.v_noise.get())
            if nf < 10 or ns < 20:
                raise ValueError("Need at least 10 flights and 20 samples per flight.")
        except ValueError as e:
            messagebox.showerror("Data settings", f"Check the data settings.\n{e}")
            return
        fid, t, X, y = generate_flights(nf, ns, noise, seed)
        ids = split_flight_ids(fid, seed)
        src = f"synthetic: seed={seed}, flights={nf}, samples/flight={ns}, noise scale={noise}"
        self._set_dataset(Dataset(fid, t, X, y, ids, src))

    def _set_dataset(self, ds):
        self.ds = ds
        self.reset_results()
        self.log(f"Dataset ready - {ds.source}")
        self.log(f"Flights train/val/test = {len(ds.ids['train'])}/{len(ds.ids['val'])}/{len(ds.ids['test'])}; "
                 f"rows = {len(ds.Xs['train'])}/{len(ds.Xs['val'])}/{len(ds.Xs['test'])}; disjoint = {ds.disjoint()}")
        self.status("Data ready. Press 'Train all models'.")
        self.redraw_all()

    def load_csv(self):
        path = filedialog.askopenfilename(title="Load dataset CSV", filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        try:
            with open(path, newline="") as f:
                rd = csv.DictReader(f)
                cols = rd.fieldnames or []
                lab = "label" if "label" in cols else ("y" if "y" in cols else None)
                need = FEATURES + ["flight_id"]
                if lab is None or any(c not in cols for c in need):
                    raise ValueError("CSV needs columns: flight_id, " + ", ".join(FEATURES) + ", label  (optional: time, split)")
                rows = list(rd)
            fid = np.array([int(float(r["flight_id"])) for r in rows])
            X = np.array([[float(r[c]) for c in FEATURES] for r in rows])
            y = np.array([int(float(r[lab])) for r in rows])
            t = np.array([float(r["time"]) if "time" in cols else i for i, r in enumerate(rows)])
            if "split" in cols:
                sp = np.array([r["split"].strip().lower() for r in rows])
                ids = {}
                for k, names in (("train", ("train", "training")), ("val", ("val", "validation", "valid")), ("test", ("test", "testing"))):
                    ids[k] = np.unique(fid[np.isin(sp, names)])
            else:
                ids = split_flight_ids(fid, int(self.v_seed.get()))
            if min(len(v) for v in ids.values()) == 0:
                raise ValueError("One of the splits has no flights.")
            self._set_dataset(Dataset(fid, t, X, y, ids, f"file: {os.path.basename(path)}"))
        except Exception as e:
            messagebox.showerror("Load CSV", str(e))

    def export_csv(self, path=None):
        if self.ds is None:
            return
        path = path or filedialog.asksaveasfilename(defaultextension=".csv", initialfile="lab08_dataset.csv")
        if not path:
            return
        ds = self.ds
        split = np.empty(len(ds.fid), object)
        for k, m in ds.mask.items():
            split[m] = k
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["flight_id", "time"] + FEATURES + ["label", "split"])
            for i in range(len(ds.fid)):
                w.writerow([int(ds.fid[i]), f"{ds.t[i]:.2f}"] + [f"{v:.6f}" for v in ds.X[i]] + [int(ds.y[i]), split[i]])
        self.log(f"Dataset exported to {path}")

    def reset_results(self):
        self.models = OrderedDict()
        self.selected = None
        self.test_done = False
        self.btn_test.configure(state="disabled")
        self.v_prog.set(0.0)
        if hasattr(self, "cmb_slice"):
            self.cmb_slice["values"] = []
            self.v_slice.set("")
        if hasattr(self, "cmb_insp"):
            self.cmb_insp["values"] = []
            self.v_insp.set("")

    # ---------------------------------------------------------------- training
    def read_hp(self):
        hp = dict(lr=float(self.v_lr.get()), batch=int(self.v_batch.get()), epochs=int(self.v_epochs.get()),
                  wd=float(self.v_wd.get()), patience=int(self.v_pat.get()), thr=float(self.v_thr.get()),
                  seed=int(self.v_init.get()), width=int(self.v_width.get()))
        if min(hp["lr"], hp["batch"], hp["epochs"], hp["patience"], hp["width"]) <= 0:
            raise ValueError("lr, batch, epochs, patience and width must be positive.")
        if hp["width"] > 512:
            raise ValueError("Neurons per hidden layer must be at most 512.")
        hp["custom"] = parse_custom_layers(self.v_clayers.get(), self.v_cneurons.get())
        return hp

    def start_training(self):
        if self.ds is None:
            return
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Training", "Training is already running.")
            return
        try:
            hp = self.read_hp()
        except ValueError as e:
            messagebox.showerror("Training settings", f"Check the training settings.\n{e}")
            return
        self.reset_results()
        self.hp_used = dict(hp, mlp3=self.v_mlp3.get(), ext=self.v_ext.get(), use_custom=self.v_usecustom.get())
        plan = (["LR", "SVM", "MLP0", "MLP1", "MLP2"] + (["MLP3"] if self.v_mlp3.get() else [])
                + (["CUSTOM"] if self.v_usecustom.get() else []) + (["LRABS"] if self.v_ext.get() else []))
        self.stop_evt.clear()
        self.txt_log.insert("end", "\n")
        self.log(f"Training {len(plan)} models: {', '.join(plan)}  |  hyper-parameters: {hp}")
        self.status("Training...")
        self.worker = threading.Thread(target=self._worker, args=(hp, plan), daemon=True)
        self.worker.start()

    def stop_training(self):
        self.stop_evt.set()
        self.status("Stopping after the current model/epoch...")

    def _worker(self, hp, plan):
        try:
            for i, key in enumerate(plan):
                if self.stop_evt.is_set():
                    break
                self.q.put(("model", key, self._fit_one(key, hp, i, len(plan))))
            self.q.put(("done", self.stop_evt.is_set()))
        except Exception:
            self.q.put(("error", traceback.format_exc()))

    def _fit_one(self, key, hp, i, total):
        ds = self.ds
        Xtr, ytr, Xva, yva = ds.Xs["train"], ds.ys["train"], ds.Xs["val"], ds.ys["val"]
        name = MODEL_INFO[key][0]
        self.q.put(("prog", i / total, f"Training {name} ({i + 1}/{total})"))
        rec = dict(key=key, name=name, short=MODEL_INFO[key][1], hist=None, test=None, thr=0.5, hidden=None)
        if key == "LR" or key == "LRABS":
            if key == "LRABS":
                absr = np.abs(ds.X[ds.mask["train"]][:, IDX_R])
                mu, sd = absr.mean(), absr.std() or 1.0

                def aug(Xs, mu=mu, sd=sd):
                    ar = np.abs(Xs[:, IDX_R] * ds.std[IDX_R] + ds.mean[IDX_R])
                    return np.column_stack([Xs, (ar - mu) / sd])
            else:
                def aug(Xs):
                    return Xs
            w, b = fit_logreg(aug(Xtr), ytr)
            rec.update(score=lambda X, w=w, b=b, aug=aug: sigmoid(aug(X) @ w + b), thr=hp["thr"],
                       arch="13 -> 1 logit (adds |r|)" if key == "LRABS" else "12 -> 1 logit (sigmoid)", n_params=len(w) + 1)
            rec["train_loss"] = bce_logits(aug(Xtr) @ w + b, ytr)
            rec["val_loss"] = bce_logits(aug(Xva) @ w + b, yva)
        elif key == "SVM":
            w, b = fit_linear_svm(Xtr, ytr)
            rec.update(score=lambda X, w=w, b=b: X @ w + b, thr=0.0, arch="12 -> score (w.x + b), hinge loss", n_params=len(w) + 1,
                       train_loss=None, val_loss=None)
        else:
            if key == "CUSTOM":
                hs = list(hp["custom"])
                rec["name"] = name = "Custom " + "-".join(str(s) for s in hs)
                rec["short"] = f"Custom {len(hs)}L"
            else:
                hs = [hp["width"]] * int(key[-1])                  # MLP0 -> [], MLP1 -> [w], MLP2 -> [w, w] ...
            hidden = len(hs)
            rec["hidden"] = hidden
            rec["hs"] = hs
            every = 25

            def prog(ep, tl, vl):
                self.q.put(("prog", (i + ep / hp["epochs"]) / total, f"{name}: epoch {ep}  val loss {vl:.4f}"))
                if ep % every == 0:
                    self.q.put(("log", f"  {name}: epoch {ep}  train {tl:.4f}  val {vl:.4f}"))
            t0 = time.time()
            net, h = train_mlp(Xtr, ytr, Xva, yva, hs, hp, hp["seed"] + hidden, prog, self.stop_evt)
            rec.update(score=lambda X, net=net: sigmoid(net.logits(X)), thr=hp["thr"], hist=h, net=net,
                       arch=arch_string(hs), n_params=net.n_params(), time=time.time() - t0,
                       train_loss=h["train"][h["best_epoch"] - 1], val_loss=h["val"][h["best_epoch"] - 1])
        rec["val"] = metrics_from_scores(yva, rec["score"](Xva), rec["thr"])
        return rec

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "log":
                    self.log(m[1])
                elif m[0] == "prog":
                    self.v_prog.set(m[1])
                    self.status(m[2])
                elif m[0] == "model":
                    rec = m[2]
                    self.models[m[1]] = rec
                    v = rec["val"]
                    extra = f", best epoch {rec['hist']['best_epoch']}/{rec['hist']['stopped']}" if rec["hist"] else ""
                    self.log(f"{rec['name']}: val acc {v['acc']:.3f}, val F1(macro) {v['f1_macro']:.3f}, val AUC {fmt(v['auc'])}{extra}")
                    self.draw_curves()
                    self.draw_val()
                    self.refresh_tables()
                elif m[0] == "done":
                    self._finish_training(m[1])
                elif m[0] == "error":
                    self.status("Error - see Log tab.")
                    self.log("ERROR:\n" + m[1])
                    messagebox.showerror("Training error", m[1][-900:])
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _finish_training(self, stopped):
        self.v_prog.set(1.0 if not stopped else self.v_prog.get())
        mlps = [r for r in self.models.values() if r["hidden"] and r["hist"]]
        if mlps:
            self.selected = min(mlps, key=lambda r: r["val_loss"])["key"]
        names = [r["name"] for r in self.models.values() if r["hidden"] is not None and r["hist"]]
        self.cmb_slice["values"] = names
        self.cmb_insp["values"] = [n for n, r in ((r["name"], r) for r in self.models.values()) if r["hidden"]]
        if self.selected:
            self.v_slice.set(self.models[self.selected]["name"])
            self.v_insp.set(self.models[self.selected]["name"])
        if self.models:
            self.btn_test.configure(state="normal")
        sel = f" Depth chosen by validation loss: {self.models[self.selected]['name']}." if self.selected else ""
        self.status(("Stopped." if stopped else "Training finished.") + sel + " Now press 'Evaluate on TEST (once)'.")
        self.log("Training finished." + sel)
        self.redraw_all()

    # ---------------------------------------------------------------- test (once)
    def evaluate_test(self):
        if not self.models or self.test_done:
            return
        if not messagebox.askyesno("Final test evaluation",
                                   "All architecture / epoch / threshold choices are now frozen.\n"
                                   "The test set will be evaluated ONCE and this button locks.\n\nContinue?"):
            return
        yte, Xte = self.ds.ys["test"], self.ds.Xs["test"]
        for r in self.models.values():
            r["test"] = metrics_from_scores(yte, r["score"](Xte), r["thr"])
            self.log(f"TEST {r['name']}: acc {r['test']['acc']:.3f}, AUC {fmt(r['test']['auc'])}, "
                     f"GENTLE-TURN P/R/F1 {r['test']['p1']:.3f}/{r['test']['r1']:.3f}/{r['test']['f1']:.3f}")
        self.test_done = True
        self.btn_test.configure(state="disabled")
        self.status("Test evaluation done (locked). Check Fig 3, Fig 4, Results table, Interpretation.")
        self.redraw_all()

    # ---------------------------------------------------------------- figures
    def draw_data(self):
        if self.ds is None:
            return self._placeholder("data", "No data")
        ds, t = self.ds, self.T
        fig = self._fig("data")
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[2.2, 1]))
        rng = np.random.default_rng(0)
        for split, mk, a in (("train", "o", 0.45),):
            Xr, yy = ds.Xraw[split], ds.ys[split]
            idx = rng.choice(len(yy), min(len(yy), 2500), replace=False)
            for c, col in ((0, t["c0"]), (1, t["c1"])):
                sel = idx[yy[idx] == c]
                ax1.scatter(Xr[sel, IDX_PHI], Xr[sel, IDX_R], s=9, c=col, alpha=a, label=CLASS_NAMES[c], linewidths=0)
        self._ax(ax1, "Training samples: roll angle vs yaw rate", "phi (rad)", "r (rad/s)")
        self._legend(ax1, loc="upper left", markerscale=2)
        splits = ["train", "val", "test"]
        n0 = [int(np.sum(ds.ys[s] == 0)) for s in splits]
        n1 = [int(np.sum(ds.ys[s] == 1)) for s in splits]
        ax2.bar(splits, n0, color=t["c0"], label=CLASS_NAMES[0])
        ax2.bar(splits, n1, bottom=n0, color=t["c1"], label=CLASS_NAMES[1])
        for i, s in enumerate(splits):
            ax2.text(i, n0[i] + n1[i], f"{len(ds.ids[s])} flights", ha="center", va="bottom", color=t["fg"], fontsize=8.5)
        self._ax(ax2, "Rows per split", None, "rows")
        ax2.set_ylim(0, max(n0[i] + n1[i] for i in range(3)) * 1.12)
        self._legend(ax2, loc="upper right")
        self.canvases["data"].draw_idle()
        d = ds.ids
        self.txt_split.delete("1.0", "end")
        self.txt_split.insert("end",
            f"Data source : {ds.source}\n"
            f"Split       : {len(d['train'])} train / {len(d['val'])} validation / {len(d['test'])} test flights (flight-level, no reshuffling afterwards)\n"
            f"Flight IDs  : train {d['train'].tolist()}\n              val   {d['val'].tolist()}\n              test  {d['test'].tolist()}\n"
            f"Disjoint check: {'PASS - no flight appears in two splits' if ds.disjoint() else 'FAIL - overlap found!'}\n"
            f"Scaling     : mean/std fitted on TRAINING rows only; flight_id and time are never given to the model.\n")

    def draw_curves(self):
        recs = [r for r in self.models.values() if r["hist"]]
        if not recs:
            return self._placeholder("curves", "Train the models to see learning curves")
        fig = self._fig("curves")
        n = len(recs)
        cols = 2 if n > 1 else 1
        axes = np.atleast_1d(fig.subplots((n + cols - 1) // cols, cols, squeeze=False)).ravel()
        t = self.T
        for ax, r in zip(axes, recs):
            h = r["hist"]
            ep = np.arange(1, len(h["train"]) + 1)
            ax.plot(ep, h["train"], color=self._color(r["key"]), lw=1.8, label="train BCE")
            ax.plot(ep, h["val"], color=t["fg"], lw=1.6, ls="--", label="validation BCE")
            be = h["best_epoch"]
            ax.axvline(be, color=t["good"], lw=1.2, ls=":")
            ax.scatter([be], [h["val"][be - 1]], color=t["good"], s=60, zorder=5, marker="*", label=f"best epoch {be}")
            self._ax(ax, f"{r['short']}  [{r['arch']}]", "epoch", "binary cross-entropy")
            self._legend(ax, loc="upper right")
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle("Figure 1 - learning curves (star = lowest validation loss, weights restored from there)", color=t["fg"], fontsize=11)
        self.canvases["curves"].draw_idle()

    def _grouped_bars(self, ax, labels, series, colors, ylim=(0, 1.12), annotate=True):
        n = len(series)
        w = 0.8 / n
        x = np.arange(len(labels))
        for i, (nm, vals) in enumerate(series):
            vals = [0 if (v is None or np.isnan(v)) else v for v in vals]
            bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=colors[i], label=nm)
            if annotate:
                for b_, v in zip(bars, vals):
                    ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7, color=self.T["fg"], rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, fontsize=8.5)
        ax.set_ylim(*ylim)

    def draw_val(self):
        if not self.models:
            return self._placeholder("val", "Train the models to see the validation comparison")
        fig = self._fig("val")
        ax = fig.subplots()
        recs = list(self.models.values())
        labels = [r["short"] for r in recs]
        t = self.T
        self._grouped_bars(ax, labels, [("accuracy", [r["val"]["acc"] for r in recs]),
                                        ("F1 (macro)", [r["val"]["f1_macro"] for r in recs]),
                                        ("ROC-AUC", [r["val"]["auc"] for r in recs])],
                           [t["c0"], t["good"], t["c1"]])
        self._ax(ax, "Figure 2 - validation comparison (linear baselines vs MLPs)", None, "score")
        self._legend(ax, loc="lower right")
        if self.selected:
            ax.text(0.01, 0.97, f"Depth picked by validation loss: {self.models[self.selected]['short']}", transform=ax.transAxes,
                    color=t["good"], fontsize=9.5, va="top", fontweight="bold")
        self.canvases["val"].draw_idle()

    def draw_conf(self):
        if not self.test_done:
            return self._placeholder("conf", "Press 'Evaluate on TEST (once)' after training")
        fig = self._fig("conf")
        recs = list(self.models.values())
        n = len(recs)
        cols = min(4, n)
        axes = np.atleast_1d(fig.subplots((n + cols - 1) // cols, cols, squeeze=False)).ravel()
        t = self.T
        for ax, r in zip(axes, recs):
            cm = r["test"]["cm"]
            ax.imshow(cm, cmap="Blues" if self.theme_name == "Light" else "viridis", vmin=0)
            tot = cm.sum(axis=1, keepdims=True)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n({100 * cm[i, j] / max(tot[i, 0], 1):.0f}% of row)", ha="center", va="center",
                            fontsize=9, fontweight="bold",
                            color=("white" if cm[i, j] > cm.max() / 2 else "black") if self.theme_name == "Light"
                            else ("white" if cm[i, j] < cm.max() / 2 else "black"))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["pred 0\nSTRAIGHT", "pred 1\nTURN"], fontsize=8, color=t["fg"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["true 0\nSTRAIGHT", "true 1\nTURN"], fontsize=8, color=t["fg"])
            ax.set_title(f"{r['short']}   acc {r['test']['acc']:.3f}", color=t["fg"], fontsize=10, fontweight="bold")
            ax.set_facecolor(t["panel"])
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle("Figure 3 - TEST confusion matrices (rows = true label, columns = prediction, GENTLE TURN = 1)", color=t["fg"], fontsize=11)
        self.canvases["conf"].draw_idle()

    def draw_test(self):
        if not self.test_done:
            return self._placeholder("test", "Press 'Evaluate on TEST (once)' after training")
        fig = self._fig("test")
        a1, a2, a3 = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1.4, 1.4]))
        recs = list(self.models.values())
        labels = [r["short"] for r in recs]
        t = self.T
        self._grouped_bars(a1, labels, [("accuracy", [r["test"]["acc"] for r in recs]), ("ROC-AUC", [r["test"]["auc"] for r in recs])],
                           [t["c0"], t["c1"]], annotate=True)
        self._ax(a1, "Overall", None, "score")
        self._legend(a1, loc="lower right")
        pc = [t["c0"], t["good"], t["c1"]]
        for ax, c, nm in ((a2, 0, "STRAIGHT (0)"), (a3, 1, "GENTLE TURN (1)")):
            self._grouped_bars(ax, labels, [("precision", [r["test"][f"p{c}"] for r in recs]), ("recall", [r["test"][f"r{c}"] for r in recs]),
                                            ("F1", [r["test"][f"f{c}"] for r in recs])], pc)
            self._ax(ax, f"Class {nm}", None, None)
            self._legend(ax, loc="lower right")
        fig.suptitle("Figure 4 - TEST metrics (probability >= threshold for LR/MLP, decision score >= 0 for the SVM)", color=t["fg"], fontsize=11)
        self.canvases["test"].draw_idle()

    def draw_slice(self):
        name = self.v_slice.get()
        rec = next((r for r in self.models.values() if r["name"] == name), None)
        if rec is None:
            return self._placeholder("slice", "Train the models, then pick an MLP above")
        ds, t = self.ds, self.T
        fig = self._fig("slice")
        ax = fig.subplots()
        phi_all, r_all = ds.X[:, IDX_PHI], ds.X[:, IDX_R]
        pr, rr = np.linspace(phi_all.min() - 0.2, phi_all.max() + 0.2, 220), np.linspace(r_all.min() - 0.03, r_all.max() + 0.03, 220)
        PG, RG = np.meshgrid(pr, rr)
        Z = np.zeros((PG.size, 12))                                    # all other inputs = 0 (training means)
        Z[:, IDX_PHI] = (PG.ravel() - ds.mean[IDX_PHI]) / ds.std[IDX_PHI]
        Z[:, IDX_R] = (RG.ravel() - ds.mean[IDX_R]) / ds.std[IDX_R]
        P = rec["score"](Z).reshape(PG.shape)
        cf = ax.contourf(PG, RG, P, levels=np.linspace(0, 1, 21), cmap="coolwarm", alpha=0.9)
        ax.contour(PG, RG, P, levels=[0.5], colors=[t["fg"]], linewidths=2, linestyles="--")
        cb = fig.colorbar(cf, ax=ax)
        cb.set_label("P(GENTLE TURN | phi, r)", color=t["fg"])
        cb.ax.tick_params(colors=t["fg"])
        if self.v_overlay.get():
            Xr, yy = ds.Xraw["val"], ds.ys["val"]
            for c, col in ((0, t["c0"]), (1, t["c1"])):
                ax.scatter(Xr[yy == c, IDX_PHI], Xr[yy == c, IDX_R], s=10, c=col, edgecolors=t["fg"], linewidths=0.3, alpha=0.7, label=f"val: {CLASS_NAMES[c]}")
            self._legend(ax, loc="upper left")
        self._ax(ax, f"Figure 5 - {rec['name']}: probability slice (other 10 standardised inputs held at 0)", "phi (rad)", "r (rad/s)")
        ax.grid(False)
        self.canvases["slice"].draw_idle()

    def _mlp_recs(self):
        """Trained MLPs (0 hidden layers included) ordered by depth, then size."""
        return sorted([r for r in self.models.values() if r.get("hist")], key=lambda r: (r["hidden"], r["n_params"]))

    def draw_depth(self):
        recs = self._mlp_recs()
        if len(recs) < 2:
            return self._placeholder("depth", "Train the models to see what extra layers cost")
        t = self.T
        fig = self._fig("depth")
        axes = fig.subplots(2, 2).ravel()
        labels = [f"{r['short']}\n({r['hidden']} hid)" for r in recs]
        cols = [self._color(r["key"]) for r in recs]
        x = np.arange(len(recs))

        def bars(ax, vals, title, ylabel, fmt_="{:.0f}", log=False):
            b = ax.bar(x, vals, color=cols)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            if log:
                ax.set_yscale("log")
            for bi, v in zip(b, vals):
                ax.text(bi.get_x() + bi.get_width() / 2, v, fmt_.format(v), ha="center", va="bottom", fontsize=8, color=t["fg"])
            ax.margins(y=0.15)
            self._ax(ax, title, None, ylabel)

        bars(axes[0], [r["n_params"] for r in recs], "1. Trainable parameters (weights + biases)", "count", "{:,.0f}", log=True)
        bars(axes[1], [r["time"] for r in recs], "2. Training time (this computer)", "seconds", "{:.1f}")
        bars(axes[2], [r["val_loss"] - r["train_loss"] for r in recs], "3. Gap = val loss - train loss (bigger = more overfitting;\nthe 0-hidden model underfits, so its gap is not overfitting)", "BCE gap", "{:.4f}")
        bars(axes[3], [r["hist"]["best_epoch"] for r in recs], "4. Epochs needed to reach the best model", "epoch", "{:.0f}")
        fig.suptitle("Figure 6 - what do extra layers cost?  (more layers = more parameters, more time, more risk; not automatically a better score)",
                     color=t["fg"], fontsize=10.5)
        self.canvases["depth"].draw_idle()

    def layer_stats(self, rec):
        """Per hidden layer: neurons, % dead ReLU units, mean fraction of neurons that fire, on VALIDATION data."""
        net = rec["net"]
        _, acts = net.forward(self.ds.Xs["val"])
        out = []
        for k in range(1, len(net.sizes) - 1):                      # hidden layers only
            a = acts[k]
            out.append(dict(layer=k, n=a.shape[1], dead=float(np.mean(a.max(axis=0) <= 0) * 100),
                            active=float(np.mean(a > 0) * 100)))
        return out

    def draw_layers(self):
        name = self.v_insp.get()
        rec = next((r for r in self.models.values() if r["name"] == name and r.get("net")), None)
        if rec is None or not rec["hidden"]:
            return self._placeholder("layers", "Train the models, then pick a network above")
        t = self.T
        fig = self._fig("layers")
        gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1.1, 1.1])
        a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        W0 = rec["net"].W[0]
        vmax = np.abs(W0).max()
        im = a1.imshow(W0, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        a1.set_yticks(range(12))
        a1.set_yticklabels(FEATURES, fontsize=8.5, color=t["fg"])
        a1.set_xticks(range(W0.shape[1]))
        a1.set_xticklabels([str(i + 1) for i in range(W0.shape[1])], fontsize=7 if W0.shape[1] > 24 else 8.5, color=t["fg"])
        a1.set_xlabel("neuron number in hidden layer 1", color=t["fg"])
        a1.set_title("A. Layer-1 weights: which inputs each neuron listens to\n(red = positive, blue = negative, pale = ignores it)",
                     color=t["fg"], fontsize=9.5, fontweight="bold")
        cb = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02)
        cb.ax.tick_params(colors=t["fg"])
        a1.set_facecolor(t["panel"])
        for sp in a1.spines.values():
            sp.set_color(t["sub"])
        st = self.layer_stats(rec)
        ly = [f"L{s['layer']}\n({s['n']})" for s in st]
        a2.barh(ly, [s["active"] for s in st], color=self._color(rec["key"]))
        a2.invert_yaxis()
        a2.set_xlim(0, 100)
        for i, s in enumerate(st):
            a2.text(s["active"] + 1, i, f"{s['active']:.0f}%", va="center", fontsize=8.5, color=t["fg"])
        self._ax(a2, "B. How much of each layer is\nswitched on (ReLU > 0)", "% of (sample, neuron) pairs active", "hidden layer (neurons)")
        a3.barh(ly, [s["dead"] for s in st], color=t["c1"])
        a3.invert_yaxis()
        a3.set_xlim(0, 100)
        for i, s in enumerate(st):
            a3.text(s["dead"] + 1, i, f"{s['dead']:.0f}%", va="center", fontsize=8.5, color=t["fg"])
        self._ax(a3, "C. Dead neurons (never fire\non validation data)", "% of neurons in the layer", None)
        fig.suptitle(f"Figure 7 - layer inspector: {rec['name']}   [{rec['arch']}]", color=t["fg"], fontsize=10.5)
        self.canvases["layers"].draw_idle()

    # ---------------------------------------------------------------- tables
    def _fill_tree(self, tree, cols, rows, first_w=190, w=135):
        tree["columns"] = cols
        for i, c in enumerate(cols):
            tree.heading(c, text=c)
            tree.column(c, width=first_w if i == 0 else w, anchor="w" if i == 0 else "center", stretch=True)
        tree.delete(*tree.get_children())
        for r in rows:
            tree.insert("", "end", values=r)

    def refresh_tables(self):
        recs = list(self.models.values())
        cols = ["Metric"] + [r["name"] for r in recs] if recs else ["Metric"]

        def tv(r, f):
            return f(r["test"]) if r["test"] else "-"
        rows = [["Test accuracy"] + [tv(r, lambda m: fmt(m["acc"])) for r in recs],
                ["STRAIGHT  P / R / F1"] + [tv(r, lambda m: f"{m['p0']:.3f} / {m['r0']:.3f} / {m['f0']:.3f}") for r in recs],
                ["GENTLE TURN  P / R / F1"] + [tv(r, lambda m: f"{m['p1']:.3f} / {m['r1']:.3f} / {m['f1']:.3f}") for r in recs],
                ["Test ROC-AUC"] + [tv(r, lambda m: fmt(m["auc"])) for r in recs]]
        self._fill_tree(self.tree_test, cols, rows, first_w=170, w=165)
        vcols = ["Model", "Architecture", "Params", "Time (s)", "Best epoch / ran", "Train BCE (best)", "Best val BCE", "Gap (val-train)",
                 "Val acc", "Val F1 (macro)", "Val AUC"]
        vrows = []
        for r in recs:
            h = r["hist"]
            tl, vl = r.get("train_loss"), r.get("val_loss")
            vrows.append([r["short"], r["arch"], r["n_params"], f"{r['time']:.1f}" if h else "-",
                          f"{h['best_epoch']} / {h['stopped']}" if h else "-",
                          fmt(tl) if tl is not None else "-", fmt(vl) if vl is not None else "-",
                          fmt(vl - tl, 4) if tl is not None and vl is not None else "-",
                          fmt(r["val"]["acc"]), fmt(r["val"]["f1_macro"]), fmt(r["val"]["auc"])])
        self._fill_tree(self.tree_val, vcols, vrows, first_w=80, w=95)
        self.tree_val.column("Architecture", width=330)
        self.lbl_selected.configure(text=(f"Selected by lowest validation BCE: {self.models[self.selected]['name']} "
                                          f"({self.models[self.selected]['arch']})") if self.selected else "")

    # ---------------------------------------------------------------- interpretation
    def refresh_interpretation(self):
        self.txt_interp.delete("1.0", "end")
        self.txt_interp.insert("end", self.build_interpretation())

    def _g(self, key, split, metric):
        r = self.models.get(key)
        if not r or not r.get(split):
            return None
        return r[split][metric]

    def build_interpretation(self):
        M, g = self.models, self._g
        if not M:
            return "Train the models first - the answers below are filled with your own numbers.\n"
        L = []
        add = L.append
        gv = lambda k, m: fmt(g(k, "val", m))
        gt = lambda k, m: fmt(g(k, "test", m))
        T = self.test_done

        add("INTERPRETATION  (numbers are taken from the current run; re-read them and put the answers in your own words)\n" + "=" * 100)
        add("\n1. Logistic regression vs linear SVM.\n"
            "   Logistic regression minimises cross-entropy (it estimates a probability through a sigmoid); a linear SVM maximises the margin\n"
            "   with hinge loss. Both end with a score w.x + b and a flat boundary w.x + b = 0, so both can only cut the 12-D space with ONE\n"
            "   hyperplane. They share the same limitation because the shape of the boundary, not the loss, is the problem.")
        add(f"\n2. Does the one-hidden-layer MLP beat both linear baselines?\n"
            f"   Validation  acc / AUC:  LR {gv('LR','acc')} / {gv('LR','auc')}   SVM {gv('SVM','acc')} / {gv('SVM','auc')}   MLP-1 {gv('MLP1','acc')} / {gv('MLP1','auc')}")
        if T:
            add(f"   Test        acc / AUC:  LR {gt('LR','acc')} / {gt('LR','auc')}   SVM {gt('SVM','acc')} / {gt('SVM','auc')}   MLP-1 {gt('MLP1','acc')} / {gt('MLP1','auc')}")
        else:
            add("   (test numbers appear after 'Evaluate on TEST')")
        add("   If MLP-1 is clearly higher on validation first and then on test, the nonlinear boundary is helping.")
        add("\n3. Why do linear models struggle when left AND right turns are both 'GENTLE TURN'?\n"
            "   Left turns sit at positive (phi, r), right turns at negative (phi, r), and STRAIGHT sits near (0, 0) in between. One class is on\n"
            "   BOTH sides of the other class, so no single straight line can put turns on one side and straight flight on the other.\n"
            "   What matters is the MAGNITUDE of r (or phi), not its sign.")
        add("\n4. Role of ReLU.\n"
            "   ReLU(a) = max(0, a) bends the mapping. Two ReLU units give |r| = ReLU(r) + ReLU(-r), a quantity that is large for both turn\n"
            "   directions. Without ReLU, every layer is linear and a stack of linear layers collapses into ONE linear layer, so the network\n"
            "   would be no better than logistic regression.")
        d = None
        if g("LR", "val", "acc") is not None and g("MLP0", "val", "acc") is not None:
            d = abs(g("LR", "val", "acc") - g("MLP0", "val", "acc"))
        add(f"\n5. Does MLP-0 (no hidden layer) reproduce logistic regression?\n"
            f"   Val acc: LR {gv('LR','acc')} vs MLP-0 {gv('MLP0','acc')}; val AUC: LR {gv('LR','auc')} vs MLP-0 {gv('MLP0','auc')}"
            + (f"  (difference in accuracy {d:.3f})." if d is not None else ".")
            + "\n   They are the same model class (12 -> 1 logit + sigmoid), so they should match closely. If not, check preprocessing,\n"
              "   weight decay, initialisation and early stopping.")
        v1, v2 = M.get("MLP1"), M.get("MLP2")
        if v1 and v2:
            helps = v2["val_loss"] < v1["val_loss"] * 0.7 and (v1["val"]["acc"] < v2["val"]["acc"] - 0.005)
            better = "improves" if helps else "does not meaningfully improve"
            why = ("   The extra layer gives a measurably better validation result here (compare the accuracy/AUC in Fig 2 as well as the loss)."
                   if helps else
                   "   One hidden layer of 16 ReLU units can already build |r|-like features, which is all this problem needs; a loss that only\n"
                   "   shrinks from e.g. 0.006 to 0.002 while accuracy stays ~100% is not a real gain. Extra depth adds parameters but little new information.")
            add(f"\n6. Does a second hidden layer help?\n"
                f"   Val acc: MLP-1 {v1['val']['acc']:.3f} vs MLP-2 {v2['val']['acc']:.3f};  best val BCE: MLP-1 {v1['val_loss']:.4f} vs MLP-2 {v2['val_loss']:.4f}"
                f" -> the second layer {better} the result.\n" + why)
        add("\n7. Training vs validation loss (underfitting / convergence / overfitting):")
        for r in M.values():
            if not r["hist"]:
                continue
            h = r["hist"]
            tr, va = r["train_loss"], r["val_loss"]
            if tr > 0.45:
                verdict = "both losses stay high -> UNDERFITTING (model too simple, as expected for a linear model)"
            elif h["best_epoch"] >= h["stopped"] - 1 and h["stopped"] >= self.hp_used["epochs"]:
                verdict = "still improving at the epoch limit -> NOT fully converged"
            elif va - tr > 0.05:
                verdict = "validation above train -> some OVERFITTING (flight-to-flight gap)"
            else:
                verdict = "curves close together -> good CONVERGENCE, little overfitting"
            add(f"   {r['short']:6s} best epoch {h['best_epoch']:3d} (ran {h['stopped']:3d}), train {tr:.4f}, val {va:.4f}: {verdict}")
        if T:
            sel = M.get(self.selected) or v1
            if sel and sel.get("test"):
                m = sel["test"]
                low = 0 if m["r0"] < m["r1"] else 1
                cm = m["cm"]
                add(f"\n8. Which class has the lower recall? ({sel['name']}, test)\n"
                    f"   Recall STRAIGHT {m['r0']:.3f}, recall GENTLE TURN {m['r1']:.3f} -> lower recall: {CLASS_NAMES[low]}.\n"
                    f"   Confusion matrix [[TN, FP],[FN, TP]] = {cm.tolist()}: FP = straight flight called a turn, FN = turns missed. "
                    "Errors are expected near mode transitions, where the state is still between the two regimes.")
        else:
            add("\n8. Lower-recall class: available after 'Evaluate on TEST'.")
        mlps = [r for r in M.values() if r["hist"] and r["hidden"] >= 0]
        if mlps:
            lt = min(mlps, key=lambda r: min(r["hist"]["train"]))
            lv = min(mlps, key=lambda r: r["val_loss"])
            add(f"\n9. Does the lowest training loss mean the best validation loss?\n"
                f"   Lowest training loss: {lt['short']} ({min(lt['hist']['train']):.4f}); lowest validation loss: {lv['short']} ({lv['val_loss']:.4f}) "
                f"-> {'same model' if lt is lv else 'different models'}.\n"
                "   Training loss only measures fit to flights already seen; a bigger model can always push it down by memorising those flights.\n"
                "   Validation loss (unseen flights) tells whether the model generalises.")
            order = ", ".join(f"{r['short']} {r['val_loss']:.4f}" for r in sorted(mlps, key=lambda r: r["val_loss"]))
            add(f"\n10. Did deeper networks consistently improve performance?\n"
                f"   Best validation BCE (low to high): {order}.\n"
                "   More layers add capacity but also more parameters to fit, harder optimisation and more chance of overfitting; once the pattern\n"
                "   is captured, extra depth gives diminishing or negative returns.")
        add("\n11. Why the exact same flight-level split for every model?\n"
            "   Differences in scores must come from the MODEL, not from an easier/harder test set. Splitting by flight (not by row) also stops\n"
            "   neighbouring snapshots of one flight leaking between train and test, which would inflate accuracy.")
        add("\n12. Does this MLP use temporal information?\n"
            "   No. Each row is ONE 12-variable snapshot; flight_id, time and past/future states are excluded, so the model cannot see history.\n"
            "   To use a sequence, stack the last k snapshots (or velocities/differences) as input, or use a recurrent / 1-D convolutional /\n"
            "   transformer model, with windows built inside each flight and the split still done by flight.")
        add(self._depth_cost_text())
        ext = M.get("LRABS")
        if ext:
            add(f"\nOptional extension - feature engineering (LR + |r|):\n"
                f"   Val acc/AUC: LR {gv('LR','acc')}/{gv('LR','auc')}  ->  LR+|r| {gv('LRABS','acc')}/{gv('LRABS','auc')}  vs MLP-1 {gv('MLP1','acc')}/{gv('MLP1','auc')}."
                + (f"\n   Test acc: LR {gt('LR','acc')}, LR+|r| {gt('LRABS','acc')}, MLP-1 {gt('MLP1','acc')}." if T else "")
                + "\n   If LR+|r| jumps close to the MLP, the MLP is learning the same useful nonlinearity automatically from the raw inputs.")
        add("\n" + "=" * 100 + "\nCONCLUSION (template filled from your run)")
        sel = M.get(self.selected)
        add("   Logistic regression and the linear SVM use different objectives (probability estimation vs margin maximisation) but both learn a\n"
            "   single hyperplane, so both are limited when the same class lies on both sides of the straight-flight region. "
            f"On validation they reach acc {gv('LR','acc')} (LR) and {gv('SVM','acc')} (SVM).")
        if sel:
            add(f"   The MLP adds ReLU hidden units, which let it combine state variables nonlinearly; the validation loss picked {sel['name']} "
                f"(acc {fmt(sel['val']['acc'])}, AUC {fmt(sel['val']['auc'])}). Adding more depth is not automatically better; "
                "see the learning curves and the validation comparison.")
        if T and sel:
            add(f"   Final test result for {sel['short']}: accuracy {fmt(sel['test']['acc'])}, AUC {fmt(sel['test']['auc'])}, "
                f"compared with LR {gt('LR','acc')} and SVM {gt('SVM','acc')}.")
        add("\n" + "=" * 100 + "\nSUBMISSION CHECKLIST")
        ds = self.ds
        hp = self.hp_used or {}
        add(f"   [x] Dataset: {ds.source}")
        add(f"   [x] Flight split: train {ds.ids['train'].tolist()} | val {ds.ids['val'].tolist()} | test {ds.ids['test'].tolist()}")
        add(f"   [{'x' if ds.disjoint() else ' '}] Flight IDs disjoint across train/val/test: {ds.disjoint()}")
        add(f"   [x] Settings: ReLU hidden activation, width {hp.get('width')}, Adam, lr {hp.get('lr')}, batch {hp.get('batch')}, max epochs {hp.get('epochs')}, "
            f"weight decay {hp.get('wd')}, patience {hp.get('patience')}, threshold {hp.get('thr')}, init seed {hp.get('seed')} (+ hidden-layer count), no dropout / batch-norm")
        add("   [x] Learning curves (Fig 1), validation comparison (Fig 2), confusion matrices (Fig 3), test metrics (Fig 4), optional slice (Fig 5)")
        add(f"   [{'x' if T else ' '}] Test set evaluated once, after freezing all choices")
        add("   [ ] Write your own short answers + conclusion in the report")
        return "\n".join(L) + "\n"

    def _depth_cost_text(self):
        recs = self._mlp_recs()
        if len(recs) < 2:
            return ""
        L = ["\n" + "=" * 100, "WHAT YOU LOSE BY USING MANY LAYERS  (numbers from your run - see Fig 6)",
             f"   {'Network':<26}{'Hidden layers':>14}{'Params':>9}{'Time (s)':>10}{'Best epoch':>12}{'Gap val-train':>15}{'Val acc':>9}"]
        for r in recs:
            L.append(f"   {r['name'][:25]:<26}{r['hidden']:>14}{r['n_params']:>9,}{r['time']:>10.1f}{r['hist']['best_epoch']:>12}"
                     f"{r['val_loss'] - r['train_loss']:>15.4f}{r['val']['acc']:>9.3f}")
        lo, hi = recs[0], recs[-1]
        L.append(f"\n   From {lo['short']} to {hi['short']}: parameters x{hi['n_params'] / max(lo['n_params'], 1):.0f}, "
                 f"training time x{hi['time'] / max(lo['time'], 1e-6):.1f}, validation accuracy {lo['val']['acc']:.3f} -> {hi['val']['acc']:.3f}.")
        best_acc = max(r["val"]["acc"] for r in recs)
        small = next(r for r in recs if r["val"]["acc"] >= best_acc - 0.005)       # recs are ordered small -> big
        bigger = [r for r in recs if (r["hidden"], r["n_params"]) > (small["hidden"], small["n_params"])]
        L.append(f"   On THIS data: the smallest network within 0.005 of the best validation accuracy ({best_acc:.3f}) is {small['name']} "
                 f"({small['n_params']:,} params). " + (f"Every bigger network ({', '.join(r['short'] for r in bigger)}) costs more parameters and time "
                 "without a real accuracy gain - that extra cost is exactly what you lose." if bigger else "No bigger network was trained."))
        L.append("""
   The cost, in simple words:
   1. More parameters. Each layer adds (inputs x neurons + neurons) numbers to learn. Doubling the width roughly quadruples a layer.
   2. Slower training. Every epoch does more maths, so time per epoch grows with layers (see time column).
   3. Overfitting risk. A big network can memorise the training flights. Sign: training loss keeps falling but validation loss stops
      or rises, so the gap (val - train) grows.
   4. Harder to train. Gradients must travel back through every layer. With many ReLU layers some neurons "die" (always 0, Fig 7 C) and
      learning slows or stalls; deeper nets often need more epochs or a better learning rate.
   5. Harder to explain. One hidden layer can be read neuron by neuron; five layers cannot.
   6. Needs more data. This dataset has only 35 training flights, so a very deep net has far more weights than evidence.
   Rule of thumb: pick the SMALLEST network whose validation score is as good as the biggest one (Occam's razor).""")
        L.append("\n" + "=" * 100 + "\nHOW TO INTERPRET THE LAYERS  (use Fig 7 together with this guide)")
        L.append("""   Think of the network as a team passing notes down a line:
   * Input layer (12 numbers): the raw snapshot - x, y, z, vx, vy, vz, phi, theta, psi, p, q, r.
   * Hidden layer 1: each neuron makes ONE simple "question" about the inputs, e.g. "is r positive?" or "is phi large and negative?".
     Fig 7 A shows this: a strong red/blue cell means that neuron cares about that input; a pale row (e.g. x, y, z) means ignored.
     For this problem you should see phi and r (and maybe p) with the strongest colours, because they separate turn from straight.
   * Hidden layer 2: combines layer-1 answers, e.g. "r is positive OR r is negative" = "turning either way" (the |r| idea).
   * Deeper layers: combine combinations. Useful only if the problem needs it; here it mostly does not, so extra layers repeat the same job.
   * Output neuron: adds everything into one number (logit); sigmoid turns it into P(GENTLE TURN). Above 0.5 = turn.
   Reading Fig 7:
   * Panel A (weights): which inputs layer 1 listens to.
   * Panel B (% active): neurons that fire for a sample. Healthy is roughly 20-70%. Near 100% = layer is almost linear (ReLU unused).
     Near 0% = the layer is mostly silent.
   * Panel C (dead neurons): neurons that never fire on any validation sample. A few are normal; more than ~30% in a layer means wasted
     capacity - usually a sign the network is deeper or wider than needed.""")
        insp = self.models.get(self.selected) if self.selected else None
        deepest = recs[-1]
        for tag, r in (("Selected network", insp), ("Deepest network", deepest)):
            if r and r.get("net") and r["hidden"]:
                st = self.layer_stats(r)
                L.append(f"\n   {tag} ({r['name']}): " + "; ".join(
                    f"L{s['layer']} {s['n']} neurons, {s['active']:.0f}% active, {s['dead']:.0f}% dead" for s in st))
        return "\n".join(L)

    # ---------------------------------------------------------------- export
    def export_all(self):
        if not self.models:
            messagebox.showinfo("Export", "Train the models first.")
            return
        folder = filedialog.askdirectory(title="Choose output folder")
        if not folder:
            return
        for key, fig in self.figs.items():
            fig.savefig(os.path.join(folder, f"lab08_{key}.png"), dpi=170, facecolor=fig.get_facecolor())
        recs = list(self.models.values())
        with open(os.path.join(folder, "lab08_results_table.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Metric"] + [r["name"] for r in recs])
            for lab, fn in (("Test accuracy", lambda m: m["acc"]), ("STRAIGHT precision", lambda m: m["p0"]), ("STRAIGHT recall", lambda m: m["r0"]),
                            ("STRAIGHT F1", lambda m: m["f0"]), ("GENTLE TURN precision", lambda m: m["p1"]), ("GENTLE TURN recall", lambda m: m["r1"]),
                            ("GENTLE TURN F1", lambda m: m["f1"]), ("Test ROC-AUC", lambda m: m["auc"])):
                w.writerow([lab] + [f"{fn(r['test']):.4f}" if r["test"] else "" for r in recs])
            w.writerow([])
            w.writerow(["Validation metric"] + [r["name"] for r in recs])
            for lab, k in (("Val accuracy", "acc"), ("Val F1 macro", "f1_macro"), ("Val ROC-AUC", "auc")):
                w.writerow([lab] + [f"{r['val'][k]:.4f}" for r in recs])
        with open(os.path.join(folder, "lab08_interpretation.txt"), "w", encoding="utf-8") as f:
            f.write(self.build_interpretation())
        with open(os.path.join(folder, "lab08_config.json"), "w") as f:
            json.dump(dict(data=self.ds.source, hyperparameters=self.hp_used,
                           split={k: v.tolist() for k, v in self.ds.ids.items()},
                           models={r["name"]: dict(arch=r["arch"], params=r["n_params"], best_epoch=(r["hist"] or {}).get("best_epoch"))
                                   for r in recs}), f, indent=2)
        self.export_csv(os.path.join(folder, "lab08_dataset.csv"))
        self.log(f"Exported figures, tables, interpretation, config and dataset to {folder}")
        self.status("Exported to: " + folder)


class _TextProxy:
    """Thin wrapper so a Text with its scrollbar frame can be packed/used like one widget."""

    def __init__(self, text, wrap):
        self._t, self._w = text, wrap

    def pack(self, **kw):
        self._w.pack(**kw)

    def insert(self, *a):
        self._t.insert(*a)

    def delete(self, *a):
        self._t.delete(*a)

    def see(self, *a):
        self._t.see(*a)


if __name__ == "__main__":
    App().mainloop()

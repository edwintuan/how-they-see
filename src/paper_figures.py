#!/usr/bin/env python
"""Figures of the short paper, drawn from the saved data at the paper's text width (6.5 in).

    python paper_figures.py --data DATA_DIR --out OUT_DIR

DATA_DIR holds
    sensors_opt.npz         best sensors of the exact linear and nonlinear scores at the 8 training noise levels
    theory_staircases.json  best sensor per noise level (36 levels) for each kind of summary
    landscape.json          resting points of the exact scores (ends of gradient ascents), per objective and noise level
    runs/<group>.json|.npz  one pair per training group, as written by sensor_jepa.py

World: 32 points on a ring, 15 wavenumbers x (cos, sin) = 30 modes; mode k is a first-order autoregressive
Gaussian process with one-step correlation rho_k = exp(-(0.012 k^2 + 0.03)) and variance s_k proportional to
(1 + k)^1.5 (mean 1). Sensor: 4 unit-norm readouts plus independent Gaussian noise of variance sigma^2.
Each fig_* function returns a matplotlib figure; main() saves them as PNG files.
"""
import argparse
import itertools
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

D64 = torch.float64
KS = np.arange(1, 16)
RHO_K = np.exp(-(0.012 * KS**2 + 0.03))
S_K = (1.0 + KS) ** 1.5 / ((1.0 + KS) ** 1.5).mean()
RHO = torch.tensor(np.repeat(RHO_K, 2), dtype=D64)
SVAR = torch.tensor(np.repeat(S_K, 2), dtype=D64)
_phi = np.zeros((32, 30))
for _i, _k in enumerate(KS):
    _phi[:, 2 * _i] = np.sqrt(2 / 32) * np.cos(2 * np.pi * _k * np.arange(32) / 32)
    _phi[:, 2 * _i + 1] = np.sqrt(2 / 32) * np.sin(2 * np.pi * _k * np.arange(32) / 32)
PHI = torch.tensor(_phi, dtype=D64)
# exponents of all products of powers of the 4 canonical correlations, total degree 1..8
MI = torch.tensor([n for n in itertools.product(range(9), repeat=4) if 1 <= sum(n) <= 8], dtype=D64)

TEXT_W = 6.5
RED, GREY_BAND, GREY = "#C8452C", "#BDBDBD", "#6B6B6B"
TRAINABLE = ["learn", "init_lin", "init_nl"]
XT = [".003", ".01", ".03", ".1", ".3", ".6", "1", "3"]
NOISE = r"readout noise variance $\sigma^2$"
BREADTH = r"modes read, $n_{\mathrm{eff}}$"


# ---------------------------------------------------------------- exact scores
def canon(W, sig2):
    """canonical correlations of readouts at consecutive times; W: (M, 4, 30) unit rows in mode coordinates"""
    Sy = (W * SVAR) @ W.mT + sig2 * torch.eye(4, dtype=D64)
    C = (W * (RHO * SVAR)) @ W.mT
    L = torch.linalg.cholesky(Sy)
    X = torch.linalg.solve_triangular(L, C, upper=False)
    Mm = torch.linalg.solve_triangular(L, X.mT, upper=False).mT
    return torch.linalg.eigvalsh(0.5 * (Mm + Mm.mT)).flip(-1).clamp_min(1e-12)


def score(W, sig2, d, kind):
    """exact best score of a whitened d-slot summary: 'lin' = sum of squared canonical correlations;
    'nl' = sum of the d largest squared products of powers of the canonical correlations (Hermite spectrum)"""
    r = canon(W, sig2)
    if kind == "lin":
        return (r**2).sum(-1)
    return torch.exp((2 * torch.log(r)) @ MI.T).topk(d, dim=-1).values.sum(-1)


def n_eff(W):
    p = torch.linalg.svdvals(W) ** 2
    return p.sum(-1) ** 2 / (p**2).sum(-1)


# ---------------------------------------------------------------- training runs
def per_model(run_dir, name, sens):
    """one row per trained model: sensor breadth, exact scores of its sensor, achieved score, Hermite-degree shares"""
    z = np.load(f"{run_dir}/{name}.npz")
    meta = json.load(open(f"{run_dir}/{name}.json"))
    g, ev = meta["group"], meta["eval"]
    d = int(g.get("d", 4))
    lv = [round(float(v), 6) for v in sens["levels"]]
    jstar_lin = dict(zip(lv, sens["J_lin"]))
    jstar_nl = dict(zip(lv, sens["J_nl4"] if d == 4 else sens["J_nl8"]))
    Wp = torch.tensor(z["S"], dtype=D64) @ PHI
    rows = []
    for i, s2 in enumerate(meta["sig2"]):
        key = round(float(s2), 6)
        rows.append(dict(group=name, enc=g.get("enc", "mlp"), reg=g.get("reg", "cov"), lam=g.get("lam"), d=d, H=g.get("H", 64), steps=g["steps"],
                         mode=meta["mode"][i], sig2=float(s2), seed=meta["seed"][i], idx=i, neff=float(n_eff(Wp[i:i + 1])),
                         J_ach=ev["J_ach"][i], J_lin_S=float(score(Wp[i:i + 1], float(s2), d, "lin")), J_nl_S=float(score(Wp[i:i + 1], float(s2), d, "nl")),
                         Jstar_lin=float(jstar_lin[key]), Jstar_nl=float(jstar_nl[key]),
                         w1=ev["w1"][i], w2=ev["w2"][i], w3=ev["w3"][i]))
    return pd.DataFrame(rows)


def breadth_over_time(run_dir, name):
    """sensor breadth at every logged step: returns steps (T,), breadth (T, M), modes (M,), noise (M,)"""
    z = np.load(f"{run_dir}/{name}.npz")
    meta = json.load(open(f"{run_dir}/{name}.json"))
    S = torch.tensor(z["snaps"], dtype=D64) @ PHI
    ne = np.stack([n_eff(S[t]).numpy() for t in range(S.shape[0])])
    return z["tr_step"], ne, np.array(meta["mode"]), np.array(meta["sig2"])


def race_table(df, conditions):
    """count, per condition and noise level, the runs that end with a second-order summary (share of at least 0.1)"""
    rows = []
    for label, sel in conditions:
        q = df[sel(df)]
        for lv, g in q.groupby(np.round(q.sig2, 6)):
            rows.append(dict(condition=label, sig2=float(lv), n=len(g), squared=int((g.w2 >= 0.1).sum()), neff_mean=g.neff.mean(),
                             J_vs_best_linear=(g.J_ach / g.Jstar_lin).mean()))
    return pd.DataFrame(rows)


RACE_MODES = {r"sensor lr $\times$10": ("G_speed_d4", "learn@x10"), r"sensor lr $\times$1": ("G_speed_d4", "learn"),
              r"sensor lr $\times$0.1": ("G_speed_d4", "learn@x0.1"), "sensor frozen 10k steps": ("G_warm_d4", "learn@warm10000"),
              "sensor frozen 30k steps": ("G_warm_d4", "learn@warm30000")}
RACE_CONDITIONS = [(lab, (lambda grp, mode: (lambda d: (d.group == grp) & (d["mode"] == mode)))(*gm)) for lab, gm in RACE_MODES.items()]
RACE_STYLE = dict(zip(RACE_MODES, [dict(color=RED, ls="-", lw=1.5), dict(color="black", ls="-", lw=1.0), dict(color="#555555", ls=":", lw=1.3),
                                   dict(color="#8A8A8A", ls="--", lw=1.1), dict(color="#8A8A8A", ls="-.", lw=1.1)]))


def race_traj(run_dir, noise):
    cache, out = {}, {}
    for label, (grp, mode) in RACE_MODES.items():
        if grp not in cache:
            cache[grp] = breadth_over_time(run_dir, grp)
        steps, ne, modes, sig2 = cache[grp]
        out[label] = (steps, ne[:, (modes == mode) & np.isclose(sig2, noise)])
    return out


def slot_maps(run_dir, name, i, n=400_000, seed=2, nb=31, lim=2.4):
    """rotate a trained summary to best match [v1, v2, h2(v1), v1 v2] (v: the readouts' two leading canonical variates)
    and bin each rotated slot over the (v1, v2) plane"""
    z = np.load(f"{run_dir}/{name}.npz")
    meta = json.load(open(f"{run_dir}/{name}.json"))
    sig2 = float(meta["sig2"][i])
    Wp = torch.tensor(z["S"][i], dtype=D64) @ PHI
    g = torch.Generator().manual_seed(seed)
    a0 = SVAR.sqrt() * torch.randn(n, 30, generator=g, dtype=D64)
    y = a0 @ Wp.T + np.sqrt(sig2) * torch.randn(n, 4, generator=g, dtype=D64)
    Sy = (Wp * SVAR) @ Wp.T + sig2 * torch.eye(4, dtype=D64)
    C = (Wp * (RHO * SVAR)) @ Wp.T
    L = torch.linalg.cholesky(Sy)
    X = torch.linalg.solve_triangular(L, C, upper=False)
    Mm = torch.linalg.solve_triangular(L, X.T, upper=False).T
    ev, U = torch.linalg.eigh(0.5 * (Mm + Mm.T))
    v = y @ torch.linalg.solve_triangular(L.T, U.flip(-1), upper=True)          # canonical variates, most predictable first
    h = y
    for k in range(3):                                                         # the trained summary network (GELU, two hidden layers)
        h = h @ torch.tensor(z[f"fW{k}"][i], dtype=D64).T + torch.tensor(z[f"fb{k}"][i], dtype=D64)
        if k < 2:
            h = torch.nn.functional.gelu(h)
    hc = h - h.mean(0)
    Zw = torch.linalg.solve_triangular(torch.linalg.cholesky(hc.T @ hc / n), hc.T, upper=False).T
    T = torch.stack([v[:, 0], v[:, 1], (v[:, 0] ** 2 - 1) / np.sqrt(2), v[:, 0] * v[:, 1]], 1)
    Uu, _, Vt = torch.linalg.svd(Zw.T @ T / n)
    A = (Zw @ (Uu @ Vt)).numpy()
    corr = (A * T.numpy()).mean(0) / (A.std(0) * T.numpy().std(0))
    edges = np.linspace(-lim, lim, nb + 1)
    ix, iy = np.digitize(v[:, 0].numpy(), edges) - 1, np.digitize(v[:, 1].numpy(), edges) - 1
    ok = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    cnt = np.zeros((nb, nb)); np.add.at(cnt, (iy[ok], ix[ok]), 1)
    maps = []
    for k in range(4):
        sm = np.zeros((nb, nb)); np.add.at(sm, (iy[ok], ix[ok]), A[ok, k])
        maps.append(np.where(cnt >= 20, sm / np.maximum(cnt, 1), np.nan))
    return dict(maps=maps, corr=corr, edges=edges)


def summary_terms(run_dir, name, i, n=400_000, seed=1):
    """the terms of a trained summary: squared canonical correlations of the summary at consecutive times, largest first,
    next to the exact largest terms for the same sensor (needs the network weights that sensor_jepa.py saves)"""
    z = np.load(f"{run_dir}/{name}.npz")
    meta = json.load(open(f"{run_dir}/{name}.json"))
    sig2 = float(meta["sig2"][i])
    Wp = torch.tensor(np.array(z["S"][i]), dtype=D64) @ PHI
    Sy = (Wp * SVAR) @ Wp.T + sig2 * torch.eye(4, dtype=D64)
    C = (Wp * (RHO * SVAR)) @ Wp.T
    Lg = torch.linalg.cholesky(torch.cat([torch.cat([Sy, C], -1), torch.cat([C, Sy], -1)], -2))
    yy = torch.randn(n, 8, generator=torch.Generator().manual_seed(seed), dtype=D64) @ Lg.T     # readouts at two consecutive times

    def enc(y):
        h, k = y, 0
        while f"fW{k}" in z.files:
            h = h @ torch.tensor(np.array(z[f"fW{k}"][i]), dtype=D64).T + torch.tensor(np.array(z[f"fb{k}"][i]), dtype=D64)
            if f"fW{k + 1}" in z.files:
                h = torch.nn.functional.gelu(h)
            k += 1
        return h

    z0, z1 = enc(yy[:, :4]), enc(yy[:, 4:])
    a0, a1 = z0 - z0.mean(0), z1 - z1.mean(0)
    Lz = torch.linalg.cholesky(0.5 * (a0.T @ a0 + a1.T @ a1) / n)
    Xz = torch.linalg.solve_triangular(Lz, a1.T @ a0 / n, upper=False)
    trained = torch.linalg.svdvals(torch.linalg.solve_triangular(Lz, Xz.T, upper=False).T) ** 2
    exact = torch.exp((2 * torch.log(canon(Wp[None], sig2)[0])) @ MI.T).topk(trained.numel()).values
    return trained.numpy(), exact.numpy()


# ---------------------------------------------------------------- drawing helpers
def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
                         "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
                         "axes.titlelocation": "left", "axes.titleweight": "normal", "axes.labelweight": "normal", "lines.linewidth": 1.5,
                         "patch.linewidth": 0.6, "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s, dx=-0.13, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def log_noise_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.set_xlabel(NOISE)


def _arrow(ax, p0, p1, ls="-", head=True):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>" if head else "-", mutation_scale=7, lw=0.8, color="black",
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def _box(ax, x0, y0, x1, y1, fc="white"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec="black", lw=0.8))


# ---------------------------------------------------------------- figures
def fig_setup(sens, seed=4):
    """figure 1: the ring world at two consecutive times, the shared noisy sensor, the shared encoder, the predictor and the loss"""
    W_IN, H_IN = TEXT_W - 0.08, 2.3        # the saved file adds a small margin on each side
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_IN); ax.set_ylim(0, H_IN); ax.axis("off")
    yt, yb = 1.72, 0.62
    g = np.random.default_rng(seed)
    a0 = np.sqrt(np.repeat(S_K, 2)) * g.standard_normal(30)
    a1 = np.repeat(RHO_K, 2) * a0 + np.sqrt((1 - np.repeat(RHO_K, 2) ** 2) * np.repeat(S_K, 2)) * g.standard_normal(30)
    th = 2 * np.pi * np.arange(33) / 32
    umax = np.abs(_phi @ a0).max()
    cx, r0 = 0.7, 0.24
    for y, a, lab in ((yt, a0, r"$u_t$"), (yb, a1, r"$u_{t+1}$")):
        u = _phi @ a
        uu = np.append(u, u[0])
        r = r0 + 0.075 * uu / umax
        ax.plot(cx + r0 * np.cos(th), y + r0 * np.sin(th), color=GREY_BAND, lw=0.6, zorder=1)
        ax.plot(cx + r * np.cos(th), y + r * np.sin(th), color="black", lw=0.8, zorder=2)
        ax.scatter(cx + r[:-1] * np.cos(th[:-1]), y + r[:-1] * np.sin(th[:-1]), s=5, c=u, cmap="PuOr_r", vmin=-umax, vmax=umax,
                   zorder=3, linewidths=0)
        ax.text(0.02, y, lab, ha="left", va="center", fontsize=9)
        _arrow(ax, (cx + r0 + 0.1, y), (1.36, y))
    _arrow(ax, (cx, yt - r0 - 0.1), (cx, yb + r0 + 0.1))
    ax.text(cx + 0.07, 0.5 * (yt + yb), r"$a\to\rho\,a+\xi$", ha="left", va="center", fontsize=7)
    # sensor: one box for both times
    xs0, xs1 = 1.36, 2.36
    xsc = 0.5 * (xs0 + xs1)
    _box(ax, xs0, 0.22, xs1, 2.18)
    ax.text(xsc, 2.04, r"sensor $S$", ha="center", va="center", fontsize=8)
    ax.text(xsc, 1.88, r"$y=Su+n$", ha="center", va="center", fontsize=7)
    ins = fig.add_axes([(xs0 + 0.1) / W_IN, 0.9 / H_IN, (xs1 - xs0 - 0.2) / W_IN, 0.6 / H_IN]); ins.axis("off")
    S = np.asarray(sens["S_lin"][3], float); S = S / np.linalg.norm(S, axis=1, keepdims=True)
    for i in range(4):
        ins.plot(np.arange(32), S[i] / 0.5 - 1.15 * i, color="#333333", lw=0.8)
    ax.text(xsc, 0.77, r"rows of $S$ on the ring", ha="center", va="center", fontsize=7)
    ax.text(xsc, 0.42, "4 readouts, gain 1\n" + r"noise variance $\sigma^2$", ha="center", va="center", fontsize=7, linespacing=1.3)
    xe0, xe1 = 2.72, 3.5
    for y, lab in ((yt, r"$y_t$"), (yb, r"$y_{t+1}$")):
        _arrow(ax, (xs1, y), (xe0, y))
        ax.text(0.5 * (xs1 + xe0), y + 0.06, lab, ha="center", va="bottom", fontsize=8)
    # encoder: one network for both times
    _box(ax, xe0, 0.22, xe1, 2.18)
    ax.text(0.5 * (xe0 + xe1), 1.24, r"encoder $f$", ha="center", va="center", fontsize=8)
    ax.text(0.5 * (xe0 + xe1), 1.06, "two-layer MLP,\nsame weights\nat both times", ha="center", va="top", fontsize=7, linespacing=1.3)
    xp0, xp1 = 3.88, 4.56
    _arrow(ax, (xe1, yt), (xp0, yt))
    ax.text(0.5 * (xe1 + xp0), yt + 0.06, r"$z_t$", ha="center", va="bottom", fontsize=8)
    _box(ax, xp0, yt - 0.18, xp1, yt + 0.18)
    ax.text(0.5 * (xp0 + xp1), yt, r"predictor $g$", ha="center", va="center", fontsize=8)
    # loss
    xl0, xl1, xl = 4.78, 6.36, 5.62
    ax.plot([xp1, xl], [yt, yt], color="black", lw=0.8)
    _arrow(ax, (xl, yt), (xl, 1.38))
    ax.text(5.1, yt + 0.06, r"$g(z_t)$", ha="center", va="bottom", fontsize=8)
    ax.plot([xe1, xl], [yb, yb], color="black", lw=0.8)
    _arrow(ax, (xl, yb), (xl, 0.98))
    ax.text(xe1 + 0.2, yb + 0.06, r"$z_{t+1}$", ha="center", va="bottom", fontsize=8)
    _box(ax, xl0, 0.98, xl1, 1.38, fc="#F3F3F3")
    ax.text(0.5 * (xl0 + xl1), 1.25, r"$\|g(z_t)-z_{t+1}\|^2+\lambda R(z)$", ha="center", va="center", fontsize=8)
    ax.text(0.5 * (xl0 + xl1), 1.08, r"$R$: covariance or SIGReg", ha="center", va="center", fontsize=7)
    # the gradient also reaches the sensor
    xg = 6.18
    ax.plot([xg, xg], [0.98, 0.1], color="black", lw=0.8, ls=(0, (3, 2)))
    ax.plot([xg, xsc], [0.1, 0.1], color="black", lw=0.8, ls=(0, (3, 2)))
    _arrow(ax, (xsc, 0.1), (xsc, 0.22))
    ax.text(4.55, 0.15, r"gradients train $g$, $f$ and the sensor $S$", ha="center", va="bottom", fontsize=7)
    return fig


def fig_theory(ts, sens):
    """figure 2: breadth of the optimal sensor, gain of the nonlinear summary, and the wavenumbers the optimal sensors read"""
    lv = np.array(ts["levels"], dtype=float)
    keys = ["toy_K4_lin", "toy_K4_nl4", "toy_K4_nl8", "toy_K4_chi2"]
    labs = [r"linear, $d=4$", r"nonlinear, $d=4$", r"nonlinear, $d=8$", r"nonlinear, $d=\infty$"]
    cols = ["#9A9A9A", RED, "#707070", "#4A4A4A"]
    th = {k: dict(neff=np.array([r["neff"] for r in ts["runs"][k]]), val=np.array([r["value"] for r in ts["runs"][k]]),
                  gain=np.array([r["gain_k"] for r in ts["runs"][k]])) for k in keys}
    gain = th["toy_K4_nl4"]["val"] / th["toy_K4_lin"]["val"]
    levels = [float(v) for v in sens["levels"]]
    toW = lambda S: (torch.tensor(S, dtype=D64) / torch.tensor(S, dtype=D64).norm(dim=-1, keepdim=True)) @ PHI
    codegain = [float(score(toW(sens["S_lin"][j])[None], lv_, 4, "nl")) / sens["J_lin"][j] for j, lv_ in enumerate(levels)]
    W_IN, H_IN = TEXT_W, 4.75
    fig = plt.figure(figsize=(W_IN, H_IN))
    P = lambda x0, y0, w, h: fig.add_axes([x0 / W_IN, y0 / H_IN, w / W_IN, h / H_IN])
    ax, bx = P(0.55, 2.75, 2.6, 1.65), P(3.78, 2.75, 2.6, 1.65)
    for lab, k, c, m in zip(labs, keys, cols, ["s", "o", "^", "D"]):
        focal = k == "toy_K4_nl4"
        ax.plot(lv, th[k]["neff"], marker=m, ms=3.2 if focal else 2.8, lw=1.5 if focal else 0.9, color=c, label=lab, zorder=3 if focal else 2,
                mfc=c if focal else "white", mew=0.8)
    for a_ in (ax, bx):
        log_noise_axis(a_); a_.margins(x=0.04)
    ax.set_ylabel(BREADTH); ax.set_ylim(0.75, 5.6); ax.set_yticks([1, 2, 3, 4])
    ax.set_title("Breadth of the optimal sensor"); ax.legend(loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.9, fontsize=7)
    letter(ax, "a", dx=-0.19)
    bx.axhline(1.0, color=GREY, lw=0.7, zorder=1)
    bx.plot(lv, gain, marker="o", ms=3.2, lw=1.5, color=RED, label="optimal sensor for $d=4$ nonlinear slots", zorder=3)
    bx.plot(levels, codegain, marker="s", ms=3.6, lw=0, color=GREY, mfc="white", mew=0.9, label="sensor kept at the linear optimum", zorder=2)
    bx.set_ylabel(r"score ratio $J^{\ast}_{4}/J^{\ast}_{\mathrm{lin}}$"); bx.set_ylim(0.97, 1.33); bx.set_yticks([1.0, 1.05, 1.10, 1.15, 1.20])
    bx.set_title("Gain from nonlinear slots ($d=4$)"); bx.legend(loc="upper left", handlelength=1.8, fontsize=7)
    letter(bx, "b", dx=-0.21)
    # which wavenumbers the optimal sensors read
    edges = np.concatenate([[lv[0] ** 1.5 / lv[1] ** 0.5], np.sqrt(lv[:-1] * lv[1:]), [lv[-1] ** 1.5 / lv[-2] ** 0.5]])
    kmax = 8
    cx_, dx_ = P(0.55, 0.45, 2.55, 1.45), P(3.25, 0.45, 2.55, 1.45)
    for a_, k, title in ((cx_, "toy_K4_lin", r"Linear summary, $d=4$"),
                         (dx_, "toy_K4_nl4", r"Nonlinear summary, $d=4$")):
        im = a_.pcolormesh(edges, np.arange(0.5, kmax + 1), th[k]["gain"][:, :kmax].T, cmap="Greys", vmin=0, vmax=4, shading="flat")
        log_noise_axis(a_)
        a_.set_yticks([1, 2, 3, 4, 5, 6, 7, 8]); a_.set_title(title)
        for s in a_.spines.values():
            s.set_visible(True); s.set_linewidth(0.6)
    cx_.set_ylabel(r"wavenumber $k$"); dx_.set_yticklabels([])
    letter(cx_, "c", dx=-0.19); letter(dx_, "d", dx=-0.06)
    cb = fig.colorbar(im, cax=P(5.95, 0.45, 0.08, 1.45), ticks=[0, 1, 2, 3, 4])
    cb.set_label("gain on wavenumber $k$"); cb.outline.set_visible(False)
    return fig


def fig_resting(dfs, land, levels, seed=3):
    """figure 3: breadth of trained sensors against the resting points of the exact linear and nonlinear scores.
    dfs: list of (table from per_model, objective key in land, title)"""
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(1, len(dfs), figsize=(TEXT_W, 3.1), sharey=True,
                            gridspec_kw=dict(wspace=0.07, left=0.085, right=0.995, top=0.9, bottom=0.33))
    for ax, (df, key, title) in zip(axs, dfs):
        tr = df[df["mode"].isin(TRAINABLE)]
        for j, lv in enumerate(levels):
            for ne, _ in land["lin_4"][f"{lv:g}"]:
                ax.plot([j - 0.42, j + 0.42], [ne, ne], color=GREY_BAND, lw=4.0, solid_capstyle="butt", zorder=1)
            for ne, _ in land[key][f"{lv:g}"]:
                ax.plot([j - 0.42, j + 0.42], [ne, ne], color=RED, lw=1.1, solid_capstyle="butt", zorder=2)
            q = tr[np.isclose(tr.sig2, lv)]
            xj = j + rng.uniform(-0.30, 0.30, len(q))
            h = q.w2.values >= 0.1
            ax.scatter(xj[h], q.neff.values[h], s=11, color="black", zorder=4, linewidths=0)
            ax.scatter(xj[~h], q.neff.values[~h], s=11, facecolors="white", edgecolors="black", linewidths=0.7, zorder=3)
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(XT[:len(levels)]); ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.set_ylim(0.7, 4.3); ax.set_yticks([1, 2, 3, 4]); ax.set_title(title); ax.set_xlabel(NOISE)
    axs[0].set_ylabel(BREADTH)
    for ax, s in zip(axs, "abc"):
        letter(ax, s, dx=-0.17 if s == "a" else -0.07)
    handles = [Line2D([0], [0], color=GREY_BAND, lw=4.0, label=r"resting point of the exact linear score"),
               Line2D([0], [0], color=RED, lw=1.1, label=r"resting point of the exact nonlinear score"),
               Line2D([0], [0], marker="o", ms=4, color="black", lw=0, label="trained sensor, second-order summary"),
               Line2D([0], [0], marker="o", ms=4, mfc="white", mec="black", mew=0.7, lw=0, label="trained sensor, linear summary")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.0), handlelength=2.0, columnspacing=1.6, fontsize=7)
    return fig


def fig_race(tab, traj, traj_noise=0.1, t_max=102):
    """figure 4: who learns first. a: runs ending with a second-order summary per timing condition and noise level;
    b: sensor breadth over training at one noise level"""
    order = list(RACE_MODES)
    levels = sorted(tab.sig2.unique())
    share = np.full((len(order), len(levels)), np.nan)
    text = [["" for _ in levels] for _ in order]
    for i, c in enumerate(order):
        for j, lv in enumerate(levels):
            q = tab[(tab.condition == c) & np.isclose(tab.sig2, lv)]
            if len(q):
                share[i, j] = q.squared.iloc[0] / q.n.iloc[0]
                text[i][j] = f"{int(q.squared.iloc[0])}/{int(q.n.iloc[0])}"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXT_W, 2.75),
                                 gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.27, left=0.215, right=0.985, top=0.86, bottom=0.19))
    ax.imshow(share, cmap="Reds", vmin=0, vmax=1.25, aspect="auto")
    for i in range(len(order)):
        for j in range(len(levels)):
            if text[i][j]:
                ax.text(j, i, text[i][j], ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.7 else "black")
    ax.set_xticks(range(len(levels))); ax.set_xticklabels(XT[:len(levels)]); ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.set_xlabel(NOISE); ax.set_title("Second-order summaries / runs")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    letter(ax, "a", dx=-0.44)
    for c in order:
        steps, ne = traj[c]
        for r in range(ne.shape[1]):
            bx.plot(np.asarray(steps) / 1000, ne[:, r], label=c if r == 0 else None, **RACE_STYLE[c])
    bx.set_xlim(-2, t_max); bx.set_ylim(-0.3, 4.3); bx.set_yticks([1, 2, 3, 4])
    bx.set_xlabel(r"training step ($\times 10^3$)"); bx.set_ylabel(BREADTH)
    bx.set_title(rf"Sensor breadth, $\sigma^2={traj_noise:g}$")
    bx.legend(loc="lower right", handlelength=2.4, labelspacing=0.2, borderaxespad=0.1, fontsize=7)
    letter(bx, "b", dx=-0.24)
    return fig


def fig_slots(rows):
    """figure 5: what the four slots hold. rows: list of (result of slot_maps, row title)"""
    names = [r"$v_1$", r"$v_2$", r"$h_2(v_1)$", r"$v_1 v_2$"]
    fig, axs = plt.subplots(len(rows), 4, figsize=(TEXT_W, 3.75),
                            gridspec_kw=dict(wspace=0.12, hspace=0.66, left=0.08, right=0.895, top=0.86, bottom=0.115), squeeze=False)
    for r, (sl, rowname) in enumerate(rows):
        ext = [sl["edges"][0], sl["edges"][-1]] * 2
        for k in range(4):
            ax = axs[r, k]
            im = ax.imshow(sl["maps"][k], origin="lower", extent=ext, cmap="PuOr_r", vmin=-3, vmax=3, aspect="equal", interpolation="nearest")
            ax.set_title(f"target {names[k]}, match {sl['corr'][k]:.2f}", fontsize=7)
            ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
            if k > 0:
                ax.set_yticklabels([])
            if r < len(rows) - 1:
                ax.set_xticklabels([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_linewidth(0.6)
        axs[r, 0].set_ylabel(r"$v_2$")
        axs[r, 0].text(-0.42, 1.30, "ab"[r], transform=axs[r, 0].transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
        axs[r, 0].text(-0.20, 1.30, rowname, transform=axs[r, 0].transAxes, fontsize=9, va="bottom", ha="left")
    for k in range(4):
        axs[-1, k].set_xlabel(r"$v_1$")
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.2, 0.014, 0.55]), ticks=[-3, 0, 3])
    cb.set_label("mean slot value"); cb.outline.set_visible(False)
    return fig


def fig_terms(rows, steps_label="320k steps"):
    """figure 6: each term of the trained summary relative to its exact value, sensor fixed at the narrow optimum.
    rows: list of (noise, trained terms, exact terms), one entry per run"""
    noises = sorted({r[0] for r in rows})
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(1, len(noises), figsize=(TEXT_W, 2.3), sharey=True,
                            gridspec_kw=dict(wspace=0.08, left=0.085, right=0.995, top=0.75, bottom=0.21), squeeze=False)
    axs = axs[0]
    for ax, lv in zip(axs, noises):
        ax.axhline(1.0, color=RED, lw=1.2, zorder=1)
        for _, tr, ex in [r for r in rows if r[0] == lv]:
            ax.scatter(np.arange(len(tr)) + rng.uniform(-0.2, 0.2, len(tr)), tr / ex, s=16, facecolors="white", edgecolors="black", linewidths=0.8, zorder=3)
        ax.set_xticks(range(4)); ax.set_xticklabels(["1st", "2nd", "3rd", "4th"]); ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.1, 1.18)
        ax.set_title(rf"$\sigma^2={lv:g}$"); ax.set_xlabel("term, largest first")
    axs[0].set_ylabel("learned / exact"); axs[0].set_yticks([0, 0.5, 1.0])
    fig.text(0.085, 0.95, f"Terms of the learned summary, sensor fixed at the narrow optimum, {steps_label}", fontsize=9, ha="left", va="center")
    handles = [Line2D([0], [0], color=RED, lw=1.2, label="exact value"),
               Line2D([0], [0], marker="o", ms=4.2, mfc="white", mec="black", mew=0.8, lw=0, label="one run")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(0.995, 0.86), ncol=2, handlelength=1.8, columnspacing=1.2, fontsize=7)
    return fig


def build_all(data):
    """load the data and return {file name: figure} for the six figures of the paper"""
    data = pathlib.Path(data)
    sens = dict(np.load(data / "sensors_opt.npz"))
    ts = json.load(open(data / "theory_staircases.json"))
    land = json.load(open(data / "landscape.json"))
    levels = [float(v) for v in sens["levels"]]
    runs = data / "runs"
    tabs = {g: per_model(runs, g, sens) for g in sorted(p.stem for p in runs.glob("*.json"))}
    allruns = pd.concat(tabs.values(), ignore_index=True)
    figs = {"fig1_setup.png": fig_setup(sens), "fig2_optimal_sensors.png": fig_theory(ts, sens)}
    figs["fig3_resting_points.png"] = fig_resting([(tabs["A_mlp_cov_d4"], "nl_4", r"Covariance penalty, $d=4$"),
                                                   (tabs["A_mlp_cov_d8"], "nl_8", r"Covariance penalty, $d=8$"),
                                                   (tabs["F_mlp_sig005_d4"], "nl_4", r"SIGReg, $d=4$")], land, levels)
    figs["fig4_timing.png"] = fig_race(race_table(allruns, RACE_CONDITIONS), race_traj(runs, 0.1))
    g, s = tabs["G_speed_d4"], tabs["F_mlp_sig005_d4"]
    i_cov = int(g[(g["mode"] == "learn@x10") & np.isclose(g.sig2, 0.1)].sort_values("neff").idx.iloc[0])
    i_sig = int(s[(s["mode"] == "freeze_nl") & np.isclose(s.sig2, 0.1)].idx.iloc[0])
    figs["fig5_slots.png"] = fig_slots([(slot_maps(runs, "G_speed_d4", i_cov), "Covariance penalty: summary slots rotated onto the targets"),
                                        (slot_maps(runs, "F_mlp_sig005_d4", i_sig), "SIGReg: summary slots rotated onto the targets")])
    t = tabs["F_long_d4"]
    t = t[(t["mode"] == "freeze_nl") & (t.sig2 < 0.9)]
    rows = [(round(float(s2), 3),) + summary_terms(runs, "F_long_d4", int(i)) for i, s2 in zip(t.idx, t.sig2)]
    figs["fig6_terms.png"] = fig_terms(rows)
    return figs, dict(tabs=tabs, allruns=allruns, terms=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(pathlib.Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "paper" / "figures"))
    args = ap.parse_args()
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    style()
    figs, _ = build_all(args.data)
    for name, fig in figs.items():
        fig.savefig(out / name)
        plt.close(fig)
    print("wrote", sorted(figs))


if __name__ == "__main__":
    main()

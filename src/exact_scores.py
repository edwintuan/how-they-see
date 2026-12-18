#!/usr/bin/env python
"""Exact scores of a sensor in the ring world, and the searches and tests built on them.

World: 32 sites on a ring and 30 Fourier modes (wavenumbers k = 1..15, cosine and sine). Mode k is a stationary
Gaussian AR(1) process with one-step correlation rho_k = exp(-(0.012 k^2 + 0.03)) and variance s_k proportional to
(1 + k)^1.5, normalized to mean 1. A sensor S (K rows of unit norm on the 32 sites) reads y_t = S u_t + n_t with
n_t ~ N(0, sigma^2 I); in mode coordinates the sensor is W = S Phi.

The readouts at consecutive times are jointly Gaussian. Their canonical correlations r_1 >= ... >= r_K are the
eigenvalues of Sigma^(-1/2) C Sigma^(-1/2), with Sigma = W diag(s) W^T + sigma^2 I and C = W diag(rho s) W^T. The best
score (sum of squared canonical correlations between z_t and z_{t+1}) of d centred, whitened summary features is

    lin    sum_i r_i^2                               linear summary (d >= K)
    nl     sum of the d largest r^(2n), n != 0       nonlinear summary with d slots (Hermite products)
    chi2   prod_i 1 / (1 - r_i^2) - 1                unlimited slots
    mi     -1/2 sum_i log(1 - r_i^2)                 one-step mutual information of the readouts

Usage (stored files are read from data/, new ones written to recomputed/, unless --data / --out say otherwise):

    python src/exact_scores.py check             numbers of Section 3 from the stored files (seconds)
    python src/exact_scores.py optimal-sensors   best sensors at the 8 training noise levels -> sensors_opt.npz
    python src/exact_scores.py staircases        best sensors at 36 noise levels for several summaries, worlds and
                                                 readout counts, and a Monte Carlo check -> theory_staircases.json
    python src/exact_scores.py landscape         resting points of the exact scores -> landscape.json
    python src/exact_scores.py race              linear score first, then the four-slot score (Table 6)

All computations run on a CPU in double precision.
"""
import argparse
import itertools
import json
import pathlib
import time

import numpy as np
import torch

D64 = torch.float64
ROOT = pathlib.Path(__file__).resolve().parent.parent
KS = np.arange(1, 16)
TRAIN_LEVELS = [0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 3.0]
LEVELS36 = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.5, 0.6, 0.7,
            0.8, 0.9, 1, 1.1, 1.3, 1.5, 1.7, 2, 2.2, 3, 4, 5, 7, 10, 15, 20, 30]
OBJECTIVES = [("lin", 4), ("nl", 4), ("nl", 8)]          # objectives of the resting-point landscape
RACE_STEPS = [0, 10, 30, 100, 300, 1000, 6000]


# ---------------------------------------------------------------- world and sensor
def make_world(expo=1.5, a=0.012, b=0.03):
    """one-step correlation and variance of the 30 modes; the cosine and sine modes of a wavenumber share both"""
    rho_k = np.exp(-(a * KS**2 + b))
    s_raw = (1.0 + KS) ** expo
    s_k = s_raw / s_raw.mean()
    return dict(rho=torch.tensor(np.repeat(rho_k, 2), dtype=D64), s=torch.tensor(np.repeat(s_k, 2), dtype=D64),
                rho_k=rho_k, s_k=s_k)


WORLD = make_world()


def mode_basis(N=32):
    """orthonormal Fourier modes on the ring as columns (N, 30): cos k, sin k for k = 1..15"""
    x = np.arange(N)
    phi = np.zeros((N, 30))
    for i, k in enumerate(KS):
        phi[:, 2 * i] = np.sqrt(2 / N) * np.cos(2 * np.pi * k * x / N)
        phi[:, 2 * i + 1] = np.sqrt(2 / N) * np.sin(2 * np.pi * k * x / N)
    return torch.tensor(phi, dtype=D64)


PHI = mode_basis()


def unit_rows(V):
    return V / V.norm(dim=-1, keepdim=True)


def to_modes(S):
    """sensor on the 32 sites (..., K, 32) -> its rows normalized on the sites, in mode coordinates (..., K, 30)"""
    return unit_rows(torch.as_tensor(np.asarray(S, dtype=np.float64))) @ PHI


def to_sites(W):
    """sensor in mode coordinates (..., K, 30) -> sensor on the 32 sites with unit rows"""
    return unit_rows(W) @ PHI.T


# ---------------------------------------------------------------- exact scores
def cancorr(W, sig2, world=WORLD):
    """canonical correlations of the readouts at consecutive times, largest first. W: (..., K, 30) in mode
    coordinates, rows used as given (normalize free parameters first); sig2: float or tensor broadcasting to (..., 1, 1)"""
    K = W.shape[-2]
    Sy = (W * world["s"]) @ W.mT + sig2 * torch.eye(K, dtype=W.dtype)
    C = (W * (world["rho"] * world["s"])) @ W.mT
    L = torch.linalg.cholesky(Sy)
    X = torch.linalg.solve_triangular(L, C, upper=False)
    M = torch.linalg.solve_triangular(L, X.mT, upper=False).mT
    return torch.linalg.eigvalsh(0.5 * (M + M.mT)).clamp_min(0).flip(-1)


_EXPONENTS = {}


def hermite_exponents(K, D):
    """all multi-indices n in N^K with 1 <= |n| <= D, as rows of a float tensor"""
    if (K, D) not in _EXPONENTS:
        _EXPONENTS[(K, D)] = torch.tensor([n for n in itertools.product(range(D + 1), repeat=K) if 1 <= sum(n) <= D], dtype=D64)
    return _EXPONENTS[(K, D)]


def top_terms(r, d):
    """the d largest eigenvalues r^(2n), n != 0, of the squared one-step operator, largest first, and the degree |n|
    of each. Products of total degree above d never enter the top d, so degrees up to d suffice."""
    E = hermite_exponents(r.shape[-1], d)
    lam = torch.exp(torch.log(r.clamp_min(1e-150)) @ (2 * E).T)
    top = lam.topk(d, dim=-1)
    return top.values, E.sum(1)[top.indices]


def objective(r, kind, d=None):
    """best score of a whitened summary from the canonical correlations r (..., K); see the module docstring"""
    if kind == "lin":
        return (r**2).sum(-1)
    if kind == "nl":
        return top_terms(r, d)[0].sum(-1)
    if kind == "chi2":
        return (1.0 / (1 - r**2)).prod(-1) - 1
    if kind == "mi":
        return -0.5 * torch.log(1 - r**2).sum(-1)
    raise ValueError(f"unknown objective {kind!r}")


def score(W, sig2, d=4, kind="lin", world=WORLD):
    """exact best score of a sensor W (..., K, 30), rows used as given"""
    return objective(cancorr(W, sig2, world), kind, d)


def n_eff(W):
    """breadth: participation ratio of the squared singular values of W"""
    p = torch.linalg.svdvals(W) ** 2
    return p.sum(-1) ** 2 / (p**2).sum(-1)


def gain_by_wavenumber(W):
    """squared weight on each wavenumber, cosine and sine modes and all rows summed: (..., 15)"""
    gp = (W**2).sum(-2)
    return gp[..., 0::2] + gp[..., 1::2]


def describe(W, sig2, world=WORLD):
    W = unit_rows(W)
    gk = gain_by_wavenumber(W)
    p = torch.linalg.svdvals(W) ** 2
    return dict(gain_k=gk.tolist(), neff=(p.sum(-1) ** 2 / (p**2).sum(-1)).item(), p=p.tolist(),
                meank=((gk * torch.tensor(KS, dtype=D64)).sum(-1) / gk.sum(-1)).item(), cancorr=cancorr(W, sig2, world).tolist())


# ---------------------------------------------------------------- gradient ascent on the exact scores
def ascend(W0, sig2, d=4, kind="lin", steps=4000, lr=0.03, world=WORLD):
    """Adam on the exact score over unit-row sensors, learning rate decayed to zero by a cosine schedule.
    W0: (..., K, 30); sig2: float or tensor broadcasting to (..., 1, 1). Every sensor climbs independently.
    Returns the end sensors (unit rows) and their scores."""
    V = W0.clone().requires_grad_(True)
    opt = torch.optim.Adam([V], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        J = score(unit_rows(V), sig2, d, kind, world)
        opt.zero_grad()
        (-J.sum()).backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        W = unit_rows(V)
        return W.detach(), score(W, sig2, d, kind, world)


def axis_candidates(K, levels, kind, d=None, world=WORLD, top=10, window=None):
    """best sensors whose readouts each look at a single mode (multisets of modes), scored in closed form:
    m readouts on one mode give r = rho s / (s + sigma^2 / m)"""
    modes = range(30) if window is None else window
    sets = torch.tensor(list(itertools.combinations_with_replacement(modes, K)))
    counts = torch.zeros(sets.shape[0], 30, dtype=D64)
    counts.scatter_add_(1, sets, torch.ones(sets.shape, dtype=D64))
    out = []
    for sg in levels:
        r = torch.where(counts > 0, world["rho"] * world["s"] / (world["s"] + sg / counts.clamp_min(1e-12)), torch.zeros(1, dtype=D64))
        r = r.topk(K, dim=-1).values
        vals = torch.cat([objective(r[i:i + 4000], kind, d) for i in range(0, r.shape[0], 4000)])
        idx = vals.topk(min(top, vals.numel())).indices
        out.append((sets[idx], vals[idx]))
    return out


def search(K, levels, kind, d=None, world=WORLD, W_extra=None, n_rand=16, steps=1500, window=None, seed=0):
    """best sensor at each noise level: Adam (learning rate 0.01 for `steps` steps, then 0.002 for 500 more) from the 10
    best single-mode layouts, the same with small and larger perturbations, n_rand random sensors and, if given,
    three perturbed copies of W_extra[level]. Returns one description per level and the best sensors (L, K, 30)."""
    gen = torch.Generator().manual_seed(seed)
    cands = axis_candidates(K, levels, kind, d, world, top=10, window=window)
    starts = []
    for li in range(len(levels)):
        Wax = torch.nn.functional.one_hot(cands[li][0], 30).to(D64)
        parts = [Wax, Wax + 0.05 * torch.randn(Wax.shape, generator=gen, dtype=D64),
                 Wax + 0.25 * torch.randn(Wax.shape, generator=gen, dtype=D64), torch.randn(n_rand, K, 30, generator=gen, dtype=D64)]
        if W_extra is not None:
            parts.append(W_extra[li].unsqueeze(0) + 0.02 * torch.randn(3, K, 30, generator=gen, dtype=D64))
        starts.append(torch.cat(parts))
    W = torch.stack(starts).clone().requires_grad_()                     # (L, starts, K, 30)
    sg = torch.tensor(levels, dtype=D64).view(-1, 1, 1, 1)
    opt = torch.optim.Adam([W], lr=0.01)
    for it in range(steps + 500):
        if it == steps:
            for pg in opt.param_groups:
                pg["lr"] = 0.002
        opt.zero_grad()
        (-objective(cancorr(unit_rows(W), sg, world), kind, d).sum()).backward()
        opt.step()
    with torch.no_grad():
        r = cancorr(unit_rows(W), sg, world)
        vals = objective(r, kind, d)
        deg = top_terms(r, d)[1] if kind == "nl" else None
    best = vals.argmax(1)
    Wb = unit_rows(torch.stack([W.detach()[i, best[i]] for i in range(len(levels))]))
    res = []
    for i, lv in enumerate(levels):
        dsc = describe(Wb[i], lv, world)
        dsc.update(sig2=lv, value=vals[i, best[i]].item(), best_axis_value=cands[i][1][0].item(), best_axis_set=cands[i][0][0].tolist(),
                   n_within_1e6=int((vals[i] > vals[i, best[i]] - 1e-6).sum()),
                   degrees=None if deg is None else sorted(int(v) for v in deg[i, best[i]].tolist()),
                   J_lin=float((torch.tensor(dsc["cancorr"]) ** 2).sum()))
        res.append(dsc)
    return res, Wb


# ---------------------------------------------------------------- resting points
def clusters(J, ne, tolJ=2e-4, tol_ne=0.08):
    """group end points of ascents that agree in score (relative 2e-4) and breadth (0.08)"""
    out = []
    for i in np.argsort(-J):
        for c in out:
            if abs(c["J"] - J[i]) < tolJ * max(1, abs(c["J"])) and abs(c["ne"] - ne[i]) < tol_ne:
                c["n"] += 1
                break
        else:
            out.append(dict(J=float(J[i]), ne=float(ne[i]), n=1))
    return out


def merge_points(points, tol=0.06):
    """merge (breadth, share) pairs whose breadths differ by less than tol; keep the larger share; sort by breadth"""
    out = []
    for ne, sh in sorted(points, key=lambda t: -t[1]):
        for o in out:
            if abs(o[0] - ne) < tol:
                o[1] = max(o[1], sh)
                break
        else:
            out.append([ne, sh])
    return sorted(out)


def landscape(sens, n_random=96, seed=2026, stab_seed=7):
    """resting points of the exact scores at the stored training noise levels: end points of ascents (4,000 steps,
    learning rate 0.03, cosine) from n_random random sensors and from the three stored optima (perturbed by 0.05),
    plus slow ascents (6,000 steps, learning rate 0.001) from the stored optima perturbed by 0.01.
    Returns {objective: {noise: [[breadth, share of random starts], ...]}}."""
    levels = [float(v) for v in sens["levels"]]
    named = torch.stack([torch.stack([to_modes(sens[k][j]) for k in ("S_lin", "S_nl4", "S_nl8")]) for j in range(len(levels))])
    sg = torch.tensor(levels, dtype=D64).view(-1, 1, 1, 1)
    gen = torch.Generator().manual_seed(seed)
    starts = {}
    for kind, d in OBJECTIVES:                                   # same order of random draws as one ascent per level
        per_level = []
        for j in range(len(levels)):
            W_rand = unit_rows(torch.randn(n_random, 4, 30, generator=gen, dtype=D64))
            pert = named[j] + 0.05 * torch.randn(named[j].shape, generator=gen, dtype=D64)
            per_level.append(torch.cat([W_rand, unit_rows(pert)]))
        starts[(kind, d)] = torch.stack(per_level)
    gen = torch.Generator().manual_seed(stab_seed)
    stab_starts = {(kind, d): torch.stack([unit_rows(named[j] + 0.01 * torch.randn(named[j].shape, generator=gen, dtype=D64))
                                           for j in range(len(levels))]) for kind, d in OBJECTIVES}
    land = {}
    for kind, d in OBJECTIVES:
        t0 = time.time()
        W, J = ascend(starts[(kind, d)], sg, d, kind)
        ne = n_eff(W)
        Ws, _ = ascend(stab_starts[(kind, d)], sg, d, kind, steps=6000, lr=0.001)
        ne_s = n_eff(Ws)
        key = f"{kind}_{d}"
        land[key] = {}
        for j, lv in enumerate(levels):
            cl = clusters(J[j, :n_random].numpy(), ne[j, :n_random].numpy())
            pts = [(c["ne"], c["n"] / n_random) for c in cl] + [(float(v), 0.0) for v in ne_s[j]]
            land[key][f"{lv:g}"] = [[round(float(a), 4), round(float(b), 4)] for a, b in merge_points(pts)]
        print(f"  {key}: done in {time.time() - t0:.0f} s", flush=True)
    return land


def rest_test(W, sig2, d, steps=3000, lr=0.001):
    """does a sensor rest under the exact linear and the exact d-slot nonlinear score? Climbs each score from the
    sensor (W: (n, K, 30) in mode coordinates, sig2: (n,) noise of each) for 3,000 steps (Adam, learning rate 0.001,
    cosine schedule) and calls the sensor resting when the score rises by less than 0.5% and the breadth changes by
    at most 0.05. Returns {objective: dict(R, ne0, ne1, rests)}."""
    sg = torch.tensor(np.asarray(sig2, dtype=np.float64)).view(-1, 1, 1)
    out = {}
    for kind in ("lin", "nl"):
        J0 = score(W, sg, d, kind)
        W1, J1 = ascend(W, sg, d, kind, steps=steps, lr=lr)
        R, ne0, ne1 = (J0 / J1).numpy(), n_eff(W).numpy(), n_eff(W1).numpy()
        out[kind] = dict(R=R, ne0=ne0, ne1=ne1, rests=(R >= 0.995) & (np.abs(ne1 - ne0) <= 0.05))
    return out


def classify(rt):
    """both / linear only / nonlinear only / neither, from the result of rest_test"""
    lin, nl = rt["lin"]["rests"], rt["nl"]["rests"]
    return np.select([lin & nl, lin & ~nl, ~lin & nl], ["both", "linear only", "nonlinear only"], "neither")


def race(levels=(0.03, 0.1, 0.3), linear_steps=RACE_STEPS, n=96, steps=6000, lr=0.01, seed=11, d=4):
    """climb the exact linear score for the first t steps and then the exact d-slot nonlinear score (Adam, constant
    learning rate), from the same n random sensors for every t. Returns {(noise, t): (breadth, nonlinear score)}."""
    gen = torch.Generator().manual_seed(seed)
    W0 = torch.stack([unit_rows(torch.randn(n, 4, 30, generator=gen, dtype=D64)) for _ in levels])          # (levels, n, 4, 30)
    W0 = W0.unsqueeze(1).expand(-1, len(linear_steps), -1, -1, -1).clone()                                  # (levels, t, n, 4, 30)
    sg = torch.tensor(levels, dtype=D64).view(-1, 1, 1, 1, 1)
    tau = torch.tensor(linear_steps).view(1, -1, 1)
    V = W0.requires_grad_(True)
    opt = torch.optim.Adam([V], lr=lr)
    for it in range(steps):
        r = cancorr(unit_rows(V), sg)
        J = torch.where(it < tau, objective(r, "lin"), objective(r, "nl", d))
        opt.zero_grad()
        (-J.sum()).backward()
        opt.step()
    with torch.no_grad():
        W = unit_rows(V)
        ne, Jn = n_eff(W), score(W, sg, d, "nl")
    return {(lv, t): (ne[i, j].numpy(), Jn[i, j].numpy()) for i, lv in enumerate(levels) for j, t in enumerate(linear_steps)}


def monte_carlo_check(W, sig2, n=2_000_000, seed=7, world=WORLD):
    """sample the readouts of sensor W (K, 30) and compare correlations of Hermite features of the two leading
    canonical variates with the predicted eigenvalues r1, r2, r1^2, r2^2, r1 r2, r1^3"""
    gen = torch.Generator().manual_seed(seed)
    K = W.shape[0]
    a0 = world["s"].sqrt() * torch.randn(n, 30, generator=gen, dtype=D64)
    a1 = world["rho"] * a0 + ((1 - world["rho"] ** 2) * world["s"]).sqrt() * torch.randn(n, 30, generator=gen, dtype=D64)
    y0 = a0 @ W.T + sig2**0.5 * torch.randn(n, K, generator=gen, dtype=D64)
    y1 = a1 @ W.T + sig2**0.5 * torch.randn(n, K, generator=gen, dtype=D64)
    Sy = (W * world["s"]) @ W.T + sig2 * torch.eye(K, dtype=D64)
    C = (W * (world["rho"] * world["s"])) @ W.T
    Lc = torch.linalg.cholesky(Sy)
    M = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, C, upper=False).mT, upper=False).mT
    ev, U = torch.linalg.eigh(0.5 * (M + M.mT))
    ev, U = ev.flip(0), U.flip(1)
    A = torch.linalg.solve_triangular(Lc.mT, U, upper=True)                     # canonical variates v = y A, unit variance
    v0, v1 = y0 @ A, y1 @ A

    def corr(p, q):
        p, q = p - p.mean(), q - q.mean()
        return float((p * q).mean() / (p.std() * q.std()))

    return dict(rho=ev[:2].tolist(), lin1=corr(v0[:, 0], v1[:, 0]), lin2=corr(v0[:, 1], v1[:, 1]),
                sq1=corr(v0[:, 0] ** 2, v1[:, 0] ** 2), sq2=corr(v0[:, 1] ** 2, v1[:, 1] ** 2),
                cross=corr(v0[:, 0] * v0[:, 1], v1[:, 0] * v1[:, 1]),
                cube1=corr(v0[:, 0] ** 3 - 3 * v0[:, 0], v1[:, 0] ** 3 - 3 * v1[:, 0]), n=n)


def mc_deviation(mc):
    r1, r2 = mc["rho"]
    pred = dict(lin1=r1, lin2=r2, sq1=r1**2, sq2=r2**2, cross=r1 * r2, cube1=r1**3)
    return max(abs(mc[k] - v) for k, v in pred.items())


# ---------------------------------------------------------------- commands
def cmd_optimal_sensors(out):
    """best sensors of the linear and the 4- and 8-slot nonlinear scores at the 8 training noise levels"""
    t0 = time.time()
    res_lin, W_lin = search(4, TRAIN_LEVELS, "lin")
    res_nl4, W_nl4 = search(4, TRAIN_LEVELS, "nl", 4, W_extra=W_lin)
    res_nl8, W_nl8 = search(4, TRAIN_LEVELS, "nl", 8, W_extra=W_lin)
    J = {k: np.array([r["value"] for r in res]) for k, res in (("lin", res_lin), ("nl4", res_nl4), ("nl8", res_nl8))}
    np.savez(out, levels=np.array(TRAIN_LEVELS), S_lin=to_sites(W_lin).numpy(), S_nl4=to_sites(W_nl4).numpy(),
             S_nl8=to_sites(W_nl8).numpy(), J_lin=J["lin"], J_nl4=J["nl4"], J_nl8=J["nl8"])
    print("noise   J*_lin   n_eff | J*_4     n_eff | J*_8     n_eff")
    for i, lv in enumerate(TRAIN_LEVELS):
        print(f"{lv:<6g}  {J['lin'][i]:.4f}  {res_lin[i]['neff']:.2f}  | {J['nl4'][i]:.4f}  {res_nl4[i]['neff']:.2f}  | "
              f"{J['nl8'][i]:.4f}  {res_nl8[i]['neff']:.2f}")
    print(f"wrote {out} in {time.time() - t0:.0f} s")


def cmd_staircases(out):
    """best sensor per noise level (36 levels) for each kind of summary, in the training world, in three other
    worlds and with 2, 3 and 6 readouts; then a Monte Carlo check of the eigenvalues r^n"""
    t0 = time.time()
    result = {"levels": LEVELS36, "runs": {}}

    def run(name, world, K, kind, d=None, W_lin=None, **kw):
        res, Wb = search(K, LEVELS36, kind, d, world=world, W_extra=W_lin, **kw)
        if W_lin is not None:                    # how the linear optimum scores under this objective
            for i, r in enumerate(res):
                r["value_of_linear_optimum"] = objective(cancorr(unit_rows(W_lin[i]), LEVELS36[i], world), kind, d).item()
        result["runs"][name] = res
        json.dump(result, open(out, "w"))
        print(f"  {name}: done at {time.time() - t0:.0f} s; breadth at 0.003/0.03/0.3/1/3 = "
              + ", ".join(f"{res[LEVELS36.index(s)]['neff']:.2f}" for s in (0.003, 0.03, 0.3, 1, 3)), flush=True)
        return Wb

    # the training world, 4 readouts
    W_lin = run("toy_K4_lin", WORLD, 4, "lin")
    for d in (4, 8, 16):
        run(f"toy_K4_nl{d}", WORLD, 4, "nl", d, W_lin=W_lin)
    run("toy_K4_chi2", WORLD, 4, "chi2", W_lin=W_lin)
    run("toy_K4_mi", WORLD, 4, "mi", W_lin=W_lin)
    # other variance and memory profiles, 4 readouts
    for name, kw in (("flat", dict(expo=0.0)), ("slowbig", dict(expo=-1.0)), ("fastforget", dict(a=0.03))):
        world = make_world(**kw)
        Wl = run(f"{name}_K4_lin", world, 4, "lin")
        run(f"{name}_K4_nl4", world, 4, "nl", 4, W_lin=Wl)
    # other numbers of readouts, training world
    for K in (2, 3):
        Wl = run(f"toy_K{K}_lin", WORLD, K, "lin")
        run(f"toy_K{K}_nl{K}", WORLD, K, "nl", K, W_lin=Wl)
    window = list(range(18))                     # 6 readouts: wavenumbers 1-9 only, to keep the enumeration small
    Wl = run("toy_K6_lin", WORLD, 6, "lin", window=window, steps=1000, n_rand=10)
    run("toy_K6_nl6", WORLD, 6, "nl", 6, W_lin=Wl, window=window, steps=1000, n_rand=10)
    # Monte Carlo check on the 4-slot optimum at noise 0.3
    _, Wt = search(4, [0.3], "nl", 4, n_rand=8, steps=800)
    result["mc_check"] = monte_carlo_check(Wt[0], 0.3)
    json.dump(result, open(out, "w"))
    print(f"  Monte Carlo check: largest deviation from r^n {mc_deviation(result['mc_check']):.4f}")
    print(f"wrote {out} in {time.time() - t0:.0f} s")


def cmd_landscape(data, out):
    sens = dict(np.load(data / "sensors_opt.npz"))
    t0 = time.time()
    land = landscape(sens)
    json.dump(land, open(out, "w"), indent=1)
    for key, per in land.items():
        print(key, {lv: [p[0] for p in pts] for lv, pts in per.items()})
    print(f"wrote {out} in {time.time() - t0:.0f} s")


def cmd_race():
    t0 = time.time()
    res = race()
    levels = sorted({lv for lv, _ in res})
    print("share of 96 random sensors that end wide (breadth above 3.5), by steps on the linear score first")
    print("noise   " + "  ".join(f"{t:>5d}" for t in RACE_STEPS))
    for lv in levels:
        print(f"{lv:<6g}  " + "  ".join(f"{np.mean(res[(lv, t)][0] > 3.5):5.2f}" for t in RACE_STEPS))
    print(f"({time.time() - t0:.0f} s)")
    return res


def cmd_check(data):
    """recompute the numbers of Section 3 from the stored files"""
    sens = dict(np.load(data / "sensors_opt.npz"))
    ts = json.load(open(data / "theory_staircases.json"))
    land = json.load(open(data / "landscape.json"))
    w = WORLD
    print(f"world: rho_1 = {w['rho_k'][0]:.3f}, s_1 = {w['s_k'][0]:.3f}, rho_15 = {w['rho_k'][-1]:.3f}, s_15 = {w['s_k'][-1]:.3f}")
    # the stored optimal sensors reproduce their stored scores
    levels = [float(v) for v in sens["levels"]]
    dev = max(abs(score(to_modes(sens[f"S_{k}"][j])[None], lv, d, kind).item() - sens[f"J_{k}"][j])
              for j, lv in enumerate(levels) for k, kind, d in (("lin", "lin", 4), ("nl4", "nl", 4), ("nl8", "nl", 8)))
    print(f"stored optimal sensors: largest difference between recomputed and stored score {dev:.1e}")
    # the example at noise 0.03
    j = levels.index(0.03)
    W_l, W_n = to_modes(sens["S_lin"][j]), to_modes(sens["S_nl4"][j])
    r_l, r_n = cancorr(W_l, 0.03), cancorr(W_n, 0.03)
    gk = lambda W: ", ".join(f"k={k}: {g:.2f}" for k, g in zip(KS, gain_by_wavenumber(W).tolist()) if g > 0.05)
    print("noise 0.03, linear optimum: reads", gk(W_l), "| r =", np.round(r_l.numpy(), 3), f"| J*_lin = {(r_l**2).sum():.4f}",
          f"| r1^4 = {r_l[0]**4:.3f}, r4^2 = {r_l[3]**2:.3f}")
    vals, deg = top_terms(r_n, 4)
    print("noise 0.03, four-slot optimum: reads", gk(W_n), "| r =", np.round(r_n[:2].numpy(), 3), "| terms",
          np.round(vals.numpy(), 3), "of degrees", deg.int().tolist(), f"| J*_4 = {vals.sum():.4f}")
    # breadth of the optimal sensors against noise
    lv36 = np.array(ts["levels"], dtype=float)
    ne = {k: np.array([r["neff"] for r in ts["runs"][k]]) for k in ts["runs"]}
    val = {k: np.array([r["value"] for r in ts["runs"][k]]) for k in ts["runs"]}
    for k in ("toy_K4_lin", "toy_K4_nl4", "toy_K4_nl8", "toy_K4_chi2", "toy_K4_mi"):
        below = np.nonzero(ne[k] < 3.5)[0]
        print(f"{k:12s}: breadth below 3.5 from noise {lv36[below[0]]:g}; breadth at 0.001: {ne[k][0]:.2f}")
    groups = []                                  # noise ranges over which the rounded breadth of the linear optimum is constant
    for lv, b in zip(lv36, np.round(ne["toy_K4_lin"]).astype(int)):
        if groups and groups[-1][2] == b:
            groups[-1][1] = lv
        else:
            groups.append([lv, lv, b])
    print("linear optimum, rounded breadth by noise range:", ", ".join(f"{b} for {lo:g}-{hi:g}" for lo, hi, b in groups))
    sel = (lv36 >= 0.007) & (lv36 <= 0.2)
    print(f"eight slots: breadth {ne['toy_K4_nl8'][0]:.2f} at 0.001, {ne['toy_K4_nl8'][sel].min():.2f}-{ne['toy_K4_nl8'][sel].max():.2f} "
          "for noise 0.007-0.2")
    gain = val["toy_K4_nl4"] / val["toy_K4_lin"]
    print(f"largest gain J*_4 / J*_lin: {gain.max():.4f} at noise {lv36[gain.argmax()]:g}")
    print(f"unlimited slots vs mutual information: largest breadth difference {np.abs(ne['toy_K4_chi2'] - ne['toy_K4_mi']).max():.1e}")
    for name in ("flat", "slowbig", "fastforget"):
        a, b = ne[f"{name}_K4_lin"], ne[f"{name}_K4_nl4"]
        print(f"world {name:10s}: breadth below 3.5 from noise {lv36[np.argmax(a < 3.5)]:g} (linear), {lv36[np.argmax(b < 3.5)]:g} (4 slots)")
    for K in (2, 3, 6):
        a, b = ne[f"toy_K{K}_lin"], ne[f"toy_K{K}_nl{K}"]
        thr = K - 0.5
        print(f"{K} readouts: breadth below {thr:g} from noise {lv36[np.argmax(a < thr)]:g} (linear), {lv36[np.argmax(b < thr)]:g} ({K} slots)")
    print(f"Monte Carlo check ({ts['mc_check']['n']:,} samples): largest deviation from r^n, |n| <= 3: {mc_deviation(ts['mc_check']):.4f}")
    # resting points at noise 0.1
    print("four-slot score, noise 0.1: resting points (breadth, share of 96 random starts):", land["nl_4"]["0.1"])
    print("linear score: resting points at noise <= 0.03:", {lv: land["lin_4"][lv] for lv in ("0.003", "0.01", "0.03")})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "optimal-sensors", "staircases", "landscape", "race"])
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder with the stored files (default: data/)")
    ap.add_argument("--out", default=None, help="output file (default: the stored file's name in recomputed/)")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    data = pathlib.Path(args.data)
    default_out = {"optimal-sensors": "sensors_opt.npz", "staircases": "theory_staircases.json", "landscape": "landscape.json"}
    out = None
    if args.command in default_out:
        out = pathlib.Path(args.out) if args.out else ROOT / "recomputed" / default_out[args.command]
        out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "check":
        cmd_check(data)
    elif args.command == "optimal-sensors":
        cmd_optimal_sensors(out)
    elif args.command == "staircases":
        cmd_staircases(out)
    elif args.command == "landscape":
        cmd_landscape(data, out)
    elif args.command == "race":
        cmd_race()


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Linear baseline of Appendix B: a linear encoder (d = 4, no bias) and a linear predictor trained together with the
sensor under the covariance penalty (lambda = 10), Adam with learning rate 0.01 and a cosine schedule, batches of 2048
fresh pairs, three seeds at each of the noise levels 0.003, 0.03, 0.3, 3 and 30. The score of each trained sensor,
J_lin(S) = sum of squared canonical correlations of its readouts, is compared with the best linear score J*_lin.

    python src/linear_baseline.py [--steps 5000 20000] [--threads N]

Runs in double precision on a CPU; 20,000 steps take several minutes. J*_lin is read from data/theory_staircases.json.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

import exact_scores as es

D64 = es.D64
LEVELS = [0.003, 0.03, 0.3, 3.0, 30.0]
SEEDS = {5000: 11, 20000: 12}                     # generator seed of each run length used in the appendix


def train(sig2_list, n_seeds, steps, seed, lam=10.0, lr=0.01, B=2048, K=4, N=32):
    """train len(sig2_list) * n_seeds independent models at once; returns the trained sensors (M, K, N) and the noise of each"""
    w, Phi = es.WORLD, es.PHI
    sig = torch.tensor(sig2_list, dtype=D64).repeat_interleave(n_seeds)
    M = sig.numel()
    g = torch.Generator().manual_seed(seed)
    S = (0.3 * torch.randn(M, K, N, generator=g, dtype=D64)).requires_grad_()
    f = (torch.rand(M, K, K, generator=g, dtype=D64) - 0.5).requires_grad_()       # same law as the default of a 4x4 linear layer
    gp = (torch.rand(M, K, K, generator=g, dtype=D64) - 0.5).requires_grad_()
    opt = torch.optim.Adam([S, f, gp], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    sd = sig.sqrt().view(M, 1, 1)
    ssq, cc = w["s"].sqrt(), ((1 - w["rho"] ** 2) * w["s"]).sqrt()
    I = torch.eye(K, dtype=D64)
    for _ in range(steps):
        a0 = ssq * torch.randn(M, B, 30, generator=g, dtype=D64)                    # mode amplitudes at t and t+1
        a1 = w["rho"] * a0 + cc * torch.randn(M, B, 30, generator=g, dtype=D64)
        u0, u1 = a0 @ Phi.T, a1 @ Phi.T
        Sn = S / S.norm(dim=-1, keepdim=True)
        y0 = u0 @ Sn.mT + sd * torch.randn(M, B, K, generator=g, dtype=D64)
        y1 = u1 @ Sn.mT + sd * torch.randn(M, B, K, generator=g, dtype=D64)
        z0, z1 = y0 @ f.mT, y1 @ f.mT
        pred = ((z0 @ gp.mT - z1) ** 2).sum(-1).mean(-1)
        z = torch.cat([z0, z1], 1)
        z = z - z.mean(1, keepdim=True)
        cov = z.mT @ z / (2 * B - 1)
        loss = (pred + lam * ((cov - I) ** 2).sum((-1, -2))).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return S.detach(), sig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, nargs="+", default=[5000, 20000])
    ap.add_argument("--data", default=str(es.ROOT / "data"))
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    ts = json.load(open(pathlib.Path(args.data) / "theory_staircases.json"))
    lv36 = [float(v) for v in ts["levels"]]
    jstar = {lv: ts["runs"]["toy_K4_lin"][lv36.index(lv)]["value"] for lv in LEVELS}
    for steps in args.steps:
        t0 = time.time()
        S, sig = train(LEVELS, 3, steps, SEEDS.get(steps, 0))
        W = es.to_modes(S)
        J = es.score(W, sig.view(-1, 1, 1), 4, "lin")
        ne = es.n_eff(W)
        print(f"\n{steps} steps, 3 seeds per noise level ({time.time() - t0:.0f} s)")
        print(" noise | score as % of J*_lin      | breadth")
        for j, lv in enumerate(LEVELS):
            ix = slice(3 * j, 3 * j + 3)
            pct = 100 * J[ix] / jstar[lv]
            print(f"{lv:6g} | " + ", ".join(f"{v:6.2f}%" for v in pct.tolist()) + "  | " + ", ".join(f"{v:.2f}" for v in ne[ix].tolist()), flush=True)


if __name__ == "__main__":
    main()

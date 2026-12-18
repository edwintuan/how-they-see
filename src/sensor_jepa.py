#!/usr/bin/env python
"""Train latent-prediction (JEPA-style) models together with a noisy, gain-limited linear sensor
on the ring world. Many independent models are trained at once as one batch (leading dimension M).

World: 32 points on a ring, 15 wavenumbers x (cos, sin) = 30 patterns. Each pattern's amplitude is an AR(1)
process with one-step memory rho_k and variance s_k.
Sensor: K readouts y = S u + n, each row of S has unit norm (gain limit), n ~ N(0, sigma^2 I) per readout.
Summary: z = f(y) with d numbers; predictor g; the same f at both times, no target network.
Loss: E|g(z_t) - z_{t+1}|^2 + regulariser, where the regulariser is either
  cov    : lam * |Cov(z) - I|_F^2                      (covariance / whitening penalty)
  sigreg : lam * sliced Epps-Pulley Gaussianity statistic (as in LeJEPA's SIGReg minimal implementation)
"""
import argparse, json, math, os, time
import numpy as np
import torch

KS = np.arange(1, 16)


def make_world(expo=1.5, a=0.012, b=0.03, N=32, device="cpu", dtype=torch.float32):
    rho_k = np.exp(-(a * KS**2 + b))
    s_raw = (1.0 + KS) ** expo
    s_k = s_raw / s_raw.mean()
    x = np.arange(N)
    Phi = np.zeros((N, 30))
    for i, k in enumerate(KS):
        Phi[:, 2 * i] = np.sqrt(2 / N) * np.cos(2 * np.pi * k * x / N)
        Phi[:, 2 * i + 1] = np.sqrt(2 / N) * np.sin(2 * np.pi * k * x / N)
    t = lambda v: torch.tensor(v, device=device, dtype=dtype)
    return dict(Phi=t(Phi), rho=t(np.repeat(rho_k, 2)), s=t(np.repeat(s_k, 2)))


def lin_init(M, fan_in, fan_out, gen, device, dtype, bias):
    """same law as torch.nn.Linear's default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))"""
    bound = 1 / math.sqrt(fan_in)
    W = ((torch.rand(M, fan_out, fan_in, generator=gen, device=device, dtype=dtype) * 2 - 1) * bound).requires_grad_()
    b = ((torch.rand(M, 1, fan_out, generator=gen, device=device, dtype=dtype) * 2 - 1) * bound).requires_grad_() if bias else None
    return W, b


def apply_lin(x, W, b):
    y = x @ W.mT
    return y if b is None else y + b


class Batch:
    """M independent models with the same architecture."""

    def __init__(self, g, world, sensors, device, dtype):
        self.g, self.world, self.device, self.dtype = g, world, device, dtype
        self.K, self.d, self.H = g.get("K", 4), g.get("d", 4), g.get("H", 64)
        # cells: one entry per model. Either g["grid"] = [{"sensor": mode, "sig2": [...], "seeds": [...]}, ...]
        # or the short form g["sig2"], g["seeds"], g["sensor"].
        grid = g.get("grid") or [dict(sensor=g.get("sensor", "learn"), sig2=g["sig2"], seeds=g["seeds"])]
        cells = [(blk.get("sensor", "learn"), float(s), int(sd), float(blk.get("alpha", 0.5)),
                  float(blk.get("lr_S_mult", 1.0)), int(blk.get("S_warm", 0)))
                 for blk in grid for s in blk["sig2"] for sd in blk["seeds"]]
        # per-model speed of the sensor relative to the group's sensor learning rate, and number of first steps with the sensor held still
        self.S_mult = torch.tensor([c[4] for c in cells], device=device, dtype=dtype).view(-1, 1, 1)
        self.S_warm = torch.tensor([c[5] for c in cells], device=device).view(-1, 1, 1)
        self.S_sched = bool((self.S_mult != 1).any() or (self.S_warm > 0).any())
        tag = lambda c: (f"@x{c[4]:g}" if c[4] != 1 else "") + (f"@warm{c[5]}" if c[5] > 0 else "")
        self.mode = [(c[0] if c[0] != "init_mix" else f"init_mix{c[3]:g}") + tag(c) for c in cells]
        self.sig2 = torch.tensor([c[1] for c in cells], device=device, dtype=dtype)
        self.seed = [c[2] for c in cells]
        M = self.M = len(cells)
        gen = self.gen = torch.Generator(device=device).manual_seed(int(g.get("seed0", 0)) * 1000 + 17)
        S = 0.3 * torch.randn(M, self.K, 32, generator=gen, device=device, dtype=dtype)
        frozen = torch.zeros(M, 1, 1, dtype=torch.bool, device=device)
        if sensors is not None:
            lv = [round(float(v), 6) for v in sensors["levels"]]
        for i, (mode, s, _, alpha, _m, _w) in enumerate(cells):
            if mode == "learn":
                continue
            # freeze_lin, freeze_nl, init_lin, init_nl: start from a stored sensor; init_mix: a blend of the two stored ones
            j = lv.index(round(s, 6))
            S_a = torch.tensor(sensors["S_lin"][j], device=device, dtype=dtype)
            S_b = torch.tensor(sensors[g.get("nl_key", "S_nl4")][j], device=device, dtype=dtype)
            if mode == "init_mix":
                S[i] = (1 - alpha) * S_a + alpha * S_b
            else:
                S[i] = S_a if mode.endswith("lin") else S_b
            frozen[i] = mode.startswith("freeze")
        self.frozen = frozen
        self.S = S.requires_grad_(True)
        self.sampler = g.get("sampler", "u")
        self.eyeK = torch.eye(self.K, device=device, dtype=dtype)
        self.enc = g.get("enc", "mlp")
        if self.enc == "linear":
            self.f = [lin_init(M, self.K, self.d, gen, device, dtype, bias=False)]
            self.gp = lin_init(M, self.d, self.d, gen, device, dtype, bias=False)
        else:
            dims = [self.K] + [self.H] * g.get("layers", 2) + [self.d]
            self.f = [lin_init(M, dims[i], dims[i + 1], gen, device, dtype, bias=True) for i in range(len(dims) - 1)]
            self.gp = lin_init(M, self.d, self.d, gen, device, dtype, bias=True)
        self.params = [p for p in [self.S] + [q for Wb in self.f for q in Wb] + list(self.gp) if p is not None and p.requires_grad]
        self.sd = self.sig2.sqrt().view(M, 1, 1)
        self.ssq = world["s"].sqrt()
        self.cc = ((1 - world["rho"] ** 2) * world["s"]).sqrt()
        # SIGReg quadrature as in the LeJEPA listing: 17 knots on [-5, 5], trapezoid rule, Gaussian window exp(-t^2/2)
        knots = 17
        t = torch.linspace(-5, 5, knots, device=device, dtype=dtype)
        dt = 10 / (knots - 1)
        wts = torch.full((knots,), dt, device=device, dtype=dtype)
        wts[[0, -1]] = dt / 2
        self.t, self.phi, self.wts = t, torch.exp(-t.square() / 2), wts * torch.exp(-t.square() / 2)

    def Sn(self):
        S = torch.where(self.frozen, self.S.detach(), self.S)
        return S / S.norm(dim=-1, keepdim=True)

    def encode(self, y):
        h = y
        for i, (W, b) in enumerate(self.f):
            h = apply_lin(h, W, b)
            if self.enc != "linear" and i < len(self.f) - 1:
                h = torch.nn.functional.gelu(h)
        return h

    def sample(self, B, gen=None):
        return self.sample_y(B, gen) if self.sampler == "y" else self.sample_u(B, gen)

    def sample_y(self, B, gen=None):
        """Same joint law of (y_t, y_t+1) as sample_u, drawn directly in readout space:
        2K normal numbers per pair instead of 60 + 2K. The sensor enters through the Cholesky factor."""
        gen = gen or self.gen
        w = self.world
        Wp = self.Sn() @ w["Phi"]                                     # (M, K, 30) sensor in pattern coordinates
        Sy = (Wp * w["s"]) @ Wp.mT + self.sig2.view(-1, 1, 1) * self.eyeK
        C = (Wp * (w["rho"] * w["s"])) @ Wp.mT
        G = torch.cat([torch.cat([Sy, C], -1), torch.cat([C, Sy], -1)], -2)
        L = torch.linalg.cholesky(G.double()).to(self.dtype)
        eps = torch.randn(self.M, B, 2 * self.K, generator=gen, device=self.device, dtype=self.dtype)
        yy = eps @ L.mT
        return yy[..., :self.K], yy[..., self.K:]

    def sample_u(self, B, gen=None):
        gen = gen or self.gen
        M, w = self.M, self.world
        a0 = self.ssq * torch.randn(M, B, 30, generator=gen, device=self.device, dtype=self.dtype)
        a1 = w["rho"] * a0 + self.cc * torch.randn(M, B, 30, generator=gen, device=self.device, dtype=self.dtype)
        Sn = self.Sn()
        proj = (w["Phi"].T @ Sn.mT)                                   # (M, 30, K): pattern -> readout
        y0 = a0 @ proj + self.sd * torch.randn(M, B, self.K, generator=gen, device=self.device, dtype=self.dtype)
        y1 = a1 @ proj + self.sd * torch.randn(M, B, self.K, generator=gen, device=self.device, dtype=self.dtype)
        return y0, y1

    def sigreg(self, z, n_slices):
        A = torch.randn(z.shape[-1], n_slices, generator=self.gen, device=self.device, dtype=self.dtype)
        A = A / A.norm(dim=0, keepdim=True)
        xt = (z @ A).unsqueeze(-1) * self.t                           # (M, N, slices, knots)
        err = (xt.cos().mean(1) - self.phi).square() + xt.sin().mean(1).square()   # (M, slices, knots)
        return ((err @ self.wts) * z.shape[1]).mean(-1)                # (M,)

    def losses(self, B):
        y0, y1 = self.sample(B)
        z0, z1 = self.encode(y0), self.encode(y1)
        pred = ((apply_lin(z0, *self.gp) - z1) ** 2).sum(-1).mean(-1)
        z = torch.cat([z0, z1], 1)
        if self.g.get("reg", "cov") == "cov":
            zc = z - z.mean(1, keepdim=True)
            cov = zc.mT @ zc / (z.shape[1] - 1)
            reg = ((cov - torch.eye(self.d, device=self.device, dtype=self.dtype)) ** 2).sum((-1, -2))
        else:
            reg = self.sigreg(z, self.g.get("slices", 32))
        return pred, reg


@torch.no_grad()
def hermite_features(v):
    """orthonormal Hermite products of independent standard normal variates v (..., K): degrees 1, 2, 3"""
    K = v.shape[-1]
    f1 = [v[..., i] for i in range(K)]
    f2 = [(v[..., i] ** 2 - 1) / math.sqrt(2) for i in range(K)] + [v[..., i] * v[..., j] for i in range(K) for j in range(i + 1, K)]
    f3 = [(v[..., i] ** 3 - 3 * v[..., i]) / math.sqrt(6) for i in range(K)]
    f3 += [(v[..., i] ** 2 - 1) / math.sqrt(2) * v[..., j] for i in range(K) for j in range(K) if j != i]
    f3 += [v[..., i] * v[..., j] * v[..., k] for i in range(K) for j in range(i + 1, K) for k in range(j + 1, K)]
    return torch.stack(f1 + f2 + f3, -1), (len(f1), len(f2), len(f3))


@torch.no_grad()
def evaluate(mb, n_eval=400_000, chunk=10_000, seed=12345):
    """statistics of the learned summary on fresh data, in float64 moments"""
    M, K, d, dev = mb.M, mb.K, mb.d, mb.device
    w = mb.world
    Sn = mb.Sn().double().cpu()
    s64, r64 = w["s"].double().cpu(), w["rho"].double().cpu()
    Wp = Sn @ w["Phi"].double().cpu()                                 # (M, K, 30) sensor in pattern coordinates
    Sy = (Wp * s64) @ Wp.mT + mb.sig2.double().cpu().view(M, 1, 1) * torch.eye(K, dtype=torch.float64)
    C = (Wp * (r64 * s64)) @ Wp.mT
    Lc = torch.linalg.cholesky(Sy)
    X = torch.linalg.solve_triangular(Lc, C, upper=False)
    Msym = torch.linalg.solve_triangular(Lc, X.mT, upper=False).mT
    ev, U = torch.linalg.eigh(0.5 * (Msym + Msym.mT))
    ev, U = ev.flip(-1).clamp_min(0), U.flip(-1)
    A = torch.linalg.solve_triangular(Lc.mT, U, upper=True).to(dev, mb.dtype)   # canonical variates v = y @ A
    gen = torch.Generator(device=dev).manual_seed(seed)
    nF = None
    acc = None
    n = 0
    for _ in range(n_eval // chunk):
        y0, y1 = mb.sample_u(chunk, gen)                              # evaluation always draws the world itself
        z0, z1 = mb.encode(y0).double(), mb.encode(y1).double()
        F0, degs = hermite_features((y0 @ A).double())
        y0d = y0.double()
        ones = torch.ones(M, chunk, 1, dtype=torch.float64, device=dev)
        Z0, Z1 = torch.cat([ones, z0], -1), torch.cat([ones, z1], -1)
        pz = (apply_lin(z0.to(mb.dtype), *mb.gp).double() - z1).pow(2).sum(-1).mean(-1)
        zs = (z0 - z0.mean(1, keepdim=True)) / z0.std(1, keepdim=True)
        cur = dict(m00=Z0.mT @ Z0, m11=Z1.mT @ Z1, m10=Z1.mT @ Z0, zF=Z0.mT @ F0, zy=Z0.mT @ torch.cat([ones, y0d], -1),
                   yy=torch.cat([ones, y0d], -1).mT @ torch.cat([ones, y0d], -1), pred=pz * chunk,
                   skew=zs.pow(3).mean(1) * chunk, kurt=zs.pow(4).mean(1) * chunk)
        acc = cur if acc is None else {k: acc[k] + cur[k] for k in cur}
        n += chunk
    acc = {k: (v / n).cpu() for k, v in acc.items()}
    mu0, mu1 = acc["m00"][:, 0, 1:], acc["m11"][:, 0, 1:]
    S00 = acc["m00"][:, 1:, 1:] - mu0.unsqueeze(-1) * mu0.unsqueeze(-2)
    S11 = acc["m11"][:, 1:, 1:] - mu1.unsqueeze(-1) * mu1.unsqueeze(-2)
    C10 = acc["m10"][:, 1:, 1:] - mu1.unsqueeze(-1) * mu0.unsqueeze(-2)
    Sz = 0.5 * (S00 + S11)
    Lz = torch.linalg.cholesky(Sz + 1e-12 * torch.eye(d, dtype=torch.float64))
    Xz = torch.linalg.solve_triangular(Lz, C10, upper=False)
    Mz = torch.linalg.solve_triangular(Lz, Xz.mT, upper=False).mT
    J_ach = (Mz ** 2).sum((-1, -2))                                   # sum of squared canonical correlations of (z_t, z_t+1)
    # energy of the whitened summary in Hermite degrees 1, 2, 3 of the sensor's canonical variates
    czF = acc["zF"][:, 1:, :]                                         # E[z F]; features have zero mean
    WF = torch.linalg.solve_triangular(Lz, czF, upper=False)          # whitened summary against orthonormal features
    e = WF ** 2
    n1, n2, n3 = degs
    w1, w2, w3 = e[..., :n1].sum((-1, -2)) / d, e[..., n1:n1 + n2].sum((-1, -2)) / d, e[..., n1 + n2:].sum((-1, -2)) / d
    # linear R^2 of the summary on the raw readouts
    muy = acc["zy"][:, 0, 1:]
    Syy = acc["yy"][:, 1:, 1:] - acc["yy"][:, 0, 1:].unsqueeze(-1) * acc["yy"][:, 0, 1:].unsqueeze(-2)
    Czy = acc["zy"][:, 1:, 1:] - mu0.unsqueeze(-1) * acc["yy"][:, 0, 1:].unsqueeze(-2)
    r2 = (torch.linalg.solve(Syy, Czy.mT).mT * Czy).sum(-1) / S00.diagonal(dim1=-2, dim2=-1)
    return dict(J_ach=J_ach.tolist(), w1=w1.tolist(), w2=w2.tolist(), w3=w3.tolist(), r2_lin=r2.mean(-1).tolist(),
                cov_dev=((Sz - torch.eye(d, dtype=torch.float64)) ** 2).sum((-1, -2)).tolist(), pred=acc["pred"].tolist(),
                skew_absmax=acc["skew"].abs().max(-1).values.tolist(), kurt_mean=acc["kurt"].mean(-1).tolist(),
                kurt_max=acc["kurt"].max(-1).values.tolist(), rho_sensor=ev.tolist())


def run_group(g, sensors, device, dtype, outdir):
    t0 = time.time()
    world = make_world(**g.get("world", {}), device=device, dtype=dtype)
    mb = Batch(g, world, sensors, device, dtype)
    steps, B, lr, lam = g["steps"], g.get("B", 2048), g.get("lr", 2e-3), g.get("lam", 10.0)
    pg = [dict(params=[mb.S], lr=g.get("lr_S", lr)), dict(params=[p for p in mb.params if p is not mb.S], lr=lr)]
    opt = torch.optim.Adam(pg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    log_every = max(1, steps // g.get("n_log", 40))
    tr_step, tr_pred, tr_reg, snaps = [], [], [], []
    for it in range(steps):
        pred, reg = mb.losses(B)
        loss = (pred + lam * reg).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if mb.S_sched:
            S_prev = mb.S.detach().clone()
        opt.step()
        if mb.S_sched:                                                # scale each model's sensor step; zero while it is held still
            with torch.no_grad():
                mb.S.copy_(S_prev + mb.S_mult * (it >= mb.S_warm) * (mb.S - S_prev))
        sched.step()
        if it % log_every == 0 or it == steps - 1:
            tr_step.append(it); tr_pred.append(pred.detach().cpu().numpy()); tr_reg.append(reg.detach().cpu().numpy())
            snaps.append(mb.Sn().detach().cpu().numpy())
        if it % max(1, steps // 5) == 0 or it == 300:
            print(f"  [{g['name']}] step {it}/{steps}  pred {pred.mean().item():.4f}  reg {reg.mean().item():.4g}  {time.time()-t0:.0f}s"
                  + (f"  ({1000*(time.time()-t0)/max(it,1):.1f} ms/step, M={mb.M})" if it == 300 else ""), flush=True)
    ev = evaluate(mb, n_eval=g.get("n_eval", 400_000))
    meta = dict(group=g, M=mb.M, sig2=mb.sig2.cpu().tolist(), seed=mb.seed, mode=mb.mode, seconds=time.time() - t0, eval=ev)
    json.dump(meta, open(os.path.join(outdir, g["name"] + ".json"), "w"))
    wts = {}
    for i, (Wt, bt) in enumerate(mb.f):                               # final encoder and predictor weights, for later inspection
        wts[f"fW{i}"] = Wt.detach().cpu().numpy()
        if bt is not None:
            wts[f"fb{i}"] = bt.detach().cpu().numpy()
    wts["gW"] = mb.gp[0].detach().cpu().numpy()
    if mb.gp[1] is not None:
        wts["gb"] = mb.gp[1].detach().cpu().numpy()
    np.savez_compressed(os.path.join(outdir, g["name"] + ".npz"), S=mb.Sn().detach().cpu().numpy(), snaps=np.stack(snaps),
                        tr_step=np.array(tr_step), tr_pred=np.stack(tr_pred), tr_reg=np.stack(tr_reg), **wts)
    print(f"[{g['name']}] done: M={mb.M} steps={steps} in {time.time()-t0:.0f}s; mean J_ach {np.mean(ev['J_ach']):.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--sensors", default="sensors_opt.npz")
    ap.add_argument("--only", default=None, help="comma-separated group names")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    os.makedirs(args.out, exist_ok=True)
    sensors = dict(np.load(args.sensors)) if os.path.exists(args.sensors) else None
    print("device", device, torch.__version__, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
    for g in cfg["groups"]:
        if args.only and g["name"] not in args.only.split(","):
            continue
        if os.path.exists(os.path.join(args.out, g["name"] + ".json")):
            print("skip (exists)", g["name"]); continue
        run_group(g, sensors, device, dtype, args.out)
    print("ALL GROUPS DONE", flush=True)

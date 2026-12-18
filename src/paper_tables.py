#!/usr/bin/env python
"""Tables of the short paper and the numbers quoted in its text, recomputed from the saved data.

    python src/paper_tables.py [--data DATA_DIR] [--out OUT_DIR] [--skip-slow]

Prints Tables 1-7 and the numbers of Section 4 and writes each table as CSV into OUT_DIR (default:
recomputed/tables/). Tables 1 (rest test), 5 (the climb on the eight-slot score) and 6 (the race on the exact scores)
run gradient ascents on the exact scores and take several minutes on a CPU; --skip-slow leaves them out.
Needs exact_scores.py and paper_figures.py from the same folder.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch

import exact_scores as es
import paper_figures as pf

D64 = es.D64
ROOT = pathlib.Path(__file__).resolve().parent.parent
LEVELS = es.TRAIN_LEVELS
REST_GROUPS = [("A_lin_cov", "Linear encoder, covariance penalty"), ("A_mlp_cov_d4", "Network, covariance penalty, d=4"),
               ("A_mlp_cov_d8", "Network, covariance penalty, d=8"), ("F_mlp_sig005_d4", "Network, SIGReg (lambda=0.05), d=4")]
RULES = [("covariance", "A_mlp_cov_d4"), ("SIGReg 0.05", "F_mlp_sig005_d4"), ("SIGReg 0.5", "F_mlp_sig05_d4")]


def at(df, lv):
    return df[np.isclose(df.sig2, lv)]


def show(title, df, out, name, fmt=None):
    print(f"\n=== {title}")
    print(df.to_string(index=False, float_format=fmt))
    df.to_csv(out / f"{name}.csv", index=False)


# ---------------------------------------------------------------- Table 4: training groups
def table_groups(tabs):
    rows = []
    for g, t in tabs.items():
        r = t.iloc[0]
        rows.append(dict(group=g, encoder=r.enc, penalty=r.reg, weight=r.lam, d=r.d, hidden=r.H, steps=r.steps, models=len(t),
                         starts=", ".join(f"{m} {n}" for m, n in t["mode"].value_counts().sort_index().items())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Table 1: rest test
def table_rest(runs, tabs):
    rows, detail = [], []
    for g, label in REST_GROUPS:
        t = tabs[g]
        t = t[t["mode"].isin(pf.TRAINABLE)]
        z = np.load(runs / f"{g}.npz")
        W = torch.tensor(z["S"][t.idx.values], dtype=D64) @ es.PHI
        rt = es.rest_test(W, t.sig2.values, int(t.d.iloc[0]))
        cls = es.classify(rt)
        n = pd.Series(cls).value_counts()
        rows.append({"learner": label, **{c: int(n.get(c, 0)) for c in ("both", "linear only", "nonlinear only", "neither")}, "runs": len(t)})
        detail.append(t[["group", "idx", "mode", "sig2", "neff"]].assign(cls=cls, R_lin=rt["lin"]["R"], R_nl=rt["nl"]["R"],
                                                                          neff_after_lin=rt["lin"]["ne1"], neff_after_nl=rt["nl"]["ne1"]))
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


# ---------------------------------------------------------------- Table 2: fixed narrow sensor, by penalty
def table_rule(tabs):
    rows = []
    for lv in LEVELS:
        row = dict(sig2=lv)
        for name, g in RULES:
            q = at(tabs[g], lv)
            q = q[q["mode"] == "freeze_nl"]
            row[name] = (q.J_ach / q.Jstar_lin).mean()
            row[f"runs ({name})"] = len(q)
            row[f"second-order share ({name})"] = q.w2.mean()
        row["linear score of the sensor"] = (q.J_lin_S / q.Jstar_lin).iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Table 3: missing terms and training loss
def geometry(W, sig2):
    """factor of the joint covariance of (y_t, y_t+1), the map A to canonical variates (v = y A) and their correlations"""
    K, I = W.shape[0], torch.eye(W.shape[0], dtype=D64)
    Sy = (W * es.WORLD["s"]) @ W.T + sig2 * I
    C = (W * (es.WORLD["rho"] * es.WORLD["s"])) @ W.T
    Lg = torch.linalg.cholesky(torch.cat([torch.cat([Sy, C], -1), torch.cat([C, Sy], -1)], -2))
    L = torch.linalg.cholesky(Sy)
    X = torch.linalg.solve_triangular(L, C, upper=False)
    M = torch.linalg.solve_triangular(L, X.T, upper=False).T
    ev, U = torch.linalg.eigh(0.5 * (M + M.T))
    ev, U = ev.flip(-1).clamp_min(0), U.flip(-1)
    return Lg, torch.linalg.solve_triangular(L.T, U, upper=True), ev


def batch_cov_penalty(zz):
    """covariance penalty |Cov(z) - I|_F^2 of each batch, as in training; zz: (batches, samples, d)"""
    zc = zz - zz.mean(1, keepdim=True)
    cov = zc.mT @ zc / (zz.shape[1] - 1)
    return ((cov - torch.eye(zz.shape[-1], dtype=D64)) ** 2).sum((-1, -2)), cov


def encoder(z, i):
    """the trained summary network of model i (GELU between linear layers)"""
    layers, k = [], 0
    while f"fW{k}" in z.files:
        layers.append((torch.tensor(np.array(z[f"fW{k}"][i]), dtype=D64), torch.tensor(np.array(z[f"fb{k}"][i]), dtype=D64)))
        k += 1

    def f(y):
        h = y
        for j, (Wl, bl) in enumerate(layers):
            h = h @ Wl.T + bl
            if j < len(layers) - 1:
                h = torch.nn.functional.gelu(h)
        return h
    return f


def trained_loss(z, sig2, i, lam=10.0, B=2048, nb=200, seed=0):
    """expected training loss of trained model i (its own predictor) at batch size B, from nb fresh batches"""
    W = torch.tensor(np.array(z["S"][i]), dtype=D64) @ es.PHI
    Lg, _, _ = geometry(W, sig2)
    yy = torch.randn(nb, B, 8, generator=torch.Generator().manual_seed(seed), dtype=D64) @ Lg.T
    f = encoder(z, i)
    z0, z1 = f(yy[..., :4]), f(yy[..., 4:])
    gW, gb = torch.tensor(np.array(z["gW"][i]), dtype=D64), torch.tensor(np.array(z["gb"][i]), dtype=D64)
    pred = ((z0 @ gW.T + gb - z1) ** 2).sum(-1).mean()
    pen, _ = batch_cov_penalty(torch.cat([z0, z1], 1))
    return float(pred + lam * pen.mean())


def constructed_losses(W, sig2, lam=10.0, B=2048, nb=200, seed=3, noise_angle=0.0):
    """lowest expected training loss of hand-built summaries [v1, v2, clipped v1^2, clipped v1 v2] (four terms) and
    [v1, v2, clipped v1^2, v3] (three terms and a noise slot), over clipping levels and feature scales, with the best
    linear predictor. Returns {four: (loss, clip of the square, clip of the product, score)}.
    On the narrow sensor the readouts' third and fourth canonical correlations are zero, so v3 is any direction in a
    two-dimensional noise subspace; noise_angle rotates it there. The four-term loss does not depend on it."""
    Lg, A, _ = geometry(W, sig2)
    if noise_angle:
        c, s = np.cos(noise_angle), np.sin(noise_angle)
        A = A.clone()
        A[:, 2], A[:, 3] = c * A[:, 2] + s * A[:, 3], -s * A[:, 2] + c * A[:, 3]
    yy = torch.randn(nb, B, 8, generator=torch.Generator().manual_seed(seed), dtype=D64) @ Lg.T
    v0, v1 = yy[..., :4] @ A, yy[..., 4:] @ A
    I4 = torch.eye(4, dtype=D64)

    def build(v, c1, c2, four):
        sq = (v[..., 0] ** 2).clamp(max=c1)
        pr = (v[..., 0] * v[..., 1]).clamp(-c2, c2) if four else v[..., 2]
        return torch.stack([v[..., 0], v[..., 1], sq, pr], -1)

    best = {}
    for four in (True, False):
        if four and noise_angle:
            continue
        for c1 in (1.5, 2.0, 3.0, 4.0, 6.0, 1e9):
            for c2 in ((0.7, 1.0, 1.5, 2.0, 3.0, 1e9) if four else (0.0,)):
                F0, F1 = build(v0, c1, c2, four), build(v1, c1, c2, four)
                both = torch.cat([F0, F1], 1).reshape(-1, 4)
                mu, sd = both.mean(0), both.std(0)
                F0, F1 = (F0 - mu) / sd, (F1 - mu) / sd
                f0, f1 = F0.reshape(-1, 4), F1.reshape(-1, 4)
                S00, S10, S11 = f0.T @ f0 / len(f0), f1.T @ f0 / len(f0), f1.T @ f1 / len(f1)
                res = (S11 - S10 @ torch.linalg.solve(S00, S10.T)).diagonal()       # residual variance per feature
                _, Cb = batch_cov_penalty(torch.cat([F0, F1], 1))
                la = torch.zeros(4, dtype=D64, requires_grad=True)                     # log feature scales
                opt = torch.optim.LBFGS([la], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    a = la.exp()
                    L = (a**2 * res).sum() + lam * (((a[:, None] * Cb * a[None, :]) - I4) ** 2).sum((-1, -2)).mean()
                    L.backward()
                    return L
                opt.step(closure)
                Lv = float(closure().detach())
                if four not in best or Lv < best[four][0]:
                    Lz = torch.linalg.cholesky(0.5 * (S00 + S11))
                    M = torch.linalg.solve_triangular(Lz, torch.linalg.solve_triangular(Lz, S10, upper=False).T, upper=False).T
                    best[four] = (Lv, c1, c2, float((torch.linalg.svdvals(M) ** 2).sum()))
    return best


def term_counts(runs, tabs, group, levels):
    """terms of the summaries learned on the fixed narrow sensor: a term counts as learned when it reaches half
    its exact value"""
    rows = []
    t = tabs[group]
    for _, r in t[(t["mode"] == "freeze_nl")].iterrows():
        if not any(np.isclose(r.sig2, lv) for lv in levels):
            continue
        trained, exact = pf.summary_terms(runs, group, int(r.idx))
        found = trained >= 0.5 * exact
        rows.append(dict(group=group, sig2=round(float(r.sig2), 6), seed=r.seed, idx=int(r.idx), found=int(found.sum()),
                         share=float(trained.sum() / exact.sum()), ratio_min_found=float((trained / exact)[found].min()),
                         ratio_max_found=float((trained / exact)[found].max()), trained=np.round(trained, 3), exact=np.round(exact, 3)))
    return pd.DataFrame(rows)


def table_terms(runs, tabs, sens, levels=(0.03, 0.1, 0.3, 0.6)):
    acc = term_counts(runs, tabs, "F_long_d4", levels)
    z = np.load(runs / "F_long_d4.npz")
    rows = []
    for lv in levels:
        j = LEVELS.index(lv)
        W = es.to_modes(sens["S_nl4"][j])
        exact = es.top_terms(es.cancorr(W, lv), 4)[0]
        built = constructed_losses(W, lv)
        three = [built[False][0]] + [constructed_losses(W, lv, noise_angle=th)[False][0] for th in np.arange(1, 6) * np.pi / 6]
        a = acc[np.isclose(acc.sig2, lv)].sort_values("idx")
        rows.append({"sig2": lv, "exact terms": ", ".join(f"{v:.3f}" for v in exact.tolist()),
                     "terms learned": ", ".join(str(v) for v in sorted(a.found, reverse=True)), "share of exact score": a.share.mean(),
                     "4 terms, built": f"{built[True][0]:.3f}", "3 terms, built": f"{min(three):.3f}-{max(three):.3f}",
                     "trained": ", ".join(f"{trained_loss(z, lv, i):.3f}" for i in a.idx)})
    return pd.DataFrame(rows), acc


# ---------------------------------------------------------------- Table 5: eight slots
def table_eight(tabs, sens, slow=True):
    W_lin = torch.stack([es.to_modes(s) for s in sens["S_lin"]])
    sg = torch.tensor(LEVELS, dtype=D64).view(-1, 1, 1)
    climbed = None
    if slow:                                     # small steps on the eight-slot score, from the linear optimum
        W_up, _ = es.ascend(W_lin, sg, 8, "nl", steps=6000, lr=0.003)
        climbed = es.n_eff(W_up).numpy()
    lin_theory = es.n_eff(W_lin).numpy()
    c, s = tabs["A_mlp_cov_d8"], tabs["H_sig005_d8"]
    rows = []
    for j, lv in enumerate(LEVELS):
        cq, sq = at(c[c["mode"] == "learn"], lv), at(s[s["mode"] == "learn"], lv)
        rows.append({"sig2": lv, "breadth, linear theory": lin_theory[j],
                     "breadth, nonlinear resting point": np.nan if climbed is None else climbed[j],
                     "breadth, covariance": cq.neff.mean(), "breadth, SIGReg": sq.neff.mean(),
                     "score, covariance": (cq.J_ach / cq.Jstar_lin).mean(), "score, SIGReg": (sq.J_ach / sq.Jstar_lin).mean(),
                     "ceiling J*_8/J*_lin": sens["J_nl8"][j] / sens["J_lin"][j], "runs (covariance, SIGReg)": f"{len(cq)}, {len(sq)}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Table 6: race on the exact scores
def table_race():
    res = es.race()
    levels = sorted({lv for lv, _ in res})
    return pd.DataFrame([{"sig2": lv, **{str(t): float(np.mean(res[(lv, t)][0] > 3.5)) for t in es.RACE_STEPS}} for lv in levels])


# ---------------------------------------------------------------- Table 7: best scores
def table_best(allruns):
    cov4 = allruns[(allruns.reg == "cov") & (allruns.enc == "mlp") & (allruns.d == 4) & (allruns.H == 64)].copy()
    cov4["ratio"] = cov4.J_ach / cov4.Jstar_lin
    rows = []
    for lv in LEVELS:
        g = at(cov4, lv)
        movable, fixed = g[~g["mode"].str.startswith("freeze")], g[g["mode"].str.startswith("freeze_nl")]
        scratch = g[g["mode"].str.startswith("learn")]
        rows.append({"sig2": lv, "ceiling J*_4/J*_lin": (g.Jstar_nl / g.Jstar_lin).iloc[0], "best, movable": movable.ratio.max(),
                     "best, fixed": fixed.ratio.max(), "best, random start": scratch.ratio.max(),
                     "median, random start": scratch.ratio.median(), "runs (movable, fixed, random)": f"{len(movable)}, {len(fixed)}, {len(scratch)}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- numbers quoted in Section 4
def near_resting_point(df, land, keys, tol=0.08):
    return np.array([min(abs(r.neff - ne) for k in keys for ne, _ in land[k][f"{r.sig2:g}"]) <= tol for r in df.itertuples()])


def text_numbers(runs, tabs, allruns, land, best, terms_acc):
    print("\n=== Numbers quoted in Section 4")
    tr = lambda g: tabs[g][tabs[g]["mode"].isin(pf.TRAINABLE)]
    a4, a8, s4 = tr("A_mlp_cov_d4"), tr("A_mlp_cov_d8"), tr("F_mlp_sig005_d4")
    print(f"4.1 covariance, d=4: {len(a4)} runs, within 0.08 of a linear or nonlinear resting point: {near_resting_point(a4, land, ['lin_4', 'nl_4']).mean():.1%}")
    print(f"4.1 covariance, d=8: {len(a8)} runs, within 0.08 of an eight-slot nonlinear resting point: {near_resting_point(a8, land, ['nl_8']).mean():.1%}, "
          f"of a linear one: {near_resting_point(a8, land, ['lin_4']).mean():.1%}")
    print(f"4.1 SIGReg, d=4: {len(s4)} runs, within 0.08 of a linear resting point: {near_resting_point(s4, land, ['lin_4']).mean():.1%}")
    rt = pf.race_table(allruns, pf.RACE_CONDITIONS)
    tot = rt.groupby("condition", sort=False)[["squared", "n"]].sum()
    plain = lambda label: label.replace(r"$\times$", "x")
    print("4.2 runs ending with a second-order summary:", "; ".join(f"{plain(c)}: {int(r.squared)} of {int(r.n)}" for c, r in tot.iterrows()))
    slow = rt[(rt.condition == list(pf.RACE_MODES)[2]) & (rt.squared > 0)]
    print("4.2 ten times slower sensor, noise levels with second-order runs:", slow.sig2.round(4).tolist())
    steps, ne, modes, sig2 = pf.breadth_over_time(runs, "G_speed_d4")
    sel = (modes == "learn@x10") & np.isclose(sig2, 0.1)
    print("4.2 ten times faster sensor at noise 0.1, breadth at the last snapshot within 2,000 steps:",
          np.round(ne[steps <= 2000][-1, sel], 2).tolist(), "| at the end:", np.round(ne[-1, sel], 2).tolist())
    steps, ne, modes, sig2 = pf.breadth_over_time(runs, "G_warm_d4")
    sel = np.char.startswith(modes.astype(str), "learn@warm") & np.isclose(sig2, 0.1)
    print("4.2 sensors released late at noise 0.1, breadth at the end:", np.round(ne[-1, sel], 2).tolist())
    sig = pd.concat([tabs["F_mlp_sig005_d4"], tabs["F_mlp_sig05_d4"]])
    q = sig[(sig["mode"] == "learn") & (sig.sig2 <= 0.31)]
    print(f"4.3 SIGReg from random sensors at noise <= 0.3: {len(q)} runs, smallest breadth {q.neff.min():.2f}, largest second-order share {q.w2.max():.4f}")
    q = tabs["A_mlp_cov_d4"]
    q = at(q[q["mode"] == "learn"], 0.3)
    print(f"4.3 covariance from random sensors at noise 0.3: breadths {np.round(q.neff.values, 2).tolist()}, narrowed (below 3.5): {(q.neff < 3.5).sum()} of {len(q)}")
    q = pd.concat([tabs["F_mlp_sig005_d4"], tabs["F_mlp_sig05_d4"], tabs["H_long_sig005_d4"]])
    q = q[q.sig2 >= 0.099]
    print(f"4.3 SIGReg, four slots, noise >= 0.1: {len(q)} runs, largest excess over the linear score of the run's own sensor: "
          f"{(q.J_ach / q.J_lin_S).max() - 1:.2%}")
    rows = []
    for name, g in RULES[1:]:
        q = tabs[g]
        q = q[(q["mode"] == "freeze_nl") & (q.sig2 > 0.005) & (q.sig2 < 0.05)]
        rows += [f"{name} at {lv:g}: {v:.2f}" for lv, v in q.groupby(q.sig2.round(4)).w2.mean().items()]
    print("4.3 SIGReg on the fixed narrow sensor, mean second-order share:", "; ".join(rows))
    b = best.set_index("sig2")
    print("4.4 best movable runs above J*_lin:", ", ".join(f"{lv:g}: {b.loc[lv, 'best, movable'] - 1:.1%}" for lv in (0.1, 0.3, 0.6, 1.0)),
          "| ceilings:", ", ".join(f"{b.loc[lv, 'ceiling J*_4/J*_lin'] - 1:.1%}" for lv in (0.1, 0.3, 0.6, 1.0)))
    print(f"4.4 random starts: best {b['best, random start'].max() - 1:.1%} above J*_lin; median within "
          f"{(b['median, random start'] - 1).abs().max():.1%} of it")
    if terms_acc is not None:
        a = terms_acc
        print(f"4.4 learned terms on the fixed narrow sensor, share of their exact value: {a.ratio_min_found.min():.0%}-{a.ratio_max_found.max():.0%}"
              f" ({a[a.sig2 <= 0.31].ratio_min_found.min():.0%}-{a[a.sig2 <= 0.31].ratio_max_found.max():.0%} for noise <= 0.3)")
        wide = term_counts(runs, tabs, "H_wide_d4", (0.1, 0.3, 0.6))
        print("4.4 network twice as wide, terms learned per run:", "; ".join(f"{lv:g}: {', '.join(str(v) for v in sorted(g.found, reverse=True))}"
                                                                        for lv, g in wide.groupby("sig2")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "recomputed" / "tables"))
    ap.add_argument("--skip-slow", action="store_true", help="leave out Tables 1, 5 (climb) and 6")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = pathlib.Path(args.data)
    t0 = time.time()
    sens = dict(np.load(data / "sensors_opt.npz"))
    land = json.load(open(data / "landscape.json"))
    runs = data / "runs"
    tabs = {g: pf.per_model(runs, g, sens) for g in sorted(p.stem for p in runs.glob("*.json"))}
    allruns = pd.concat(tabs.values(), ignore_index=True)
    allruns.to_csv(out / "runs_per_model.csv", index=False)
    f3 = lambda v: f"{v:.3f}"
    groups = table_groups(tabs)
    show(f"Table 4: training groups ({groups.models.sum()} models)", groups, out, "table4_groups")
    if not args.skip_slow:
        rest, rest_detail = table_rest(runs, tabs)
        show("Table 1: rest test", rest, out, "table1_rest_test")
        rest_detail.to_csv(out / "table1_rest_test_per_model.csv", index=False)
    show("Table 2: score with the sensor fixed at the narrow four-slot optimum, relative to J*_lin", table_rule(tabs), out, "table2_fixed_sensor", f3)
    terms, acc = table_terms(runs, tabs, sens)
    show("Table 3: missing terms and training loss (three terms, built: range over the direction of the noise slot)", terms, out,
         "table3_terms_and_loss", f3)
    acc.drop(columns=["trained", "exact"]).to_csv(out / "table3_terms_per_run.csv", index=False)
    show("Table 5: eight slots", table_eight(tabs, sens, slow=not args.skip_slow), out, "table5_eight_slots", lambda v: f"{v:.3f}")
    if not args.skip_slow:
        show("Table 6: share of 96 random sensors ending wide, by steps on the linear score first", table_race(), out, "table6_race", lambda v: f"{v:.2f}")
    best = table_best(allruns)
    show("Table 7: best scores relative to J*_lin (covariance penalty, four slots, 64 units)", best, out, "table7_best_scores", f3)
    text_numbers(runs, tabs, allruns, land, best, acc)
    print(f"\nwrote CSV files to {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

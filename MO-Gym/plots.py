"""Figures for the SURFACE experiments (matplotlib, figure_by_CC style).

Reads results/<env>.json + results/<env>.npz written by run_experiment.py and emits PDFs into
figures/: PF coverage scatter (SURFACE vs uniform), uniformity-metric bars, the cost-vs-uniformity
ladder (grid needs O(N^{M-1}) to match SURFACE at N), the beta-sweep (J bounded away from 0; front
contraction), and the quadratic surrogate-error-vs-fill-distance validation.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")

BLUE = "#1f77b4"   # SURFACE
RED = "#d62728"    # uniform weighting
GRAY = "0.7"


def _load(key):
    with open(os.path.join(RESULTS, f"{key}.json")) as f:
        j = json.load(f)
    z = dict(np.load(os.path.join(RESULTS, f"{key}.npz")))
    return j, z


def _project(ref, F):
    """PCA-to-2D using the reference front's principal axes, applied to both ref and F.
    A faithful chart for the M=3 case (the front is a 2-manifold); not used for M>=4."""
    mu = ref.mean(0)
    _, _, Vt = np.linalg.svd(ref - mu, full_matrices=False)
    P = Vt[:2].T
    return (ref - mu) @ P, (F - mu) @ P


def fig_coverage(key):
    """Objective-space coverage. M=2: raw (f1,f2); M=3: 2-D PCA chart of the 2-manifold.
    M>=4: no plot -- a (>=3)-manifold has no faithful 2-D view, so uniformity is reported by the
    metrics (computed in full M-D), not a scatter."""
    j, z = _load(key)
    M = j["M"]
    if M >= 4:
        return
    from surface.envs import get_spec
    ref, surf, uni = z["ref_F"], z["surface_F"], z["uniform_F"]
    labels = get_spec(key).obj_labels
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, (F, col, name, mark_v) in zip(
            axes, [(surf, BLUE, "SURFACE", True), (uni, RED, "uniform weighting", False)]):
        if M == 2:
            P2, F2, xlab, ylab = ref[:, :2], F[:, :2], labels[0], labels[1]
        else:
            P2, F2 = _project(ref, F)
            xlab, ylab = "PC1", "PC2"
        ax.scatter(P2[:, 0], P2[:, 1], s=6, color=GRAY, alpha=0.45, zorder=1)
        ax.scatter(F2[:, 0], F2[:, 1], s=30, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        if mark_v:
            ax.scatter(F2[:M, 0], F2[:M, 1], s=70, facecolors="none", edgecolors="k",
                       linewidth=1.1, zorder=4, label=r"pinned $\mathbf{e}_m$")
            ax.legend(fontsize=7.5, frameon=False, loc="best")
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)
        ax.set_title(f"{name}  (N={j['N']})", fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
    sub = "raw objectives" if M == 2 else "2-D PCA chart of the 2-manifold"
    fig.suptitle(f"{j['display']} (M={M}): PF coverage ({sub}, $\\beta$={j['beta']})", fontsize=11)
    fig.tight_layout()
    _save(fig, f"{key}_coverage")


def fig_metric_bars(key):
    j, _ = _load(key)
    s, u = j["methods"]["surface"], j["methods"]["uniform"]
    names = ["cv_nn", "fill", "igd"]
    labels = ["CV(nn-gap)", "fill dist", "IGD"]
    sv = [s[n] for n in names]; uv = [u[n] for n in names]
    x = np.arange(len(names)); w = 0.36
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.bar(x - w/2, sv, w, color=BLUE, label="SURFACE")
    ax.bar(x + w/2, uv, w, color=RED, label="uniform")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("lower = more uniform / better coverage")
    ax.set_title(f"{j['display']}  (N={j['N']})", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, f"{key}_metrics")


def fig_cost_curve(key):
    j, _ = _load(key)
    ladder = j["grid_ladder"]; sp = j["surface_point"]
    n = [d["n"] for d in ladder]; igd = [d["igd"] for d in ladder]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(n, igd, "o-", color=RED, label="Das-Dennis grid")
    ax.axhline(sp["igd"], color=BLUE, ls="--", lw=1, label=f"SURFACE IGD (N={sp['n']})")
    ax.scatter([sp["n"]], [sp["igd"]], color=BLUE, s=50, zorder=5, edgecolor="white")
    ax.set_xscale("log"); ax.set_xlabel("# probes (solves)"); ax.set_ylabel("IGD (lower better)")
    ax.set_title(f"{j['display']}: cost vs coverage\n(grid needs $O(N^{{M-1}})$ to match SURFACE)",
                 fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, f"{key}_cost")


def fig_beta_sweep(key):
    j, _ = _load(key)
    sw = j["beta_sweep"]
    b = [d["beta"] for d in sw]
    jmin = [d["J_min"] for d in sw]; jmax = [d["J_max"] for d in sw]
    ratio = [d["J_ratio"] for d in sw]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax1.plot(b, jmin, "o-", color=BLUE, label=r"$\min_K J$")
    ax1.plot(b, jmax, "s--", color=RED, label=r"$\max_K J$")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel(r"$\beta$"); ax1.set_ylabel("surface density J(w) on K")
    ax1.set_title(r"$J$ bounded away from 0 on the interior ($\beta>0$)", fontsize=9)
    ax1.legend(fontsize=8, frameon=False)
    ax2.plot(b, ratio, "o-", color=BLUE)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel(r"$\beta$"); ax2.set_ylabel(r"$J_{\max}/J_{\min}$ (conditioning)")
    ax2.set_title(r"front stiffer / worse-conditioned as $\beta\downarrow$", fontsize=9)
    fig.suptitle(f"{j['display']}: KL temperature sweep", fontsize=10)
    fig.tight_layout()
    _save(fig, f"{key}_beta")


def fig_quadratic():
    path = os.path.join(RESULTS, "quadratic_validation.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = json.load(f)["rows"]
    h = [r["h_d"] for r in rows]; fe = [r["f_err"] for r in rows]; pe = [r["psi_err"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.loglog(h, fe, "o-", color=BLUE, label=r"$\|\hat f_{PF}-f_{PF}\|_\infty$")
    ax.loglog(h, pe, "s-", color=RED, label=r"$\|\hat\psi-\psi\|$")
    ax.set_xlabel("probe fill distance $h_d$"); ax.set_ylabel("error")
    ax.set_title("Quadratic testbed: surrogate consistency\n(validates Lemma surrogate)", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, "quadratic_validation")


def fig_theory():
    path = os.path.join(RESULTS, "theory.json")
    if not os.path.exists(path):
        return
    T = json.load(open(path))
    # --- convergence curves: R_t and E_t vs iteration, exact vs surrogate ---
    c = T["convergence"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a1.semilogy(np.abs(c["R_exact"]) + 1e-18, "o-", color=BLUE, ms=3, label="exact geometry")
    a1.semilogy(np.abs(c["R_surr"]) + 1e-18, "s--", color=RED, ms=3, label="surrogate")
    a1.set_xlabel("Lloyd iteration"); a1.set_ylabel(r"centroidal residual $R_t$")
    a1.set_title(r"$R_t\to0$ floor-free (both)", fontsize=9); a1.legend(fontsize=8, frameon=False)
    a2.semilogy(np.abs(c["E_exact"]) + 1e-18, "o-", color=BLUE, ms=3, label="exact (no floor)")
    a2.semilogy(np.abs(c["E_surr"]) + 1e-18, "s--", color=RED, ms=3, label="surrogate (floor)")
    a2.set_xlabel("Lloyd iteration"); a2.set_ylabel(r"energy gap $\mathcal{E}_t$")
    a2.set_title(r"$\mathcal{E}_t\to0$ exact; $\to$floor with surrogate", fontsize=9)
    a2.legend(fontsize=8, frameon=False)
    fig.suptitle("Convergence on the quadratic testbed (Thm., Cor. residual)", fontsize=10)
    fig.tight_layout(); _save(fig, "theory_convergence")

    # --- floor vs N with N^{-2/(M-1)} reference ---
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, key in zip(axes, ("M2", "M3")):
        d = T["floor"][key]
        Ns = np.array([r["N"] for r in d["rows"]], float)
        fl = np.array([r["floor"] for r in d["rows"]], float)
        rate = d["rate"]
        ax.loglog(Ns, fl, "o-", color=BLUE, label="reconstruction error")
        ref = fl[0] * (Ns / Ns[0]) ** (-rate)
        ax.loglog(Ns, ref, ":", color="0.4", label=fr"$N^{{-{rate:.0f}}}$ reference")
        ax.set_xlabel("N (probes)"); ax.set_ylabel("floor (recon. error)")
        ax.set_title(fr"$M={key[1]}$: floor $\sim N^{{-2/(M-1)}}={{}}N^{{-{rate:.0f}}}$", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(r"Reconstruction floor scaling (Thm., rem:tightness)", fontsize=10)
    fig.tight_layout(); _save(fig, "theory_floor_vs_N")

    # --- equidistribution: cell-mass CV, single-init vs best-of-restarts ---
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, key in zip(axes, ("M2", "M3")):
        d = T["equidistribution"][key]
        Ns = [r["N"] for r in d["rows"]]
        ax.plot(Ns, [r["cvmass_single"] for r in d["rows"]], "s--", color=RED, label="single init")
        ax.plot(Ns, [r["cvmass_best"] for r in d["rows"]], "o-", color=BLUE,
                label=f"best of {d['restarts']} restarts")
        ax.set_xlabel("N"); ax.set_ylabel("cell-mass CV"); ax.set_ylim(bottom=0)
        ax.set_title(fr"$M={key[1]}$: restarts recover uniform cells", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Equidistribution: restarts approach the energy-minimal CVT (rem:energy_uniform)",
                 fontsize=10)
    fig.tight_layout(); _save(fig, "theory_equidistribution")


def _save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name + ".pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))


def main():
    import sys
    keys = sys.argv[1:] or ["fruit-tree", "resource-gathering", "four-room", "deep-sea-treasure"]
    fig_quadratic()
    fig_theory()
    for k in keys:
        if not os.path.exists(os.path.join(RESULTS, f"{k}.json")):
            print("skip (no results):", k)
            continue
        for fn in (fig_coverage, fig_metric_bars, fig_cost_curve, fig_beta_sweep):
            try:
                fn(k)
            except Exception as e:
                print(f"  [{k}] {fn.__name__} failed: {e}")


if __name__ == "__main__":
    main()

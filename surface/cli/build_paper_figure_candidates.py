"""Build direct, source-indexed paper-figure candidates from frozen analyses."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


COLORS = {
    "surface": "#0072B2", "uniform": "#E69F00", "oracle_j": "#009E73",
    "smsemoa": "#CC79A7", "nsga3": "#666666", "umod": "#D55E00",
    "hvgrad": "#56B4E9", "agg_pbi": "#F0E442",
}
DISPLAY = {
    "surface": "SURFACE", "uniform": "Uniform", "oracle_j": r"Oracle-$J$",
    "umod": "UMOD", "deagng": "DEA-GNG", "lmpfe": "LMPFE", "subset": "Subset",
    "nsga3": "NSGA-III", "smsemoa": "SMS-EMOA", "moead": "MOEA/D",
    "moead_awa": "MOEA/D-AWA", "agg_mtche": "Agg-mTche", "agg_ls": "Agg-LS",
    "agg_pbi": "Agg-PBI", "epo": "EPO", "pmgda": "PMGDA", "hvgrad": "HVGrad",
}
MARKERS = {
    "surface": "*", "uniform": "s", "oracle_j": "^", "smsemoa": "D",
    "nsga3": "o", "umod": "v", "hvgrad": "P", "agg_pbi": "X",
}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10.5,
        "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.6,
        "lines.linewidth": 1.8, "lines.markersize": 5,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(figure: plt.Figure, output: Path, stem: str) -> None:
    figure.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def _method_style(method: str) -> dict[str, Any]:
    return {
        "color": COLORS.get(method, "#999999"),
        "marker": MARKERS.get(method, "o"),
        "label": DISPLAY.get(method, method),
    }


def _format_control_axis(axis: plt.Axes) -> None:
    axis.xaxis.label.set_size(14)
    axis.yaxis.label.set_size(14)
    axis.tick_params(axis="both", labelsize=12.5)


def _one_round_rate_figure(
    data: dict[str, Any], output: Path, stem: str, objectives: int
) -> None:
    probes = np.asarray(data["free_probes"], dtype=int)
    series = (
        ("curved_mass_residual", "curved-mass residual", COLORS["surface"], "o"),
        ("density_c0_error", r"density $C^0$ error", "#D55E00", "s"),
        ("chart_c1_error", r"chart $C^1$ error", "#009E73", "^"),
    )
    figure, axis = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
    for field, label, color, marker in series:
        axis.plot(probes, np.asarray(data[field], dtype=float),
                  color=color, marker=marker, label=label)
    exponent = -2.0 / (objectives - 1)
    anchor = float(np.asarray(data["chart_c1_error"], dtype=float)[-1])
    guide = anchor * (probes / probes[-1]) ** exponent
    exponent_label = "-1" if objectives == 3 else "-2/5"
    axis.plot(
        probes, guide, color="#555555", linestyle="--", linewidth=1.6,
        label=rf"theoretical $N^{{{exponent_label}}}$",
    )
    axis.set(xscale="log", yscale="log", xlabel="free probes",
             ylabel="error / residual")
    axis.set_xticks(probes, [str(value) for value in probes])
    axis.legend(frameon=False, fontsize=9.2)
    _format_control_axis(axis)
    _save(figure, output, stem)



def controlled_figures(radial: dict[str, Any], resolution: list[dict[str, str]],
                       m4_resolution: list[dict[str, str]],
                       m3_rates: dict[str, Any],
                       m6_rates: dict[str, Any],
                       quadratic: list[dict[str, str]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
    kappa = np.asarray(radial["kappa"], dtype=float)
    x = np.exp(4.0 * kappa / 3.0) * np.sqrt(
        (8.0 * kappa**2 + 8.0 * kappa + 3.0) / 3.0
    )
    for method in ("uniform", "surface", "oracle_j"):
        y = np.asarray(radial["r_pf"][method], dtype=float)
        axis.plot(x, y, **_method_style(method))
    axis.set(
        xscale="log",
        xlabel=r"PF-area distortion $D_\kappa=J_{\max}/J_{\min}$",
        ylabel=r"PF-area residual $R_{\rm PF}$",
    )
    axis.axhline(0.0, color="#555555", linewidth=0.7)
    axis.legend(frameon=False, fontsize=11)
    _format_control_axis(axis)
    _save(figure, output, "controlled_radial_distortion")

    figure, axis = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
    rows = sorted((row for row in resolution if row["method"] == "surface"), key=lambda row: int(row["free_probes"]))
    probes = np.asarray([int(row["free_probes"]) for row in rows])
    series = (
        ("r_pf_high", r"terminal $R_{\rm PF}$", COLORS["surface"], "o"),
        ("density_sup_error", r"density $L_\infty$ error", "#D55E00", "s"),
        ("chart_c1_error", r"chart $C^1$ error", "#009E73", "^"),
    )
    for field, label, color, marker in series:
        axis.plot(probes, [float(row[field]) for row in rows], color=color, marker=marker, label=label)
    axis.set(xscale="log", yscale="log", xlabel="free probes", ylabel="error / residual")
    axis.set_xticks(probes, [str(value) for value in probes])
    axis.legend(frameon=False, fontsize=10)
    _format_control_axis(axis)
    _save(figure, output, "controlled_dtlz2_resolution")

    _one_round_rate_figure(
        m3_rates, output, "controlled_dtlz2_m3_one_round_rates", objectives=3
    )

    # Cache-free reconstructed-density ladder.
    m4_rows = sorted(m4_resolution, key=lambda row: int(row["partition_level"]))
    m4_probes = np.asarray([int(row["free_probes"]) for row in m4_rows])
    # Match metric colors across the controlled-rate figures.
    m4_series = (
        ("curved_mass_residual", "curved-mass residual", COLORS["surface"], "o"),
        ("heldout_divergence_error", "held-out divergence", "#D55E00", "s"),
        ("flat_mass_cv", "flat-cell CV", "#009E73", "^"),
    )
    figure, axis = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
    for field, label, color, marker in m4_series:
        axis.plot(m4_probes, [float(row[field]) for row in m4_rows],
                  color=color, marker=marker, label=label)
    axis.set(yscale="log", xlabel="free probes", ylabel="error / residual")
    axis.set_xticks(m4_probes, [str(value) for value in m4_probes])
    axis.legend(frameon=False, fontsize=9.2)
    _format_control_axis(axis)
    _save(figure, output, "controlled_dtlz2_m4_resolution")

    _one_round_rate_figure(
        m6_rates, output, "controlled_dtlz2_m6_one_round_rates", objectives=6
    )

    order = ["1", "2", "4", "8", "16", "exact"]
    by_key = {(row["method"], row["inner_label"]): row for row in quadratic}
    position = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(4.6, 3.45), constrained_layout=True)
    for method in ("surface", "uniform"):
        values = [float(by_key[(method, label)]["finest_independent_r_pf"]) for label in order]
        axis.plot(position, values, **_method_style(method))
    surface_values = [float(by_key[("surface", label)]["finest_independent_r_pf"]) for label in order]
    axis.set(xticks=position, xticklabels=order, xlabel="inner gradient steps", ylabel=r"PF-area residual $R_{\rm PF}$")
    axis.legend(frameon=False)
    axis.text(0.98, 0.08, rf"SURFACE $\leq {max(surface_values):.3g}$", transform=axis.transAxes, ha="right", fontsize=8, color=COLORS["surface"])
    _save(figure, output, "controlled_quadratic_residual")

    figure, axis = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
    decision = [float(by_key[("surface", label)]["terminal_max_decision_error"]) for label in order]
    axis.plot(position, decision, color="#666666", marker="x", linestyle="--")
    axis.set(xticks=position, xticklabels=order, xlabel="inner gradient steps", ylabel="maximum decision error")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _save(figure, output, "controlled_quadratic_decision_error")


def rank_figure(rows: list[dict[str, str]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(3.2, 2.55), constrained_layout=True)
    offsets = {
        "surface": (5, 4), "uniform": (5, 4), "smsemoa": (5, -12),
        "subset": (5, 4), "nsga3": (5, -11), "lmpfe": (-25, 8),
        "moead_awa": (8, -12), "moead": (8, -6),
        "deagng": (-42, 10), "umod": (5, 10),
    }
    for row in rows:
        method = row["method"]
        x = float(row["coverage_mean_rank"])
        y = float(row["normalized_hypervolume_gap_mean_mean_rank"])
        xerr = float(row["coverage_rank_sample_std"])
        yerr = float(row["normalized_hypervolume_gap_mean_rank_sample_std"])
        highlighted = method in {"surface", "uniform", "smsemoa"}
        rank_color = COLORS.get(method, "#888888") if highlighted else "#888888"
        rank_zorder = {"surface": 12, "uniform": 11, "smsemoa": 10}.get(method, 3)
        axis.errorbar(
            x, y, xerr=xerr, yerr=yerr, fmt=MARKERS.get(method, "o"),
            markersize=12 if method == "surface" else 8,
            color=rank_color, ecolor=rank_color,
            elinewidth=1.5, capsize=3.0, capthick=1.4,
            alpha=1.0 if highlighted else 0.72, zorder=rank_zorder,
        )
        dx, dy = offsets[method]
        axis.annotate(
            DISPLAY[method], (x, y), xytext=(dx, dy),
            textcoords="offset points", fontsize=9.2 if highlighted else 6.4,
            color=rank_color if highlighted else "#555555",
            fontweight="bold" if highlighted else "normal",
            zorder=rank_zorder + 1,
        )
    axis.set(xlabel=r"PF-area coverage rank $\downarrow$", ylabel=r"HV-gap rank $\downarrow$")
    axis.set_xlim(0.0, 10.5); axis.set_ylim(0.0, 10.7)
    axis.xaxis.label.set_size(12.5)
    axis.yaxis.label.set_size(12.5)
    axis.tick_params(axis="both", labelsize=11)
    _save(figure, output, "synthetic_mean_rank_tradeoff")

def cardinality_figures(rows: list[dict[str, str]], output: Path) -> None:
    selected = ("surface", "uniform", "smsemoa", "nsga3", "umod")
    metrics = (
        ("mass_max_relative_deviation_mean", "mass_max_relative_deviation_sample_std", r"PF-area imbalance $R_\infty$", "pf_area_imbalance"),
        ("normalized_hypervolume_gap_mean", "normalized_hypervolume_gap_sample_std", "normalized HV gap", "hv_gap"),
    )
    for objectives in (2, 3):
        for mean_field, std_field, ylabel, suffix in metrics:
            figure, axis = plt.subplots(figsize=(4.6, 3.45), constrained_layout=True)
            ticks = sorted({int(row["returned_points"]) for row in rows if row["benchmark"] == "dtlz2" and int(row["objectives"]) == objectives})
            for method in selected:
                series = sorted((row for row in rows if row["benchmark"] == "dtlz2" and int(row["objectives"]) == objectives and row["method"] == method), key=lambda row: int(row["returned_points"]))
                x = np.asarray([int(row["returned_points"]) for row in series])
                y = np.asarray([float(row[mean_field]) for row in series])
                error = np.asarray([float(row[std_field]) for row in series])
                style = _method_style(method)
                axis.errorbar(x, y, yerr=error, color=style["color"], marker=style["marker"], label=style["label"], capsize=2, linewidth=1.5, alpha=1.0 if method in {"surface", "uniform", "smsemoa"} else 0.75)
            axis.set(xlabel=r"returned cardinality $N$", ylabel=ylabel, title=rf"DTLZ2, $M={objectives}$")
            axis.set_xticks(ticks)
            axis.legend(frameon=False, ncol=2, fontsize=7.5)
            _save(figure, output, f"dtlz2_m{objectives}_{suffix}")

def _anchor_ratios(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    anchors = [row for row in rows if row["deterministic_anchor"] == "True"]
    output: dict[str, dict[str, float]] = {}
    for environment in sorted({row["environment"] for row in anchors}):
        by_method = {row["method"]: row for row in anchors if row["environment"] == environment}
        output[environment] = {
            "residual": float(by_method["surface"]["pf_area_voronoi_residual_mean"]) / float(by_method["uniform"]["pf_area_voronoi_residual_mean"]),
            "igd": float(by_method["surface"]["area_weighted_igd_mean"]) / float(by_method["uniform"]["area_weighted_igd_mean"]),
            "hv": float(by_method["surface"]["hypervolume_normalized_environment_returns_mean"]) / float(by_method["uniform"]["hypervolume_normalized_environment_returns_mean"]),
        }
    return output


def mogym_figure(rows: list[dict[str, str]], output: Path) -> None:
    ratios = _anchor_ratios(rows)
    order = ("deep_sea_treasure", "resource_gathering", "fruit_tree")
    names = ("Deep Sea\nTreasure", "Resource\nGathering", "Fruit Tree")
    metrics = (("residual", r"$R_{\rm PF}^{\rm Vor}$ ratio", False), ("igd", r"area-IGD ratio", False), ("hv", "environment-HV ratio", True))
    figure, axes = plt.subplots(1, 3, figsize=(8.2, 2.75), constrained_layout=True)
    for axis, (metric, ylabel, higher) in zip(axes, metrics):
        values = np.asarray([ratios[environment][metric] for environment in order])
        bars = axis.bar(np.arange(3), values, color=COLORS["surface"], width=0.66)
        axis.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0)
        axis.set(xticks=np.arange(3), xticklabels=names, ylabel=ylabel, title=("higher is better" if higher else "lower is better"))
        low = min(values.min(), 1.0); high = max(values.max(), 1.0)
        pad = max(0.05, 0.18 * (high - low))
        axis.set_ylim(max(0.0, low - pad), high + pad)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width()/2, value, f"{(value-1)*100:+.1f}%", ha="center", va="bottom", fontsize=8)
    figure.suptitle("SURFACE relative to Uniform under the common soft-value solver", fontsize=10)
    _save(figure, output, "mogym_common_solver_ratios")


def compas_figure(payload: dict[str, Any], output: Path) -> None:
    rows = {row["method"]: row["metrics"] for row in payload["method_summaries"]}
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.45), constrained_layout=True)
    highlighted = {"surface", "uniform", "umod", "hvgrad", "agg_pbi"}
    offset_a = {"surface": (5, 5), "uniform": (-34, 5), "umod": (5, 5), "hvgrad": (-39, -14), "agg_pbi": (-18, -13)}
    offset_b = {"surface": (5, 7), "uniform": (5, 4), "umod": (5, 4), "hvgrad": (-10, 13), "agg_pbi": (5, 4)}
    for method, metrics in rows.items():
        color = COLORS.get(method, "#AAAAAA") if method in highlighted else "#B7B7B7"
        marker = MARKERS.get(method, "o")
        size = 95 if method == "surface" else 48 if method in highlighted else 28
        u, hv = metrics["uniformity"], metrics["hypervolume"]
        axes[0].errorbar(u["mean"], hv["mean"], xerr=u["standard_deviation"], yerr=hv["standard_deviation"], fmt=marker, color=color, markersize=np.sqrt(size), capsize=2, alpha=1.0 if method in highlighted else 0.65)
        spacing, accuracy = metrics["spacing"], metrics["mean_accuracy"]
        axes[1].errorbar(spacing["mean"], accuracy["mean"], xerr=spacing["standard_deviation"], yerr=accuracy["standard_deviation"], fmt=marker, color=color, markersize=np.sqrt(size), capsize=2, alpha=1.0 if method in highlighted else 0.65)
        if method in highlighted:
            axes[0].annotate(DISPLAY[method], (u["mean"], hv["mean"]), xytext=offset_a[method], textcoords="offset points", fontsize=7.3, fontweight="bold" if method == "surface" else "normal")
            axes[1].annotate(DISPLAY[method], (spacing["mean"], accuracy["mean"]), xytext=offset_b[method], textcoords="offset points", fontsize=7.3, fontweight="bold" if method == "surface" else "normal")
    axes[0].set(xlabel="minimum-distance uniformity (higher is better)", ylabel="held-out hypervolume (higher is better)", title="(a) coverage–volume trade-off")
    axes[1].set(xlabel="spacing (lower is better)", ylabel="mean held-out accuracy (higher is better)", title="(b) spread–accuracy trade-off")
    figure.suptitle("COMPAS: no method dominates all empirical criteria", fontsize=10)
    _save(figure, output, "compas_tradeoff_summary")


def _water_effects(rows: list[dict[str, str]]) -> list[dict[str, float]]:
    by_key = {(row["method"], int(row["seed"])): row for row in rows}
    seeds = sorted({seed for method, seed in by_key if method == "surface"})
    output = []
    for seed in seeds:
        surface = by_key[("surface", seed)]; uniform = by_key[("uniform", seed)]
        output.append({
            "seed": float(seed),
            "hv_percent": 100.0 * (float(surface["hypervolume"]) / float(uniform["hypervolume"]) - 1.0),
            "nondominated_delta": float(surface["nondominated_policies"]) - float(uniform["nondominated_policies"]),
            "spacing_ratio": float(surface["return_space_spacing"]) / float(uniform["return_space_spacing"]),
        })
    return output


def water_figure(rows: list[dict[str, str]], output: Path) -> None:
    effects = _water_effects(rows)
    metrics = (("hv_percent", "HV change (%)", 0.0), ("nondominated_delta", "nondominated-policy change", 0.0), ("spacing_ratio", "spacing ratio", 1.0))
    figure, axes = plt.subplots(1, 3, figsize=(8.2, 2.75), constrained_layout=True)
    for axis, (field, ylabel, reference) in zip(axes, metrics):
        values = np.asarray([row[field] for row in effects])
        x = np.linspace(-0.12, 0.12, len(values))
        axis.scatter(x, values, color=COLORS["surface"], s=34, zorder=3)
        axis.scatter([0.0], [values.mean()], color="#111111", marker="D", s=40, zorder=4, label="mean")
        axis.axhline(reference, color="#555555", linestyle="--", linewidth=1)
        axis.set(xlim=(-0.35, 0.35), xticks=[], ylabel=ylabel)
        axis.text(0.03, 0.95, f"mean {values.mean():.3g}", transform=axis.transAxes, va="top", fontsize=8)
    axes[0].set_title("(a) dominated volume")
    axes[1].set_title("(b) set size")
    axes[2].set_title("(c) return-space spread")
    figure.suptitle("Water Reservoir $M=2$: paired SURFACE effects over five seeds", fontsize=10)
    _save(figure, output, "water_m2_paired_effects")



def baseline_diagnosis(payload: dict[str, Any], output: Path) -> None:
    primary_tasks = {"zdt1", "zdt2", "zdt4", "dtlz2", "dtlz3", "dtlz4"}
    rows = [
        row for row in payload["aggregate_rows"]
        if row["benchmark"] in primary_tasks
        and ((row["benchmark"].startswith("zdt") and int(row["objectives"]) == 2)
             or (row["benchmark"].startswith("dtlz") and int(row["objectives"]) in (2, 3)))
    ]
    keys = sorted({(row["benchmark"], int(row["objectives"]), int(row["returned_points"])) for row in rows})
    fields = (
        ("mass_max_relative_deviation_mean", r"$R_\infty$"),
        ("area_weighted_igd_mean", "area-IGD"),
        ("pf_area_fill_distance_mean", "fill"),
        ("normalized_hypervolume_gap_mean", "HV gap"),
    )
    methods = [method for method in DISPLAY if method not in {"oracle_j", "agg_mtche", "agg_ls", "agg_pbi", "epo", "pmgda", "hvgrad"}]
    records = []
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        wins = []
        for field, _ in fields:
            count = 0
            for key in keys:
                group = {row["method"]: row for row in rows if (row["benchmark"], int(row["objectives"]), int(row["returned_points"])) == key}
                count += float(group[method][field]) < float(group["uniform"][field])
            wins.append(count)
        records.append({
            "method": method, "wins": wins,
            "mean_gd": float(np.mean([float(row["generational_distance_to_pf_mean"]) for row in method_rows])),
            "duplicate_runs": int(sum(int(row["duplicate_runs"]) for row in method_rows)),
        })
    lines = [
        "# Why Uniform ranks ahead of most population baselines", "",
        f"The rank plot covers {len(keys)} task--dimension groups and is an end-to-end comparison. SURFACE and Uniform use the analytic/common-oracle scalarized solution map; population baselines also bear finite optimization error.", "",
        "| Method | beats Uniform on $R_\infty$ | area-IGD | fill | HV gap | mean distance to PF | duplicate runs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        wins = [f"{value}/{len(keys)}" for value in record["wins"]]
        lines.append(f"| {DISPLAY[record['method']]} | {wins[0]} | {wins[1]} | {wins[2]} | {wins[3]} | {record['mean_gd']:.4g} | {record['duplicate_runs']} |")
    lines.extend([
        "",
        "SMS-EMOA does beat Uniform on pointwise PF-area imbalance and HV gap in five of nine groups, and Subset beats it on HV gap in five of nine. The aggregate coverage rank nevertheless favors Uniform because no population method beats Uniform on area-weighted IGD in these registered groups, and only a few beat it on fill distance.", "",
        "The largest penalty is not merely geometry: several finite-budget population runs have substantial PF-convergence error or duplicate/nondominated-set collapse, especially on DTLZ3 and DTLZ4. Therefore the plot must be described as end-to-end. It is not evidence that uniform weights are intrinsically superior to every adaptive baseline under a common exact optimizer.", "",
    ])
    write_text_atomic(output / "BASELINE_RANK_DIAGNOSIS.md", "\n".join(lines))

def build(args: argparse.Namespace) -> Path:
    _style()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    radial = _load_json(args.radial)
    resolution = _load_csv(args.resolution)
    m4_resolution = _load_csv(args.m4_resolution)
    m3_rates = _load_json(args.m3_rates)
    m6_rates = _load_json(args.m6_rates)
    quadratic = _load_csv(args.quadratic)
    ranks = _load_csv(args.ranks)
    cardinality = _load_csv(args.cardinality)
    mogym = _load_csv(args.mogym)
    compas = _load_json(args.compas)
    water = _load_csv(args.water)
    primary = _load_json(args.primary)

    controlled_figures(radial, resolution, m4_resolution, m3_rates, m6_rates, quadratic, output)
    rank_figure(ranks, output)
    cardinality_figures(cardinality, output)
    mogym_figure(mogym, output)
    compas_figure(compas, output)
    water_figure(water, output)
    baseline_diagnosis(primary, output)

    sources = [args.radial, args.resolution, args.m4_resolution, args.m3_rates, args.m6_rates, args.quadratic, args.ranks, args.cardinality, args.mogym, args.compas, args.water, args.primary]
    write_json_atomic(output / "source_index.json", {
        "schema_version": "paper-figure-candidates-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": [{"path": str(path.resolve()), "sha256": _hash(path)} for path in sources],
        "figures": {
            "controlled_radial_distortion": "individual controlled figure; linear y-axis",
            "controlled_dtlz2_resolution": "individual multi-round M=3 transport-floor appendix diagnostic; log y-axis",
            "controlled_dtlz2_m3_one_round_rates": "individual archived one-round exact-inner M=3 chart/density/curved-mass rate figure with dashed N^-1 guide; log axes",
            "controlled_dtlz2_m4_resolution": "individual faithful cache-free M=4 reconstructed-density ladder; held-out divergence, independent curved-mass residual, and flat-cell CV; log y-axis",
            "controlled_dtlz2_m6_one_round_rates": "individual archived one-round exact-inner M=6 chart/density/curved-mass rate figure with dashed N^-2/5 guide; log axes",
            "controlled_quadratic_residual": "individual controlled figure; linear y-axis",
            "controlled_quadratic_decision_error": "individual appendix diagnostic; linear y-axis",
            "synthetic_mean_rank_tradeoff": "end-to-end rank candidate with across-task SD",
            "dtlz2_m2_pf_area_imbalance": "individual cardinality figure",
            "dtlz2_m2_hv_gap": "individual cardinality figure",
            "dtlz2_m3_pf_area_imbalance": "individual cardinality figure",
            "dtlz2_m3_hv_gap": "individual cardinality figure",
            "mogym_common_solver_ratios": "main-paper application candidate; deterministic anchors only",
            "compas_tradeoff_summary": "appendix candidate until Adult is complete",
            "water_m2_paired_effects": "appendix/limitations candidate",
        },
    })
    write_text_atomic(output / "VISUAL_AUDIT.md", "\n".join([
        "# Paper figure visual audit", "",
        "This directory contains direct replots from frozen tables, with both PNG and vector PDF output.", "",
        "## Controlled figures", "",
        "- Main-paper controlled panels are saved as independent title-free PDFs and composed 1x3 only in LaTeX.",
        "- No generated panel contains (a), (b), or (c) labels.",
        "- Radial distortion uses a log x-axis and linear y-axis.",
        "- The main-paper center and right panels are matched archived one-round exact-inner M=3/M=6 rate studies; both combine chart, density, and curved-mass errors on log axes.",
        "- The newer multi-round M=3 transport-floor plot and the M=4 Oracle-J certificate remain separate appendix assets.",
        "- Quadratic residual and decision error remain separate appendix diagnostics.", "",
        "## Synthetic comparison", "",
        "- Each DTLZ2 cardinality metric/dimension is a separate figure and returned cardinality is denoted N.",
        "- The mean-rank figure omits an internal title; its caption carries the description.",
        "- The mean-rank plot shows +/-1 sample SD across the nine task--dimension groups. These are across-task rank dispersions, not optimizer-seed error bars.",
        "- The rank comparison is end-to-end: Surface/Uniform use analytic/common-oracle scalarized solutions while population methods also bear finite optimization error.", "",
        "## Applications", "",
        "- MO-Gym common-solver ratios remain a main-paper candidate.",
        "- COMPAS remains appendix-only until Adult is complete and retains the source-derived/common-model label.",
        "- Water M=2 remains an applications/limitations figure rather than a headline win.", "",
    ]))
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radial", required=True, type=Path)
    parser.add_argument("--resolution", required=True, type=Path)
    parser.add_argument("--m4-resolution", required=True, type=Path)
    parser.add_argument("--m3-rates", required=True, type=Path)
    parser.add_argument("--m6-rates", required=True, type=Path)
    parser.add_argument("--quadratic", required=True, type=Path)
    parser.add_argument("--ranks", required=True, type=Path)
    parser.add_argument("--cardinality", required=True, type=Path)
    parser.add_argument("--mogym", required=True, type=Path)
    parser.add_argument("--compas", required=True, type=Path)
    parser.add_argument("--water", required=True, type=Path)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(build(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())

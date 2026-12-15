#!/usr/bin/env python3
"""Generate the 10-copy benzamidine--trypsin LiGaMD validation figures.

The repository stores processed, replica-level data rather than trajectories.
Everything plotted here comes from the CSV files in ``data/``.

Styling uses ``prism_graphpad.py`` (vendored beside this script) so the figures
match the GraphPad Prism-like house style used elsewhere in the project.

Run from this directory:

    python make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from prism_graphpad import (
    PRISM_COLORS,
    add_panel_label,
    plot_bar,
    prism_style,
    save_figure,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

EXPERIMENT_DG = -6.2        # kcal/mol, benzamidine--trypsin
BOUND_CUT = 5.0             # A, S1 occupancy criterion used throughout
UNBOUND_CUT = 10.0          # A, dissociation criterion


def figure_dissociation() -> None:
    """Fig 1: every replica loses its ligand; the boost that did it."""
    tr = pd.read_csv(DATA / "distance_traces_0p5ns.csv")
    summary = pd.read_csv(DATA / "replica_summary.csv")

    fig = plt.figure(figsize=(9.6, 3.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0])
    ax0, ax1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    replicas = sorted(tr["replica"].unique())
    for i, rep in enumerate(replicas):
        d = tr[tr["replica"] == rep]
        ax0.plot(d["time_ns"], d["bound_molecule_distance_A"],
                 color=PRISM_COLORS[i % len(PRISM_COLORS)], lw=1.0,
                 alpha=0.9, label=rep)
    ax0.axhline(UNBOUND_CUT, color="#4A4A4A", ls="--", lw=1.1, zorder=0)
    ax0.annotate("dissociated (%.0f \u00c5)" % UNBOUND_CUT,
                 (12, UNBOUND_CUT * 1.14), fontsize=7, color="#4A4A4A")
    prod_start = tr.loc[tr["production"] == 1, "time_ns"].min()
    ax0.axvline(prod_start, color="#9A9A9A", lw=1.0, ls=":")
    ax0.annotate("production\nstarts", (prod_start + 7, 5.1), fontsize=6.5,
                 color="#8A8A8A", va="center", ha="left")
    ax0.set_yscale("log")
    ax0.set_xlabel("Time (ns)")
    ax0.set_ylabel("Bound BEN N–Asp189 CG (Å)")
    ax0.set_xlim(0, tr["time_ns"].max())
    ax0.legend(ncol=3, fontsize=7, loc="upper left")
    ax0.set_title("Every replica loses the crystallographic ligand", pad=8)
    add_panel_label(ax0, "A", x=-0.11)

    tidy = pd.concat([
        pd.DataFrame({"replica": summary["replica"],
                      "component": "ligand",
                      "boost": summary["boost_ligand_mean"]}),
        pd.DataFrame({"replica": summary["replica"],
                      "component": "second group",
                      "boost": summary["boost_bonded_mean"]}),
    ])
    plot_bar(tidy, x="replica", y="boost", group="component",
             error="none", points=False, ax=ax1)
    ax1.set_xlabel("")
    ax1.set_ylabel("Mean boost (kcal/mol)")
    ax1.set_title("Production boost by group", pad=8)
    ax1.legend(title="", fontsize=7.5)
    add_panel_label(ax1, "B", x=-0.16)

    print(save_figure(fig, FIGURES / "dissociation_and_boost"))
    plt.close(fig)


def figure_pmf() -> None:
    """Fig 2: the reweighted 1D free energy profile and its estimators."""
    pmf = pd.read_csv(DATA / "pmf_1d.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.9), layout="constrained")
    series = [
        ("pmf_modified", "as simulated (biased)", "#4A4A4A", "-", 1.6),
        ("pmf_cum1", "1st order", PRISM_COLORS[7], "-", 1.2),
        ("pmf_cum2", "2nd order (reported)", PRISM_COLORS[1], "-", 2.1),
        ("pmf_cum3", "3rd order", PRISM_COLORS[0], "--", 1.2),
        ("pmf_expavg", "exponential average", PRISM_COLORS[2], ":", 1.4),
    ]
    for col, label, color, ls, lw in series:
        d = pmf[["d_A", col]].dropna()
        ax.plot(d["d_A"], d[col], color=color, ls=ls, lw=lw, label=label)
    ax.axvspan(4.5, 8.0, color="#C9C9C9", alpha=0.25, zorder=0)
    ax.annotate("transition region:\ncrossed too fast\nto converge", (6.25, 19.3),
                fontsize=7, ha="center", va="top", color="#5A5A5A")
    ax.set_xlim(2.5, 20)
    ax.set_xlabel("Nearest BEN N–Asp189 CG (Å)")
    ax.set_ylabel("Free energy (kcal/mol)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("Reweighted PMF, 6 × 500 ns", pad=8)
    print(save_figure(fig, FIGURES / "reweighted_pmf"))
    plt.close(fig)


def figure_limits() -> None:
    """Fig 3: why the benchmark does not yield a converged dG."""
    dg = pd.read_csv(DATA / "binding_free_energy.csv")
    cum = pd.read_csv(DATA / "cumulant_convergence.csv")
    dist = pd.read_csv(DATA / "boost_distribution_rep1.csv")
    terms = pd.read_csv(DATA / "cumulant_terms.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), layout="constrained")

    ax = axes[0]
    for i, (est, marker) in enumerate((("1D PMF cutoff", "o"),
                                       ("3D volume integral", "s"))):
        d = dg[dg["estimator"] == est]
        ax.plot(d["parameter_A"], d["dG_kcal_per_mol"], marker=marker,
                color=PRISM_COLORS[1 if i == 0 else 0], lw=1.8,
                markerfacecolor="white", markeredgewidth=1.2, label=est)
    ax.axhline(EXPERIMENT_DG, color="#4A4A4A", ls="--", lw=1.1)
    ax.annotate("experiment", (16.0, EXPERIMENT_DG + 0.35), fontsize=7,
                ha="right", color="#4A4A4A")
    ax.annotate("saturation ceiling\n$V_{box}/N_{ligand}$", (11.5, -3.0),
                fontsize=7, ha="center", color=PRISM_COLORS[0])
    ax.set_xlabel("Position of the dividing surface (Å)")
    ax.set_ylabel("$\\Delta G$ (kcal/mol)")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("3D removes the cutoff dependence,\nthen saturates", pad=8)
    add_panel_label(ax, "A")

    ax = axes[1]
    ax.plot(cum["order_index"], cum["dG_kcal_per_mol"], marker="o",
            color=PRISM_COLORS[2], lw=1.8, markerfacecolor="white",
            markeredgewidth=1.2)
    ax.axhline(EXPERIMENT_DG, color="#4A4A4A", ls="--", lw=1.1)
    ax.annotate("experiment", (0.05, EXPERIMENT_DG + 0.45), fontsize=7,
                color="#4A4A4A")
    ax.set_xticks(cum["order_index"])
    ax.set_xticklabels(cum["order"])
    ax.set_xlabel("Cumulant order")
    ax.set_ylabel("$\\Delta G$ (kcal/mol)")
    ax.set_title("No convergence with cumulant order", pad=8)
    add_panel_label(ax, "B")

    ax = axes[2]
    for i, (state, color) in enumerate((("occupied", PRISM_COLORS[1]),
                                        ("empty", PRISM_COLORS[0]))):
        d = dist[dist["site_state"] == state]
        ax.fill_between(d["dV_kcal_per_mol"], 0, d["density"], color=color,
                        alpha=0.45, linewidth=0, label="S1 %s" % state)
        row = terms[(terms["replica"] == "rep1") & (terms["site_state"] == state)]
        need = float(row["dV_needed"].iloc[0])
        top = float(row["dV_max_sampled"].iloc[0])
        # the gap the estimator has to extrapolate across
        ax.axvspan(top, need, color=color, alpha=0.16, linewidth=0)
        ax.axvline(top, color=color, lw=1.4)
        ax.axvline(need, color=color, lw=1.6, ls=":")
        ax.annotate("S1 %s\nmax sampled %.0f  |  needs %.0f" % (state, top, need),
                    (0.97, 0.93 - 0.16 * i), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7, color=color)
    ax.set_xlim(0, 58)
    ax.set_ylim(0, 0.155)
    ax.set_xlabel("Total boost $\\Delta V$ (kcal/mol)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("rep1: the weight comes from $\\Delta V$\nthe run never visited",
                 pad=8)
    add_panel_label(ax, "C")

    print(save_figure(fig, FIGURES / "reweighting_limits"))
    plt.close(fig)


def main() -> None:
    prism_style()
    figure_dissociation()
    figure_pmf()
    figure_limits()


if __name__ == "__main__":
    main()

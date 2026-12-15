#!/usr/bin/env python3
"""Reusable GraphPad Prism-like scientific plotting utility.

The module can be imported from a notebook or used directly from the command
line with a tidy CSV/TSV file.  It intentionally controls appearance only; it
does not perform project-specific data processing.

Examples
--------
Grouped column plot with raw observations and mean +/- SD::

    python prism_graphpad.py bar results.csv --x model --y auc --group split \
        --error sd --points --ylabel "ROC-AUC" --ylim 0.5 1.0 -o figures/auc

XY plot with one line per group::

    python prism_graphpad.py line kinetics.csv --x time --y response \
        --group treatment --error sem --xlabel "Time (min)" -o figures/time

ROC curves::

    python prism_graphpad.py roc predictions.csv --truth label --score probability \
        --group model -o figures/roc

Notebook use::

    from prism_graphpad import prism_style, plot_bar, save_figure
    prism_style()
    fig, ax = plot_bar(df, x="model", y="auc", group="split")
    save_figure(fig, "figures/auc")

Dependencies: numpy, pandas, matplotlib.  scikit-learn is needed only for ROC
and precision-recall curves.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


# Colour-blind-aware, print-friendly categorical palette.
PRISM_COLORS = (
    "#2A78D6",  # blue
    "#E76F51",  # vermilion
    "#43A047",  # green
    "#8E5AA9",  # purple
    "#E9A23B",  # amber
    "#20A4A7",  # teal
    "#D64C7F",  # magenta
    "#6F7C85",  # slate
)

PRISM_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "prism_blue", ["#F5F9FE", "#CDE2FB", "#86B6EF", "#3987E5", "#184F95"]
)
PRISM_DIVERGING = LinearSegmentedColormap.from_list(
    "prism_blue_red",
    ["#184F95", "#4C91DC", "#B9D5F3", "#F5F5F2", "#F2B7B5", "#E35A56", "#8E1F1E"],
)


def prism_style(font: str = "Arial", font_size: float = 10) -> None:
    """Apply a clean GraphPad Prism-like Matplotlib style globally.

    Arial is requested first and Matplotlib falls back to Liberation Sans or
    DejaVu Sans when Arial is unavailable.  Text remains editable in PDF/SVG.
    """
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, "Liberation Sans", "DejaVu Sans"],
            "font.size": font_size,
            "font.weight": "bold",
            "axes.labelsize": font_size + 1,
            "axes.labelweight": "bold",
            "axes.titlesize": font_size + 1,
            "axes.titleweight": "bold",
            "axes.linewidth": 1.4,
            "axes.edgecolor": "black",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.unicode_minus": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "legend.frameon": False,
            "legend.fontsize": font_size - 1,
            "legend.handlelength": 1.7,
            "lines.linewidth": 1.8,
            "lines.markersize": 5,
            "errorbar.capsize": 3,
            "figure.dpi": 120,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _palette(levels: Sequence[object], colors: Sequence[str] | None = None) -> dict[object, str]:
    colors = tuple(colors or PRISM_COLORS)
    return {level: colors[i % len(colors)] for i, level in enumerate(levels)}


def _ordered(values: pd.Series, order: Sequence[str] | None = None) -> list[object]:
    if order:
        observed = set(values.dropna().astype(str))
        return [v for v in order if v in observed]
    return list(pd.unique(values.dropna()))


def _error(values: Iterable[float], kind: str) -> float:
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    if kind == "none" or len(a) < 2:
        return 0.0
    sd = float(np.std(a, ddof=1))
    if kind == "sd":
        return sd
    if kind == "sem":
        return sd / math.sqrt(len(a))
    if kind == "ci95":
        return 1.96 * sd / math.sqrt(len(a))
    raise ValueError(f"Unknown error type: {kind}")


def _finish_axis(
    ax: plt.Axes,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ylim: Sequence[float] | None = None,
    xlim: Sequence[float] | None = None,
    reference: float | None = None,
) -> None:
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=8)
    if ylim:
        ax.set_ylim(*ylim)
    if xlim:
        ax.set_xlim(*xlim)
    if reference is not None:
        ax.axhline(reference, color="#7A7A7A", lw=1.1, ls="--", zorder=0)
    ax.tick_params(which="both", top=False, right=False)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.15, y: float = 1.04) -> None:
    """Add a bold panel label such as A, B, or C."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")


def save_figure(
    fig: plt.Figure,
    output: str | Path,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 600,
) -> list[Path]:
    """Save a figure in raster and editable vector formats.

    ``output`` is a filename stem.  Any suffix it already has is ignored.
    """
    stem = Path(output)
    if stem.suffix:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt.lower()}")
        fig.savefig(path, dpi=dpi if fmt.lower() == "png" else None)
        written.append(path)
    return written


def plot_bar(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    group: str | None = None,
    error: str = "sd",
    points: bool = True,
    connect: str | None = None,
    order: Sequence[str] | None = None,
    group_order: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    ax: plt.Axes | None = None,
    seed: int = 1234,
) -> tuple[plt.Figure, plt.Axes]:
    """Mean column plot with optional groups, errors, and raw observations."""
    fig, ax = (plt.subplots(figsize=(4.4, 3.4), layout="constrained") if ax is None else (ax.figure, ax))
    xs = _ordered(data[x], order)
    groups = _ordered(data[group], group_order) if group else [None]
    pal = _palette(groups, colors)
    width = min(0.72 / max(len(groups), 1), 0.62)
    centers = np.arange(len(xs), dtype=float)
    rng = np.random.default_rng(seed)

    for gi, level in enumerate(groups):
        offset = (gi - (len(groups) - 1) / 2) * width
        means, errors = [], []
        for category in xs:
            mask = data[x].astype(str).eq(str(category))
            if group:
                mask &= data[group].astype(str).eq(str(level))
            vals = pd.to_numeric(data.loc[mask, y], errors="coerce").dropna().to_numpy()
            means.append(float(np.mean(vals)) if len(vals) else np.nan)
            errors.append(_error(vals, error))
            if points and len(vals):
                jitter = rng.uniform(-0.18 * width, 0.18 * width, len(vals))
                ax.scatter(
                    centers[xs.index(category)] + offset + jitter,
                    vals,
                    s=19,
                    facecolor="white",
                    edgecolor=pal[level],
                    linewidth=0.9,
                    alpha=0.9,
                    zorder=4,
                )
        ax.bar(
            centers + offset,
            means,
            width=width * 0.88,
            yerr=errors if error != "none" else None,
            color=pal[level],
            edgecolor=pal[level],
            linewidth=1.0,
            error_kw={"elinewidth": 1.2, "capthick": 1.2, "ecolor": "black"},
            label=str(level) if group else None,
            zorder=2,
        )

    # Optional pairing across x categories. Best used without a grouping column.
    if connect and not group:
        wide = data.pivot_table(index=connect, columns=x, values=y, aggfunc="first")
        for _, row in wide.reindex(columns=xs).dropna().iterrows():
            ax.plot(centers, row.to_numpy(float), color="#9A9A9A", lw=0.8, alpha=0.55, zorder=1)

    ax.set_xticks(centers)
    ax.set_xticklabels([str(v) for v in xs])
    if group:
        ax.legend(title=group, title_fontproperties={"weight": "bold"})
    return fig, ax


def plot_line(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    group: str | None = None,
    error: str = "none",
    colors: Sequence[str] | None = None,
    markers: bool = True,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """XY plot; repeated x values are summarized as mean +/- SD/SEM/95% CI."""
    fig, ax = (plt.subplots(figsize=(4.5, 3.4), layout="constrained") if ax is None else (ax.figure, ax))
    groups = _ordered(data[group]) if group else [None]
    pal = _palette(groups, colors)
    for level in groups:
        d = data.loc[data[group].eq(level)].copy() if group else data.copy()
        d[x] = pd.to_numeric(d[x], errors="coerce")
        d[y] = pd.to_numeric(d[y], errors="coerce")
        d = d.dropna(subset=[x, y])
        agg = d.groupby(x, sort=True)[y].agg(list)
        xv = agg.index.to_numpy(float)
        mean = np.array([np.mean(v) for v in agg], dtype=float)
        err = np.array([_error(v, error) for v in agg], dtype=float)
        ax.plot(xv, mean, color=pal[level], marker="o" if markers else None,
                markerfacecolor="white", markeredgewidth=1.2,
                label=str(level) if group else None)
        if error != "none":
            ax.fill_between(xv, mean - err, mean + err, color=pal[level], alpha=0.16, linewidth=0)
    if group:
        ax.legend(title=group, title_fontproperties={"weight": "bold"})
    return fig, ax


def plot_scatter(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    group: str | None = None,
    colors: Sequence[str] | None = None,
    fit: bool = False,
    identity: bool = False,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Scatter plot with optional per-group least-squares fit."""
    fig, ax = (plt.subplots(figsize=(4.0, 3.6), layout="constrained") if ax is None else (ax.figure, ax))
    groups = _ordered(data[group]) if group else [None]
    pal = _palette(groups, colors)
    all_x, all_y = [], []
    for level in groups:
        d = data.loc[data[group].eq(level)].copy() if group else data.copy()
        xv = pd.to_numeric(d[x], errors="coerce").to_numpy(float)
        yv = pd.to_numeric(d[y], errors="coerce").to_numpy(float)
        ok = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[ok], yv[ok]
        all_x.extend(xv); all_y.extend(yv)
        ax.scatter(xv, yv, s=28, facecolor="white", edgecolor=pal[level], linewidth=1.1,
                   alpha=0.9, label=str(level) if group else None)
        if fit and len(xv) >= 2:
            slope, intercept = np.polyfit(xv, yv, 1)
            xx = np.linspace(xv.min(), xv.max(), 100)
            ax.plot(xx, slope * xx + intercept, color=pal[level], lw=1.6)
    if identity and all_x and all_y:
        lo, hi = min(min(all_x), min(all_y)), max(max(all_x), max(all_y))
        ax.plot([lo, hi], [lo, hi], color="#777777", ls="--", lw=1.1, zorder=0)
    if group:
        ax.legend(title=group, title_fontproperties={"weight": "bold"})
    return fig, ax


def plot_distribution(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    kind: str = "box",
    order: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    points: bool = True,
    ax: plt.Axes | None = None,
    seed: int = 1234,
) -> tuple[plt.Figure, plt.Axes]:
    """Box, violin, or dot distribution plot for independent columns."""
    fig, ax = (plt.subplots(figsize=(4.4, 3.5), layout="constrained") if ax is None else (ax.figure, ax))
    levels = _ordered(data[x], order)
    pal = _palette(levels, colors)
    values = [pd.to_numeric(data.loc[data[x].astype(str).eq(str(v)), y], errors="coerce").dropna().to_numpy() for v in levels]
    pos = np.arange(1, len(levels) + 1)
    if kind == "box":
        bp = ax.boxplot(values, positions=pos, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.5},
                        whiskerprops={"linewidth": 1.2}, capprops={"linewidth": 1.2})
        for patch, level in zip(bp["boxes"], levels):
            patch.set(facecolor=pal[level], edgecolor=pal[level], alpha=0.72, linewidth=1.2)
    elif kind == "violin":
        vp = ax.violinplot(values, positions=pos, widths=0.72, showmeans=False, showmedians=True, showextrema=False)
        for body, level in zip(vp["bodies"], levels):
            body.set_facecolor(pal[level]); body.set_edgecolor(pal[level]); body.set_alpha(0.55)
        vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)
    elif kind != "dot":
        raise ValueError(f"Unknown distribution kind: {kind}")
    if points or kind == "dot":
        rng = np.random.default_rng(seed)
        for p, level, vals in zip(pos, levels, values):
            ax.scatter(p + rng.uniform(-0.12, 0.12, len(vals)), vals, s=20, facecolor="white",
                       edgecolor=pal[level], linewidth=0.9, alpha=0.9, zorder=3)
    ax.set_xticks(pos); ax.set_xticklabels([str(v) for v in levels])
    return fig, ax


def plot_heatmap(
    data: pd.DataFrame,
    *,
    row: str,
    column: str,
    value: str,
    cmap: str | mpl.colors.Colormap = PRISM_SEQUENTIAL,
    annotate: bool = True,
    fmt: str = ".2g",
    center: float | None = None,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Heatmap from tidy rows, columns, and values."""
    table = data.pivot_table(index=row, columns=column, values=value, aggfunc="mean")
    fig, ax = (plt.subplots(figsize=(max(4.0, 0.55 * table.shape[1] + 2),
                                     max(3.3, 0.38 * table.shape[0] + 1.5)), layout="constrained")
               if ax is None else (ax.figure, ax))
    vals = table.to_numpy(float)
    if center is None:
        im = ax.imshow(vals, cmap=cmap, aspect="auto")
    else:
        limit = np.nanmax(np.abs(vals - center))
        im = ax.imshow(vals, cmap=PRISM_DIVERGING if cmap is PRISM_SEQUENTIAL else cmap,
                       vmin=center - limit, vmax=center + limit, aspect="auto")
    ax.set_xticks(range(table.shape[1])); ax.set_xticklabels(table.columns, rotation=45, ha="right")
    ax.set_yticks(range(table.shape[0])); ax.set_yticklabels(table.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if annotate:
        midpoint = np.nanmin(vals) + 0.58 * (np.nanmax(vals) - np.nanmin(vals))
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(j, i, format(vals[i, j], fmt), ha="center", va="center",
                            fontsize=8.5, color="white" if vals[i, j] > midpoint else "black")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(value); cb.outline.set_linewidth(1.0)
    return fig, ax


def plot_classifier_curve(
    data: pd.DataFrame,
    *,
    truth: str,
    score: str,
    group: str | None = None,
    kind: str = "roc",
    colors: Sequence[str] | None = None,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """ROC or precision-recall curves with AUC/AP shown in the legend."""
    try:
        from sklearn.metrics import (
            auc,
            average_precision_score,
            precision_recall_curve,
            roc_curve,
        )
    except ImportError as exc:
        raise RuntimeError("ROC/PR plots require scikit-learn") from exc

    fig, ax = (plt.subplots(figsize=(4.0, 3.6), layout="constrained") if ax is None else (ax.figure, ax))
    groups = _ordered(data[group]) if group else [None]
    pal = _palette(groups, colors)
    for level in groups:
        d = data.loc[data[group].eq(level)].copy() if group else data.copy()
        yt = pd.to_numeric(d[truth], errors="coerce").to_numpy(float)
        ys = pd.to_numeric(d[score], errors="coerce").to_numpy(float)
        ok = np.isfinite(yt) & np.isfinite(ys)
        yt, ys = yt[ok].astype(int), ys[ok]
        if len(np.unique(yt)) < 2:
            continue
        prefix = f"{level}: " if group else ""
        if kind == "roc":
            xx, yy, _ = roc_curve(yt, ys)
            metric = auc(xx, yy)
            label = f"{prefix}AUC = {metric:.3f}"
        else:
            yy, xx, _ = precision_recall_curve(yt, ys)  # x=recall, y=precision
            metric = average_precision_score(yt, ys)
            label = f"{prefix}AP = {metric:.3f}"
        ax.plot(xx, yy, color=pal[level], label=label)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1.0, zorder=0)
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    else:
        prevalence = pd.to_numeric(data[truth], errors="coerce").mean()
        ax.axhline(prevalence, color="#888888", ls="--", lw=1.0, zorder=0)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc="best")
    return fig, ax


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV, TSV, or tab-delimited TXT based on the filename suffix."""
    path = Path(path)
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=sep)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create publication-ready GraphPad Prism-like plots from tidy CSV/TSV data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples\n--------\n", 1)[-1].split("Notebook use::", 1)[0],
    )
    parser.add_argument("plot", choices=["bar", "line", "scatter", "box", "violin", "dot", "heatmap", "roc", "pr"])
    parser.add_argument("input", help="Tidy CSV, TSV, or TXT input file")
    parser.add_argument("-o", "--output", default="prism_figure", help="Output filename stem")
    parser.add_argument("--x"); parser.add_argument("--y"); parser.add_argument("--group")
    parser.add_argument("--truth"); parser.add_argument("--score")
    parser.add_argument("--row"); parser.add_argument("--column"); parser.add_argument("--value")
    parser.add_argument("--xlabel"); parser.add_argument("--ylabel"); parser.add_argument("--title")
    parser.add_argument("--ylim", nargs=2, type=float); parser.add_argument("--xlim", nargs=2, type=float)
    parser.add_argument("--reference", type=float, help="Optional horizontal reference line")
    parser.add_argument("--error", choices=["none", "sd", "sem", "ci95"], default="sd")
    parser.add_argument("--points", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fit", action="store_true", help="Add least-squares line to a scatter plot")
    parser.add_argument("--identity", action="store_true", help="Add y=x line to a scatter plot")
    parser.add_argument("--connect", help="Subject/pair identifier for connected bar observations")
    parser.add_argument("--order", nargs="+"); parser.add_argument("--group-order", nargs="+")
    parser.add_argument("--colors", nargs="+", help="Hex colours in display order")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf", "svg"], choices=["png", "pdf", "svg", "eps"])
    parser.add_argument("--width", type=float); parser.add_argument("--height", type=float)
    parser.add_argument("--font", default="Arial"); parser.add_argument("--font-size", type=float, default=10)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--rotate-x", type=float, default=0)
    return parser


def _require(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{n}" for n in names if getattr(args, n) is None]
    if missing:
        raise SystemExit(f"{args.plot} requires {' and '.join(missing)}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    prism_style(args.font, args.font_size)
    data = read_table(args.input)

    if args.plot == "bar":
        _require(args, "x", "y")
        fig, ax = plot_bar(data, x=args.x, y=args.y, group=args.group, error=args.error,
                           points=args.points, connect=args.connect, order=args.order,
                           group_order=args.group_order, colors=args.colors)
    elif args.plot == "line":
        _require(args, "x", "y")
        fig, ax = plot_line(data, x=args.x, y=args.y, group=args.group,
                            error=args.error, colors=args.colors)
    elif args.plot == "scatter":
        _require(args, "x", "y")
        fig, ax = plot_scatter(data, x=args.x, y=args.y, group=args.group,
                               colors=args.colors, fit=args.fit, identity=args.identity)
    elif args.plot in {"box", "violin", "dot"}:
        _require(args, "x", "y")
        fig, ax = plot_distribution(data, x=args.x, y=args.y, kind=args.plot,
                                    order=args.order, colors=args.colors, points=args.points)
    elif args.plot == "heatmap":
        _require(args, "row", "column", "value")
        fig, ax = plot_heatmap(data, row=args.row, column=args.column, value=args.value)
    else:
        _require(args, "truth", "score")
        fig, ax = plot_classifier_curve(data, truth=args.truth, score=args.score,
                                        group=args.group, kind=args.plot, colors=args.colors)

    _finish_axis(ax, xlabel=args.xlabel, ylabel=args.ylabel, title=args.title,
                 ylim=args.ylim, xlim=args.xlim, reference=args.reference)
    if args.rotate_x:
        plt.setp(ax.get_xticklabels(), rotation=args.rotate_x,
                 ha="right" if args.rotate_x else "center", rotation_mode="anchor")
    if args.width or args.height:
        current = fig.get_size_inches()
        fig.set_size_inches(args.width or current[0], args.height or current[1])

    written = save_figure(fig, args.output, args.formats, args.dpi)
    plt.close(fig)
    for path in written:
        print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Figures for the Phase 3 publication study (figures/study/*.png).

  quality_vs_med.png    MED vs mean PSNR, one panel per workload, every unique design
  metric_rho.png        Spearman rho (with 95 % bootstrap interval) of each error
                        metric vs each quality loss
  portability_area.png  published 45 nm area vs our sky130 area (EvoApprox8b + Lite)
  pareto_area.png       MED vs sky130 multiplier area, every design, by family

Colours: one fixed hue per family (validated for colour-vision deficiency with
the dataviz palette checker); each family also has its own marker shape, so
colour is never the only cue. All numbers come from results/study/*.csv.
Usage:  python -m study.figures
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from study.pool import REPO, RESULTS

OUT = REPO / "figures" / "study"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FAM = {   # fixed order: colour, marker, label
    "trunc": ("#257de0", "o", "Column truncation (ours, N)"),
    "evo":   ("#f47230", "s", "EvoApproxLib Lite"),
    "e8b":   ("#00b894", ".", "EvoApprox8b"),
    "comp":  ("#f2a600", "D", "Truncation + bias constant"),
    "bam":   ("#ee7fac", "^", "BAM-style row/column mask"),
    "perf":  ("#008a17", "v", "Row perforation"),
    "optr":  ("#6a4ce2", "P", "Operand truncation"),
    "compz": ("#ec4647", "X", "Truncation + zero-gated constant"),
}
DRAW_ORDER = ["e8b", "evo", "bam", "perf", "optr", "comp", "compz", "trunc"]   # big family first


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
    })


def tidy(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", fontsize=9.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def scatter_fam(ax, df, x, y, size=22):
    for fam in DRAW_ORDER:
        d = df[df.family == fam]
        if len(d):
            c, m, lab = FAM[fam]
            ax.scatter(d[x], d[y], s=size if m != "." else 30, marker=m, color=c,
                       edgecolors=SURFACE, linewidths=0.6, label=f"{lab} ({len(d)})", alpha=0.9)


def unique_designs():
    pool = pd.read_csv(RESULTS / "pool.csv", keep_default_na=False)
    return pool[pool.duplicate_of == ""][["design", "family"]]


def quality_vs_med():
    u = unique_designs()
    err = pd.read_csv(RESULTS / "error_metrics.csv")[["design", "MED"]]
    img = pd.read_csv(RESULTS / "image_quality.csv")
    img["psnr_db"] = img["psnr_db"].replace(np.inf, np.nan)
    q = img.groupby(["design", "workload"])["psnr_db"].mean().unstack()
    df = u.merge(err, on="design").merge(q, left_on="design", right_index=True)
    wls = [("smooth", "Gaussian smoothing"), ("sharpen_lap", "Laplacian sharpening (signed)"),
           ("edge", "Edge detection (Sobel)"), ("denoise", "Rather et al. denoise")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), constrained_layout=True, sharex=True)
    for ax, (wl, title) in zip(axes, wls):
        scatter_fam(ax, df, "MED", wl, 14)
        ax.set_xscale("log")
        tidy(ax, title, "MED (uniform inputs, log)", "PSNR vs exact (dB, mean of images)")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(f"Image quality vs mean error distance, {len(df)} unique 8x8 multipliers",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "quality_vs_med.png", dpi=150)
    plt.close(fig)


def metric_rho():
    c = pd.read_csv(RESULTS / "metric_correlation.csv")
    cifar = "cifar:full_top1_drop_pp" if (c.target == "cifar:full_top1_drop_pp").any() else "cifar:top1_drop_pp"
    targets = [t for t in ["smooth:PSNR_loss", "sharpen_lap:PSNR_loss", "edge:PSNR_loss",
                           "denoise:PSNR_loss", "mnist:top1_drop_pp", cifar]
               if t in set(c.target)]
    metrics = ["ER", "abs_ME", "MED", "MRED", "RMSE", "VarE", "EDmax", "EDmax_count", "EDmax_freq"]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.2 * len(targets), 3.9),
                             constrained_layout=True, sharey=True)
    for ax, t in zip(np.atleast_1d(axes), targets):
        d = c[c.target == t].set_index("metric")
        wl = t.split(":")[0]
        ms = metrics + [m for m in (f"wMED_{wl}", f"abs_wME_{wl}", f"wMSE_{wl}") if m in d.index]
        d = d.loc[ms]
        y = np.arange(len(ms))
        colors = ["#257de0" if not m.startswith(("wMED", "abs_wME", "wMSE")) else "#f47230" for m in ms]
        ax.barh(y, d.spearman, height=0.6, color=colors)
        ax.errorbar(d.spearman, y, xerr=[d.spearman - d.ci_lo, d.ci_hi - d.spearman],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.set_yticks(y, [m.replace(f"_{wl}", " (workload)") for m in ms])
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.invert_yaxis()
        tidy(ax, t.replace(":", " · ").replace("_", " "), "Spearman rho (95 % bootstrap CI)")
    fig.suptitle("How well each error metric ranks designs by quality loss "
                 "(blue: uniform-input metric, orange: workload-weighted)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "metric_rho.png", dpi=150)
    plt.close(fig)


def portability_area():
    p = RESULTS / "portability_designs.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    s = pd.read_csv(RESULTS / "portability.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    scatter_fam(ax, d.dropna(subset=["pub45_area_um2"]), "pub45_area_um2", "area_mul_um2", 16)
    rho = s[(s.quantity == "area")].set_index("library")["spearman"].rename({"e8b": "8b", "evo": "Lite"})
    note = ", ".join(f"{k}: rho = {v:.2f}" for k, v in rho.items())
    tidy(ax, "Area: published 45 nm vs our sky130 re-synthesis",
         "Published area, 45 nm (um^2)", "Our area, sky130 open flow (um^2)")
    ax.text(0.02, 0.97, f"Spearman {note}", transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.legend(loc="lower right", fontsize=7)
    fig.savefig(OUT / "portability_area.png", dpi=150)
    plt.close(fig)


def pareto_area():
    p = RESULTS / "ppa.csv"
    if not p.exists():
        return
    ppa = pd.read_csv(p, keep_default_na=False)
    err = pd.read_csv(RESULTS / "error_metrics.csv")[["design", "MED"]]
    df = ppa[ppa.duplicate_of == ""].merge(err, on="design")
    df["area_mul_um2"] = df["area_mul_um2"].astype(float)
    exact = float(ppa.loc[ppa.design == "exact", "area_mul_um2"].iloc[0])
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    scatter_fam(ax, df, "MED", "area_mul_um2", 16)
    ax.axhline(exact, color=MUTED, linewidth=0.9, linestyle="--")
    ax.text(df.MED.max(), exact, "exact Dadda (N = 0) ", va="bottom", ha="right", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    tidy(ax, "Accuracy vs area on sky130 (tt, 25 C, 1.80 V; Yosys + OpenSTA)",
         "MED (uniform inputs, log)", "Multiplier area (um^2)")
    ax.legend(loc="lower left", fontsize=7)
    fig.savefig(OUT / "pareto_area.png", dpi=150)
    plt.close(fig)


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    quality_vs_med()
    metric_rho()
    portability_area()
    pareto_area()
    print(f"wrote {', '.join(sorted(p.name for p in OUT.glob('*.png')))} to figures/study/")


if __name__ == "__main__":
    main()

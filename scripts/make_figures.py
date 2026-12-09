"""Build the five figures of the paper from the result tables.

Run from the repository root:  python scripts/make_figures.py
Reads results/ (aggregator_check, rank_decomposition) and each cohort's analysis tables
(subzoo.csv, gapdriver/subzoo.csv, gapdriver/formula.csv) from results/cohorts/<cohort>/analysis/,
or from runs/<cohort>/analysis/ with --runs-root runs. Writes figures/fig{1..5}_*.pdf and .png
(300 dpi) and prints the plotted values at a few coverages, for checking against the paper.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

RESULTS = Path("results")             # set from the command line in main()
RUNS = RESULTS / "cohorts"
OUT = Path("figures")

DATASETS = ["adni", "sepsis", "drought"]
DS_NAME = {"adni": "ADNI", "sepsis": "Sepsis", "drought": "Drought"}
DS_COLOR = {"adni": "#0072B2", "sepsis": "#D55E00", "drought": "#009E73"}
FAM_COLOR = {"universal": "#999999", "highorder": "#E69F00", "temporal": "#0072B2"}
FAM_NAME = {"universal": "Universal", "highorder": "High-order", "temporal": "Temporal"}
STRENGTHS = ["weak", "medium", "strong"]
STR_LS = {"weak": ":", "medium": "--", "strong": "-"}
STR_MARKER = {"weak": "v", "medium": "s", "strong": "o"}
RULES = [  # (aggregator value in CSV, legend label, colour, linestyle)
    ("mean rank", "Mean rank", "#0072B2", "-"),
    ("median rank", "Median rank", "#009E73", "-"),
    ("top-k votes", "Top-k votes", "#E69F00", "-"),
    ("mean score", "Mean normalised score", "#D55E00", "-"),
    ("unanimity", "Unanimity", "#000000", ":"),
]
CHECK_COVS = [0.5, 0.6, 0.667, 0.75, 1.0]

WIDE = (7.2, 2.6)
COV_TICKS = [0, 0.25, 0.5, 0.75, 1]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


# ----------------------------------------------------------------- helpers
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote {OUT / name}.pdf/.png")


def panel_label(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontweight="bold",
            fontsize=8, ha="right", va="bottom")


def pct_yaxis(ax):
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))


def coverage_xaxis(ax, label):
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks(COV_TICKS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel(label)


def guides(ax):
    for c in (1 / 2, 2 / 3):
        ax.axvline(c, color="#888888", lw=0.7, ls=":", zorder=0.5)


def three_panels():
    fig, axes = plt.subplots(1, 3, figsize=WIDE, sharey=True)
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        panel_label(ax, "abc"[i])
        ax.text(0.03, 0.97, DS_NAME[ds], transform=ax.transAxes, ha="left", va="top",
                fontsize=8)
        pct_yaxis(ax)
    return fig, axes


def report(title, table):
    """table: dict row-name -> Series indexed by rounded coverage."""
    print(f"\n  {title}")
    print("  " + " " * 28 + "".join(f"{c:>8}" for c in CHECK_COVS))
    for name, s in table.items():
        vals = "".join(f"{s.get(c, np.nan):8.3f}" for c in CHECK_COVS)
        print(f"  {name:<28}{vals}")


def subzoo(ds):
    s = pd.read_csv(RUNS / ds / "analysis" / "subzoo.csv")
    s["cov"] = s.coverage.round(3)
    return s


# ----------------------------------------------------------------- figure 1
def fig1():
    print("\nFigure 1")
    fig, axes = three_panels()
    checks = {}
    for ax, ds in zip(axes, DATASETS):
        s = subzoo(ds)
        curve = s.groupby(["family", "strength", "cov"], as_index=False).admitted.mean()
        guides(ax)
        for fam in ["universal", "highorder", "temporal"]:
            for st in STRENGTHS:
                c = curve[(curve.family == fam) & (curve.strength == st)].sort_values("cov")
                if c.empty:
                    continue
                ax.plot(c["cov"], c.admitted * 100, color=FAM_COLOR[fam],
                        ls="none" if fam == "universal" else STR_LS[st],
                        marker=STR_MARKER[st], mfc=FAM_COLOR[fam], mec="white", mew=0.4,
                        zorder=3 if fam == "universal" else 2)
        coverage_xaxis(ax, "Coverage (share of models\nthat use the shortcut)")
        ts = curve[(curve.family == "temporal") & (curve.strength == "strong")]
        checks[f"{DS_NAME[ds]} temporal strong"] = ts.set_index("cov").admitted
        ho = curve[curve.family == "highorder"].groupby("cov").admitted.mean()
        checks[f"{DS_NAME[ds]} high-order (mean)"] = ho
    axes[0].set_ylabel("Samples with the shortcut\nin the top four (%)")

    fam_handles = [Line2D([], [], color=FAM_COLOR[f], lw=2, label=FAM_NAME[f])
                   for f in FAM_COLOR]
    str_handles = [Line2D([], [], color="#444444", ls=STR_LS[s], marker=STR_MARKER[s],
                          label=s.capitalize()) for s in STRENGTHS]
    fig.legend(handles=fam_handles + str_handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.4,
               handlelength=2.4)
    fig.tight_layout(w_pad=0.8)
    report("strong temporal (expect ADNI .000 .011 .183 .632 .729 | "
           "Sepsis .001 .205 .569 .891 .955 | Drought .002 .261 .642 .980 .992); "
           "high-order mean 2/3->1: sepsis .368->.640, drought .374->.753", checks)
    save(fig, "fig1_admission_vs_coverage")


# ----------------------------------------------------------------- figure 2
def fig2():
    print("\nFigure 2")
    p = pd.read_csv(RESULTS / "rank_decomposition" / "params.csv")
    row = p[(p.dataset == "sepsis") & (p.config == "temporal_strong")].iloc[0]
    n, d, u = row.n, row.d, row.u
    cstar = (d - n) / (u - n)
    mid = (u + n) / 2
    print(f"  n={n:.3f} d={d:.3f} u={u:.3f} c*={cstar:.3f} midpoint={mid:.3f} "
          "(expect 0.170 0.706 0.955 0.683 0.563)")

    blue = "#0072B2"
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.grid(False)
    ax.axvspan(cstar, 1, color=blue, alpha=0.08, lw=0, zorder=0)
    ax.text((cstar + 1) / 2, 0.40, "admitted", color=blue, ha="center", va="bottom",
            fontsize=7)
    ax.axvline(0.5, color="#888888", lw=0.7, ls=":", zorder=1)
    ax.axhline(mid, color="#888888", lw=0.7, ls=":", zorder=1)
    ax.text(0.02, mid - 0.015, f"midpoint $(u+n)/2$ = {mid:.2f}", color="#555555",
            fontsize=6.5, va="top")
    ax.axhline(d, color="black", lw=0.9, ls="--", zorder=2)
    ax.text(0.02, d + 0.015, f"cutoff $d$ = {d:.2f}", fontsize=7, va="bottom")

    ax.plot([0, 1], [n, u], color=blue, lw=1.6, zorder=3)
    ax.text(0.03, 0.44, r"$R_s = cu + (1-c)n$", color=blue, fontsize=7.5,
            ha="left", va="bottom")
    ax.plot([0, 1], [n, u], ls="none", marker="o", ms=3, color=blue, zorder=4)
    ax.annotate(f"$n$ = {n:.2f}", (0, n), xytext=(5, -2), textcoords="offset points",
                fontsize=7, va="top", color=blue)
    ax.annotate(f"$u$ = {u:.2f}", (1, u), xytext=(-6, 1), textcoords="offset points",
                fontsize=7, ha="right", va="bottom", color=blue)

    ax.plot([cstar, cstar], [0, d], color="black", lw=0.8, zorder=2)
    ax.plot(cstar, d, "o", ms=4.5, color="black", zorder=5)
    ax.text(cstar + 0.015, 0.01, rf"$c^* \approx {cstar:.2f}$", fontsize=7.5,
            va="bottom", ha="left")
    ax.annotate("$d$ above the midpoint,\nso $c^* > 1/2$", xy=(0.5, mid),
                xytext=(0.33, 0.18), fontsize=6.5, color="#555555", ha="left",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks(COV_TICKS)
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Coverage $c$")
    ax.set_ylabel("Consensus rank (scaled; 1 = top)")
    fig.tight_layout()
    save(fig, "fig2_formula_schematic")


# ----------------------------------------------------------------- figure 3
def fig3():
    print("\nFigure 3")
    fit = pd.read_csv(RESULTS / "rank_decomposition" / "fit.csv")

    mae = fit.assign(ae=fit.error.abs()).groupby("dataset").ae.mean()
    r = fit.observed.corr(fit.predicted)
    print(f"  rows={len(fit)} per dataset={fit.dataset.value_counts().to_dict()}")
    print(f"  MAE {mae.round(3).to_dict()} (expect adni .034 sepsis .021 drought .053);"
          f" r={r:.3f} (expect 0.987)")

    # Benchmark only. The simulated-voter fit is reported in the text as the switch
    # location (median c* against the observed switch, Appendix C): with n and d from
    # the clean setting the formula switches one grid step late, which a scatter of
    # all grid points exaggerates.
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    ax.plot([0, 100], [0, 100], color="#999999", lw=0.8, zorder=1)
    ax.set_xlim(-3, 103)
    ax.set_aspect("equal")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    pct_yaxis(ax)
    ax.set_xlabel("Predicted admission (%)")
    ax.set_ylabel("Observed admission (%)")
    for ds in DATASETS:
        f = fit[fit.dataset == ds]
        ax.scatter(f.predicted * 100, f.observed * 100, s=12, color=DS_COLOR[ds],
                   alpha=0.7, lw=0, label=DS_NAME[ds], zorder=2)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    ax.text(0.98, 0.03, f"MAE: ADNI {mae['adni']:.3f}, Sepsis {mae['sepsis']:.3f},\n"
            f"Drought {mae['drought']:.3f}; r = {r:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig3_formula_fit")


# ----------------------------------------------------------------- figure 4
def fig4():
    print("\nFigure 4")
    a = pd.read_csv(RESULTS / "aggregator_check" / "subzoo_temporal.csv")
    a = a[a.config == "temporal_strong"].copy()
    a["cov"] = a.coverage.round(3)
    curve = a.groupby(["dataset", "aggregator", "cov"], as_index=False).admitted.mean()
    unknown = set(curve.aggregator) - {r[0] for r in RULES}
    if unknown:
        print(f"  WARNING: unplotted aggregators {unknown}")

    fig, axes = three_panels()
    checks = {}
    for ax, ds in zip(axes, DATASETS):
        guides(ax)
        for agg, label, col, ls in RULES:
            c = curve[(curve.dataset == ds) & (curve.aggregator == agg)].sort_values("cov")
            ax.plot(c["cov"], c.admitted * 100, color=col, ls=ls, marker="o",
                    mec="white", mew=0.4, label=label)
            checks[f"{DS_NAME[ds]} {agg}"] = c.set_index("cov").admitted
        coverage_xaxis(ax, "Coverage (share of models\nthat use the shortcut)")
    axes[0].set_ylabel("Samples with the shortcut\nin the top four (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0),
               frameon=False, columnspacing=1.4, handlelength=2.4)
    fig.tight_layout(w_pad=0.8)
    report("voting rules: temporal shortcut, sub-zoo admission by coverage", checks)
    save(fig, "fig4_voting_rules")


# ----------------------------------------------------------------- figure 5
def fig5():
    print("\nFigure 5")
    match = {"adni": "temporal_strong", "sepsis": "temporal_medium",
             "drought": "temporal_medium"}
    fig, axes = three_panels()
    checks = {}
    for ax, ds in zip(axes, DATASETS):
        g = pd.read_csv(RUNS / ds / "analysis" / "gapdriver" / "subzoo.csv")
        g = g[g.aggregator == "mean rank"].copy()
        g["cov"] = g.coverage.round(3)
        gd = g.groupby("cov").in_top_k.mean()

        s = subzoo(ds)
        sc = s[s.config == match[ds]].groupby("cov").admitted.mean()

        fm = pd.read_csv(RUNS / ds / "analysis" / "gapdriver" / "formula.csv")
        fm["cov"] = fm.coverage.round(3)
        fm = fm.set_index("cov").sort_index()

        guides(ax)
        ax.plot(fm.index, fm.predicted * 100, color="#777777", ls="--", lw=1.0,
                label="Formula prediction (gap driver)", zorder=2)
        ax.plot(sc.index, sc * 100, color="#D55E00", marker="s", ms=3.2,
                label="Temporal shortcut (not true)", zorder=3)
        ax.plot(gd.index, gd * 100, color="#009E73", marker="o", ms=3.5,
                label="Gap driver (true)", zorder=4)
        strength = match[ds].split("_")[1]
        ax.text(0.03, 0.87, f"shortcut: {strength}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, color="#555555")
        coverage_xaxis(ax, "Readers' coverage (share of\nmodels that read the signal)")

        checks[f"{DS_NAME[ds]} gap driver"] = gd
        checks[f"{DS_NAME[ds]} shortcut ({strength})"] = sc
        checks[f"{DS_NAME[ds]} formula"] = fm.predicted
        checks[f"{DS_NAME[ds]} formula.observed"] = fm.observed
    axes[0].set_ylabel("Samples in the top four (%)")
    h, l = axes[0].get_legend_handles_labels()
    order = [2, 1, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1.6,
               handlelength=2.6)
    fig.tight_layout(w_pad=0.8)
    report("gap driver vs temporal shortcut: sub-zoo admission by coverage", checks)
    save(fig, "fig5_gap_driver")


def main():
    global RESULTS, RUNS, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder of the result tables")
    ap.add_argument("--runs-root", default=None,
                    help="folder with <cohort>/analysis/ (default: <results>/cohorts)")
    ap.add_argument("--out", default="figures", help="output folder")
    args = ap.parse_args()
    RESULTS = Path(args.results)
    RUNS = Path(args.runs_root) if args.runs_root else RESULTS / "cohorts"
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()


if __name__ == "__main__":
    main()

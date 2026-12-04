"""Step 4: exploratory data analysis of the target and features.

Writes figures to reports/figures/ and a summary to reports/eda.md.
Everything here is descriptive: nothing is used to choose features or models.

Usage:  python -m rpsds.eda [--mode current|stable]
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from shapely.geometry import shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

from .harmonise import PROCESSED  # noqa: E402
from .paths import INTERIM, REPORTS, ROOT  # noqa: E402

FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- Palette (reference instance of the dataviz method, light mode) ----
INK, INK2, GRID, AXIS, SURFACE, NODATA = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#e7e7e7"
SERIES = ["#257de0", "#f47230", "#00b894"]               # categorical slots 1-3
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_RAMP = ["#fde3d3", "#f9c1a0", "#f69a6c", "#f47230", "#d65a1c", "#a94414", "#7a300d"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6aaaa", "#ec4647", "#a51f20"])

# Map extent in EPSG:3035 (metres): mainland Europe and Turkey; outermost regions are cut off.
EXTENT = (2.45e6, 7.6e6, 1.35e6, 5.45e6)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, name: str) -> str:
    fig.savefig(FIG / name)
    plt.close(fig)
    return f"figures/{name}"


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                                     for v in row) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Maps
# --------------------------------------------------------------------------
def _paths(geom) -> list[Path]:
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    out = []
    for p in polys:
        p = orient(p, 1.0)   # exterior counter-clockwise, holes clockwise -> holes stay empty
        rings = [p.exterior] + list(p.interiors)
        verts, codes = [], []
        for r in rings:
            xy = np.asarray(r.coords)
            verts += xy.tolist()
            codes += [Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]
        out.append(Path(verts, codes))
    return out


def load_shapes(mode: str) -> dict[str, list[Path]]:
    fc = json.loads((PROCESSED / f"units_{mode}.geojson").read_text(encoding="utf-8"))
    return {f["properties"]["unit"]: _paths(shape(f["geometry"])) for f in fc["features"]}


def choropleth(ax, shapes, values: pd.Series, cmap, norm, title: str) -> None:
    for unit, paths in shapes.items():
        v = values.get(unit, np.nan)
        color = NODATA if pd.isna(v) else cmap(norm(v))
        for p in paths:
            ax.add_patch(PathPatch(p, facecolor=color, edgecolor=SURFACE, linewidth=0.25))
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left")


def binned_legend(ax, bounds, colors, fmt: str, title: str) -> None:
    labels = [f"{fmt.format(a)} to {fmt.format(b)}" for a, b in zip(bounds[:-1], bounds[1:])]
    handles = [Patch(facecolor=c, edgecolor="none") for c in colors] + [Patch(facecolor=NODATA)]
    ax.legend(handles, labels + ["no data"], title=title, loc="upper right", bbox_to_anchor=(0.0, 1.0),
              fontsize=8, title_fontsize=8, labelcolor=INK2, handlelength=1.2)   # outside, left of map


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["current", "stable"], default="current")
    args = ap.parse_args(argv)

    d = pd.read_csv(PROCESSED / f"features_{args.mode}.csv.gz")
    labels = pd.read_csv(INTERIM / "geo_labels.csv", dtype=str, keep_default_na=False)
    names = dict(zip(labels["geo"], labels["name"]))
    shapes = load_shapes(args.mode)
    t = d[d["y_rel"].notna()].copy()
    last = int(t["year"].max())
    md = ["# Exploratory data analysis", "",
          f"Generated by `python -m rpsds.eda --mode {args.mode}`. Descriptive only: nothing here is used to "
          "select features or models. Maps cut off the outermost regions (Canaries, Azores, Madeira, French "
          "overseas regions).", ""]

    # ---- 1. Why a relative target: how much of the change is common to the country? ----
    raw = d.dropna(subset=["d_u_next"])
    cy = raw.groupby(["country", "year"])["d_u_next"].transform("mean")
    yr = raw.groupby("year")["d_u_next"].transform("mean")
    r2_year = 1 - ((raw["d_u_next"] - yr) ** 2).sum() / ((raw["d_u_next"] - raw["d_u_next"].mean()) ** 2).sum()
    r2_cy = 1 - ((raw["d_u_next"] - cy) ** 2).sum() / ((raw["d_u_next"] - raw["d_u_next"].mean()) ** 2).sum()
    md += ["## 1. How much of a region's unemployment change is shared with its country?", "",
           f"Of the variance in the raw one-year change `d_u_next` ({len(raw):,} region-years), year effects "
           f"alone explain **{r2_year:.0%}** and country-by-year effects **{r2_cy:.0%}**. The remaining "
           f"**{1 - r2_cy:.0%}** is region-specific, which is what `y_rel` isolates. So national movements "
           "account for about half of a region's change; regional indicators cannot foresee those, which is "
           "why the target is defined relative to the country.", ""]

    # ---- 2. Maps: level now, latest relative change, how often in the top 10% ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    u_now = d[d["year"] == last + 1].set_index("unit")["u"]
    bounds = [0, 3, 4, 5, 6, 8, 11, 40]
    norm = BoundaryNorm(bounds, len(BLUE_RAMP))
    choropleth(axes[0], shapes, u_now, ListedColormap(BLUE_RAMP), norm,
               f"Unemployment rate {last + 1} (%)")
    binned_legend(axes[0], bounds, BLUE_RAMP, "{:g}", "%")
    y_last = t[t["year"] == last].set_index("unit")["y_rel"]
    dnorm = matplotlib.colors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    choropleth(axes[1], shapes, y_last.clip(-2, 2), DIVERGING, dnorm,
               f"Target y_rel: change {last}-{last + 1} relative to the country (pp)")
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=dnorm)
    cb = fig.colorbar(sm, ax=axes[1], fraction=0.03, pad=0.01, extend="both")
    cb.set_label("pp (red = worse than the country)", color=INK2)
    cb.outline.set_visible(False)
    f_maps = _save(fig, "maps_level_and_target.png")

    fig, ax = plt.subplots(figsize=(7, 5.2))
    share_top = t.groupby("unit")["y_top10"].mean() * 100
    share_top = share_top[t.groupby("unit").size() >= 8]   # at least 8 years observed
    b2 = [0, 2.5, 5, 10, 15, 20, 30, 100]
    choropleth(ax, shapes, share_top, ListedColormap(ORANGE_RAMP), BoundaryNorm(b2, len(ORANGE_RAMP)),
               "Share of years in the top 10% of y_rel (%)")
    binned_legend(ax, b2, ORANGE_RAMP, "{:g}", "% of years (regions with 8+ years)")
    f_top = _save(fig, "map_top10_frequency.png")
    md += ["## 2. Where?", "", f"![maps]({f_maps})", "",
           "Left: unemployment is highest in southern Spain, southern Italy, Greece, the French overseas "
           "regions and parts of Turkey. Right: the target for the latest year; red regions deteriorated "
           "relative to their country.", "", f"![top10]({f_top})", "",
           "If being in the top 10% were pure chance, every region would be there in about 10% of years.", ""]

    top_units = (t.groupby("unit").agg(years=("y_top10", "size"), top10=("y_top10", "sum"),
                                       mean_y_rel=("y_rel", "mean"))
                 .query("years >= 8").assign(share=lambda x: 100 * x.top10 / x.years)
                 .sort_values("share", ascending=False).head(12).reset_index())
    top_units.insert(1, "name", top_units["unit"].map(names))
    md += ["Regions most often in the top 10%:", "", _md(top_units.round(2)), ""]

    by_c = (t.groupby("country").agg(regions=("unit", "nunique"), rows=("y_rel", "size"),
                                     sd_y_rel=("y_rel", "std"), share_top10=("y_top10", "mean"))
            .sort_values("sd_y_rel", ascending=False).reset_index())
    by_c["share_top10"] = (100 * by_c["share_top10"]).round(1)
    rho = by_c["sd_y_rel"].corr(by_c["share_top10"], method="spearman")
    md += ["### Who ends up in the top 10%? Volatility differs a lot between countries", "",
           "The top-10% label is pooled over all regions in a year. Countries whose regions are volatile "
           "anyway (larger LFS sampling noise, more cyclical economies) therefore dominate it: rank "
           f"correlation between a country's sd of `y_rel` and its regions' top-10% share: {rho:.2f}.", "",
           "**Implication for modelling:** a model can score well on the pooled label partly by learning "
           "*which countries are volatile*, rather than which regions within a country are at risk. "
           "In step 5 we should also report within-country ranking metrics, and consider a scaled target "
           "(y_rel divided by the country's sd, estimated on training years only).", "",
           _md(by_c.round(2)), ""]

    # ---- 3. Over time ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    q = d.groupby("year")["u"].quantile([.1, .5, .9]).unstack()
    ax = axes[0]
    ax.fill_between(q.index, q[0.1], q[0.9], color=BLUE_RAMP[1], linewidth=0, label="10th-90th percentile")
    ax.plot(q.index, q[0.5], color=SERIES[0], linewidth=2, label="median region")
    ax.set_title("Regional unemployment rate (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", labelcolor=INK2)
    ax = axes[1]
    sd = t.groupby("year").agg(raw=("d_u_next", "std"), rel=("y_rel", "std"))
    ax.plot(sd.index, sd["raw"], color=SERIES[1], linewidth=2, label="raw change d_u_next")
    ax.plot(sd.index, sd["rel"], color=SERIES[0], linewidth=2, label="relative change y_rel")
    ax.set_title("Spread across regions of the change from t to t+1 (sd, pp)")
    ax.set_xlabel("origin year t")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", labelcolor=INK2)
    f_time = _save(fig, "over_time.png")
    md += ["## 3. Over time", "", f"![time]({f_time})", "",
           "Regional unemployment diverged strongly during the euro crisis (2010-2014) and has converged "
           "since. The raw change is consistently more spread out than the relative change, because part "
           "of it is the country moving as a whole; relative to the country, the spread is lower and more "
           "stable over time.", ""]

    # ---- 4. Is there signal? Persistence and mean reversion ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    corr = t.groupby("year").apply(lambda g: pd.Series({
        "past": g["d_u_rel"].corr(g["y_rel"], method="spearman"),
        "level": g["u_rel"].corr(g["y_rel"], method="spearman")}), include_groups=False)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.plot(corr.index, corr["level"], color=SERIES[0], linewidth=2, marker="o", markersize=4,
            label="u_rel: level vs. country")
    ax.plot(corr.index, corr["past"], color=SERIES[1], linewidth=2, marker="o", markersize=4,
            label="d_u_rel: last year's relative change")
    ax.set_title("Rank correlation with the target, per year")
    ax.set_xlabel("origin year t")
    ax.legend(loc="lower left", labelcolor=INK2)
    ax = axes[1]
    s = t.dropna(subset=["u_rel"])
    s = s.assign(bin=pd.qcut(s["u_rel"], 10))
    g = s.groupby("bin", observed=True).agg(x=("u_rel", "median"), y=("y_rel", "mean"),
                                            se=("y_rel", lambda v: v.std() / np.sqrt(len(v))))
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.errorbar(g["x"], g["y"], yerr=1.96 * g["se"], color=SERIES[0], linewidth=2, marker="o",
                markersize=6, capsize=3, label="mean y_rel per decile, 95% CI")
    ax.set_title("Mean reversion: regions above the national rate improve relatively")
    ax.set_xlabel("u_rel at t: unemployment rate minus national rate (pp, decile median)")
    ax.set_ylabel("mean y_rel (pp)")
    ax.legend(loc="upper right", labelcolor=INK2)
    f_sig = _save(fig, "signal.png")
    auto = t.groupby("unit").apply(lambda g: g.sort_values("year")["y_rel"].autocorr(), include_groups=False)
    md += ["## 4. Is there anything to predict?", "", f"![signal]({f_sig})", "",
           f"- Rank correlation between `u_rel` and `y_rel`, pooled: "
           f"{t['u_rel'].corr(t['y_rel'], method='spearman'):.2f}; between last year's relative change and "
           f"the target: {t['d_u_rel'].corr(t['y_rel'], method='spearman'):.2f}.",
           f"- Median within-region autocorrelation of `y_rel` across years: {auto.median():.2f}. "
           "Negative values mean relative changes partly reverse the next year (noise in small LFS samples "
           "plus mean reversion), so simply extrapolating last year's change will not work.",
           "- These are weak univariate signals; the question for the models is whether combinations of "
           "features do better than the benchmarks.", ""]

    # ---- 5. Target distribution and data quality ----
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(-6, 6, 61)
    for flag, color, lab in [(False, SERIES[0], "no break"), (True, SERIES[1], "break in u(t+1)")]:
        v = t.loc[t["target_break"] == flag, "y_rel"].clip(-6, 6)
        ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{lab} (n={len(v):,}, sd={v.std():.2f})")
    ax.set_title("Distribution of the target y_rel")
    ax.set_xlabel("y_rel (pp, clipped at ±6)")
    ax.set_ylabel("density")
    ax.legend(loc="upper right", labelcolor=INK2)
    f_dist = _save(fig, "target_distribution.png")
    tail = (t["y_rel"].abs() > 4).mean()
    md += ["## 5. Target distribution and data quality", "", f"![dist]({f_dist})", "",
           f"- Heavy tails: {tail:.1%} of region-years have |y_rel| > 4 pp (a normal distribution with the "
           f"same sd would give {math.erfc(4 / t['y_rel'].std() / math.sqrt(2)):.1%}). "
           "Consider a robust loss (Huber) or evaluating with MAE and rank metrics.",
           f"- Years with a series break have a wider target distribution, so break years add noise; "
           "a robustness check without them is worthwhile.",
           f"- Low-reliability flags: {t['target_lowrel'].mean():.1%} of rows.", ""]

    # ---- 6. Feature coverage over time ----
    feats = [c for c in d.columns if c not in
             ("unit", "country", "year", "u_next", "d_u_next", "d_u_nat_next", "y_rel", "y_top10",
              "y_top10_raw", "target_break", "target_lowrel", "n_units_country")]
    cov = t.groupby("year")[feats].apply(lambda g: g.notna().mean()).T * 100
    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(cov.values, aspect="auto", cmap=LinearSegmentedColormap.from_list("b", BLUE_RAMP),
                   vmin=0, vmax=100)
    ax.set_yticks(range(len(cov.index)), cov.index, fontsize=7)
    ax.set_xticks(range(len(cov.columns)), cov.columns, rotation=90, fontsize=7)
    ax.grid(False)
    ax.set_title("Feature coverage by origin year (% of target rows)")
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.outline.set_visible(False)
    f_cov = _save(fig, "feature_coverage.png")
    md += ["## 6. Feature coverage", "", f"![coverage]({f_cov})", "",
           "Sector shares and GDP start a year later (they are lagged to t-1) and are missing for CH, TR "
           "and UK. Models need imputation inside the folds or must handle missing values (tree models).", ""]

    # ---- 7. Redundancy between features ----
    c = t[feats].astype(float).corr(method="spearman")
    order = c.abs().sum().sort_values(ascending=False).index   # simple ordering by overall correlation
    c = c.loc[order, order]
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(c.values, cmap=DIVERGING.reversed(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(c)), c.index, fontsize=7)
    ax.grid(False)
    ax.set_title("Spearman correlation between features")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.outline.set_visible(False)
    f_corr = _save(fig, "feature_correlation.png")
    pairs = (c.where(np.triu(np.ones(c.shape, dtype=bool), 1)).stack().rename("rho").reset_index()
             .rename(columns={"level_0": "feature a", "level_1": "feature b"}))
    pairs = pairs.reindex(pairs["rho"].abs().sort_values(ascending=False).index).head(10)
    md += ["## 7. Redundant features", "", f"![corr]({f_corr})", "",
           "Most strongly related pairs (expected, since several features are transformations of each "
           "other). Regularised linear models and trees cope with this; it matters for interpreting "
           "importance (SHAP/permutation importance get split between correlated features).", "",
           _md(pairs.round(2)), ""]

    (REPORTS / "eda.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Figures -> {FIG.relative_to(ROOT)}; report -> {(REPORTS / 'eda.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

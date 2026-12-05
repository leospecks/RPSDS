"""Step 6: interpretation, robustness checks and a live risk ranking.

1. Interpretation: a random forest with the tuned hyperparameters is fitted on all
   rows with a target; SHAP values show which features drive its predictions.
   SHAP explains the *model*, not causal effects, and correlated features share
   credit, so feature groups are reported as well.
2. Robustness: the random forest vs. the mean-reversion benchmark on the
   within-country metric under alternative choices (two-year horizon, stable
   regions, without COVID years, EU-27 + EFTA only).
3. Live ranking: the final model predicts the change from the latest year to the
   next one; regions are ranked within their country.

Usage:  python -m pipeline.step06_interpret   (run python -m pipeline.step05_models first)
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from matplotlib.colors import ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from pipeline.common.paths import INTERIM, PROCESSED, REPORTS, ROOT  # noqa: E402
from pipeline.common.plotting import (AXIS, BLUE_RAMP, DIVERGING, INK2, NODATA, SERIES,  # noqa: E402
                                  choropleth, load_shapes)
from pipeline.common.plotting import save as _save  # noqa: E402
from pipeline.step05_models.models import (ID_COLS, MODELS, SEED, TARGET_COLS, WINSOR, bootstrap_diff,  # noqa: E402
                     expanding_folds, metrics, run_folds, within_country, within_country_by_year)

FINAL = ("random_forest", "raw")
BENCH = ("mean_reversion", "raw")
EU_EFTA = set("AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK "
              "CH IS LI NO".split())
COVID_ORIGINS = (2019, 2020)    # targets 2020 and 2021
TEST_START = 2013

GROUPS = {
    "Unemployment level vs. country": ["u", "u_nat", "u_rel"],
    "Unemployment dynamics": ["d_u", "d_u_3y", "d_u_nat", "d_u_rel"],
    "Neighbouring regions": ["nb_u", "nb_d_u", "nb_u_gap"],
    "Labour market structure": ["u_youth", "u_youth_rel", "ltu_share", "ltu_share_rel",
                                "unemp_low_edu_share", "unemp_high_edu_share", "youth_share_active",
                                "activity_rate", "activity_rate_rel"],
    "Sector structure": ["share_a", "share_c", "share_f", "share_g_i", "share_j", "share_k", "share_l",
                         "share_m_n", "share_o_q", "share_r_u", "share_industry_ex_manuf", "share_c_rel",
                         "share_f_rel", "emp_growth"],
    "Income and growth": ["gdp_pc_pps", "gdp_pc_rel", "gdp_growth_rel"],
    "Demography": ["pop_growth", "share_65plus", "share_0_14", "log_pop"],
    "Data quality": ["break_t"],
}


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                     (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(out)


def load(mode: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(PROCESSED / f"features_{mode}.csv.gz")
    df[["target_break", "target_lowrel"]] = df[["target_break", "target_lowrel"]].fillna(False).astype(bool)
    return df, [c for c in df.columns if c not in ID_COLS + TARGET_COLS]


def best_params(mode: str) -> dict:
    raw = json.loads((PROCESSED / f"best_params_{mode}.json").read_text())
    return {tuple(k.split("|")): v["params"] for k, v in raw.items()}


def fit_final(data: pd.DataFrame, features: list[str], params: dict):
    y = data["y_rel"]
    y = y.clip(y.quantile(WINSOR[0]), y.quantile(WINSOR[1]))
    return MODELS["random_forest"][1](params).fit(data[features], y)


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------
def compare(p: pd.DataFrame, rng, label: str) -> dict:
    """Within-country Spearman of the final model vs. the benchmark, with paired CI."""
    a = p[(p["model"] == FINAL[0]) & (p["variant"] == FINAL[1])]
    b = p[(p["model"] == BENCH[0]) & (p["variant"] == BENCH[1])]
    diff, lo, hi = bootstrap_diff(within_country_by_year(a), within_country_by_year(b), rng)
    return {"check": label, "test rows": len(a), "mean reversion": within_country(b),
            "random forest": within_country(a), "difference": diff, "95% CI low": lo, "95% CI high": hi}


def two_year_target(df: pd.DataFrame) -> pd.Series:
    """(u(t+2) - u(t)) - (u_nat(t+2) - u_nat(t)); missing for one-region countries."""
    u2 = df[["unit", "year", "u"]].assign(year=df["year"] - 2).rename(columns={"u": "u2"})
    n2 = df[["country", "year", "u_nat"]].drop_duplicates().assign(year=lambda x: x["year"] - 2) \
        .rename(columns={"u_nat": "u_nat2"})
    m = df[["unit", "country", "year", "u", "u_nat", "n_units_country"]] \
        .merge(u2, on=["unit", "year"], how="left").merge(n2, on=["country", "year"], how="left")
    y = (m["u2"] - m["u"]) - (m["u_nat2"] - m["u_nat"])
    return y.where(m["n_units_country"] > 1).set_axis(df.index)


def robustness(params: dict, rng) -> pd.DataFrame:
    rows = []
    main_preds = pd.read_csv(PROCESSED / "predictions_current.csv.gz")
    exp = main_preds[main_preds["scheme"] == "expanding"]
    rows.append(compare(exp, rng, "Main result (expanding window, all test years)"))
    rows.append(compare(exp[~exp["year"].isin(COVID_ORIGINS)], rng,
                        "Without COVID target years (2020, 2021)"))
    rows.append(compare(exp[exp["country"].isin(EU_EFTA)], rng, "EU-27 + EFTA regions only"))
    lo = exp["target_break"].astype(bool) | exp["target_lowrel"].astype(bool)
    rows.append(compare(exp[~lo], rng, "Without break / low-reliability target years"))

    # Two-year horizon: train on origins <= T-2 (their targets are known at T)
    df, feats = load("current")
    df["y_rel"] = two_year_target(df)
    data = df[df["y_rel"].notna()]
    last = int(data["year"].max())
    folds = [(data[data["year"] <= t - 2], data[data["year"] == t]) for t in range(TEST_START, last + 1)]
    p = pd.concat([run_folds(m, params[(m, v)], v, folds, feats, "h2") for m, v in (FINAL, BENCH)])
    rows.append(compare(p, rng, "Two-year horizon (t to t+2)"))

    # Stable regions (merged territories, same definition in all years)
    df, feats = load("stable")
    data = df[df["y_rel"].notna()]
    folds = expanding_folds(data, range(TEST_START, int(data["year"].max()) + 1))
    p = pd.concat([run_folds(m, params[(m, v)], v, folds, feats, "stable") for m, v in (FINAL, BENCH)])
    rows.append(compare(p, rng, "Stable regions (merged territories)"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    params = best_params("current")
    df, feats = load("current")
    data = df[df["y_rel"].notna()].reset_index(drop=True)
    labels = pd.read_csv(INTERIM / "geo_labels.csv", dtype=str, keep_default_na=False)
    names = dict(zip(labels["geo"], labels["name"]))
    md = ["# Interpretation, robustness and live ranking", "",
          "Generated by `python -m pipeline.step06_interpret`. Final model: random forest on the raw target with the "
          f"hyperparameters tuned in step 5 ({json.dumps(params[FINAL])}).", ""]

    # ---- 1. SHAP ----
    print("Fitting final model and computing SHAP values ...", flush=True)
    rf = fit_final(data, feats, params[FINAL])
    sv = shap.TreeExplainer(rf).shap_values(data[feats], check_additivity=False)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=feats).sort_values(ascending=False)
    group_of = {f: g for g, fs in GROUPS.items() for f in fs}
    missing = set(feats) - set(group_of)
    assert not missing, f"features without group: {missing}"
    gimp = imp.groupby(imp.index.map(group_of)).sum().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.55})
    top = imp.head(15)[::-1]
    axes[0].barh(range(len(top)), top.values, color=SERIES[0], height=0.6)
    axes[0].set_yticks(range(len(top)), top.index, fontsize=8)
    axes[0].set_title("Top 15 features: mean |SHAP| (pp)")
    g = gimp[::-1]
    axes[1].barh(range(len(g)), g.values, color=SERIES[0], height=0.6)
    axes[1].set_yticks(range(len(g)), g.index, fontsize=8)
    axes[1].set_title("Feature groups: sum of mean |SHAP| (pp)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    f_imp = _save(fig, "06_shap_importance")

    top4 = list(imp.index[:4])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, f in zip(axes.ravel(), top4):
        x, s = data[f], sv[:, feats.index(f)]
        ok = x.notna().to_numpy()
        ax.scatter(x[ok], s[ok], s=4, alpha=0.25, color=SERIES[0], linewidths=0, rasterized=True)
        lo_, hi_ = x[ok].quantile([0.01, 0.99])
        bins = pd.cut(x[ok].clip(lo_, hi_), 20)
        bm = pd.DataFrame({"x": x[ok].to_numpy(), "s": s[ok], "b": bins.to_numpy()}).groupby("b", observed=True).mean()
        ax.plot(bm["x"], bm["s"], color=SERIES[1], linewidth=2, label="binned mean")
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xlim(lo_, hi_)
        ax.set_title(f)
        ax.set_ylabel("SHAP value (pp)")
        ax.legend(loc="upper right", labelcolor=INK2, fontsize=8)
    fig.suptitle("How the top features move the prediction", x=0.01, ha="left", fontweight="bold")
    f_dep = _save(fig, "06_shap_dependence")

    imp_tab = pd.DataFrame({"feature": imp.index[:15], "mean |SHAP| (pp)": imp.values[:15],
                            "group": [group_of[f] for f in imp.index[:15]]})
    gtab = pd.DataFrame({"group": gimp.index, "sum of mean |SHAP| (pp)": gimp.values,
                         "share": gimp.values / gimp.sum()})
    md += ["## 1. What drives the predictions?", "",
           f"SHAP values of the final model on all {len(data):,} rows with a target. Mean |SHAP| is the average "
           "absolute contribution of a feature to a prediction, in pp of `y_rel`. SHAP describes the model, not "
           "causal effects; correlated features (e.g. `u_rel`, `nb_u_gap`, `u_youth_rel`) share credit, so the "
           "group view is more reliable than single ranks.", "",
           f"![importance]({f_imp})", "", _md(gtab), "", _md(imp_tab), "",
           f"![dependence]({f_dep})", ""]

    # ---- 2. Robustness ----
    print("Robustness checks ...", flush=True)
    rob = robustness(params, rng)
    md += ["## 2. Robustness", "",
           "Within-country Spearman of the random forest vs. the mean-reversion benchmark; difference with a "
           "year-block bootstrap 95% CI. Subsets re-use the step-5 predictions; the two-year horizon and the "
           "stable regions are re-estimated with the same hyperparameters.", "", _md(rob), ""]

    # ---- 3. Live ranking ----
    latest = int(df["year"].max())
    live = df[(df["year"] == latest) & (df["n_units_country"] > 1)].copy()
    live["pred_y_rel"] = rf.predict(live[feats])
    live["rank_in_country"] = live.groupby("country")["pred_y_rel"].rank(ascending=False, method="first")
    live["regions_in_country"] = live.groupby("country")["unit"].transform("size")
    live["top20_in_country"] = live["rank_in_country"] <= np.ceil(0.2 * live["regions_in_country"])
    live["name"] = live["unit"].map(names)
    out = live[["unit", "name", "country", "u", "u_rel", "pred_y_rel", "rank_in_country",
                "regions_in_country", "top20_in_country"]].sort_values(["country", "rank_in_country"])
    out = out.rename(columns={"u": f"u_{latest}", "u_rel": f"u_rel_{latest}",
                              "pred_y_rel": f"predicted_y_rel_{latest}_{latest + 1}"})
    out.round(3).to_csv(REPORTS / f"06_ranking_{latest + 1}.csv", index=False)

    allp = pd.read_csv(PROCESSED / "predictions_current.csv.gz")
    rf_test = allp[(allp["scheme"] == "expanding") & (allp["model"] == FINAL[0]) & (allp["variant"] == FINAL[1])]
    hit = metrics(rf_test)["prec_top20_within"]

    shapes = load_shapes("current")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    pv = live.set_index("unit")["pred_y_rel"]
    lim = float(np.ceil(pv.abs().quantile(0.98) * 4) / 4)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    choropleth(axes[0], shapes, pv.clip(-lim, lim), DIVERGING, norm,
               f"Predicted change {latest}-{latest + 1} relative to the country (pp)")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGING, norm=norm), ax=axes[0], fraction=0.03, pad=0.01,
                      extend="both")
    cb.set_label("pp (red = expected to worsen vs. country)", color=INK2)
    cb.outline.set_visible(False)
    flag = live.set_index("unit")["top20_in_country"].astype(float)
    choropleth(axes[1], shapes, flag, ListedColormap([BLUE_RAMP[0], SERIES[1]]),
               matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5], 2),
               f"Flagged: top 20% risk within the country ({latest + 1})")
    axes[1].legend([Patch(color=SERIES[1]), Patch(color=BLUE_RAMP[0]), Patch(color=NODATA)],
                   ["top 20% in its country", "other regions", "no forecast"], loc="upper center",
                   bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, labelcolor=INK2)
    f_map = _save(fig, f"06_ranking_{latest + 1}_map")

    flagged = out[out["top20_in_country"]].copy()
    flagged = flagged.sort_values(f"predicted_y_rel_{latest}_{latest + 1}", ascending=False)
    md += [f"## 3. Live risk ranking for {latest}-{latest + 1}", "",
           f"The final model, trained on all origin years up to {latest - 1}, predicts each region's change in "
           f"unemployment from {latest} to {latest + 1} relative to its country, using data published for "
           f"{latest} (regional accounts for {latest - 1}). Regions are ranked within their country; the top 20% "
           "are flagged. One-region countries have no relative forecast.", "",
           f"**How reliable is a flag?** In the test years 2013-{latest - 1}, {hit:.0%} of regions flagged in the "
           "top 20% of their country actually ended up there (20% by chance). The ranking is a screening tool, "
           f"not a forecast of individual outcomes. {latest} data are partly provisional.", "",
           f"**What the flags mean.** {(flagged[f'u_rel_{latest}'] < 0).mean():.0%} of flagged regions currently "
           "have unemployment *below* their national rate. In line with the SHAP results, the model mainly "
           "expects regions that are doing unusually well relative to their country to partly converge back. "
           "A flag signals a likely relative deterioration, not a region that is already in difficulty; for "
           "targeting support, the ranking should be read together with the current level.", "",
           f"![ranking]({f_map})", "",
           f"Full ranking: `reports/06_ranking_{latest + 1}.csv`. Flagged regions ({len(flagged)}):", "",
           _md(flagged.drop(columns=["top20_in_country"]).round(2)), ""]

    (REPORTS / "06_interpretation.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f} s -> {(REPORTS / '06_interpretation.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 5: benchmarks and machine learning models, evaluated out of sample.

Question: can we rank regions by their coming unemployment change *relative to
their country* (target `y_rel`) better than simple benchmarks?

Design (decided before looking at any test result):

* Primary metric: **within-country Spearman** rank correlation between predicted
  and actual y_rel, computed per country-year with at least MIN_REGIONS regions and
  averaged weighted by the number of regions. It measures what the policy question
  asks (which regions of a country are most at risk) and cannot be won by learning
  which countries are volatile. Hyperparameters are tuned on this metric.
* Secondary: pooled Spearman per year, RMSE and MAE (pp), precision@top-10% pooled,
  precision@top-20% within country.
* Two target variants:
    raw     y_rel in pp
    scaled  y_rel / s_c, where s_c is a robust (MAD-based) scale of y_rel in the
            region's country, estimated on training rows only and shrunk towards the
            pooled scale. Predictions are multiplied back by s_c. Within a country s_c
            is constant, so differences on the within-country metric isolate the
            effect of scaling on *training* (less weight on volatile countries).
* Validation schemes:
    expanding   test origin years TEST_START..last, training on origin years <= T-1
                (their targets are known when forecasting from year T)
    loco        leave one country out: train on all other countries and all years.
                Uses other countries' future years; acceptable because the relative
                target removes most common shocks, but stated as a caveat.
* Hyperparameters are tuned once on validation years TUNE_YEARS (before the test
  period) with the same expanding-window logic. Everything fitted on data (scales,
  winsorising thresholds, imputation, standardisation) is fitted inside each fold.

Usage:  python -m pipeline.step05_models [--mode current|stable]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import ElasticNet, LinearRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pipeline.common.paths import PROCESSED, REPORTS, ROOT  # noqa: E402
from pipeline.common.plotting import AXIS, INK2, SERIES  # noqa: E402
from pipeline.common.plotting import save as _save  # noqa: E402

SEED = 42
MIN_REGIONS = 5          # country-years with fewer regions are skipped in within-country metrics
TUNE_YEARS = range(2008, 2013)
TEST_START = 2013
SHRINK_K = 20            # pseudo-observations pulling a country's scale towards the pooled scale
WINSOR = (0.01, 0.99)    # training target is clipped at these quantiles (fitted in-fold)
N_BOOT = 2000

ID_COLS = ["unit", "country", "year"]
TARGET_COLS = ["u_next", "d_u_next", "d_u_nat_next", "y_rel", "y_top10", "y_top10_raw",
               "target_break", "target_lowrel", "n_units_country"]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def _linear(est):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), est)


MODELS = {
    # name: (feature set, builder(params), grid, variants)
    "zero": (None, None, [{}], ["raw"]),
    "persistence": (None, None, [{}], ["raw"]),
    "mean_reversion": (["u_rel"], lambda p: _linear(LinearRegression()), [{}], ["raw", "scaled"]),
    "ols": ("all", lambda p: _linear(LinearRegression()), [{}], ["raw", "scaled"]),
    "elastic_net": ("all", lambda p: _linear(ElasticNet(random_state=SEED, max_iter=5000, **p)),
                    [{"alpha": a, "l1_ratio": r} for a in [0.003, 0.01, 0.03, 0.1, 0.3]
                     for r in [0.2, 0.5, 0.9]], ["raw", "scaled"]),
    "random_forest": ("all", lambda p: RandomForestRegressor(n_estimators=200, random_state=SEED,
                                                             n_jobs=-1, **p),
                      [{"max_depth": d, "min_samples_leaf": m, "max_features": f}
                       for d in [8, None] for m in [10, 30] for f in [0.33, 0.66]], ["raw", "scaled"]),
    "boosting": ("all", lambda p: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                                                random_state=SEED, **p),
                 [{"max_leaf_nodes": n, "min_samples_leaf": m, "l2_regularization": l2, "loss": loss}
                  for n in [15, 31] for m in [20, 60] for l2 in [0.0, 1.0]
                  for loss in ["squared_error", "absolute_error"]], ["raw", "scaled"]),
}
LABELS = {"zero": "No relative change (0)", "persistence": "Persistence (last relative change)",
          "mean_reversion": "Mean reversion (OLS on u_rel)", "ols": "OLS, all features",
          "elastic_net": "Elastic net", "random_forest": "Random forest",
          "boosting": "Gradient boosting"}


class CountryScale:
    """Robust scale of y_rel per country (MAD x 1.4826), shrunk towards the pooled scale."""

    def fit(self, country: pd.Series, y: pd.Series) -> "CountryScale":
        def mad(v):
            return 1.4826 * np.median(np.abs(v - np.median(v)))
        self.pooled = mad(y.to_numpy())
        g = pd.DataFrame({"c": country.to_numpy(), "y": y.to_numpy()}).groupby("c")["y"]
        n, s = g.size(), g.apply(lambda v: mad(v.to_numpy()))
        self.scale = np.sqrt((n * s ** 2 + SHRINK_K * self.pooled ** 2) / (n + SHRINK_K))
        return self

    def __call__(self, country: pd.Series) -> np.ndarray:
        return country.map(self.scale).fillna(self.pooled).to_numpy()


def fit_predict(model: str, params: dict, variant: str, train: pd.DataFrame, test: pd.DataFrame,
                features: list[str]) -> np.ndarray:
    """Fit on train, return predictions of y_rel (pp) for test."""
    if model == "zero":
        return np.zeros(len(test))
    if model == "persistence":
        return test["d_u_rel"].fillna(0).to_numpy()
    cols, build, _, _ = MODELS[model]
    cols = features if cols == "all" else cols
    y = train["y_rel"]
    if variant == "scaled":
        scale = CountryScale().fit(train["country"], y)
        y = y / scale(train["country"])
    lo, hi = y.quantile(WINSOR[0]), y.quantile(WINSOR[1])
    est = build(params).fit(train[cols], y.clip(lo, hi))
    pred = est.predict(test[cols])
    return pred * scale(test["country"]) if variant == "scaled" else pred


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def _spearman(a: pd.Series, b: pd.Series) -> float:
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return a.rank().corr(b.rank())


def within_country_by_year(p: pd.DataFrame) -> pd.Series:
    """Per year: region-weighted mean of within-country Spearman (country-years with enough regions)."""
    g = p.groupby(["year", "country"])
    rho = g.apply(lambda d: _spearman(d["y_true"], d["y_pred"]) if len(d) >= MIN_REGIONS else np.nan,
                  include_groups=False)
    n = g.size()
    df = pd.DataFrame({"rho": rho, "n": n}).dropna()
    return df.groupby("year").apply(lambda d: np.average(d["rho"], weights=d["n"]), include_groups=False)


def within_country(p: pd.DataFrame) -> float:
    g = p.groupby(["year", "country"])
    rho = g.apply(lambda d: _spearman(d["y_true"], d["y_pred"]) if len(d) >= MIN_REGIONS else np.nan,
                  include_groups=False)
    df = pd.DataFrame({"rho": rho, "n": g.size()}).dropna()
    return float(np.average(df["rho"], weights=df["n"])) if len(df) else np.nan


def _precision_top(d: pd.DataFrame, share: float) -> float:
    if d["y_pred"].nunique() < 2:
        return np.nan
    k = max(1, int(np.ceil(share * len(d))))
    true_top = set(d.nlargest(k, "y_true").index)
    return len(true_top & set(d.nlargest(k, "y_pred").index)) / k


def metrics(p: pd.DataFrame) -> dict:
    err = p["y_pred"] - p["y_true"]
    pooled = p.groupby("year").apply(lambda d: _spearman(d["y_true"], d["y_pred"]), include_groups=False)
    prec10 = p.groupby("year").apply(lambda d: _precision_top(d, 0.10), include_groups=False)
    g = p.groupby(["year", "country"])
    prec20 = g.apply(lambda d: _precision_top(d, 0.20) if len(d) >= MIN_REGIONS else np.nan,
                     include_groups=False)
    w = pd.DataFrame({"v": prec20, "n": g.size()}).dropna()
    return {"within_spearman": within_country(p),
            "pooled_spearman": pooled.mean(),
            "rmse": float(np.sqrt((err ** 2).mean())), "mae": float(err.abs().mean()),
            "prec_top10_pooled": prec10.mean(),
            "prec_top20_within": float(np.average(w["v"], weights=w["n"])) if len(w) else np.nan,
            "n": len(p)}


# --------------------------------------------------------------------------
# Tuning and evaluation
# --------------------------------------------------------------------------
def expanding_folds(data: pd.DataFrame, years) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    return [(data[data["year"] <= t - 1], data[data["year"] == t]) for t in years]


def run_folds(model, params, variant, folds, features, scheme) -> pd.DataFrame:
    out = []
    for train, test in folds:
        pred = fit_predict(model, params, variant, train, test, features)
        out.append(test[ID_COLS + ["y_rel", "y_top10", "target_break", "target_lowrel"]]
                   .assign(y_pred=pred, model=model, variant=variant, scheme=scheme))
    return pd.concat(out).rename(columns={"y_rel": "y_true"})


def tune(data, features) -> dict:
    folds = expanding_folds(data, TUNE_YEARS)
    best = {}
    for model, (_, _, grid, variants) in MODELS.items():
        for variant in variants:
            scores = []
            for params in grid:
                p = run_folds(model, params, variant, folds, features, "tune")
                scores.append((within_country(p), params))
            score, params = max(scores, key=lambda s: -np.inf if np.isnan(s[0]) else s[0])
            best[(model, variant)] = {"params": params, "tune_within_spearman": score}
            print(f"  tuned {model:15s} {variant:6s} within-country rho={score:.3f}  {params}", flush=True)
    return best


def bootstrap_diff(a: pd.Series, b: pd.Series, rng) -> tuple[float, float, float]:
    """Mean of per-year differences a-b with a year-block bootstrap 95% CI."""
    d = (a - b).dropna().to_numpy()
    boots = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(N_BOOT)]
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                     (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(out)


def results_table(preds: pd.DataFrame, scheme: str, clean: bool = False) -> pd.DataFrame:
    p = preds[preds["scheme"] == scheme]
    if clean:
        p = p[~(p["target_break"].astype(bool) | p["target_lowrel"].astype(bool))]
    rows = []
    for (model, variant), d in p.groupby(["model", "variant"], sort=False):
        rows.append({"model": LABELS[model], "target": variant, **metrics(d)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["current", "stable"], default="current")
    args = ap.parse_args(argv)
    t0 = time.time()

    df = pd.read_csv(PROCESSED / f"features_{args.mode}.csv.gz")
    features = [c for c in df.columns if c not in ID_COLS + TARGET_COLS]
    data = df[df["y_rel"].notna()].reset_index(drop=True)
    data[["target_break", "target_lowrel"]] = data[["target_break", "target_lowrel"]].astype(bool)
    last = int(data["year"].max())

    print(f"{len(data):,} rows with target, {len(features)} features. Tuning on {TUNE_YEARS.start}-"
          f"{TUNE_YEARS.stop - 1} ...", flush=True)
    best = tune(data, features)

    print("Evaluating ...", flush=True)
    exp_folds = expanding_folds(data, range(TEST_START, last + 1))
    countries = sorted(data["country"].unique())
    loco_folds = [(data[data["country"] != c], data[data["country"] == c]) for c in countries]
    preds = []
    for (model, variant), b in best.items():
        preds.append(run_folds(model, b["params"], variant, exp_folds, features, "expanding"))
        preds.append(run_folds(model, b["params"], variant, loco_folds, features, "loco"))
        print(f"  evaluated {model} {variant}", flush=True)
    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(PROCESSED / f"predictions_{args.mode}.csv.gz", index=False)
    (PROCESSED / f"best_params_{args.mode}.json").write_text(json.dumps(
        {f"{m}|{v}": b for (m, v), b in best.items()}, indent=2, default=str))

    # ---- Tables ----
    exp = results_table(preds, "expanding")
    exp_clean = results_table(preds, "expanding", clean=True)
    loco = results_table(preds, "loco")

    # ---- Paired comparison against the mean-reversion benchmark (expanding, per year) ----
    rng = np.random.default_rng(SEED)
    pe = preds[preds["scheme"] == "expanding"]
    base = within_country_by_year(pe[(pe["model"] == "mean_reversion") & (pe["variant"] == "raw")])
    comp, per_year = [], {}
    for (model, variant), d in pe.groupby(["model", "variant"], sort=False):
        s = within_country_by_year(d)
        per_year[(model, variant)] = s
        # zero has no ranking; mean reversion with one feature ranks identically within a country
        # in both variants (the scale is constant there), so comparing it with itself is trivial.
        if model in ("zero", "mean_reversion"):
            continue
        m, lo, hi = bootstrap_diff(s, base, rng)
        comp.append({"model": LABELS[model], "target": variant, "diff vs mean reversion": m,
                     "95% CI low": lo, "95% CI high": hi, "years better": int((s > base).sum()),
                     "years": int(s.notna().sum())})
    comp = pd.DataFrame(comp)

    # ---- Figures ----
    best_ml = exp[exp["model"].isin([LABELS[m] for m in ("elastic_net", "random_forest", "boosting", "ols")])] \
        .sort_values("within_spearman", ascending=False).iloc[0]
    key = next(k for k in per_year if LABELS[k[0]] == best_ml["model"] and k[1] == best_ml["target"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axhline(0, color=AXIS, linewidth=1)
    for (k, color, lab) in [(("mean_reversion", "raw"), SERIES[0], LABELS["mean_reversion"]),
                            (key, SERIES[1], f"{LABELS[key[0]]} ({key[1]} target)"),
                            (("persistence", "raw"), SERIES[2], LABELS["persistence"])]:
        s = per_year[k]
        ax.plot(s.index, s.values, color=color, linewidth=2, marker="o", markersize=4, label=lab)
    ax.set_title("Within-country rank correlation per test year (expanding window)")
    ax.set_xlabel("origin year t (predicting t to t+1)")
    ax.set_ylabel("Spearman rho")
    ax.legend(loc="lower left", labelcolor=INK2, fontsize=8)
    f_year = _save(fig, "05_models_per_year")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    e = exp[exp["model"] != LABELS["zero"]].sort_values("within_spearman")
    ylab = [f"{m} ({t})" for m, t in zip(e["model"], e["target"])]
    colors = [SERIES[1] if t == "scaled" else SERIES[0] for t in e["target"]]
    ax.barh(range(len(e)), e["within_spearman"], color=colors, height=0.6)
    ax.set_yticks(range(len(e)), ylab, fontsize=8)
    ax.axvline(0, color=AXIS, linewidth=1)
    for i, v in enumerate(e["within_spearman"]):
        ax.text(max(v, 0) + 0.005, i, f"{v:.3f}", va="center", ha="left", fontsize=8, color=INK2)
    ax.set_title("Within-country rank correlation, test years (higher is better)")
    ax.set_xlabel("Spearman rho")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=SERIES[0]), Patch(color=SERIES[1])], ["raw target", "scaled target"],
              loc="lower right", labelcolor=INK2, fontsize=8)
    f_bar = _save(fig, "05_models_within_spearman")

    # ---- Report ----
    params = pd.DataFrame([{"model": LABELS[m], "target": v, "chosen hyperparameters": json.dumps(b["params"]),
                            "tuning within-country rho": b["tune_within_spearman"]}
                           for (m, v), b in best.items()])
    md = ["# Models: benchmarks vs. machine learning", "",
          f"Generated by `python -m pipeline.step05_models --mode {args.mode}` ({time.time() - t0:.0f} s). Design, "
          "metrics and validation schemes were fixed before evaluation; see the module docstring.", "",
          "**Primary metric:** within-country Spearman rank correlation between predicted and actual `y_rel` "
          f"(country-years with at least {MIN_REGIONS} regions, weighted by regions). Secondary: pooled "
          "Spearman per year, RMSE/MAE in pp, precision of the predicted top 10% (pooled) and top 20% within "
          "each country (base rates 0.10 and 0.20 by chance).", "",
          "**Targets:** `raw` = y_rel in pp; `scaled` = y_rel divided by a robust country scale estimated on "
          "training rows only, predictions scaled back. Within a country the scale is constant, so the "
          "raw/scaled difference on the within-country metric isolates the effect of scaling on training.", "",
          f"## 1. Expanding window (test origin years {TEST_START}-{last}, {len(exp_folds)} folds)", "",
          f"![bar]({f_bar})", "", _md(exp), "",
          "### Paired comparison with the mean-reversion benchmark", "",
          "Difference in within-country Spearman per test year, averaged; 95% CI from a year-block bootstrap "
          f"({N_BOOT} draws). A CI excluding 0 means a consistent improvement across years.", "",
          _md(comp), "", f"![per year]({f_year})", "",
          "### Robustness: evaluation without break and low-reliability target years", "",
          "Same predictions, rows with `target_break` or `target_lowrel` removed at evaluation only.", "",
          _md(exp_clean), "",
          f"## 2. Leave one country out ({len(loco_folds)} folds)", "",
          "Trains on all other countries (including their later years) and predicts the held-out country; "
          "tests whether patterns transfer to a country the model has never seen. The held-out country gets "
          "the pooled scale in the scaled variant.", "", _md(loco), "",
          "## 3. Tuning", "",
          f"Hyperparameters chosen on validation years {TUNE_YEARS.start}-{TUNE_YEARS.stop - 1} "
          "(expanding window, before the test period) by within-country Spearman.", "", _md(params), ""]
    (REPORTS / "05_models.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f} s -> {(REPORTS / '05_models.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

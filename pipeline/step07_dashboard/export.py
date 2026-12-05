"""Step 7: export the data for the interactive dashboard (dashboard/index.html).

Writes five small files to dashboard/data/:
  regions.geojson   region boundaries (EPSG:3035, simplified to 2 km, rounded to 100 m)
  countries.geojson country outlines (same simplification), for the borders between countries
  predictions.csv   one row per region and origin year t: actual relative change t -> t+1,
                    context (unemployment level, raw and national change, data flags) and the
                    expanding-window prediction of every model and target variant; the latest
                    year has no actual value and holds a live forecast from models fitted on
                    all years with a target
  metrics.csv       accuracy per model, target variant and year (within-country Spearman,
                    top-20%-within-country hit rate), as in step 5
  models.json       model settings for the specification panel: tuned hyperparameters, fixed
                    settings, training rows per year and the fitted mean-reversion coefficients

Usage:  python -m pipeline.step07_dashboard   (run python -m pipeline.step05_models first)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping, shape

from pipeline.common.paths import INTERIM, PROCESSED, ROOT
from pipeline.step05_models.models import (ID_COLS, MIN_REGIONS, MODELS, SHRINK_K, TARGET_COLS, WINSOR, CountryScale,
                                        fit_predict, metrics)

OUT = ROOT / "dashboard" / "data"
SKIP = {"zero"}            # a constant 0 prediction gives an empty map
TOLERANCE, GRID = 2000, 100   # metres: drawing tolerance and coordinate rounding


def export_regions(mode: str, names: dict[str, str]) -> int:
    fc = json.loads((PROCESSED / f"units_{mode}.geojson").read_text(encoding="utf-8"))
    feats = []
    for f in fc["features"]:
        g = shape(f["geometry"]).simplify(TOLERANCE, preserve_topology=True)
        g = shapely.set_precision(g, GRID)
        if g.is_empty:
            continue
        unit = f["properties"]["unit"]
        feats.append({"type": "Feature", "properties": {"unit": unit, "name": names.get(unit, unit),
                                                         "country": f["properties"]["country"]},
                      "geometry": mapping(g)})
    out = OUT / "regions.geojson"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")),
                   encoding="utf-8")

    # country outlines, drawn as thicker lines between countries
    by_country: dict[str, list] = {}
    for f in fc["features"]:
        by_country.setdefault(f["properties"]["country"], []).append(shape(f["geometry"]))
    countries = []
    for c, geoms in sorted(by_country.items()):
        g = shapely.union_all(geoms).buffer(0).simplify(TOLERANCE, preserve_topology=True)
        countries.append({"type": "Feature", "properties": {"country": c, "name": names.get(c, c)},
                          "geometry": mapping(shapely.set_precision(g, GRID))})
    (OUT / "countries.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": countries}, separators=(",", ":")), encoding="utf-8")
    return out.stat().st_size


def mean_reversion_fit(train: pd.DataFrame, variant: str) -> dict:
    """Coefficients of the mean-reversion benchmark on the original u_rel scale.

    Refits the same pipeline as step 5 (median imputation, standardisation, OLS on the
    winsorised target) and undoes the standardisation, so y_hat = alpha + beta * u_rel.
    For the scaled variant the coefficients refer to the scaled target.
    """
    cols, build, _, _ = MODELS["mean_reversion"]
    y = train["y_rel"]
    if variant == "scaled":
        y = y / CountryScale().fit(train["country"], y)(train["country"])
    y = y.clip(y.quantile(WINSOR[0]), y.quantile(WINSOR[1]))
    pipe = build({}).fit(train[cols], y)
    scaler, ols = pipe.steps[1][1], pipe.steps[2][1]
    beta = ols.coef_[0] / scaler.scale_[0]
    alpha = ols.intercept_ - ols.coef_[0] * scaler.mean_[0] / scaler.scale_[0]
    return {"alpha": round(float(alpha), 4), "beta": round(float(beta), 4)}


def main(argv: list[str] | None = None) -> int:
    t0 = time.time()
    mode = "current"
    OUT.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(INTERIM / "geo_labels.csv", dtype=str, keep_default_na=False)
    names = dict(zip(labels["geo"], labels["name"]))
    size = export_regions(mode, names)

    feat = pd.read_csv(PROCESSED / f"features_{mode}.csv.gz")
    features = [c for c in feat.columns if c not in ID_COLS + TARGET_COLS]
    preds = pd.read_csv(PROCESSED / f"predictions_{mode}.csv.gz")
    preds = preds[(preds["scheme"] == "expanding") & ~preds["model"].isin(SKIP)]
    raw_params = json.loads((PROCESSED / f"best_params_{mode}.json").read_text())
    params = {tuple(k.split("|")): v["params"] for k, v in raw_params.items()}
    keys = [(m, v) for m, (_, _, _, variants) in MODELS.items() if m not in SKIP for v in variants]

    # ---- test-period predictions, wide: one column per model and target variant ----
    preds["key"] = preds["model"] + "__" + preds["variant"]
    wide = preds.pivot_table(index=["unit", "year"], columns="key", values="y_pred").reset_index()

    # ---- live forecast for the latest year, each model fitted on all rows with a target ----
    latest = int(feat["year"].max())
    train = feat[feat["y_rel"].notna()]
    live = feat[feat["year"] == latest][["unit", "year"]].copy()
    test = feat[feat["year"] == latest]
    for m, v in keys:
        live[f"{m}__{v}"] = fit_predict(m, params.get((m, v), {}), v, train, test, features)
    wide = pd.concat([wide, live], ignore_index=True)

    ctx = feat[["unit", "country", "year", "u", "u_rel", "d_u_next", "d_u_nat_next", "y_rel",
                "target_break", "target_lowrel"]].rename(columns={"y_rel": "actual"})
    ctx["flag"] = np.where(ctx["target_break"] == True, "break",  # noqa: E712 (column holds NaN too)
                           np.where(ctx["target_lowrel"] == True, "low reliability", ""))  # noqa: E712
    out = ctx.drop(columns=["target_break", "target_lowrel"]).merge(wide, on=["unit", "year"], how="inner")
    out = out.sort_values(["year", "unit"])
    pred_cols = [f"{m}__{v}" for m, v in keys]
    out[["u", "u_rel", "d_u_next", "d_u_nat_next", "actual"] + pred_cols] = \
        out[["u", "u_rel", "d_u_next", "d_u_nat_next", "actual"] + pred_cols].round(3)
    out.to_csv(OUT / "predictions.csv", index=False)

    # ---- accuracy per model, variant and year ----
    rows = []
    for (m, v, year), d in preds.groupby(["model", "variant", "year"]):
        r = metrics(d)
        rows.append({"model": m, "variant": v, "year": year, "within_spearman": round(r["within_spearman"], 3),
                     "prec_top20_within": round(r["prec_top20_within"], 3), "n": r["n"]})
    for (m, v), d in preds.groupby(["model", "variant"]):   # all test years together
        r = metrics(d)
        rows.append({"model": m, "variant": v, "year": "all", "within_spearman": round(r["within_spearman"], 3),
                     "prec_top20_within": round(r["prec_top20_within"], 3), "n": r["n"]})
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)

    # ---- model settings for the specification panel ----
    years = sorted(int(y) for y in preds["year"].unique()) + [latest]
    n_train = {y: int((train["year"] <= y - 1).sum()) for y in years}
    spec = {"fixed": {"trees": 200, "boosting_iterations": 200, "learning_rate": 0.05,
                      "winsor": list(WINSOR), "shrink_k": SHRINK_K, "min_regions": MIN_REGIONS,
                      "n_features": len(features)},
            "n_train": n_train, "params": {f"{m}__{v}": params.get((m, v), {}) for m, v in keys},
            "mean_reversion": {}}
    for v in ("raw", "scaled"):
        fits = {}
        for y in years:
            tr = train[train["year"] <= y - 1]
            fits[y] = mean_reversion_fit(tr, v)
        spec["mean_reversion"][v] = fits
    (OUT / "models.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")

    print(f"Dashboard data -> {OUT.relative_to(ROOT)}: regions.geojson ({size / 1e6:.1f} MB), "
          f"predictions.csv ({len(out):,} rows, {out['year'].min()}-{latest}), metrics.csv "
          f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

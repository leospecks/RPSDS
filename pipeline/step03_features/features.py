"""Step 3 of the pipeline: build the prediction target and the features.

One row per region unit and *origin year* t. The forecast is assumed to be made
right after the LFS results for year t are published (spring of t+1):

    information set:  LFS and population data up to year t (publication lag 1),
                      regional accounts (GDP, sector employment) up to t-1 (lag 2).
    target:           change in the unemployment rate from t to t+1,
                      relative to the change in the region's country.

The shift for each source is derived from `pub_lag_years` in datasets.py.

This module outputs *raw* features only: no scaling, imputation, winsorising or
feature selection. Those must be fitted inside the cross-validation folds (step 5)
to avoid leakage.

Usage:  python -m pipeline.step03_features [--mode current|stable]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

from pipeline.common.paths import DATA, PROCESSED, REPORTS, ROOT
from pipeline.step01_collect.datasets import BY_CODE
from pipeline.step02_harmonise import nuts

NEIGHBOUR_TOLERANCE_M = 1000   # regions within 1 km count as neighbours
TOP_SHARE = 0.10               # share of regions labelled "largest increase" per year

# Shift (in years) so that a feature dated t only uses data published by spring t+1.
LAG_LFS = BY_CODE["lfst_r_lfp2act"].pub_lag_years - 1        # 0 -> use year t
LAG_ACCOUNTS = BY_CODE["nama_10r_2gdp"].pub_lag_years - 1    # 1 -> use year t-1
LAG_POP = BY_CODE["demo_r_pjangroup"].pub_lag_years - 1      # 0 -> use year t

SECTORS = {"a": "agriculture", "b_e": "industry", "c": "manufacturing", "f": "construction",
           "g_i": "trade, transport, hospitality", "j": "information & communication",
           "k": "finance", "l": "real estate", "m_n": "business services",
           "o_q": "public admin, education, health", "r_u": "arts & other services"}

# name -> (source, lag in years, description). Filled in as features are created.
DICTIONARY: dict[str, tuple[str, int, str]] = {}


def _doc(name: str, source: str, lag: int, text: str) -> None:
    DICTIONARY[name] = (source, lag, text)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _lag(df: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    """Values of `cols` from year t-k, aligned to year t (per unit)."""
    if k == 0:
        return df[cols]
    shifted = df[["unit", "year"] + cols].assign(year=df["year"] + k)
    return df[["unit", "year"]].merge(shifted, on=["unit", "year"], how="left")[cols].set_axis(df.index)


def _country_total(df: pd.DataFrame, col: str) -> pd.Series:
    """Sum over all units of the same country and year (aligned to df)."""
    return df.groupby(["country", "year"])[col].transform(lambda s: s.sum(min_count=1))


def neighbours(units: list[str]) -> pd.DataFrame:
    """Pairs of units whose full-resolution boundaries are within the tolerance."""
    poly = nuts.polygons()
    # merged units of the stable mode are named "CODE1+CODE2": their territory is the union
    geoms = [poly[u] if u in poly else shapely.union_all([poly[c] for c in u.split("+")]) for u in units]
    tree = STRtree(geoms)
    left, right = tree.query(geoms, predicate="dwithin", distance=NEIGHBOUR_TOLERANCE_M)
    pairs = {(units[i], units[j]) for i, j in zip(left, right) if i != j}
    return pd.DataFrame(sorted(pairs), columns=["unit", "neighbour"])


def _unit_list(mode: str) -> list[str]:
    fc = json.loads((PROCESSED / f"units_{mode}.geojson").read_text(encoding="utf-8"))
    return sorted(f["properties"]["unit"] for f in fc["features"])


# --------------------------------------------------------------------------
# Target
# --------------------------------------------------------------------------
REPAIRED_NATIONAL: list[dict] = []   # filled by repair_national, shown in the report


def repair_national(national: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Replace national rows that are impossible given their regions.

    If the regions of a country add up to clearly *more* active people than the
    national figure, the national row is wrong (missing regions can only make the
    regional sum smaller). Example: Eurostat's FR 2012 national row holds only the
    overseas departments (750 thousand active, 25.1% unemployment). Such rows are
    replaced by the sum of the regions.
    """
    reg = panel.dropna(subset=["unemp_15_74", "active_15_74"]).groupby(["country", "year"])[
        ["unemp_15_74", "active_15_74"]].sum().add_suffix("_reg").reset_index()
    nat = national.merge(reg, on=["country", "year"], how="left")
    bad = nat["active_15_74_reg"] > 1.05 * nat["active_15_74"]
    for r in nat[bad].itertuples():
        REPAIRED_NATIONAL.append({"country": r.country, "year": r.year,
                                  "national active (thousand)": r.active_15_74,
                                  "sum of regions": round(r.active_15_74_reg, 1),
                                  "u_rate national": round(r.u_rate, 2),
                                  "u_rate from regions": round(100 * r.unemp_15_74_reg / r.active_15_74_reg, 2)})
    nat.loc[bad, "u_rate"] = 100 * nat.loc[bad, "unemp_15_74_reg"] / nat.loc[bad, "active_15_74_reg"]
    return nat.drop(columns=["unemp_15_74_reg", "active_15_74_reg"])


def add_target(df: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    nat = national[["country", "year", "u_rate"]].rename(columns={"u_rate": "u_nat"})
    df = df.merge(nat, on=["country", "year"], how="left")
    nxt = df[["unit", "year", "u_rate", "u_rate_flag"]].assign(year=df["year"] - 1) \
        .rename(columns={"u_rate": "u_next", "u_rate_flag": "u_next_flag"})
    df = df.merge(nxt, on=["unit", "year"], how="left")
    nat_next = nat.assign(year=nat["year"] - 1).rename(columns={"u_nat": "u_nat_next"})
    df = df.merge(nat_next, on=["country", "year"], how="left")

    df["d_u_next"] = df["u_next"] - df["u_rate"]
    df["d_u_nat_next"] = df["u_nat_next"] - df["u_nat"]
    # Units per country-year with data: in one-region countries the relative target is
    # just rounding noise, so it is left missing there.
    df["n_units_country"] = df.groupby(["country", "year"])["u_rate"].transform("count")
    rel = df["d_u_next"] - df["d_u_nat_next"]
    df["y_rel"] = rel.where(df["n_units_country"] > 1)

    def top(col: str) -> pd.Series:
        thr = df.groupby("year")[col].transform(lambda s: s.quantile(1 - TOP_SHARE))
        return (df[col] >= thr).astype("Int64").where(df[col].notna())

    df["y_top10"] = top("y_rel")          # main classification target
    df["y_top10_raw"] = top("d_u_next")   # comparison: largest raw increases
    df["target_break"] = df["u_next_flag"].fillna("").str.contains("b").where(df["u_next"].notna())
    df["target_lowrel"] = (df["u_next_flag"].fillna("").str.contains("u")
                           | df["u_rate_flag"].fillna("").str.contains("u")).where(df["u_next"].notna())
    return df.drop(columns=["u_next_flag", "u_nat_next"])


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def add_features(df: pd.DataFrame, nbrs: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    L = LAG_LFS

    # ---- Unemployment dynamics (LFS, year t) ----
    u = _lag(df, ["u_rate"], L)["u_rate"]
    f["u"] = u
    _doc("u", "LFS", L, "Unemployment rate 15-74 (%), recomputed from counts")
    f["d_u"] = u - _lag(df, ["u_rate"], L + 1)["u_rate"]
    _doc("d_u", "LFS", L, "Change in unemployment rate over the last year (pp)")
    f["d_u_3y"] = u - _lag(df, ["u_rate"], L + 3)["u_rate"]
    _doc("d_u_3y", "LFS", L, "Change in unemployment rate over the last three years (pp)")
    u_nat = df["u_nat"]
    u_nat_prev = df[["country", "year"]].assign(year=df["year"] - 1).merge(
        df[["country", "year", "u_nat"]].drop_duplicates(), on=["country", "year"], how="left")["u_nat"]
    f["u_nat"] = u_nat
    _doc("u_nat", "LFS", L, "National unemployment rate (%)")
    f["d_u_nat"] = u_nat - u_nat_prev.set_axis(df.index)
    _doc("d_u_nat", "LFS", L, "Change in national unemployment rate over the last year (pp)")
    f["u_rel"] = u - u_nat
    _doc("u_rel", "LFS", L, "Unemployment rate minus national rate (pp)")
    f["d_u_rel"] = f["d_u"] - f["d_u_nat"]
    _doc("d_u_rel", "LFS", L, "Last year's change minus national change (pp): past value of the target")

    # ---- Labour market structure (LFS, year t) ----
    lfs = _lag(df, ["unemp_15_74", "unemp_15_24", "active_15_24", "active_15_74", "active_15_64",
                    "ltu_15_74", "unemp_edu_low", "unemp_edu_high"], L)
    f["u_youth"] = 100 * lfs["unemp_15_24"] / lfs["active_15_24"]
    _doc("u_youth", "LFS", L, "Youth unemployment rate 15-24 (%)")
    f["ltu_share"] = 100 * lfs["ltu_15_74"] / lfs["unemp_15_74"]
    _doc("ltu_share", "LFS", L, "Long-term unemployed (12+ months) as % of unemployed")
    f["unemp_low_edu_share"] = 100 * lfs["unemp_edu_low"] / lfs["unemp_15_74"]
    _doc("unemp_low_edu_share", "LFS", L, "% of unemployed with at most lower secondary education (ISCED 0-2)")
    f["unemp_high_edu_share"] = 100 * lfs["unemp_edu_high"] / lfs["unemp_15_74"]
    _doc("unemp_high_edu_share", "LFS", L, "% of unemployed with tertiary education (ISCED 5-8)")
    f["youth_share_active"] = 100 * lfs["active_15_24"] / lfs["active_15_74"]
    _doc("youth_share_active", "LFS", L, "Share of 15-24 year olds in the active population (%)")

    # ---- Population (year t) ----
    P = LAG_POP
    pop = _lag(df, ["pop_total", "pop_0_14", "pop_15_24", "pop_25_64"], P)
    pop_prev = _lag(df, ["pop_total"], P + 1)["pop_total"]
    f["activity_rate"] = 100 * 1000 * lfs["active_15_64"] / (pop["pop_15_24"] + pop["pop_25_64"])
    _doc("activity_rate", "LFS + population", L, "Active population 15-64 / population 15-64 (%)")
    f["pop_growth"] = 100 * np.log(pop["pop_total"] / pop_prev)
    _doc("pop_growth", "Population", P, "Population growth over the last year (log %)")
    f["share_65plus"] = 100 * (pop["pop_total"] - pop["pop_0_14"] - pop["pop_15_24"] - pop["pop_25_64"]) \
        / pop["pop_total"]
    _doc("share_65plus", "Population", P, "Population aged 65+ (% of total)")
    f["share_0_14"] = 100 * pop["pop_0_14"] / pop["pop_total"]
    _doc("share_0_14", "Population", P, "Population aged 0-14 (% of total)")
    f["log_pop"] = np.log(pop["pop_total"])
    _doc("log_pop", "Population", P, "Log population (region size)")

    # ---- Economic structure (regional accounts, year t-1) ----
    A = LAG_ACCOUNTS
    emp_cols = [f"emp_{s}" for s in SECTORS] + ["emp_total"]
    emp = _lag(df, emp_cols, A)
    for s, label in SECTORS.items():
        if s == "b_e":   # industry incl. manufacturing: keep manufacturing (c) separately instead
            continue
        f[f"share_{s}"] = 100 * emp[f"emp_{s}"] / emp["emp_total"]
        _doc(f"share_{s}", "Regional accounts", A, f"Employment share: {label} (%)")
    f["share_industry_ex_manuf"] = 100 * (emp["emp_b_e"] - emp["emp_c"]) / emp["emp_total"]
    _doc("share_industry_ex_manuf", "Regional accounts", A,
         "Employment share: mining, energy, water (NACE B, D, E) (%)")
    emp_prev = _lag(df, ["emp_total"], A + 1)["emp_total"]
    f["emp_growth"] = 100 * np.log(emp["emp_total"] / emp_prev)
    _doc("emp_growth", "Regional accounts", A, "Employment growth over the year (log %)")

    # ---- GDP (regional accounts, year t-1) ----
    g = df[["unit", "country", "year"]].copy()
    g[["gdp_eur", "gdp_pps"]] = _lag(df, ["gdp_mio_eur", "gdp_mio_pps"], A).to_numpy()
    g["pop_a"] = _lag(df, ["pop_total"], A)["pop_total"].to_numpy()
    g["gdp_eur_prev"] = _lag(df, ["gdp_mio_eur"], A + 1)["gdp_mio_eur"].to_numpy()
    f["gdp_pc_pps"] = 1e6 * g["gdp_pps"] / g["pop_a"] / 1000
    _doc("gdp_pc_pps", "Regional accounts + population", A, "GDP per head (thousand PPS, EU27=comparable)")
    # Country aggregates from regions with complete data, so the exchange rate cancels.
    ok = g[["gdp_eur", "gdp_eur_prev", "gdp_pps", "pop_a"]].notna().all(axis=1)
    gc = g[ok].groupby(["country", "year"])[["gdp_eur", "gdp_eur_prev", "gdp_pps", "pop_a"]].sum()
    gc = g[["country", "year"]].merge(gc.reset_index(), on=["country", "year"], how="left").set_axis(df.index)
    f["gdp_pc_rel"] = 100 * np.log(f["gdp_pc_pps"] / (1e6 * gc["gdp_pps"] / gc["pop_a"] / 1000))
    _doc("gdp_pc_rel", "Regional accounts + population", A, "GDP per head relative to the country (log %)")
    f["gdp_growth_rel"] = 100 * (np.log(g["gdp_eur"] / g["gdp_eur_prev"])
                                 - np.log(gc["gdp_eur"] / gc["gdp_eur_prev"]))
    _doc("gdp_growth_rel", "Regional accounts", A,
         "Nominal GDP growth minus the country's (log pp); exchange-rate effects cancel")

    # ---- Within-country deviations of key structure variables ----
    for col in ["u_youth", "ltu_share", "share_c", "share_f", "activity_rate"]:
        mean = f[col].groupby([df["country"], df["year"]]).transform("mean")
        f[f"{col}_rel"] = f[col] - mean
        src, lag, text = DICTIONARY[col]
        _doc(f"{col}_rel", src, lag, f"{text}, minus the country mean of regions")

    # ---- Spatial: neighbour averages (year t) ----
    tmp = pd.concat([df[["unit", "year"]], f[["u", "d_u"]]], axis=1)
    nb = nbrs.merge(tmp.rename(columns={"unit": "neighbour"}), on="neighbour")
    nb = nb.groupby(["unit", "year"])[["u", "d_u"]].mean().add_prefix("nb_").reset_index()
    nb = df[["unit", "year"]].merge(nb, on=["unit", "year"], how="left").set_axis(df.index)
    f["nb_u"], f["nb_d_u"] = nb["nb_u"], nb["nb_d_u"]
    _doc("nb_u", "LFS", L, "Mean unemployment rate of neighbouring regions (%)")
    _doc("nb_d_u", "LFS", L, "Mean last-year change in unemployment of neighbouring regions (pp)")
    f["nb_u_gap"] = f["u"] - f["nb_u"]
    _doc("nb_u_gap", "LFS", L, "Unemployment rate minus neighbours' mean (pp)")

    # ---- Data quality of the features ----
    f["break_t"] = df["break"].astype(float)
    _doc("break_t", "LFS", L, "Break in the LFS series in year t (flag b)")
    return f


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                                     for v in row) + " |")
    return "\n".join(out)


def write_report(data: pd.DataFrame, feats: list[str], nbrs: pd.DataFrame, units: list[str],
                 national: pd.DataFrame, panel: pd.DataFrame, mode: str) -> None:
    has_y = data["y_rel"].notna()
    out = ["# Target and features", "",
           f"Generated by `python -m pipeline.step03_features --mode {mode}`; output "
           f"`data/processed/features_{mode}.csv.gz` (one row per region unit and origin year t).", "",
           "**Information set.** The forecast is made right after the LFS results for year t are published "
           f"(spring t+1). LFS and population features use year t; regional accounts (GDP, sector employment) "
           f"use year t-{LAG_ACCOUNTS} because they are published about two years after the reference year. "
           "Eurostat only provides the latest data vintage, so later revisions are a remaining source of "
           "look-ahead we cannot remove.", "",
           "Features are raw: no scaling, imputation or selection. These must be fitted inside the "
           "cross-validation folds.", ""]

    # Target
    out += ["## Target", "",
            "- `y_rel` = (u(t+1) - u(t)) - (u_country(t+1) - u_country(t)), in pp. Missing for one-region "
            "countries, where it is only rounding noise.",
            f"- `y_top10` = 1 if `y_rel` is in the top {TOP_SHARE:.0%} of regions in that year; "
            "`y_top10_raw` the same for the raw change `d_u_next`.",
            "- `target_break`: u(t+1) flagged as a break in series; `target_lowrel`: u(t) or u(t+1) flagged "
            "low reliability. Nothing is dropped here.",
            "",
            f"- Rows with `y_rel`: **{has_y.sum():,}** ({data.loc[has_y, 'unit'].nunique()} units, "
            f"{data.loc[has_y, 'country'].nunique()} countries, origin years "
            f"{data.loc[has_y, 'year'].min()}-{data.loc[has_y, 'year'].max()})",
            f"- of which `target_break`: {data.loc[has_y, 'target_break'].mean():.1%}, "
            f"`target_lowrel`: {data.loc[has_y, 'target_lowrel'].mean():.1%}",
            f"- `y_rel`: mean {data['y_rel'].mean():.3f}, sd {data['y_rel'].std():.2f}, "
            f"1%/99% quantiles {data['y_rel'].quantile(.01):.2f} / {data['y_rel'].quantile(.99):.2f} pp",
            f"- Rows for origin year {data['year'].max()} (no target yet, for the live risk ranking): "
            f"{(data['year'] == data['year'].max()).sum()}", ""]
    per_year = data[has_y].groupby("year").agg(units=("unit", "size"), countries=("country", "nunique"),
                                               top10=("y_top10", "sum"),
                                               mean_d_u_next=("d_u_next", "mean"),
                                               sd_y_rel=("y_rel", "std")).reset_index()
    out += ["### Per origin year", "", _md(per_year), ""]

    # Consistency of national vs regional rates
    p = panel.dropna(subset=["u_rate", "active_15_74"])
    agg = p.groupby(["country", "year"]).apply(
        lambda d: pd.Series({"n": len(d), "u_reg": 100 * d["unemp_15_74"].sum() / d["active_15_74"].sum()}),
        include_groups=False).reset_index()
    agg = agg.merge(national[["country", "year", "u_rate"]], on=["country", "year"])
    agg["gap"] = agg["u_reg"] - agg["u_rate"]
    full = agg[agg["n"] > 1]
    out += ["### Repaired national rows", "",
            "National rows where the regions add up to more than 105% of the national active population, "
            "which is impossible. The national rate is replaced by the rate of the summed regions.", "",
            _md(pd.DataFrame(REPAIRED_NATIONAL)) if REPAIRED_NATIONAL else "None.", ""]
    out += ["### Check: national rate vs. aggregate of the regions (after repair)", "",
            f"Active-weighted regional rate minus national rate, over {len(full):,} country-years: "
            f"mean absolute gap {full['gap'].abs().mean():.3f} pp, max {full['gap'].abs().max():.2f} pp. "
            "Large gaps mean some regions of the country are missing that year.", "",
            _md(full.reindex(full["gap"].abs().sort_values(ascending=False).index).head(8)
                [["country", "year", "n", "u_reg", "u_rate", "gap"]]), ""]

    # Feature dictionary + coverage
    rows = []
    for name in feats:
        src, lag, text = DICTIONARY[name]
        col = data.loc[has_y, name]
        rows.append({"feature": name, "description": text, "source": src,
                     "year used": "t" if lag == 0 else f"t-{lag}",
                     "coverage": f"{col.notna().mean():.0%}"})
    out += ["## Feature dictionary", "", "Coverage = share of rows with a target that have the feature.", "",
            _md(pd.DataFrame(rows)), ""]

    by_country = data[has_y].groupby("country")[feats].apply(lambda d: d.notna().mean()).mean(axis=1)
    weak = data[has_y].groupby("country")[["share_c", "gdp_pc_pps", "ltu_share", "nb_u"]] \
        .apply(lambda d: d.notna().mean()).round(2)
    weak.insert(0, "all features", by_country.round(2))
    out += ["### Coverage by country (share of target rows with the feature)", "",
            _md(weak.reset_index()), ""]

    # Neighbours
    n_nb = nbrs.groupby("unit").size().reindex(units, fill_value=0)
    out += ["## Neighbours", "",
            f"Units within {NEIGHBOUR_TOLERANCE_M} m of each other (full-resolution GISCO boundaries, "
            f"also across borders). Mean {n_nb.mean():.1f} neighbours per unit. "
            f"Units without neighbours ({(n_nb == 0).sum()}): {', '.join(n_nb[n_nb == 0].index)}", ""]

    # Exploratory correlations
    corr = data.loc[has_y, feats].apply(lambda c: c.astype(float).corr(data.loc[has_y, "y_rel"], method="spearman"))
    corr = corr.sort_values(key=abs, ascending=False)
    leaks = corr[corr.abs() > 0.9]
    out += ["## Exploratory: Spearman correlation with `y_rel`", "",
            "Univariate, for orientation only; not used to select features. "
            + ("**Warning: |rho| > 0.9 suggests leakage: " + ", ".join(leaks.index) + "**" if len(leaks)
               else "No feature has |rho| > 0.9 (a typical sign of leakage)."), "",
            _md(corr.round(3).rename("rho").reset_index().rename(columns={"index": "feature"})), ""]

    (REPORTS / "03_features.md").write_text("\n".join(out), encoding="utf-8")


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["current", "stable"], default="current",
                    help="which harmonised panel to use (default: current)")
    args = ap.parse_args(argv)
    REPAIRED_NATIONAL.clear()   # module-level log; reset so repeated runs in one process (run_all) do not duplicate

    panel = pd.read_csv(PROCESSED / f"panel_{args.mode}.csv.gz", low_memory=False)
    national = repair_national(pd.read_csv(PROCESSED / "national.csv.gz"), panel)
    units = _unit_list(args.mode)

    nb_path = DATA / f"region_neighbours_{args.mode}.csv"
    print("Computing neighbours ...", flush=True)
    nbrs = neighbours(units)
    nbrs.to_csv(nb_path, index=False)

    df = panel.sort_values(["unit", "year"]).reset_index(drop=True)
    df = add_target(df, national)
    f = add_features(df, nbrs)
    feats = list(f.columns)

    ids = ["unit", "country", "year"]
    targets = ["u_next", "d_u_next", "d_u_nat_next", "y_rel", "y_top10", "y_top10_raw",
               "target_break", "target_lowrel", "n_units_country"]
    data = pd.concat([df[ids + targets], f], axis=1)
    data = data[data["year"] >= 2000]   # 1999 has no previous year for the change features
    data = data[f.loc[data.index, "u"].notna()].reset_index(drop=True)  # need u(t) to forecast

    out = PROCESSED / f"features_{args.mode}.csv.gz"
    data.to_csv(out, index=False)
    write_report(data, feats, nbrs, units, national, panel, args.mode)
    print(f"{len(data):,} rows ({data['y_rel'].notna().sum():,} with target), {len(feats)} features "
          f"-> {out.relative_to(ROOT)}; report -> {(REPORTS / '03_features.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step 2 of the pipeline: harmonise NUTS 2 boundaries into a consistent regional panel.

Eurostat publishes older years in older NUTS versions (e.g. Hungary's HU10 until
2012, then HU11 + HU12), and different datasets use different versions. We
therefore define *units*: territories that are consistent over time, and map
each dataset onto them.

1. Units are built from the codes of the target data (regional LFS counts) only,
   so predictors published in another NUTS version cannot coarsen the target.
   Two codes are linked if their territories overlap by at least LINK_SHARE of
   the smaller one (Eurostat GISCO boundaries, equal-area projection); linked
   codes form a component (connected group).
2. Two modes, both written to disk:
     stable:  each component is one unit with the same territory in every year
              (e.g. HU11 + HU12 together = old HU10, 1999-2025)
     current: units are the latest codes only; a split region gets data only
              from the year its new codes were introduced (HU11, HU12 from 2013).
   One-to-one recodes with (almost) unchanged territory (e.g. SI01 -> SI03,
   NL31 -> NL35) are treated as the same unit in both modes.
3. For each unit, year and variable we choose a tiling: a set of published codes
   that together cover the unit's territory, and sum their counts. Only counts
   (thousand persons, million euro, population) are summed; rates are recomputed
   from the summed counts afterwards.

Usage:  python -m pipeline.step02_harmonise
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

from pipeline.common.paths import DATA, INTERIM, PROCESSED, REPORTS, ROOT
from pipeline.step01_collect.coverage import load
from pipeline.step02_harmonise import nuts

LINK_SHARE = 0.10     # link two codes if overlap >= 10% of the smaller territory
RENAME_SHARE = 0.90   # same territory if overlap >= 90% of both territories
INSIDE_SHARE = 0.90   # a code can be part of a unit's tiling if >= 90% of it lies inside
COVER_SHARE = 0.90    # a tiling must cover >= 90% of the unit and of each of its member codes
MODES = ("stable", "current")


# --------------------------------------------------------------------------
# Variables
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Var:
    name: str
    dataset: str
    filters: dict[str, str | list[str]]   # a list means: sum over these values
    additive: bool = True                 # counts can be summed across codes
    keep_flag: bool = False               # keep a <name>_flag column in the panel


NACE = ["TOTAL", "A", "B-E", "C", "F", "G-I", "J", "K", "L", "M_N", "O-Q", "R-U"]
NACE_LFS = ["TOTAL", "A", "B-E", "F", "G-I", "J", "K", "L", "M_N", "O-Q", "R-U"]


def _nace_name(code: str) -> str:
    return code.lower().replace("-", "_")


VARIABLES: list[Var] = [
    # Unemployed persons (thousands), LFS
    Var("unemp_15_74", "lfst_r_lfu3pers", {"age": "Y15-74", "isced11": "TOTAL"}, keep_flag=True),
    Var("unemp_15_24", "lfst_r_lfu3pers", {"age": "Y15-24", "isced11": "TOTAL"}, keep_flag=True),
    Var("unemp_edu_low", "lfst_r_lfu3pers", {"age": "Y15-74", "isced11": "ED0-2"}),
    Var("unemp_edu_mid", "lfst_r_lfu3pers", {"age": "Y15-74", "isced11": "ED3_4"}),
    Var("unemp_edu_high", "lfst_r_lfu3pers", {"age": "Y15-74", "isced11": "ED5-8"}),
    # Active population (thousands), LFS
    Var("active_15_74", "lfst_r_lfp2act", {"age": "Y15-74"}, keep_flag=True),
    Var("active_15_24", "lfst_r_lfp2act", {"age": "Y15-24"}, keep_flag=True),
    Var("active_15_64", "lfst_r_lfp2act", {"age": "Y15-64"}),
    # Long-term unemployed (thousands), LFS
    Var("ltu_15_74", "lfst_r_lfu2ltu", {"unit": "THS_PER"}, keep_flag=True),
    # Employment by sector (thousands), regional accounts and LFS
    *[Var(f"emp_{_nace_name(n)}", "nama_10r_3empers", {"nace_r2": n}) for n in NACE],
    *[Var(f"lfsemp_{_nace_name(n)}", "lfst_r_lfe2en2", {"nace_r2": n}) for n in NACE_LFS],
    # GDP (million)
    Var("gdp_mio_eur", "nama_10r_2gdp", {"unit": "MIO_EUR"}),
    Var("gdp_mio_pps", "nama_10r_2gdp", {"unit": "MIO_PPS_EU27_2020"}),
    # Population on 1 January
    Var("pop_total", "demo_r_pjangroup", {"age": "TOTAL"}),
    Var("pop_0_14", "demo_r_pjangroup", {"age": ["Y_LT5", "Y5-9", "Y10-14"]}),
    Var("pop_15_24", "demo_r_pjangroup", {"age": ["Y15-19", "Y20-24"]}),
    Var("pop_25_64", "demo_r_pjangroup",
        {"age": ["Y25-29", "Y30-34", "Y35-39", "Y40-44", "Y45-49", "Y50-54", "Y55-59", "Y60-64"]}),
    # Official unemployment rate: not additive, only kept where a unit is a single code.
    # Used to validate the rate we recompute from counts.
    Var("u_rate_official", "lfst_r_lfu3rt", {"age": "Y15-74", "isced11": "TOTAL"},
        additive=False, keep_flag=True),
]

TARGET_DATASETS = ("lfst_r_lfu3pers", "lfst_r_lfp2act")


def _merge_flags(flags: pd.Series) -> str:
    return "".join(sorted(set("".join(flags.dropna().astype(str)))))


def extract(var: Var, nuts_level: int) -> pd.DataFrame:
    """One variable as (geo, year, value, flag) at the given NUTS level."""
    df = load(var.dataset)
    df = df[df["nuts_level"] == nuts_level]
    summed = None
    for dim, val in var.filters.items():
        if isinstance(val, list):
            df, summed = df[df[dim].isin(val)], (dim, len(val))
        else:
            df = df[df[dim] == val]
    if summed:
        g = df.groupby(["geo", "year"])
        df = g.agg(value=("value", lambda s: s.sum(min_count=summed[1]) if s.notna().sum() == summed[1]
                          else np.nan),
                   flag=("flag", _merge_flags)).reset_index()
    else:
        if df.duplicated(["geo", "year"]).any():
            raise ValueError(f"{var.name}: filters do not identify a unique series")
        df = df[["geo", "year", "value", "flag"]].copy()
    df["flag"] = df["flag"].fillna("")
    return df


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------
@dataclass
class Unit:
    unit: str                    # unit id (a code, or codes joined by "+")
    country: str
    kind: str                    # unchanged | renamed | merged | current-split
    members: list[str]           # LFS codes that belong to this unit
    exact: list[str]             # codes that by themselves equal the unit's territory
    geometry: object = field(repr=False, default=None)


def target_codes() -> pd.DataFrame:
    """NUTS 2 codes of the target data with their first and last year."""
    d = pd.concat([load(c) for c in TARGET_DATASETS])
    d = d[(d["nuts_level"] == 2) & d["value"].notna()]
    return d.groupby("geo")["year"].agg(first="min", last="max")


def components(codes: list[str]) -> tuple[list[list[str]], list[tuple[str, str, float, float]]]:
    poly = nuts.polygons()
    missing = [c for c in codes if c not in poly]
    if missing:
        raise KeyError(f"No GISCO boundary for codes: {missing}")
    geoms = [poly[c] for c in codes]
    tree = STRtree(geoms)
    parent = {c: c for c in codes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = []
    for i, j in zip(*tree.query(geoms, predicate="intersects")):
        if i >= j:
            continue
        s_i, s_j = nuts.overlap(geoms[i], geoms[j])
        if max(s_i, s_j) >= LINK_SHARE:      # overlap >= share of the smaller territory
            edges.append((codes[i], codes[j], round(s_i, 3), round(s_j, 3)))
            parent[find(codes[i])] = find(codes[j])
    groups: dict[str, list[str]] = {}
    for c in codes:
        groups.setdefault(find(c), []).append(c)
    return [sorted(g) for g in groups.values()], edges


def build_units(mode: str, codes: pd.DataFrame, comps: list[list[str]]) -> list[Unit]:
    poly = nuts.polygons()
    units: list[Unit] = []
    for comp in comps:
        country = comp[0][:2]
        if len(comp) == 1:
            c = comp[0]
            units.append(Unit(c, country, "unchanged", [c], [c], poly[c]))
            continue
        last = codes.loc[comp, "last"]
        latest = sorted(last[last == last.max()].index)
        # Older codes with (almost) the same territory as one latest code are aliases.
        # The old code must not also cover a substantial part of another latest code:
        # by area alone, HU10 looks like a rename of HU12 (Pest), but it also contains
        # all of Budapest (HU11).
        alias = {k: [k] for k in latest}
        for p in comp:
            if p in latest:
                continue
            for k in latest:
                if min(nuts.overlap(poly[p], poly[k])) < RENAME_SHARE:
                    continue
                others = [k2 for k2 in latest if k2 != k]
                if all(max(nuts.overlap(poly[p], poly[k2])) < LINK_SHARE for k2 in others):
                    alias[k].append(p)
        only_renames = sum(len(v) for v in alias.values()) == len(comp)
        if only_renames or mode == "current":
            for k in latest:
                kind = "renamed" if len(alias[k]) > 1 else ("unchanged" if only_renames else "current-split")
                units.append(Unit(k, country, kind, sorted(alias[k]), sorted(alias[k]), poly[k]))
        else:  # stable: whole component is one unit
            geom = shapely.union_all([poly[c] for c in comp])
            units.append(Unit("+".join(latest), country, "merged", comp, [], geom))
    return sorted(units, key=lambda u: u.unit)


# --------------------------------------------------------------------------
# Tiling and aggregation
# --------------------------------------------------------------------------
class Tiler:
    """Finds which published codes cover a unit's territory, with cached overlaps."""

    def __init__(self, units: list[Unit]):
        self.units = {u.unit: u for u in units}
        self.by_country: dict[str, list[str]] = {}
        for u in units:
            self.by_country.setdefault(u.country, []).append(u.unit)
        self.poly = nuts.polygons()
        self._inter: dict[tuple[str, str], float] = {}     # area of code within unit
        self._pair: dict[tuple[str, str], float] = {}      # overlap share of the smaller code
        self._cache: dict[tuple[str, frozenset], tuple[tuple[str, ...] | None, tuple[str, ...] | None]] = {}

    def inter_area(self, code: str, unit: str) -> float:
        key = (code, unit)
        if key not in self._inter:
            g, u = self.poly.get(code), self.units[unit].geometry
            self._inter[key] = 0.0 if g is None or not g.intersects(u) else g.intersection(u).area
        return self._inter[key]

    def inside(self, code: str, unit: str) -> float:
        return self.inter_area(code, unit) / self.poly[code].area

    def spills_over(self, code: str, unit: str) -> bool:
        """True if the code also covers a substantial part of another unit.

        Needed because area shares hide small city regions: old HU10 lies 92% inside
        HU12 (Pest) by area, but also contains all of Budapest (HU11).
        """
        g = self.poly[code]
        for other in self.by_country[self.units[unit].country]:
            if other == unit:
                continue
            share = self.inter_area(code, other) / min(g.area, self.units[other].geometry.area)
            if share >= LINK_SHARE:
                return True
        return False

    def pair_area(self, a: str, b: str) -> float:
        """Area of the intersection of two codes (cached)."""
        key = (a, b) if a < b else (b, a)
        if key not in self._pair:
            ga, gb = self.poly[a], self.poly[b]
            self._pair[key] = ga.intersection(gb).area if ga.intersects(gb) else 0.0
        return self._pair[key]

    def overlapping(self, a: str, b: str) -> bool:
        return self.pair_area(a, b) / min(self.poly[a].area, self.poly[b].area) >= LINK_SHARE

    def covers_members(self, combo: tuple[str, ...], unit: str) -> bool:
        """Every member territory of the unit must be covered, not just most of the area.

        An area threshold alone would accept e.g. HR02 + HR06 for Croatia's continental unit,
        missing Zagreb (HR05): 2% of the area but a large share of the population.
        """
        for m in self.units[unit].members:
            cover = sum(self.pair_area(m, c) for c in combo) / self.poly[m].area
            if cover < COVER_SHARE:
                return False
        return True

    def tilings(self, unit: str, available: frozenset[str]) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
        """(coarsest tiling, finest tiling) of `unit` from `available` codes, or None."""
        key = (unit, available)
        if key in self._cache:
            return self._cache[key]
        u = self.units[unit]
        exact = [c for c in u.exact if c in available]
        if exact:                                    # fast path: the unit's own code
            res = ((exact[-1],), (exact[-1],))       # prefer the latest code
        else:
            cand = sorted(c for c in available
                          if c[:2] == u.country and c in self.poly and self.inside(c, unit) >= INSIDE_SHARE
                          and not self.spills_over(c, unit))
            valid = []
            if cand and len(cand) <= 14:
                area = u.geometry.area
                for r in range(1, len(cand) + 1):
                    for combo in combinations(cand, r):
                        if any(self.overlapping(a, b) for a, b in combinations(combo, 2)):
                            continue
                        cover = sum(self.inter_area(c, unit) for c in combo) / area
                        if cover >= COVER_SHARE and self.covers_members(combo, unit):
                            valid.append(combo)
            res = (valid[0], valid[-1]) if valid else (None, None)
        self._cache[key] = res
        return res


def harmonise_var(var: Var, units: list[Unit], tiler: Tiler) -> tuple[pd.DataFrame, list[dict]]:
    """Values of one variable per unit and year; plus checks where two tilings exist."""
    df = extract(var, nuts_level=2).dropna(subset=["value"])
    by_year = {y: g.set_index("geo") for y, g in df.groupby("year")}
    rows, checks = [], []
    for y, g in by_year.items():
        available = frozenset(g.index)
        for u in units:
            coarse, fine = tiler.tilings(u.unit, available)
            if coarse is None or (not var.additive and len(coarse) > 1):
                continue
            rows.append({"unit": u.unit, "year": y, var.name: g.loc[list(coarse), "value"].sum(),
                         f"{var.name}_flag": _merge_flags(g.loc[list(coarse), "flag"]),
                         f"{var.name}_codes": "+".join(coarse)})
            if var.additive and fine != coarse:
                a, b = g.loc[list(coarse), "value"].sum(), g.loc[list(fine), "value"].sum()
                checks.append({"variable": var.name, "unit": u.unit, "year": y,
                               "coarse": "+".join(coarse), "fine": "+".join(fine),
                               "coarse_sum": a, "fine_sum": b, "rel_diff": (b - a) / a if a else np.nan})
    cols = ["unit", "year", var.name, f"{var.name}_flag", f"{var.name}_codes"]
    return pd.DataFrame(rows, columns=cols), checks


def build_panel(units: list[Unit]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tiler = Tiler(units)
    panel = pd.DataFrame([(u.unit, u.country) for u in units], columns=["unit", "country"])
    years = pd.DataFrame({"year": range(1999, 2026)})
    panel = panel.merge(years, how="cross")
    all_checks = []
    for var in VARIABLES:
        vals, checks = harmonise_var(var, units, tiler)
        all_checks += checks
        keep = ["unit", "year", var.name] + ([f"{var.name}_flag"] if var.keep_flag else [])
        if var.name == "active_15_74":
            keep.append("active_15_74_codes")   # documents which published codes were used
        panel = panel.merge(vals[keep], on=["unit", "year"], how="left")

    panel["u_rate"] = 100 * panel["unemp_15_74"] / panel["active_15_74"]
    panel["u_rate_youth"] = 100 * panel["unemp_15_24"] / panel["active_15_24"]
    panel["u_rate_flag"] = (panel["unemp_15_74_flag"].fillna("") + panel["active_15_74_flag"].fillna("")) \
        .map(lambda s: "".join(sorted(set(s))))
    panel["break"] = panel["u_rate_flag"].str.contains("b")
    # drop years in which a unit has no data at all
    value_cols = [v.name for v in VARIABLES]
    panel = panel[panel[value_cols].notna().any(axis=1)].reset_index(drop=True)
    return panel, pd.DataFrame(all_checks)


def build_national() -> pd.DataFrame:
    out = None
    for var in VARIABLES:
        if var.dataset not in ("lfst_r_lfu3pers", "lfst_r_lfp2act", "lfst_r_lfu2ltu", "lfst_r_lfu3rt"):
            continue
        d = extract(var, nuts_level=0).rename(columns={"geo": "country", "value": var.name,
                                                       "flag": f"{var.name}_flag"})
        if not var.keep_flag:
            d = d.drop(columns=f"{var.name}_flag")
        out = d if out is None else out.merge(d, on=["country", "year"], how="outer")
    out["u_rate"] = 100 * out["unemp_15_74"] / out["active_15_74"]
    return out.sort_values(["country", "year"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def _labels() -> dict[str, str]:
    lab = pd.read_csv(INTERIM / "geo_labels.csv", dtype=str, keep_default_na=False)
    return dict(zip(lab["geo"], lab["name"]))


def units_table(units: list[Unit], mode: str) -> pd.DataFrame:
    labels = _labels()
    return pd.DataFrame([{
        "mode": mode, "unit": u.unit, "country": u.country, "kind": u.kind,
        "name": " + ".join(labels.get(c, c) for c in u.unit.split("+")),
        "members": "+".join(u.members), "area_km2": round(u.geometry.area / 1e6, 1),
    } for u in units])


def write_geojson(units: list[Unit], path) -> None:
    feats = []
    for u in units:
        g = shapely.simplify(u.geometry, 500)   # 500 m tolerance: for maps only
        feats.append(f'{{"type":"Feature","properties":{{"unit":"{u.unit}","country":"{u.country}"}},'
                     f'"geometry":{shapely.to_geojson(g)}}}')
    path.write_text('{"type":"FeatureCollection","crs":{"type":"name","properties":'
                    '{"name":"urn:ogc:def:crs:EPSG::3035"}},"features":[' + ",".join(feats) + "]}",
                    encoding="utf-8")


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                       (f"{v:.4g}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(lines)


def _target_pairs(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.dropna(subset=["u_rate"])[["unit", "year"]]
    return p.merge(p.assign(year=p["year"] - 1), on=["unit", "year"])


def write_report(codes, comps, edges, results, national) -> None:
    labels = _labels()
    out = ["# NUTS 2 harmonisation report", "",
           "Generated by `python -m pipeline.step02_harmonise`. See the module docstring for the method.", "",
           f"Thresholds: link codes if overlap >= {LINK_SHARE:.0%} of the smaller territory; "
           f"same territory if >= {RENAME_SHARE:.0%} of both; tiling codes must lie >= {INSIDE_SHARE:.0%} "
           f"inside a unit and cover >= {COVER_SHARE:.0%} of it.", ""]

    # Mode comparison
    rows = []
    for mode, (units, panel, _) in results.items():
        pairs = _target_pairs(panel)
        rows.append({"mode": mode, "units": len(units),
                     "units with u_rate in 2024": panel.loc[(panel.year == 2024) & panel.u_rate.notna(), "unit"].nunique(),
                     "region-years with u_rate": int(panel["u_rate"].notna().sum()),
                     "region-years with u(t) and u(t+1)": len(pairs)})
    out += ["## Mode comparison", "",
            "`stable`: one unit per group of linked codes, same territory in all years. "
            "`current`: latest codes only, so split regions start in the year of the split.", "",
            _md(pd.DataFrame(rows)), ""]

    # Components
    multi = [c for c in comps if len(c) > 1]
    rows = [{"codes": ", ".join(f"{c} ({codes.loc[c, 'first']}-{codes.loc[c, 'last']})" for c in comp),
             "names": "; ".join(f"{c}: {labels.get(c, '?')}" for c in comp)} for comp in multi]
    out += [f"## Groups of linked codes ({len(multi)})", "",
            "Codes (first-last year with LFS data). Every other code is its own unit.", "",
            _md(pd.DataFrame(rows)), "", "### Overlaps between different codes", "",
            _md(pd.DataFrame(edges, columns=["code a", "code b", "share of a in b", "share of b in a"])), ""]

    # Territory changes under an unchanged code
    tc = nuts.territory_changes(set(codes.index))
    out += ["## Same code, different polygon across NUTS versions", "",
            "Overlap below 90% between two versions of one code. Expected causes are generalised "
            "coastlines, lakes (IJsselmeer) and islands; anything else would be a real boundary change "
            "that the code did not record and needs a closer look.", "",
            _md(pd.DataFrame(tc, columns=["code", "version a", "version b", "min share"])) if tc else "None.", ""]

    # Aggregation checks
    units, panel, checks = results["stable"]
    out += ["## Check: alternative tilings of the same territory", ""]
    if len(checks):
        s = checks.groupby("variable")["rel_diff"].agg(n="size", max_abs=lambda x: x.abs().max()).reset_index()
        out += ["Where Eurostat publishes both old and new codes for the same year, the sum of the new "
                "codes should equal the old code (up to rounding).", "", _md(s), "",
                "Largest differences:", "",
                _md(checks.reindex(checks["rel_diff"].abs().sort_values(ascending=False).index).head(10)), ""]
    else:
        out += ["No year has two different valid tilings for any unit, so there is nothing to compare "
                "(old and new codes are never published for the same year).", ""]

    # Target tilings must only use the unit's own LFS codes
    out += ["## Check: target data only from the unit's own codes", ""]
    for mode, (units_m, panel_m, _) in results.items():
        members = {u.unit: set(u.members) for u in units_m}
        used = panel_m.dropna(subset=["active_15_74_codes"])
        bad = used[[not set(c.split("+")) <= members[u]
                    for u, c in zip(used["unit"], used["active_15_74_codes"])]]
        out.append(f"- {mode}: {len(bad)} unit-years use LFS codes outside the unit"
                   + (f" (e.g. {bad[['unit', 'year', 'active_15_74_codes']].head(5).to_dict('records')})"
                      if len(bad) else ""))
    out.append("")

    # Rate validation
    single = panel[panel["u_rate_official"].notna()]
    diff = (single["u_rate"] - single["u_rate_official"]).abs()
    lost = single["u_rate"].isna().sum()
    out += ["## Check: recomputed vs. official unemployment rate", "",
            "Rate recomputed as unemployed / active population (15-74) vs. the published rate, "
            "for unit-years where the published rate exists (stable mode).", "",
            f"- Compared: {diff.notna().sum():,} unit-years",
            f"- Mean absolute difference: {diff.mean():.3f} pp; 99th percentile: {diff.quantile(.99):.3f} pp; "
            f"max: {diff.max():.3f} pp",
            f"- Official rate published but a count suppressed (rate lost by recomputing): {lost}", ""]
    worst = single.assign(diff=diff).nlargest(8, "diff")[["unit", "year", "u_rate", "u_rate_official",
                                                          "unemp_15_74", "active_15_74", "u_rate_flag"]]
    out += ["Largest differences:", "", _md(worst), ""]

    # Flags
    pairs = _target_pairs(panel)
    out += ["## Data quality flags (stable mode, unit-years with u_rate)", "",
            f"- Break in series (b): {panel.loc[panel.u_rate.notna(), 'break'].mean():.1%}",
            f"- Low reliability (u): {panel.loc[panel.u_rate.notna(), 'u_rate_flag'].str.contains('u').mean():.1%}",
            "", "## National series", "",
            f"`national.csv.gz`: {national['country'].nunique()} countries, "
            f"{national['year'].min()}-{national['year'].max()}, from the NUTS 0 rows of the same LFS datasets.", ""]

    (REPORTS / "02_harmonisation.md").write_text("\n".join(out), encoding="utf-8")


def main() -> int:
    codes = target_codes()
    print(f"{len(codes)} NUTS 2 codes in the target data; computing overlaps ...", flush=True)
    comps, edges = components(sorted(codes.index))

    results, tables = {}, []
    for mode in MODES:
        units = build_units(mode, codes, comps)
        panel, checks = build_panel(units)
        panel.to_csv(PROCESSED / f"panel_{mode}.csv.gz", index=False)
        write_geojson(units, PROCESSED / f"units_{mode}.geojson")
        tables.append(units_table(units, mode))
        results[mode] = (units, panel, checks)
        print(f"[{mode}] {len(units)} units, {len(panel):,} unit-years -> "
              f"{(PROCESSED / f'panel_{mode}.csv.gz').relative_to(ROOT)}")

    national = build_national()
    national.to_csv(PROCESSED / "national.csv.gz", index=False)
    pd.concat(tables).to_csv(DATA / "region_units.csv", index=False)
    write_report(codes, comps, edges, results, national)
    print(f"Units table -> {(DATA / 'region_units.csv').relative_to(ROOT)}; "
          f"report -> {(REPORTS / '02_harmonisation.md').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

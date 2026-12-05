"""NUTS region geometries (Eurostat GISCO) and territorial overlap utilities.

We download the NUTS level-2 boundaries of every NUTS version (2003-2024) in the
equal-area projection EPSG:3035, so polygon areas are directly comparable.
For each code we keep the polygon of the *latest* version containing it: by
the NUTS rules, a code whose boundary changes gets a new code, so older and
newer polygons of the same code describe (nearly) the same territory. Small
differences come only from generalisation of coastlines, lakes and islands.
"""

from __future__ import annotations

import json
from functools import lru_cache

import shapely
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from pipeline.common.paths import RAW
from pipeline.step01_collect.eurostat import _get

GISCO = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson"
VERSIONS = [2003, 2006, 2010, 2013, 2016, 2021, 2024]
REFERENCE_VERSION = 2024     # the version of the latest LFS data
GISCO_DIR = RAW / "gisco"


def download_boundaries(refresh: bool = False) -> None:
    GISCO_DIR.mkdir(parents=True, exist_ok=True)
    for v in VERSIONS:
        path = GISCO_DIR / f"NUTS_RG_01M_{v}_3035_LEVL_2.geojson"
        if path.exists() and not refresh:
            continue
        print(f"Downloading GISCO NUTS {v} boundaries ...", flush=True)
        path.write_bytes(_get(f"{GISCO}/{path.name}"))


@lru_cache(maxsize=1)
def polygons_by_version() -> dict[int, dict[str, BaseGeometry]]:
    """NUTS version -> {code: polygon}."""
    download_boundaries()
    out: dict[int, dict[str, BaseGeometry]] = {}
    for v in VERSIONS:
        fc = json.loads((GISCO_DIR / f"NUTS_RG_01M_{v}_3035_LEVL_2.geojson").read_text(encoding="utf-8"))
        out[v] = {f["properties"]["NUTS_ID"]: shapely.make_valid(shape(f["geometry"]))
                  for f in fc["features"]}
    return out


@lru_cache(maxsize=1)
def polygons() -> dict[str, BaseGeometry]:
    """Code -> polygon of the latest NUTS version containing the code."""
    poly: dict[str, BaseGeometry] = {}
    for v in VERSIONS:  # later versions overwrite earlier ones
        poly.update(polygons_by_version()[v])
    return poly


def territory_changes(codes: set[str], threshold: float = 0.9) -> list[tuple[str, int, int, float]]:
    """Codes whose polygon differs between consecutive NUTS versions they appear in.

    Returns (code, version_a, version_b, min overlap share) for shares below threshold.
    Expected hits are coastline/lake/island generalisation (e.g. IJsselmeer in NL),
    but a real boundary change under an unchanged code would also show up here.
    """
    byv = polygons_by_version()
    out = []
    for c in sorted(codes):
        vs = [v for v in VERSIONS if c in byv[v]]
        for a, b in zip(vs, vs[1:]):
            s = min(overlap(byv[a][c], byv[b][c]))
            if s < threshold:
                out.append((c, a, b, round(s, 3)))
    return out


def overlap(a: BaseGeometry, b: BaseGeometry) -> tuple[float, float]:
    """Share of a inside b, share of b inside a."""
    inter = a.intersection(b).area
    return inter / a.area, inter / b.area

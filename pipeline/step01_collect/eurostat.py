"""Download Eurostat datasets (SDMX 2.1 TSV bulk endpoint) and convert them to tidy tables.

Tidy format (one row per observation):
    <dimension columns...>, geo, nuts_level, year, value, flag

`flag` keeps Eurostat's observation flags, e.g.
    b = break in time series, u = low reliability, d = definition differs,
    p = provisional, e = estimated.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import time
from pathlib import Path

import pandas as pd
import requests

from pipeline.common.paths import RAW

API = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1"
TIMEOUT = 120
RETRIES = 3

# Aggregates and extra-regio codes that are not real NUTS regions.
_NON_REGION = re.compile(r"^(EU|EA|EFTA|EEA)|.{2,}Z{1,2}$")
_CELL = re.compile(r"^\s*(?P<value>[-+]?[\d.]+(?:[eE][-+]?\d+)?|:)?\s*(?P<flag>[a-z]*)\s*$")


def _get(url: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            return r.content
        except requests.RequestException as err:
            last_err = err
            if attempt < RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Download failed after {RETRIES} attempts: {url}") from last_err


def download(code: str, refresh: bool = False) -> Path:
    """Download the full dataset as gzipped TSV into data/raw/ (cached)."""
    path = RAW / f"{code}.tsv.gz"
    if path.exists() and not refresh:
        return path
    content = _get(f"{API}/data/{code}?format=TSV&compressed=true")
    if content[:2] != b"\x1f\x8b":  # Eurostat returns an HTML/XML error page on failure
        raise RuntimeError(f"{code}: response is not gzip data: {content[:200]!r}")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)
    return path


def download_geo_labels(refresh: bool = False) -> Path:
    """Download the GEO code list (code -> English name)."""
    path = RAW / "geo_labels.tsv"
    if path.exists() and not refresh:
        return path
    path.write_bytes(_get(f"{API}/codelist/ESTAT/GEO/latest?format=TSV&lang=en"))
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path: Path) -> pd.DataFrame:
    """Parse a raw Eurostat TSV(.gz) file into a tidy long DataFrame (all slices)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        wide = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)

    key_col = wide.columns[0]                       # e.g. "freq,sex,age,unit,geo\TIME_PERIOD"
    dims = key_col.split("\\")[0].split(",")
    wide.columns = [key_col] + [c.strip() for c in wide.columns[1:]]

    keys = wide[key_col].str.split(",", expand=True)
    keys.columns = dims
    wide = pd.concat([keys, wide.drop(columns=key_col)], axis=1)

    long = wide.melt(id_vars=dims, var_name="year", value_name="cell")
    parts = long["cell"].str.extract(_CELL)
    long["value"] = pd.to_numeric(parts["value"].replace(":", None), errors="coerce")
    long["flag"] = parts["flag"].fillna("")
    long = long.drop(columns="cell")

    # Annual data only; the year column is then a clean integer.
    if "freq" in long:
        long = long[long["freq"] == "A"].drop(columns="freq")
    long["year"] = long["year"].astype(int)
    return long


def tidy(path: Path, keep: dict[str, list[str]] | None = None, max_nuts_level: int = 2) -> pd.DataFrame:
    """Read a raw file, apply dimension filters, keep NUTS levels 0..max_nuts_level."""
    df = read_tsv(path)
    for dim, values in (keep or {}).items():
        if dim not in df:
            raise KeyError(f"{path.name}: dimension '{dim}' not found (have {list(df.columns)})")
        unknown = set(values) - set(df[dim].unique())
        if unknown:
            raise ValueError(f"{path.name}: values {sorted(unknown)} not found in dimension '{dim}'")
        df = df[df[dim].isin(values)]

    df = df[~df["geo"].str.match(_NON_REGION)]
    df["nuts_level"] = df["geo"].str.len() - 2
    df = df[df["nuts_level"].between(0, max_nuts_level)]

    # Drop cells that carry neither a value nor a flag (pure padding in the TSV).
    df = df[df["value"].notna() | (df["flag"] != "")]

    dim_cols = [c for c in df.columns if c not in ("geo", "nuts_level", "year", "value", "flag")]
    cols = dim_cols + ["geo", "nuts_level", "year", "value", "flag"]
    return df[cols].sort_values(cols[:-2]).reset_index(drop=True)


def read_geo_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path, sep="\t", header=None, names=["geo", "name"], dtype=str,
                         keep_default_na=False)
    return labels.drop_duplicates("geo")

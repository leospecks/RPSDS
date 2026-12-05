"""Step 1 of the pipeline: download all Eurostat datasets and build tidy tables.

Usage (from the repository root):
    python -m pipeline.step01_collect              # use cached raw files where present
    python -m pipeline.step01_collect --refresh    # re-download everything from Eurostat
    python -m pipeline.step01_collect --only lfst_r_lfu3rt nama_10r_2gdp

Outputs:
    data/raw/<code>.tsv.gz       full raw download (gitignored)
    data/interim/<code>.csv.gz   tidy, filtered table (gitignored)
    data/interim/geo_labels.csv  region code -> name
    data/manifest.json           what was downloaded, when, row counts, checksums (committed)
    reports/coverage.md          coverage of NUTS 2 regions per year (committed)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from pipeline.common.paths import INTERIM, MANIFEST, ROOT
from pipeline.step01_collect import eurostat
from pipeline.step01_collect.coverage import write_coverage_report
from pipeline.step01_collect.datasets import BY_CODE, DATASETS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    ap.add_argument("--only", nargs="+", metavar="CODE", help="process only these dataset codes")
    args = ap.parse_args(argv)

    datasets = DATASETS
    if args.only:
        unknown = set(args.only) - set(BY_CODE)
        if unknown:
            ap.error(f"unknown dataset codes: {sorted(unknown)}")
        datasets = [BY_CODE[c] for c in args.only]

    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"datasets": {}}
    failures = []

    for ds in datasets:
        print(f"[{ds.code}] fetching (cached unless --refresh) ...", flush=True)
        try:
            raw = eurostat.download(ds.code, refresh=args.refresh)
            df = eurostat.tidy(raw, ds.keep)
        except Exception as err:  # noqa: BLE001 - report and continue with the other datasets
            print(f"[{ds.code}] FAILED: {err}", file=sys.stderr)
            failures.append((ds, err))
            continue

        out = INTERIM / f"{ds.code}.csv.gz"
        df.to_csv(out, index=False)
        n2 = df.loc[df["nuts_level"] == 2, "geo"].nunique()
        print(f"[{ds.code}] {len(df):,} rows, {n2} NUTS-2 codes, "
              f"years {df['year'].min()}-{df['year'].max()} -> {out.relative_to(ROOT)}")

        manifest["datasets"][ds.code] = {
            "description": ds.description,
            "role": ds.role,
            "filters": ds.keep,
            "pub_lag_years": ds.pub_lag_years,
            "raw_file_retrieved_utc": datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc)
                                      .isoformat(timespec="seconds"),
            "raw_sha256": eurostat.sha256(raw),
            "tidy_rows": len(df),
            "nuts2_codes": int(n2),
            "years": [int(df["year"].min()), int(df["year"].max())],
        }

    labels = eurostat.read_geo_labels(eurostat.download_geo_labels(refresh=args.refresh))
    labels.to_csv(INTERIM / "geo_labels.csv", index=False)

    manifest["source"] = eurostat.API
    manifest["note"] = ("Eurostat serves only the latest data vintage; re-running the "
                        "pipeline later may give slightly different (revised) values.")
    manifest["datasets"] = dict(sorted(manifest["datasets"].items()))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    write_coverage_report()

    fatal = [ds.code for ds, _ in failures if not ds.optional]
    if failures:
        print(f"\n{len(failures)} dataset(s) failed: {[ds.code for ds, _ in failures]}", file=sys.stderr)
    return 1 if fatal else 0


if __name__ == "__main__":
    raise SystemExit(main())

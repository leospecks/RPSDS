"""Central place for project paths, resolved relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"              # untouched downloads from Eurostat and GISCO (gitignored)
INTERIM = DATA / "interim"      # tidy long-format tables, one per dataset (gitignored)
PROCESSED = DATA / "processed"  # harmonised panel, features, predictions (gitignored)
REPORTS = ROOT / "reports"      # generated reports and figures (committed)
MANIFEST = DATA / "manifest.json"  # committed: what was downloaded, when, checksums

for _p in (RAW, INTERIM, PROCESSED, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

"""Central place for project paths, resolved relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"            # untouched downloads from Eurostat (gitignored)
INTERIM = DATA / "interim"    # tidy long-format tables, one per dataset (gitignored)
REPORTS = ROOT / "reports"    # coverage reports and other generated summaries
MANIFEST = DATA / "manifest.json"  # committed: what was downloaded, when, checksums

for _p in (RAW, INTERIM, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

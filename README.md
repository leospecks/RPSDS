# Which European Regions Are at Risk of Rising Unemployment?

Project for the Research and Policy Seminar: Machine Learning and Data Science.

We test whether regional labour market and economic indicators can predict which European NUTS-2 regions will experience the largest unemployment increases in the following year, comparing simple benchmarks and panel regressions with machine learning models (random forests, gradient boosting).

## Contents

- `proposal/`: proposal presentation (LaTeX Beamer source and compiled PDF)
- `rpsds/`: Python code for the data pipeline
- `data/manifest.json`: record of the downloaded datasets (retrieval time, checksums, row counts)
- `reports/coverage.md`: how many regions have data in each year, per dataset

## Setup

```
pip install -r requirements.txt
```

## Data pipeline

Step 1: download all Eurostat datasets and build tidy tables (takes about a minute):

```
python -m rpsds.fetch_data              # uses cached downloads in data/raw/ if present
python -m rpsds.fetch_data --refresh    # re-download everything
python -m rpsds.fetch_data --only lfst_r_lfu3rt
```

This creates:

| Path | Content | In git? |
|---|---|---|
| `data/raw/<code>.tsv.gz` | Full raw download from the Eurostat SDMX API | no |
| `data/interim/<code>.csv.gz` | Tidy table: dimensions, `geo`, `nuts_level`, `year`, `value`, `flag` | no |
| `data/interim/geo_labels.csv` | Region code to region name | no |
| `data/manifest.json` | What was downloaded, when, and checksums | yes |
| `reports/coverage.md` | Regions with data per year, target sample size | yes |

The datasets and the slices we keep are defined in `rpsds/datasets.py`. To add a predictor, add an entry there and re-run the pipeline.

Eurostat flags are kept in the `flag` column: `b` = break in series, `u` = low reliability, `d` = definition differs, `p` = provisional, `e` = estimated.

Note: Eurostat only serves the latest data vintage, so values can change slightly when the pipeline is re-run later. Compare `data/manifest.json` to see whether your download matches.

## Building the presentation

```
cd proposal
latexmk -pdf proposal.tex
```

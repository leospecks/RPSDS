# Which European Regions Are at Risk of Rising Unemployment?

Project for the Research and Policy Seminar: Machine Learning and Data Science.

We test whether regional labour market and economic indicators can predict which European NUTS-2 regions will experience the largest unemployment increases in the following year, comparing simple benchmarks and panel regressions with machine learning models (random forests, gradient boosting).

## Contents

- `proposal/`: proposal presentation (LaTeX Beamer source and compiled PDF)
- `dashboard/`: interactive map dashboard (predicted vs. actual values per year, model and target)
- `final/`: final presentation (LaTeX Beamer source and compiled PDF; uses the figures in `reports/figures/`)
- `theme/`: shared Beamer theme and WU logo used by both presentations
- `pipeline/`: Python code for the data pipeline, one subfolder per step:

```
pipeline/
  common/            paths.py (project folders), plotting.py (figure style, palette, maps)
  step01_collect/    datasets.py, eurostat.py, fetch_data.py, coverage.py
  step02_harmonise/  nuts.py (GISCO boundaries), harmonise.py
  step03_features/   features.py
  step04_eda/        eda.py
  step05_models/     models.py
  step06_interpret/  interpret.py
  step07_dashboard/  export.py (data for the dashboard)
  run_all.py         runs all steps in order
```
- `data/manifest.json`: record of the downloaded datasets (retrieval time, checksums, row counts)
- `reports/01_coverage.md`: how many regions have data in each year, per dataset

## Setup

```
pip install -r requirements.txt
```

## Data pipeline

Run everything in order (about 12 minutes; downloads are cached), or each step on its own as described below:

```
python -m pipeline.run_all              # all steps
python -m pipeline.run_all --from 3     # start at step 3 (outputs of earlier steps must exist)
```

Step 1: download all Eurostat datasets and build tidy tables (takes about a minute):

```
python -m pipeline.step01_collect              # uses cached downloads in data/raw/ if present
python -m pipeline.step01_collect --refresh    # re-download everything
python -m pipeline.step01_collect --only lfst_r_lfu3rt
```

This creates:

| Path | Content | In git? |
|---|---|---|
| `data/raw/<code>.tsv.gz` | Full raw download from the Eurostat SDMX API | no |
| `data/interim/<code>.csv.gz` | Tidy table: dimensions, `geo`, `nuts_level`, `year`, `value`, `flag` | no |
| `data/interim/geo_labels.csv` | Region code to region name | no |
| `data/manifest.json` | What was downloaded, when, and checksums | yes |
| `reports/01_coverage.md` | Regions with data per year, target sample size | yes |

The datasets and the slices we keep are defined in `pipeline/step01_collect/datasets.py`. To add a predictor, add an entry there and re-run the pipeline.

Eurostat flags are kept in the `flag` column: `b` = break in series, `u` = low reliability, `d` = definition differs, `p` = provisional, `e` = estimated.

Note: Eurostat only serves the latest data vintage, so values can change slightly when the pipeline is re-run later. Compare `data/manifest.json` to see whether your download matches.

Step 2: harmonise NUTS 2 boundaries into a consistent regional panel (takes about 5 minutes,
mostly polygon overlaps; also downloads the GISCO boundary files of all NUTS versions once, ~170 MB):

```
python -m pipeline.step02_harmonise
```

Eurostat publishes older years in older NUTS versions (e.g. Hungary's HU10 until 2012, then HU11 + HU12). We link codes whose territories overlap, using the official GISCO boundaries, and build two versions of the panel:

- `stable`: linked codes are merged into one unit with the same territory in every year (e.g. HU11+HU12, 1999-2025).
- `current`: only today's regions; a split region has data from the year of the split (HU11 and HU12 from 2013).

Counts (unemployed, active population, employment, GDP, population) are summed across codes, and rates are recomputed from the sums. Method, thresholds and validation checks are in `pipeline/step02_harmonise/harmonise.py` and `reports/02_harmonisation.md`.

| Path | Content | In git? |
|---|---|---|
| `data/processed/panel_<mode>.csv.gz` | One row per region unit and year: counts, `u_rate`, `u_rate_youth`, quality flags, `break` | no |
| `data/processed/national.csv.gz` | National series (NUTS 0) from the same LFS datasets, for the relative target | no |
| `data/processed/units_<mode>.geojson` | Simplified unit boundaries for maps (EPSG:3035) | no |
| `data/region_units.csv` | Units, their member codes and names, for both modes | yes |
| `reports/02_harmonisation.md` | Linked code groups, mode comparison, validation checks | yes |

Step 3: build the target and features (about 15 seconds):

```
python -m pipeline.step03_features                 # uses the "current" panel (today's regions)
python -m pipeline.step03_features --mode stable   # robustness check with merged, constant territories
```

One row per region and origin year t. The forecast is made after the LFS results for year t are published, so LFS and population features use year t and regional accounts (GDP, sector employment) use year t-1.

- Main target `y_rel`: change in the unemployment rate from t to t+1 minus the change in the region's country (pp). Missing for one-region countries.
- Classification target `y_top10`: region is in the top 10% of `y_rel` in that year.
- About 40 raw features: unemployment level and dynamics, youth and long-term unemployment, education of the unemployed, activity rate, demographics, sector shares, GDP per head and growth relative to the country, neighbour averages. No scaling or imputation: that happens inside the cross-validation folds.
- Rows for the latest year have no target yet and are kept for a live risk ranking.

| Path | Content | In git? |
|---|---|---|
| `data/processed/features_<mode>.csv.gz` | Targets and features | no |
| `data/region_neighbours_<mode>.csv` | Pairs of neighbouring regions (within 1 km) | yes |
| `reports/03_features.md` | Feature dictionary, coverage, target summary, checks | yes |

Step 4: exploratory analysis (about 20 seconds):

```
python -m pipeline.step04_eda
```

Writes `reports/04_eda.md` with figures in `reports/figures/`: maps of unemployment, the target and how often regions are in the top 10%; developments over time; persistence and mean reversion; target distribution; feature coverage and correlations. Descriptive only; nothing is used to choose features or models.

Step 5: benchmarks and machine learning models (several minutes):

```
python -m pipeline.step05_models
```

Compares simple benchmarks (no change, persistence, mean reversion) with OLS, elastic net, random forest and gradient boosting, each on the raw target `y_rel` and on a scaled target (`y_rel` divided by a robust country scale, so volatile countries do not dominate training). Primary metric: within-country Spearman rank correlation. Validation: expanding window over test years 2013-2024 (hyperparameters tuned on 2008-2012) and leave-one-country-out. Results in `reports/05_models.md`; predictions in `data/processed/predictions_<mode>.csv.gz`.

Step 6: interpretation, robustness and live ranking (about a minute; needs step 5 and
`python -m pipeline.step03_features --mode stable` for the stable-regions check):

```
python -m pipeline.step06_interpret
```

- SHAP values of the final model (random forest, raw target): which features and feature groups drive the predictions.
- Robustness of the random forest vs. the mean-reversion benchmark: without COVID years, EU-27 + EFTA only, without break years, two-year horizon, stable regions.
- Live ranking: predicted change from the latest year to the next, relative to the country; the top 20% of each country are flagged. Saved as `reports/06_ranking_<year>.csv` with a map.

Results in `reports/06_interpretation.md`.

Step 7: export the data for the interactive dashboard (about 15 seconds; needs step 5):

```
python -m pipeline.step07_dashboard
```

Writes `dashboard/data/` (region and country boundaries, predictions of every model and target variant for the test years 2013-2024 plus a forecast for the latest year, accuracy per year, model settings). To open the dashboard, start a local web server (browsers block loading data files from `file://`):

```
python -m http.server 8000 -d dashboard
```

and go to http://localhost:8000. Drop-downs select the year, model and training target; the left map shows the predicted and the right map the actual change relative to the country, on the same colour scale. Hover a region for details, scroll to zoom, click a region to zoom to its country. Below the maps, the specification of the selected model is written out as equations (target, model, estimation objective with the tuned hyperparameters, scaled target, training sample of the selected year; for the mean-reversion benchmark also the fitted coefficients). The starting view can be set in the URL, e.g. `?year=2025&model=boosting&target=scaled&colour=rank&top=1`.

## Building the presentations

```
cd proposal && latexmk -pdf proposal.tex
cd final && latexmk -pdf final.tex
```

Both decks load the shared theme from `theme/` (`beamerthemewu.sty`), so the slide style is changed in one place. The final presentation includes the figures from `reports/figures/` directly, so re-running the pipeline updates them; the numbers in the slide text and tables are typed in and must be updated by hand if results change.

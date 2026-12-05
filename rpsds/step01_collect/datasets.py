"""Registry of the Eurostat datasets used in the project.

Each dataset is downloaded *in full* (they are small) and cached in data/raw/.
The `keep` filters below are only applied when building the tidy tables in
data/interim/, so adding a new slice later never requires a new download.

`pub_lag_years` records our assumption of how many years after the reference
year the data become available (e.g. regional LFS for year t is published in
spring t+1 -> lag 1; regional GDP for year t appears around early t+2 -> lag 2).
It is used later when building leakage-free features. Note: Eurostat only
serves the latest data vintage, so we cannot reconstruct true real-time data;
this is a limitation to state in the paper.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dataset:
    code: str
    description: str
    role: str                                  # "target", "predictor", "context"
    keep: dict[str, list[str]] = field(default_factory=dict)
    pub_lag_years: int = 1
    optional: bool = False                     # failure to download is not fatal


DATASETS: list[Dataset] = [
    # ---- Core: unemployment rates ------------------------------------------
    Dataset(
        code="lfst_r_lfu3rt",
        description="Unemployment rate (%) by sex, age, educational attainment, NUTS 2 (LFS)",
        role="target",
        keep={
            "sex": ["T"],
            # Y15-74: headline rate (target). Y15-24: youth. Y_GE25: used with education
            # breakdowns, where rates for 25+ are more meaningful.
            "age": ["Y15-74", "Y15-24", "Y_GE25"],
            "isced11": ["TOTAL", "ED0-2", "ED3_4", "ED5-8"],
        },
        # NUTS-0 rows of this same dataset give the national rate for the
        # relative-to-country target (same survey and definitions as the regions).
        pub_lag_years=1,
    ),
    Dataset(
        code="lfst_r_lfu2ltu",
        description="Long-term unemployment (12 months or more), NUTS 2 (LFS)",
        role="predictor",
        keep={
            "sex": ["T"],
            "age": ["Y15-74"],
            "isced11": ["TOTAL"],
            # PC_UNE: share of the unemployed; PC_ACT: share of the active population;
            # THS_PER: counts, needed to aggregate regions when harmonising boundaries
            "unit": ["PC_UNE", "PC_ACT", "THS_PER"],
        },
        pub_lag_years=1,
    ),
    Dataset(
        code="lfst_r_lfu3pers",
        description="Unemployment (thousand persons) by sex, age, education, NUTS 2 (LFS)",
        role="predictor",
        keep={
            "sex": ["T"],
            "age": ["Y15-74", "Y15-24"],
            "isced11": ["TOTAL", "ED0-2", "ED3_4", "ED5-8"],
        },
        pub_lag_years=1,
    ),
    Dataset(
        code="lfst_r_lfp2act",
        description="Economically active population (thousand persons) by sex, age, NUTS 2 (LFS)",
        role="predictor",
        keep={"sex": ["T"], "age": ["Y15-74", "Y15-24", "Y15-64"]},
        pub_lag_years=1,
    ),
    # ---- Economic structure -------------------------------------------------
    Dataset(
        code="nama_10r_3empers",
        description="Employment (thousand persons) by NACE Rev. 2, NUTS 2 (regional accounts, from 2000)",
        role="predictor",
        # Primary source for sector shares: starts in 2000 and has manufacturing (C)
        # separately. Includes NUTS 3 rows, which are dropped when tidying.
        keep={"wstatus": ["EMP"]},
        pub_lag_years=2,
    ),
    Dataset(
        code="lfst_r_lfe2en2",
        description="Employment (thousand persons) by NACE Rev. 2, NUTS 2 (LFS, from 2008)",
        role="predictor",
        # Secondary / robustness source: only from 2008 and no separate manufacturing.
        keep={"sex": ["T"], "age": ["Y15-74"]},
        pub_lag_years=1,
        optional=True,
    ),
    Dataset(
        code="nama_10r_2gdp",
        description="Gross domestic product (GDP) at current market prices, NUTS 2",
        role="predictor",
        keep={"unit": ["EUR_HAB", "PPS_EU27_2020_HAB", "MIO_EUR", "MIO_PPS_EU27_2020"]},
        pub_lag_years=2,
    ),
    # ---- Demographics --------------------------------------------------------
    Dataset(
        code="demo_r_pjangroup",
        description="Population on 1 January by 5-year age group and sex, NUTS 2",
        role="predictor",
        keep={"sex": ["T"]},
        pub_lag_years=1,
    ),
    # ---- National context ----------------------------------------------------
    Dataset(
        code="une_rt_a",
        description="Unemployment by sex and age, annual (national, cross-check only)",
        role="context",
        keep={"sex": ["T"], "age": ["Y15-74"], "unit": ["PC_ACT"]},
        pub_lag_years=1,
        optional=True,
    ),
]

BY_CODE = {d.code: d for d in DATASETS}

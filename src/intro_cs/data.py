"""Loading the three Introductory Case Studies datasets.

All three datasets are committed under ``data/`` (small, public coursework data),
so the package is self-contained and needs no downloads.

* ``happiness.csv`` - World Happiness Report 2005-2018 (165 countries x years),
  semicolon-delimited with *comma* decimal separators (European export).
* ``sandwich.sav``  - SPSS file, 48 sandwiches with ant counts and bread /
  topping / butter categories (German labels, mapped to English).
* ``aspirin.csv``   - 20,021 participants: aspirin vs placebo, heart attack,
  smoking status, age (semicolons, English labels).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyreadstat

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

HAPPINESS_PATH = DATA_DIR / "happiness.csv"
SANDWICH_PATH = DATA_DIR / "sandwich.sav"
ASPIRIN_PATH = DATA_DIR / "aspirin.csv"

# Happiness columns that are the continuous outcome/explanatory variables.
HAPPINESS_COLUMNS = [
    "Life Ladder",
    "Log GDP per capita",
    "Social support",
    "Healthy life expectancy at birth",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
    "Confidence in national government",
    "Democratic Quality",
    "Delivery Quality",
    "Positive affect",
    "Negative affect",
]

# SPSS code -> English label. Bread/Topping match the original notebook; the
# Butter mapping is *corrected* here - the SPSS value labels are {1: "ja",
# 2: "nein"} (1 = yes, 2 = no), but the original notebook mapped them the
# other way round ({1: "no", 2: "yes"}). See the README note on this.
BREAD_LABELS = {
    1.0: "White",
    2.0: "Multigrain",
    3.0: "Whole Grain",
    4.0: "Rye",
}
TOPPING_LABELS = {
    1.0: "Ham-Pickles",
    2.0: "Peanut Butter",
    3.0: "Yeast Spread",
}
BUTTER_LABELS = {1.0: "yes", 2.0: "no"}


def load_happiness(path: str | Path = HAPPINESS_PATH) -> pd.DataFrame:
    """Load the World Happiness Report (semicolon + comma-decimal export).

    Returns a frame with one row per country-year and the continuous variables
    coerced to numeric. ``Country name`` and ``Year`` are kept as identifiers.
    """
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    df = df.drop(columns=[c for c in df.columns if str(c).strip() == ""])
    df.columns = [str(c).strip() for c in df.columns]
    for col in HAPPINESS_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


def load_sandwiches(path: str | Path = SANDWICH_PATH) -> pd.DataFrame:
    """Load the ant-count sandwich data and map SPSS codes to English labels.

    Returns ``[Ants, Bread, Topping, Butter]`` (48 rows).
    """
    df, _ = pyreadstat.read_sav(str(path))
    out = pd.DataFrame(index=df.index)
    out["Ants"] = df[df.columns[0]]
    out["Bread"] = df[df.columns[1]].map(BREAD_LABELS)
    out["Topping"] = df[df.columns[2]].map(TOPPING_LABELS)
    out["Butter"] = df[df.columns[3]].map(BUTTER_LABELS)
    return out.reset_index(drop=True)


def load_aspirin(path: str | Path = ASPIRIN_PATH) -> pd.DataFrame:
    """Load the aspirin trial data (``[Group, HeartAttack, Smoker, Age]``)."""
    df = pd.read_csv(path, sep=";")
    return df[["Group", "HeartAttack", "Smoker", "Age"]].reset_index(drop=True)

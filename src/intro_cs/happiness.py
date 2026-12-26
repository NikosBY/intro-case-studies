"""Project 1 - World Happiness Report: descriptive data analysis.

The original notebook ("Goodbye Germany") explored the 2005-2018 World
Happiness Report: the Life Ladder outcome, its correlations with the explanatory
variables, income inequality (Gini), and several top/bottom-country comparisons
(corruption, healthy life expectancy, positive/negative affect).

Everything here is descriptive + correlation; there is no inferential model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The explanatory variables tested against Life Ladder (Project 1, Section 4).
CANDIDATE_PREDICTORS = [
    "Log GDP per capita",
    "Social support",
    "Healthy life expectancy at birth",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
    "Confidence in national government",
]

TARGET = "Life Ladder"


def mean_life_ladder(data: pd.DataFrame) -> pd.Series:
    """Mean Life Ladder per country (2005-2018 pooled)."""
    return data.groupby("Country name")[TARGET].mean()


def top_bottom(data: pd.DataFrame, n: int = 5) -> tuple[pd.Series, pd.Series]:
    """Top-``n`` and bottom-``n`` countries by mean Life Ladder."""
    m = mean_life_ladder(data)
    return m.nlargest(n), m.nsmallest(n)


def correlations(data: pd.DataFrame,
                 candidates: list[str] = CANDIDATE_PREDICTORS) -> pd.DataFrame:
    """Pearson correlation of each candidate variable with Life Ladder.

    Returns a frame with ``variable``, ``r`` and ``p`` (two-sided, on the
    pairwise-complete rows).
    """
    rows = []
    for var in candidates:
        if var not in data.columns:
            continue
        sub = data[[var, TARGET]].dropna()
        if len(sub) < 3 or sub[var].nunique() < 2:
            rows.append({"variable": var, "r": np.nan, "p": np.nan})
            continue
        r = sub[var].corr(sub[TARGET])
        # two-sided p-value for Pearson r
        n = len(sub)
        from scipy import stats

        t = r * np.sqrt((n - 2) / max(1.0 - r * r, 1e-12))
        p = 2 * stats.t.sf(abs(t), n - 2)
        rows.append({"variable": var, "r": float(r), "p": float(p)})
    return pd.DataFrame(rows)


def gini(values: pd.Series) -> float:
    """Gini coefficient of a (non-negative) income distribution.

    ``G = 2 * sum(i * y_sorted) / (n * sum(y_sorted)) - (n + 1) / n`` for
    ascending ``y_sorted`` - the standard rank-based estimator.
    """
    y = np.sort(values.dropna().to_numpy(dtype=float))
    y = y[y >= 0]
    n = len(y)
    if n == 0 or y.sum() == 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((2 * (idx * y).sum()) / (n * y.sum()) - (n + 1) / n)


def lorenz_curve(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative income share (x = cumulative population share, y = share)."""
    y = np.sort(values.dropna().to_numpy(dtype=float))
    y = y[y >= 0]
    c = np.concatenate([[0.0], np.cumsum(y)])
    c = c / c[-1]
    x = np.concatenate([[0.0], np.arange(1, len(y) + 1)]) / len(y)
    return x, c


def country_means(data: pd.DataFrame, countries: list[str],
                  variables: list[str]) -> pd.DataFrame:
    """Pooled (2005-2018) means of ``variables`` for the given countries."""
    sub = data[data["Country name"].isin(countries)]
    out = sub.groupby("Country name")[variables].mean()
    return out.reindex(countries)


def gini_for_year(data: pd.DataFrame, year: int,
                  column: str = "GINI index (World Bank estimate)") -> float:
    """Gini for a single year, from the pre-computed World Bank column.

    The original notebook recomputed a Gini from the raw household-income
    values and got ~0.15; the report's headline figure is the *average* World
    Bank Gini for the sample, which is what this returns for the chosen year.
    """
    sub = data[data["Year"] == year]
    return float(sub[column].mean()) if not sub.empty else float("nan")

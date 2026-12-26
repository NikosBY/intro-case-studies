"""Project 2 - "Ants on the picnic blanket": comparing K-distributions with ANOVA.

The data are 48 sandwiches; for each we recorded the number of *ants* plus the
bread type, topping and whether it had butter. The question is whether ants
differ across these categories. The original notebook fit one-way ANOVA per
factor, then post-hoc Tukey HSD on the one factor that came out significant
(Topping).

Note: the Butter factor is balanced with only 2 groups of 24, so it has
comparably low power to the 4- and 3-group factors.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

FACTORS = ["Bread", "Topping", "Butter"]
RESPONSE = "Ants"


def central_tendency(data: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Mean / median / std of the ant count per level of ``factor``."""
    return data.groupby(factor)[RESPONSE].agg(["mean", "median", "std"])


def one_way_anova(data: pd.DataFrame, factor: str) -> dict:
    """One-way ANOVA of ant count across the levels of ``factor``.

    Returns the ANOVA row as a dict (df, F, p) plus per-group means.
    """
    model = ols(f"{RESPONSE} ~ C({factor})", data=data).fit()
    table = anova_lm(model, typ=1)
    return {
        "factor": factor,
        "df_between": int(table["df"].iloc[0]),
        "df_within": int(table["df"].iloc[1]),
        "F": float(table["F"].iloc[0]),
        "p": float(table["PR(>F)"].iloc[0]),
        "means": central_tendency(data, factor)["mean"].round(2).to_dict(),
    }


def all_anovas(data: pd.DataFrame, factors: list[str] = FACTORS) -> list[dict]:
    """Run one-way ANOVA for every factor and return the result list."""
    return [one_way_anova(data, f) for f in factors]


def tukey_hsd(data: pd.DataFrame, factor: str) -> list[dict]:
    """Tukey HSD pairwise comparisons for ``factor`` (alpha = 0.05)."""
    res = pairwise_tukeyhsd(endog=data[RESPONSE], groups=data[factor], alpha=0.05)
    table = res._results_table.data
    header = [str(h) for h in table[0]]

    def col(row, name):
        return row[header.index(name)]

    return [
        {
            "group1": str(col(r, "group1")),
            "group2": str(col(r, "group2")),
            "meandiff": float(col(r, "meandiff")),
            "p_adj": float(col(r, "p-adj")),
            "lower": float(col(r, "lower")),
            "upper": float(col(r, "upper")),
            "reject": bool(col(r, "reject")),
        }
        for r in table[1:]
    ]


def pairwise_ttests(data: pd.DataFrame, factor: str) -> list[dict]:
    """All pairwise Welch t-tests for ``factor`` (what the notebook showed)."""
    levels = sorted(data[factor].dropna().unique())
    rows = []
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            g1, g2 = levels[i], levels[j]
            x = data.loc[data[factor] == g1, RESPONSE].to_numpy()
            y = data.loc[data[factor] == g2, RESPONSE].to_numpy()
            t, p = stats.ttest_ind(x, y, equal_var=False)
            rows.append({"group1": g1, "group2": g2, "t": float(t), "p": float(p)})
    return rows


def bonferroni_corrected_p(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    """Which pairwise p-values survive a Bonferroni correction."""
    m = len(pvalues)
    return [min(p * m, 1.0) < alpha for p in pvalues]

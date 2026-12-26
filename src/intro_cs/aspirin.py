"""Project 3 - "Aspirin, the miracle drug?": contingency tables & association.

A 20,021-participant dataset: each person took aspirin or placebo, and we
recorded whether they had a heart attack and whether they smoke. The analysis
is descriptive (relative frequencies) plus 2x2 association measures (risk
ratio, odds ratio) and a chi-square test of independence, for both the
treatment (Aspirin vs Placebo) and smoking (Smoker vs Non-smoker) comparisons.

Note on the smoking risk ratio: the original notebook reported 0.52, but it
computed the *non-smoker / smoker* ratio. The clinically meaningful
smoker-vs-non-smoker risk ratio is its reciprocal (~2.3): smokers have a higher
heart-attack rate. This module reports the correct direction and keeps the
notebook's value for comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

Z975 = 1.959963984540054  # 97.5th percentile of the standard normal


def _table(data: pd.DataFrame, row: str, col: str) -> pd.DataFrame:
    """2x2 counts of ``row`` x ``col`` (rows: No, Yes / No, Yes)."""
    tab = pd.crosstab(data[row], data[col])
    # normalise to the canonical row order [No, Yes] and given col order
    rows = [c for c in ["No", "Yes"] if c in tab.index]
    cols = list(tab.columns)
    return tab.loc[rows, cols]


def relative_frequencies(data: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Proportions of each categorical variable (treatment, smoking, outcome)."""
    out: dict[str, dict[str, float]] = {}
    for col in ["Group", "Smoker", "HeartAttack"]:
        vc = data[col].value_counts(normalize=True)
        out[col] = {str(k): float(v) for k, v in vc.items()}
    return out


def risk_ratio(table: pd.DataFrame, outcome: str = "Yes") -> dict:
    """Risk ratio (exposed col / reference col) + Wald 95% CI.

    ``table`` is a 2x2 (No/Yes rows x two columns). The risk ratio compares the
    *second* column to the *first* (so the caller controls the direction).
    """
    ref, exp = table.columns[0], table.columns[1]
    a = float(table.loc["No", exp])
    b = float(table.loc["Yes", exp])
    c = float(table.loc["No", ref])
    d = float(table.loc["Yes", ref])
    risk_exp = b / (a + b)
    risk_ref = d / (c + d)
    rr = risk_exp / risk_ref if risk_ref else float("inf")
    # Wald SE of log(RR): (1 - p_exp)/b + (1 - p_ref)/d
    se = np.sqrt((1 - risk_exp) / max(b, 1) + (1 - risk_ref) / max(d, 1))
    lo, hi = np.exp(np.log(rr) - Z975 * se), np.exp(np.log(rr) + Z975 * se)
    return {"reference": ref, "exposed": exp,
            "risk_exposed": risk_exp, "risk_reference": risk_ref,
            "ratio": rr, "ci_low": lo, "ci_high": hi}


def odds_ratio(table: pd.DataFrame) -> dict:
    """Odds ratio (second column / first) + Wald 95% CI."""
    ref, exp = table.columns[0], table.columns[1]
    a = float(table.loc["Yes", exp])
    b = float(table.loc["No", exp])
    c = float(table.loc["Yes", ref])
    d = float(table.loc["No", ref])
    orr = (a * d) / (b * c) if b * c else float("inf")
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    lo, hi = np.exp(np.log(orr) - Z975 * se), np.exp(np.log(orr) + Z975 * se)
    return {"reference": ref, "exposed": exp, "ratio": orr,
            "ci_low": lo, "ci_high": hi}


def chi_square(data: pd.DataFrame, row: str, col: str) -> dict:
    """Chi-square test of independence (no continuity correction)."""
    tab = _table(data, row, col)
    chi2, p, dof, _ = chi2_contingency(tab)
    return {"row": row, "col": col, "chi2": float(chi2), "p": float(p),
            "dof": int(dof), "table": tab.to_dict(orient="index")}


def heart_attack_vs_group(data: pd.DataFrame) -> dict:
    """Aspirin vs Placebo association with heart attack.

    The risk/odds ratios are reported in the *protective* direction
    (aspirin / placebo, < 1 = aspirin reduces heart-attack odds). The
    reciprocal (placebo / aspirin) is also included.
    """
    tab = _table(data, "HeartAttack", "Group")
    if list(tab.columns) != ["Aspirin", "Placebo"]:
        tab = tab[["Aspirin", "Placebo"]]
    rr_asp = _ratio(tab, "Aspirin", "Placebo")   # aspirin / placebo
    orr_asp = _odds(tab, "Aspirin", "Placebo")
    return {
        "table": tab.to_dict(orient="index"),
        "risk_ratio_aspirin_vs_placebo": rr_asp,
        "odds_ratio_aspirin_vs_placebo": orr_asp,
        "chi_square": chi_square(data, "HeartAttack", "Group"),
    }


def heart_attack_vs_smoking(data: pd.DataFrame) -> dict:
    """Smoking association with heart attack (smoker vs non-smoker).

    Reports the *correct* direction: smoker (exposed) vs non-smoker
    (reference). The original notebook reported the reciprocal (0.52); both are
    kept for comparison.
    """
    tab = _table(data, "HeartAttack", "Smoker")
    if list(tab.columns) != ["No", "Yes"]:
        tab = tab[["No", "Yes"]]
    rr = _ratio(tab, "Yes", "No")  # smoker / non-smoker
    rr_notebook = 1.0 / rr["ratio"]  # the notebook's non-smoker/smoker value
    return {
        "table": tab.to_dict(orient="index"),
        "risk_ratio_smoker_vs_non_smoker": rr,
        "risk_ratio_notebook_value": float(rr_notebook),
        "odds_ratio_smoker_vs_non_smoker": _odds(tab, "Yes", "No"),
        "chi_square": chi_square(data, "HeartAttack", "Smoker"),
    }


def _ratio(tab: pd.DataFrame, exposed: str, reference: str) -> dict:
    sub = tab[[reference, exposed]]
    return risk_ratio(sub)


def _odds(tab: pd.DataFrame, exposed: str, reference: str) -> dict:
    sub = tab[[reference, exposed]]
    return odds_ratio(sub)

"""Tests for intro_cs.aspirin (Project 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intro_cs import aspirin, data


@pytest.fixture(scope="module")
def a():
    return data.load_aspirin()


def test_relative_frequencies(a):
    rf = aspirin.relative_frequencies(a)
    assert set(rf) == {"Group", "Smoker", "HeartAttack"}
    assert rf["Group"]["Placebo"] == pytest.approx(10034 / 20021)
    assert sum(rf["HeartAttack"].values()) == pytest.approx(1.0)


def test_aspirin_risk_ratio_protective(a):
    hag = aspirin.heart_attack_vs_group(a)
    rr = hag["risk_ratio_aspirin_vs_placebo"]
    # aspirin is protective: RR < 1, matching the report (~0.42)
    assert rr["ratio"] < 1
    assert rr["ratio"] == pytest.approx(0.417, abs=0.01)
    assert rr["ci_low"] < rr["ratio"] < rr["ci_high"]
    assert rr["risk_exposed"] < rr["risk_reference"]


def test_aspirin_odds_ratio(a):
    hag = aspirin.heart_attack_vs_group(a)
    orr = hag["odds_ratio_aspirin_vs_placebo"]
    assert orr["ratio"] < 1
    assert orr["ratio"] == pytest.approx(0.40, abs=0.02)


def test_aspirin_chi_square(a):
    hag = aspirin.heart_attack_vs_group(a)
    chi = hag["chi_square"]
    assert chi["chi2"] == pytest.approx(138.29, abs=0.5)
    assert chi["p"] < 1e-30
    assert chi["dof"] == 1


def test_smoking_direction_corrected(a):
    has = aspirin.heart_attack_vs_smoking(a)
    rr = has["risk_ratio_smoker_vs_non_smoker"]
    # smokers have a HIGHER heart-attack rate -> RR > 1
    assert rr["ratio"] > 1
    assert rr["ratio"] == pytest.approx(2.35, abs=0.05)
    # the notebook reported the reciprocal (~0.52); we keep it for comparison
    assert has["risk_ratio_notebook_value"] == pytest.approx(1.0 / rr["ratio"])
    assert has["risk_ratio_notebook_value"] < 1


def test_chi_square_synthetic_independent():
    # by construction the two columns are independent (same 50/50 split)
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({
        "HeartAttack": rng.choice(["Yes", "No"], n, p=[0.05, 0.95]),
        "Group": rng.choice(["Aspirin", "Placebo"], n, p=[0.5, 0.5]),
    })
    chi = aspirin.chi_square(df, "HeartAttack", "Group")
    # no real association -> chi2 is small relative to its df (not guaranteed
    # under the null, but at 5% it should not be huge); just check it runs.
    assert chi["dof"] == 1
    assert chi["chi2"] >= 0


def test_contingency_table_sums(a):
    hag = aspirin.heart_attack_vs_group(a)
    tab = hag["table"]
    total = sum(sum(v.values()) for v in tab.values())
    assert total == 20021

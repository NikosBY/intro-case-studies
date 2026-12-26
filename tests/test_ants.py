"""Tests for intro_cs.ants (Project 2)."""

from __future__ import annotations

import pandas as pd
import pytest

from intro_cs import ants, data


@pytest.fixture(scope="module")
def s():
    return data.load_sandwiches()


def test_central_tendency_shape(s):
    ct = ants.central_tendency(s, "Bread")
    assert set(ct.columns) == {"mean", "median", "std"}
    assert len(ct) == 4  # four bread types


def test_anova_all_factors(s):
    res = ants.all_anovas(s)
    assert {r["factor"] for r in res} == {"Bread", "Topping", "Butter"}
    for r in res:
        assert r["F"] >= 0
        assert 0 <= r["p"] <= 1
        assert len(r["means"]) >= 2


def test_anova_expected_significance(s):
    """Bread is not significant; Topping and Butter are (the report's result)."""
    res = {r["factor"]: r for r in ants.all_anovas(s)}
    assert res["Bread"]["p"] > 0.05
    assert res["Topping"]["p"] < 0.05
    assert res["Butter"]["p"] < 0.05


def test_tukey_topping_pairwise(s):
    tk = ants.tukey_hsd(s, "Topping")
    # 3 levels -> 3 pairwise comparisons
    assert len(tk) == 3
    for row in tk:
        assert 0 <= row["p_adj"] <= 1
        assert {"group1", "group2", "meandiff", "reject"} <= set(row)
    # Ham-Pickles has the most ants -> it should differ from the others
    hp = [r for r in tk if "Ham-Pickles" in (r["group1"], r["group2"])]
    assert any(r["reject"] for r in hp)


def test_bonferroni_correction():
    # three identical small p-values: only survive if p*3 < 0.05
    assert ants.bonferroni_corrected_p([0.01, 0.01, 0.01]) == [True, True, True]
    assert ants.bonferroni_corrected_p([0.02, 0.02, 0.02]) == [False, False, False]
    assert ants.bonferroni_corrected_p([]) == []


def test_anova_synthetic_difference():
    # a synthetic frame with a real between-group difference
    df = pd.DataFrame({
        "Ants": [10, 11, 12, 10, 11] + [30, 31, 32, 30, 31],
        "Topping": ["A"] * 5 + ["B"] * 5,
    })
    r = ants.one_way_anova(df, "Topping")
    assert r["p"] < 0.01
    assert abs(r["means"]["B"] - r["means"]["A"]) > 10

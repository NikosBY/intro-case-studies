"""Tests for intro_cs.happiness (Project 1).

Uses the committed dataset (small), so the assertions are against the actual
World Happiness Report numbers from the report.
"""

from __future__ import annotations

import pandas as pd
import pytest

from intro_cs import data, happiness


@pytest.fixture(scope="module")
def h():
    return data.load_happiness()


def test_top_bottom_5(h):
    top, bottom = happiness.top_bottom(h)
    # the report's top / bottom 5 by mean Life Ladder
    assert top.index[0] in {"Denmark", "Finland", "Norway", "Switzerland"}
    assert bottom.index[0] in {"South Sudan", "Togo", "Central African Republic"}
    # every top-5 country has a higher mean Life Ladder than every bottom-5 one
    assert top.min() > bottom.max()


def test_correlations_log_gdp_strongest(h):
    corr = happiness.correlations(h).set_index("variable")
    # Log GDP per capita has the strongest positive correlation with Life Ladder
    strongest = corr["r"].idxmax()
    assert strongest == "Log GDP per capita"
    assert corr.loc["Log GDP per capita", "r"] > 0.7
    # perceptions of corruption is negatively related
    assert corr.loc["Perceptions of corruption", "r"] < 0


def test_gini_bounds_and_known(h):
    # perfect equality -> 0
    assert happiness.gini(pd.Series([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.0)
    # a real 2018 Gini is in (0, 1)
    rawcol = "gini of household income reported in Gallup, by wp5-year"
    raw = pd.to_numeric(h[h["Year"] == 2018][rawcol], errors="coerce")
    g = happiness.gini(raw)
    assert 0.0 < g < 1.0
    # matches the notebook's ~0.15 to 2 decimals
    assert g == pytest.approx(0.15, abs=0.01)


def test_lorenz_curve_endpoints():
    x, y = happiness.lorenz_curve(pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert x[0] == 0.0
    assert y[0] == 0.0
    assert x[-1] == 1.0
    assert y[-1] == pytest.approx(1.0)
    # the Lorenz curve lies below the 45-degree line of equality
    assert (y <= x + 1e-9).all()


def test_country_means(h):
    means = happiness.country_means(
        h, ["China", "Germany"], ["Life Ladder", "Log GDP per capita"])
    assert set(means.index) == {"China", "Germany"}
    assert means["Life Ladder"].notna().all()

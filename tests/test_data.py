"""Tests for intro_cs.data - loading the three committed datasets."""

from __future__ import annotations

import pytest

from intro_cs import data


def test_load_happiness_shape():
    h = data.load_happiness()
    assert h["Country name"].nunique() == 165
    assert len(h) == 1704
    assert h["Year"].min() == 2005
    assert h["Year"].max() == 2018
    # numeric columns actually coerced to float
    assert h["Life Ladder"].dtype.kind == "f"
    assert h["Log GDP per capita"].dtype.kind == "f"
    assert h["Life Ladder"].notna().all()


def test_load_sandwiches_labels():
    s = data.load_sandwiches()
    assert len(s) == 48
    # balanced categories
    assert s["Bread"].value_counts().max() == 12
    assert s["Topping"].value_counts().max() == 16
    # butter is the *corrected* mapping: 1=ja=yes
    assert set(s["Butter"]) == {"yes", "no"}
    assert s["Butter"].value_counts().max() == 24
    assert s["Ants"].mean() == pytest.approx(43.5)


def test_load_aspirin():
    a = data.load_aspirin()
    assert len(a) == 20021
    assert set(a["Group"]) == {"Aspirin", "Placebo"}
    assert set(a["HeartAttack"]) == {"Yes", "No"}
    assert a["Age"].dtype.kind in "iuf"


def test_missing_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_happiness(tmp_path / "nope.csv")

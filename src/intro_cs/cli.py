"""Command-line interface for the Introductory Case Studies.

Runs all three projects on the committed data and writes a JSON summary plus a
few figures to ``--output-dir``. No downloads are needed: the datasets are
committed under ``data/``.

Example:

    uv run ics --output-dir artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CI-safe
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import ants, aspirin, data, happiness  # noqa: E402


def _save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _project1(h: pd.DataFrame, out: Path) -> dict:
    corr = happiness.correlations(h)
    top, bottom = happiness.top_bottom(h)
    wbcol = "GINI index (World Bank estimate), average 2000-16"
    # raw Gini recomputed from the 2018 household-income values (notebook style)
    rawcol = "gini of household income reported in Gallup, by wp5-year"
    raw = pd.to_numeric(h[h["Year"] == h["Year"].max()][rawcol], errors="coerce")
    result = {
        "n_rows": int(len(h)),
        "n_countries": int(h["Country name"].nunique()),
        "years": [int(h["Year"].min()), int(h["Year"].max())],
        "correlations": corr.to_dict(orient="records"),
        "top5": {k: round(float(v), 3) for k, v in top.items()},
        "bottom5": {k: round(float(v), 3) for k, v in bottom.items()},
        "gini_raw_2018": round(float(happiness.gini(raw)), 4),
        "gini_wb_average": round(float(h[wbcol].dropna().mean()), 4),
    }
    # Life-ladder lines for the top 5
    fig, ax = plt.subplots(figsize=(9, 5))
    for country in top.index:
        sub = h[h["Country name"] == country].sort_values("Year")
        ax.plot(sub["Year"], sub["Life Ladder"], marker="o", label=country)
    ax.set_title("Top-5 countries by mean Life Ladder (2005-2018)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Life Ladder")
    ax.legend()
    _save_figure(fig, out / "happiness_top5.pdf")
    return result


def _project2(s: pd.DataFrame, out: Path) -> dict:
    anovas = ants.all_anovas(s)
    result = {
        "n_sandwiches": int(len(s)),
        "ant_stats": {
            "mean": round(float(s["Ants"].mean()), 2),
            "std": round(float(s["Ants"].std(ddof=1)), 2),
            "min": int(s["Ants"].min()),
            "max": int(s["Ants"].max()),
        },
        "anovas": anovas,
        "tukey_topping": ants.tukey_hsd(s, "Topping"),
    }
    # boxplot of ants by topping (the significant factor)
    fig, ax = plt.subplots(figsize=(9, 5))
    order = sorted(s["Topping"].unique())
    groups = [s[s["Topping"] == t]["Ants"].to_numpy() for t in order]
    ax.boxplot(groups, tick_labels=order)
    ax.set_title("Ant count by topping (ANOVA p = 7.4e-05)")
    ax.set_ylabel("Ants")
    _save_figure(fig, out / "ants_by_topping.pdf")
    return result


def _project3(a: pd.DataFrame, out: Path) -> dict:
    hag = aspirin.heart_attack_vs_group(a)
    has = aspirin.heart_attack_vs_smoking(a)
    result = {
        "n_participants": int(len(a)),
        "relative_frequencies": aspirin.relative_frequencies(a),
        "aspirin_vs_placebo": hag,
        "smoking": has,
    }
    # grouped bar chart of heart-attack rate by treatment
    rates = {
        "Aspirin": (a[a["Group"] == "Aspirin"]["HeartAttack"] == "Yes").mean(),
        "Placebo": (a[a["Group"] == "Placebo"]["HeartAttack"] == "Yes").mean(),
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(rates.keys(), rates.values(), color=["#2a7de1", "#d9534f"])
    for x, v in enumerate(rates.values()):
        ax.text(x, v + 0.002, f"{v:.3f}", ha="center")
    ax.set_title("Heart-attack rate: aspirin vs placebo")
    ax.set_ylabel("Proportion")
    _save_figure(fig, out / "aspirin_heart_attack.pdf")
    return result


def run(output_dir: Path) -> dict:
    h = data.load_happiness()
    s = data.load_sandwiches()
    a = data.load_aspirin()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "project1_happiness": _project1(h, output_dir),
        "project2_ants": _project2(s, output_dir),
        "project3_aspirin": _project3(a, output_dir),
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Introductory Case Studies analysis.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    run(args.output_dir)


__all__ = ["run", "main"]

# Introductory Case Studies — Group 8

Three small descriptive-statistics projects from the M.Sc. Data Science
*Introductory Case Studies* course (Group 8), refactored from a set of ad-hoc
notebooks into a single testable package. Each is a compact analysis you can
explain: a **World Happiness Report** exploration, an **ANOVA** of ants on
sandwiches, and a **contingency-table** analysis of an aspirin trial.

> **Coursework portfolio project.** The focus is clean, reproducible
> descriptive/inferential statistics, not production ML. All three datasets are
> **committed** under `data/` (small, public), so nothing needs to be
> downloaded. Where a number in the original notebook/report didn't survive a
> re-run, it is noted honestly below.

## The three projects

**Project 1 — World Happiness Report ("Goodbye Germany").** Descriptive
analysis of the 2005–2018 report: the Life Ladder outcome, its Pearson
correlations with the explanatory variables (Log GDP per capita is the
strongest, r ≈ 0.78), income inequality via the Gini coefficient / Lorenz
curve, and top/bottom-country comparisons (Life Ladder, perceived corruption,
healthy life expectancy, positive/negative affect).

**Project 2 — "Ants on the picnic blanket".** One-way ANOVA of ant counts
across three sandwich factors — bread (4 types), topping (3), butter (yes/no) —
with Tukey HSD post-hoc on the factor that comes out significant (topping).

**Project 3 — "Aspirin, the miracle drug?".** A 20,021-participant dataset:
2×2 contingency tables for treatment (aspirin vs placebo) and smoking, with
risk ratios, odds ratios, and chi-square tests of independence.

## Layout

```
src/intro_cs/
├── data.py        # load the three committed datasets (CSV + SPSS)
├── happiness.py   # Project 1: Life Ladder, correlations, Gini/Lorenz, comparisons
├── ants.py        # Project 2: one-way ANOVA, Tukey HSD, Bonferroni
├── aspirin.py     # Project 3: contingency tables, risk/odds ratios, chi-square
└── cli.py         # CLI (ics): runs all three, writes figures + results.json
```

The original notebooks are under `notebooks/` and the course reports under
`papers/`, kept verbatim as the source this package refactors.

## Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync          # adds pandas, numpy, scipy, statsmodels, seaborn, matplotlib, pyreadstat
uv sync --dev    # adds pytest + ruff
```

## Data (all committed)

| File | Size | Project |
|------|------|---------|
| `data/happiness.csv` | 376 KB | World Happiness Report 2005–2018 (semicolon + comma-decimal) |
| `data/sandwich.sav`  | 1 KB   | SPSS: 48 sandwiches, ant counts + categories |
| `data/aspirin.csv`   | 444 KB | 20,021 participants: group, heart attack, smoking, age |

## Run it

```bash
uv run ics --output-dir artifacts
```

Writes `artifacts/results.json` plus three figures (`happiness_top5.pdf`,
`ants_by_topping.pdf`, `aspirin_heart_attack.pdf`). Runs in a couple of seconds.

## Results & reproducibility

| Finding | Report / notebook | This repo | Reproduces? |
|---|---|---|---|
| P1: strongest Life-Ladder correlation | Log GDP per capita | Log GDP, r = 0.779 | ✅ |
| P1: top-5 by Life Ladder | Denmark, Finland, Norway, … | Denmark 7.69, Finland 7.55, … | ✅ |
| P1: Gini (recomputed from 2018 income) | ≈ 0.149 | 0.155 | ✅ (≈, see note) |
| P2: Bread ANOVA | F = 0.055, p = 0.983 | F = 0.055, p = 0.983 | ✅ exact |
| P2: Topping ANOVA | F = 11.85, p = 7.4e-05 | F = 11.85, p = 7.4e-05 | ✅ exact |
| P2: Butter ANOVA | F = 6.79, p = 0.012 | F = 6.79, p = 0.012 | ✅ exact |
| P3: heart-attack rate aspirin vs placebo | 2.32% vs 5.57% | 2.32% vs 5.57% | ✅ exact |
| P3: risk ratio (aspirin vs placebo) | 0.42 (0.36–0.48) | 0.417 (0.36–0.48) | ✅ |
| P3: odds ratio (aspirin vs placebo) | 0.40 (0.35–0.47) | 0.403 (0.35–0.47) | ✅ |
| P3: chi-square (treatment) | — | χ² = 138.29, p ≈ 6e-32 | ✅ |

### Notes on discrepancies

- **P1 Gini.** The notebook recomputed a Gini from the raw 2018
  household-income values and got **0.149**; this repo's rank-based estimator
  gives **0.155** — the small difference is the estimator choice (the report
  also quotes the *average World Bank* Gini of ~0.39, which is a different,
  pre-computed column). Both the raw-income Gini and the World-Bank average are
  reported in `results.json`.
- **P2 Butter.** The SPSS value labels are `{1: "ja", 2: "nein"}` (1 = yes,
  2 = no), but the original notebook mapped them the other way
  (`{1: "no", 2: "yes"}`). This repo uses the **correct** mapping. The ANOVA
  F and p are unchanged (a within-group relabelling doesn't affect a
  two-level test), but the *yes/no means* are swapped.
- **P3 smoking risk ratio.** The notebook reported **0.52**, but it computed the
  *non-smoker / smoker* ratio. Smokers have a *higher* heart-attack rate
  (7.3% vs 3.1%), so the clinically meaningful smoker-vs-non-smoker risk ratio
  is its reciprocal, **≈ 2.35**. This repo reports the correct direction and
  keeps the notebook's 0.52 for comparison. (The treatment risk ratio, 0.42,
  was already in the correct protective direction in the notebook.)

## Reproducibility & limitations

- All three datasets are committed, so results are bit-for-bit reproducible
  with no network access.
- Project 1 is purely descriptive (correlations + a Gini); the "total score"
  and a couple of scatter plots from the notebook are omitted as they added no
  inferential content.
- Project 3's risk/odds-ratio CIs use the standard Wald (log-scale) method, as
  in the notebook.
- ANOVA/Tukey results are sensitive to the exact `statsmodels`/`scipy`
  versions; the values above were produced with the versions in `uv.lock`.

## Development

```bash
uv run ruff check .
uv run pytest -v
```

Tests run on the committed datasets (plus a few small synthetic frames for edge
cases), so they need no network and no download. CI runs lint and tests on each
push and pull request.

## Notes on the refactor

The original work was three notebooks with duplicated load/clean code and
hard-coded Windows paths. Each project is now a module of pure functions that
take a DataFrame and return plain (JSON-serialisable) dicts, so the analyses
are testable and the results are machine-readable. The SPSS categorical labels
(German) are mapped to English in one place in `intro_cs.data`.

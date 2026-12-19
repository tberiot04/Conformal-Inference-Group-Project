# Testing a regression coefficient under exchangeable errors: simulations

MATH 598 (McGill) group project. This repository contains the literature review and
simulation study: the report (`simulation_study.pdf`), the simulation code and the data
the code needs.

## The question

In `Y = X beta + Z b + eps`, with `X` a fixed `n x p` nuisance design (intercept included)
and errors that are only exchangeable, can `H0: b = 0` be tested with finite-sample size
control and non-trivial power once `p >= n/2`? The report compares four permutation tests:

| Test | Reference | Guarantee under H0 | Needs |
|---|---|---|---|
| FL | Freedman and Lane (1983) | none in finite samples | n - p - 1 >= 1 |
| CPT | Lei and Bickel (2021) | exact, size alpha | n >= 19p |
| RPT | Wen, Wang and Wang (2025) | size <= alpha | p < n/2 |
| PALMRT | Guan (2024) | size < 2 alpha | n > 2p for power |

## Files

| File | What it is |
|---|---|
| `simulation_study.pdf` | the report |
| `tests.py` | the four tests and the OLS t-test, vectorised over replications |
| `common.py` | seeds, error laws, power calibration, binomial size rule |
| `validate.py` | Simulation 1: each test rerun in a setting from its own paper |
| `benchmark.py` | Simulation 2: all tests on one design, p/n from 0.05 to 0.8 |
| `star.py` | Project STAR application (class level) |
| `unit_checks.py` | fast tests against slow literal implementations |
| `recheck.py` | the same comparison on the Simulation 2 designs |
| `make_tables.py` | writes the report's LaTeX tables and every number quoted in its text |
| `make_figures.py` | draws the report's summary figure |
| `star.csv` | Project STAR, from the R package mlmRev (dataset `star`) |
| `lb_published.csv` | published power values of Lei and Bickel (2021), from their repository |

## Reproducing the results

Python 3 with numpy, scipy, pandas and matplotlib (tested with Python 3.13, numpy 2.5,
scipy 1.18, pandas 3.0, matplotlib 3.11). Run the scripts from the repository folder. Results
are written to `results/`, and the report's tables and figure to `tex/`.

```
python validate.py lb        # Lei and Bickel setting (about 10 minutes)
python validate.py rpt       # Wen, Wang and Wang setting
python validate.py palmrt    # Guan setting
python benchmark.py run      # Simulation 2
python benchmark.py confirm  # reruns flagged cells with 20,000 replications
python star.py               # Project STAR (about 5 minutes)
python unit_checks.py
python recheck.py
python make_tables.py
python make_figures.py
```

Every random stream is seeded from the cell it belongs to, so the runs reproduce the
numbers in the report.

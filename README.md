# Proper-Score Observation-Driven Filters: Local Precision and Stationary Tracking Risk (replication)

Replication of Livieri & Palmari, *Proper-Score Observation-Driven Filters: Local Precision and Stationary Tracking Risk*, arXiv:2608.02828 (v5).

The repository implements the paper's population tracking-efficiency calculations (Table 3), its simulation studies
(excursion duration, finite-horizon gain comparison of Table 4, permanent break, jump contamination) and the empirical
fixed-fit studies of Appendix B (twelve equity indices, S&P 500 shock propagation, pre-event paths, Nile location filters),
together with the scoring-rule catalogue of Appendix S9 (Tables S1, S2, S4, Figure S1).
Findings, paper comparisons, deviations and missing items are in `results/RESULTS.md`.

## Layout

| Path | Content |
|---|---|
| `src/` | flat library modules: scores and drivers (`scores.py`), filters and fitting (`filters.py`, `empirical.py`, `location.py`), population constants (`population.py`), simulations (`simulation.py`), evaluation (`evaluation.py`), comparators (`comparators.py`), catalogue (`catalogue.py`), all parameters (`config.py`) |
| `data/data_loader.py` | market data (Yahoo Finance index quotes, FRED baht rate, Nile flows); QuantX Dataloader client for OHLCV bars |
| `exp/` | one script per experiment, `exp1` ... `exp10` |
| `tests/` | pytest suite |
| `results/` | aggregate tables (`.csv`), static figures (`.png`) and `RESULTS.md` |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # optional: the keys are only needed by the market_data tests and the Dataloader client
```

## Experiments

Run from the repository root; every command overwrites its files in `results/`.

| Command | Experiment | Paper |
|---|---|---|
| `python -m exp.exp1` | tracking efficiency, multipliers, target shifts | Table 3 |
| `python -m exp.exp2` | recovery time from a large upward error | Section 6.1 |
| `python -m exp.exp3` | finite-horizon gain comparison, Gaussian CRPS, t5 | Table 4 |
| `python -m exp.exp4 --workers 3` | twelve-market fixed-fit factorial (about 15 min) | Appendix B |
| `python -m exp.exp5` | single-observation shock on the S&P 500 | Figure B.2 |
| `python -m exp.exp6` | pre-event paths (baht float, 29 Sep 2008) | Figure B.4 |
| `python -m exp.exp7` | permanent variance break | Figure B.3 |
| `python -m exp.exp8` | jump contamination, frozen versus refitted (10 seeds) | Appendix B.5 |
| `python -m exp.exp9` | Nile location filters | Figure B.6 |
| `python -m exp.exp10` | scoring-rule catalogue | Tables S1, S2, S4, Figure S1 |

All experiments run at the paper's configuration; no scale was reduced. `./reproduce.sh` runs the tests and all experiments.

## Tests

```bash
python -m pytest -m "not market_data"   # unit tests on synthetic inputs
python -m pytest                        # also the market-data slice tests (need DATALOADER_API_KEY)
```

# Guide for coding agents

Replication of Livieri & Palmari, "Proper-Score Observation-Driven Filters: Local Precision and Stationary Tracking Risk" (arXiv:2608.02828).

## Layout
- `src/` flat modules (no subdirectories); `src/config.py` holds every parameter as a module-level variable with a unit/source comment.
- `data/data_loader.py` is the only place that loads market data (Yahoo Finance index quotes, FRED `DEXTHUS`, Nile flows, QuantX Dataloader client). Caches go to `/tmp/qca_cache`, never into the repository.
- `exp/exp1.py` ... `exp/exp10.py` experiment scripts calling `src/` functions; `tests/` all pytest files; `results/` aggregate `.csv` tables, static `.png` figures and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; API keys only in an uncommitted `.env` (see `.env.example`).
- Tests: `python -m pytest -m "not market_data"` (full suite: `python -m pytest`).
- Experiments: `python -m exp.expN` for N = 1..10 (`exp4 --workers 3`; `exp8` runs 10 seeds). All use the paper's full configuration; `./reproduce.sh` runs everything.
- A rerun overwrites the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must be checked against the new files and updated by hand.

## Conventions
- Parameters only in `src/config.py`; data only through `data/`.
- Never commit raw or market-derived time series (prices, returns, paths, signals) or `.html` files; `results/` holds only aggregate tables and static images.
- Unit tests use synthetic inputs; tests on market data are marked `market_data` and skipped without keys.

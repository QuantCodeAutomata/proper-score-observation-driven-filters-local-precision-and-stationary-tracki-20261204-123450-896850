#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
python -m pytest -m "not market_data" -q
for n in 1 2 3 5 6 7 8 9 10; do python -m exp.exp$n; done
python -m exp.exp4 --workers 3

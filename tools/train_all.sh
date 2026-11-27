#!/bin/sh
# Sequential training runs used in the report.
set -e
cd "$(dirname "$0")/.."  # repository root
for seed in 0 1 2; do
  for mode in bc_ppo ppo; do
    mkdir -p runs/${mode}_seed${seed}
    uv run python -u src/algorithms/train.py --mode $mode --seed $seed 2>&1 | grep -v '^Autoreset' > runs/${mode}_seed${seed}/train.log
  done
done

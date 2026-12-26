#!/bin/bash
# 补齐 1MB 口径：A1 冻结臂、A3 松档回放0.5
set -u
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p logs || exit 1
pids=()
python3 run.py --arm A1 --seed 20261202 --out out_v9_A1 > logs/v9_a1.log 2>&1 & pids+=($!)
python3 run.py --arm A3 --replay 0.5 --gate-worst 0.15 --gate-cum 0.30 --seed 20261202 --out out_v9_A3r050 > logs/v9_a3r050.log 2>&1 & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "v9 done fail=$fail"
exit "$fail"

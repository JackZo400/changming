#!/bin/bash
# 五组并行，每组单线程：A2′(回放0) + A2 rf0.2/0.5 各两个新种子
set -u
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p logs || exit 1
pids=()
run() {  # run <logname> <outdir> <args...>
  local log="$1"; shift
  local out="$1"; shift
  python3 run.py --out "$out" "$@" > "logs/$log" 2>&1 &
  pids+=($!)
}
run v8p.log            out_v8p            --arm A2p --replay 0
run s777_a2r020.log    out_s777_A2r020    --arm A2 --replay 0.2 --seed 777
run s1203_a2r020.log   out_s1203_A2r020   --arm A2 --replay 0.2 --seed 20261203
run s777_a2r050.log    out_s777_A2r050    --arm A2 --replay 0.5 --seed 777
run s1203_a2r050.log   out_s1203_A2r050   --arm A2 --replay 0.5 --seed 20261203
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all done fail=$fail"
exit "$fail"

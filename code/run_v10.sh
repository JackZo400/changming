#!/bin/bash
# 2026-12-02 21:26 三件事：A2' 补种子 / 登记档 3%-5% 重跑 / 写入推过 2500 看淘汰
set -u
cd "$(dirname "$0")" || exit 1
mkdir -p logs || exit 1
pids=()
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

run () { # name outdir args...
  local n="$1"; shift; local o="$1"; shift
  mkdir -p "$o" || exit 1
  python3 run.py --out "$o" "$@" > "logs/$n.log" 2>&1 &
  pids+=($!)
}

run s777_A2p    out_s777_A2p    --arm A2p --replay 0.0 --seed 777      --bytes 1000000
run s1203_A2p   out_s1203_A2p   --arm A2p --replay 0.0 --seed 20261203 --bytes 1000000
run t050_A3     out_t050_A3     --arm A3  --replay 0.5 --gate-worst 0.03 --gate-cum 0.05 --bytes 1000000
run t020_A3     out_t020_A3     --arm A3  --replay 0.2 --gate-worst 0.03 --gate-cum 0.05 --bytes 1000000
run evict_A2    out_evict_A2    --arm A2  --replay 0.5 --epochs 30      --bytes 1000000
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
echo "all done fail=$fail"
exit "$fail"

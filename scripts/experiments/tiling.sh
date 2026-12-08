#!/usr/bin/env bash
# tbl:tiling: full resolution with tiles vs downscaling to 1024, main model v2, polylines and level 1.
#   down : inference.resize_to=1024 (as elsewhere)      tl_x<k>[w]_down, _prim
#   tile : resize_to=0, tile=512 (full resolution)      tl_x<k>[w]_tile, _prim
# Parts (ONLY=...):
#   scaled   the v1 test drawings rendered 2x / 3x larger with their line widths (data/abc_ds_test_x{2,3}, made by
#            `techvec raster configs/dataprep/abc_ds_test_x{2,3}.yaml`; x1 = data/abc_ds_v2_test, the same rasters):
#            runs/tiling_x<k>.csv; peak GPU memory (nvidia-smi, every second) and wall time -> runs/tiling_resources.csv;
#            a first pass with 2 drawings per style times the x3 tiles
#   widths   geometry k x larger, line widths, dashes and blur kept in px (a larger sheet scanned with the same pen,
#            data/abc_ds_test_x{2,3}w): runs/tiling_x<k>w.csv, px of x1
#   memory   real GPU memory and time on real drawings, tiles vs downscaling (tiling_memory.py): runs/tiling_memory.csv
# Metrics: techvec eval geometry --detail. L = drawings per line style (default 10, i.e. 30 per scale).
# One GPU job at a time.
source "$(dirname "$0")/../_common.sh"
L=${L:-10}
RES=runs/tiling_resources.csv

one() {  # exp dataset limit [--set ...]
  local exp=$1 ds=$2 lim=$3; shift 3
  [ -d runs/$exp/svg ] && { echo "skip $exp"; return; }
  local mon=$(mktemp)
  ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $mon; sleep 1; done ) &
  local mpid=$! t0=$(date +%s)
  $TV run $LINES --data $ds --exp $exp --limit $lim $(models $V2) "$@" 2>&1 | grep -E "^\[|error" || true
  local t1=$(date +%s)
  kill $mpid 2>/dev/null; wait $mpid 2>/dev/null || true  # 143 after kill; set -e would stop the script
  echo "$exp,$lim,$((t1 - t0)),$(sort -n $mon | tail -1)" >> $RES
  rm -f $mon
  $TV fit $PRIM runs/$exp runs/${exp}_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1
}

prim() { [ -d runs/${1}_prim ] || $TV fit $PRIM runs/$1 runs/${1}_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1; }

if part scaled; then
  [ -f $RES ] || echo "exp,limit,seconds,peak_gpu_mb" > $RES
  echo "=== timing pass: x3, 2 drawings per style $(date)"
  one tl_probe_x3_down data/abc_ds_test_x3 2 --set inference.resize_to=1024
  one tl_probe_x3_tile data/abc_ds_test_x3 2 --set inference.resize_to=0 --set inference.tile=512
  tail -2 $RES

  echo "=== x1 reference (same rasters, no resize needed) $(date)"
  one tl_x1 data/abc_ds_v2_test $L --set inference.resize_to=1024
  for k in 3 2; do
    echo "=== x$k $(date)"
    one tl_x${k}_down data/abc_ds_test_x$k $L --set inference.resize_to=1024
    one tl_x${k}_tile data/abc_ds_test_x$k $L --set inference.resize_to=0 --set inference.tile=512
    $TV eval geometry --gt data/abc_ds_test_x$k --detail --out runs/tiling_x$k.csv \
      --runs runs/tl_x${k}_down runs/tl_x${k}_down_prim runs/tl_x${k}_tile runs/tl_x${k}_tile_prim 2>&1 | tail -6
  done
  $TV eval geometry --gt data/abc_ds_v2_test --detail --out runs/tiling_x1.csv --runs runs/tl_x1 runs/tl_x1_prim 2>&1 | tail -3
  cat $RES
fi

if part widths; then
  for k in 2 3; do
    echo "=== x${k}w $(date)"
    for v in "down --set inference.resize_to=1024" "tile --set inference.resize_to=0 --set inference.tile=512"; do
      x=tl_x${k}w_${v%% *}
      [ -d runs/$x/svg ] || $TV run $LINES --data data/abc_ds_test_x${k}w --exp $x --limit $L $(models $V2) ${v#* } 2>&1 \
        | grep -E "^\[|rror" || true
      prim $x
    done
    $TV eval geometry --gt data/abc_ds_test_x${k}w --detail --out runs/tiling_x${k}w.csv \
      --runs runs/tl_x${k}w_down runs/tl_x${k}w_down_prim runs/tl_x${k}w_tile runs/tl_x${k}w_tile_prim 2>&1 | tail -6
  done
fi

if part memory; then
  echo "=== GPU memory $(date)"
  uv run python scripts/experiments/tiling_memory.py
fi
echo "=== all done $(date)"

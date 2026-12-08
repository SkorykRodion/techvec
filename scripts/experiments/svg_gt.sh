#!/usr/bin/env bash
# Every method on the Wikimedia SVG set (data/svg_gt_{clean,scan}, scripts/datasets/svg_gt_build.py), 20 drawings each.
#   sg_<kind>_{skeleton,potrace}_thr{45,75}    classical tracers
#   sg_<kind>_{base,v2,text}, _prim            polylines (upstream DeepSketch light, v2, v3_text with text: none), level 1
#   sg_<kind>_l2_a                             level 2 A of v2
#   sg_<kind>_lt_{l1,a}                        v2 with line types (techvec vectorize), level 1 and level 2 A
# -> runs/svg_gt_<kind>.csv, runs/svg_gt_lt_<kind>.csv (techvec eval geometry --mask) and their _topology.csv: the
# Wikimedia tables of the thesis. One GPU job at a time.
source "$(dirname "$0")/../_common.sh"
for k in clean scan; do
  DS=data/svg_gt_$k
  for thr in 45 75; do
    if [ ! -d runs/sg_${k}_skeleton_thr$thr ]; then
      tmp=runs/_sg_tmp; rm -rf $tmp
      $TV baselines configs/baselines.yaml $DS/png/1 $tmp --variant 1 --set thr=0.$thr 2>&1 | grep -E "images in|ERROR"
      for m in skeleton potrace; do mv $tmp/$m runs/sg_${k}_${m}_thr$thr; done; rm -rf $tmp
    fi
  done
  for e in base:$BASE v2:$V2 text:$TX; do
    x=sg_${k}_${e%%:*}
    echo "=== $x $(date)"
    [ -d runs/$x/svg ] || $TV run $LINES --data $DS --exp $x --variants 1 --set inference.udf=${e#*:} --set inference.ndc=$NDC 2>&1 | grep -E "^\[|rror" || true
    [ -d runs/${x}_prim ] || $TV fit $PRIM runs/$x runs/${x}_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1
  done
  echo "=== level 2 $k $(date)"
  [ -d runs/sg_${k}_l2_a ] || $TV level2 $PRIM --images runs/sg_${k}_v2/input --exp sg_${k}_l2 --methods a $(models $V2) 2>&1 | grep -E "^\[|rror|->" || true
  R="runs/sg_${k}_potrace_thr45 runs/sg_${k}_potrace_thr75 runs/sg_${k}_skeleton_thr45 runs/sg_${k}_skeleton_thr75"
  for x in base base_prim v2 v2_prim l2_a text text_prim; do R="$R runs/sg_${k}_$x"; done
  $TV eval geometry --gt $DS --mask --runs $R --out runs/svg_gt_$k.csv 2>&1 | tail -14
  $TV eval topology --gt $DS --mask --self --runs $R --out runs/svg_gt_${k}_topology.csv 2>&1 | tail -14
  echo "=== line types $k $(date)"
  for e in l1 a; do
    x=sg_${k}_lt_$e; r=""; [ $e = a ] && r="--set level2={}"
    # networks without tiles, as in the other rows
    [ -d runs/$x/svg/1 ] || $TV vectorize $PRIM $DS/png/1 runs/$x/svg/1 $(models $V2) \
      --set linetypes=true --set inference.tile=0 $r 2>&1 | grep -E "rror|Traceback" || true
  done
  R="runs/sg_${k}_v2_prim runs/sg_${k}_lt_l1 runs/sg_${k}_l2_a runs/sg_${k}_lt_a"
  $TV eval geometry --gt $DS --mask --runs $R --out runs/svg_gt_lt_$k.csv 2>&1 | tail -6
  $TV eval topology --gt $DS --mask --self --runs $R --out runs/svg_gt_lt_${k}_topology.csv 2>&1 | tail -6
  for x in base v2 text l2_a lt_l1 lt_a; do echo "$x: $(ls runs/sg_${k}_$x/svg/1/*.svg 2>/dev/null | wc -l) of 20"; done
done
echo "=== all done $(date)"

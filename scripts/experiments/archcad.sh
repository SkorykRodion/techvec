#!/usr/bin/env bash
# Methods on the ArchCAD fragments (data/archcad_{clean,thick}, scripts/datasets/archcad_build.py): tbl:archcad.
#   scripts/experiments/archcad.sh            all 150:  runs/ac_<kind>_*
#   PILOT=10 scripts/experiments/archcad.sh   the first 10 by name (data/archcad_<kind>_p10, made here): runs/ac10_<kind>_*
#   KINDS="clean" ...                  one raster kind;  L2_thick=50: level 2 on the first 50 of thick (0 = all, -1 = none)
# skeleton / potrace (thr 0.45, 0.75), DeepSketch light (base), v2: polylines and level 1 (_prim), level 2 A of v2.
# -> runs/archcad[10]_<kind>.csv, _topology.csv.  One GPU job at a time.
source "$(dirname "$0")/../_common.sh"
N=${PILOT:-}; L2_clean=${L2_clean:-0}; L2_thick=${L2_thick:-50}
for k in ${KINDS:-clean thick}; do
  DS=data/archcad_$k; A=ac${N}_$k
  if [ -n "$N" ]; then
    SRC=$DS; DS=${SRC}_p$N
    if [ ! -d $DS ]; then
      mkdir -p $DS/png/1 $DS/svg $DS/labels
      for n in $(ls $SRC/svg | head -$N | sed 's/.svg$//'); do
        cp $SRC/png/1/$n.png $DS/png/1/; cp $SRC/svg/$n.svg $DS/svg/; cp $SRC/labels/$n.json $DS/labels/
      done
    fi
  fi
  R=""
  for thr in 45 75; do
    if [ ! -d runs/${A}_skeleton_thr$thr ]; then
      tmp=runs/_ac_tmp; rm -rf $tmp
      $TV baselines configs/baselines.yaml $DS/png/1 $tmp --variant 1 --set thr=0.$thr 2>&1 | grep -E "images in|ERROR" || true
      for m in skeleton potrace; do mv $tmp/$m runs/${A}_${m}_thr$thr; done; rm -rf $tmp
    fi
    R="$R runs/${A}_potrace_thr$thr runs/${A}_skeleton_thr$thr"
  done
  for e in base:$BASE v2:$V2; do
    x=${A}_${e%%:*}
    echo "=== $x $(date)"
    [ -d runs/$x/svg ] || $TV run $LINES --data $DS --exp $x --variants 1 --set inference.udf=${e#*:} --set inference.ndc=$NDC 2>&1 | grep -E "^\[|rror" || true
    [ -d runs/${x}_prim ] || $TV fit $PRIM runs/$x runs/${x}_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1
    R="$R runs/$x runs/${x}_prim"
  done
  l2=L2_$k
  if [ "${!l2}" -ge 0 ]; then
    echo "=== level 2 $k $(date)"
    [ -d runs/${A}_l2_a ] || $TV level2 $PRIM --images runs/${A}_v2/input --exp ${A}_l2 --methods a --workers 4 --limit ${!l2} \
      $(models $V2) 2>&1 | grep -E "prims|rror|->" | tail -5 || true
  fi
  C=runs/archcad${N}_$k
  if [ "${!l2}" -eq 0 ]; then R="$R runs/${A}_l2_a"
  elif [ "${!l2}" -gt 0 ]; then                             # the images of level 2 only, every method
    $TV eval geometry --gt $DS --detail --runs $R runs/${A}_l2_a --out ${C}_l2.csv 2>&1 | tail -14
    $TV eval topology --gt $DS --self --runs runs/${A}_v2 runs/${A}_v2_prim runs/${A}_l2_a --limit ${!l2} --out ${C}_l2_topology.csv 2>&1 | tail -6
  fi
  $TV eval geometry --gt $DS --detail --runs $R --out $C.csv 2>&1 | tail -14
  $TV eval topology --gt $DS --self --runs $R --out ${C}_topology.csv 2>&1 | tail -14
  for x in $R; do echo "$x: $(ls $x/svg/1/*.svg 2>/dev/null | wc -l) of $(ls $DS/png/1 | wc -l)"; done
done
echo "=== all done $(date)"

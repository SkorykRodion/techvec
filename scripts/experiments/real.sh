#!/usr/bin/env bash
# Every method on the real drawings of the thesis (data/real_thesis, 17 drawings, long side <= 1024): tbl:real-segments
# and the panels of fig:real-* (scripts/tables/thesis_tables.sh real_compare_*, scripts/tables/thesis_figures.sh).
#   rt_base / rt_ft / rt_v2 / rt_text      polylines: upstream DeepSketch light, abc_full (stage 1), v2 (main), v3_text
#                                          ("text mode" = v3_text draws the field, text: none, as in real_v3*)
#   rt_*_prim                              level 1
#   rt_v2_lt_l1, rt_text_lt_l1, rt_v2_lt_a vectorize with line types: level 1, level 2 (A; BASA-58 takes about 2 h)
#   rt_{skeleton,potrace}_thr{45,75}       classical tracers on the input shrunk to 1024
#   rt_full_*                              Dessin_de_definition: full resolution with tiles, level 1
# Parts (ONLY=...): poly (tracers, polylines, level 1), lt_l1, full, lt_a (level 2; slow).
# GPU memory of tiles vs downscaling on these drawings: scripts/experiments/tiling.sh memory. One GPU job at a time.
source "$(dirname "$0")/../_common.sh"
IN=data/real_thesis

poly() {  # exp model
  if [ ! -d runs/$1/svg ]; then
    $TV run $LINES --data $IN --exp $1 $(models $2) 2>&1 | grep -E "^\[|rror" || true
  fi
  [ -d runs/$1_prim ] || $TV fit $PRIM runs/$1 runs/$1_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1
}
vect() {  # exp model input extra...
  local exp=$1 m=$2 in=$3; shift 3
  [ -f runs/$exp/DONE ] && { echo "skip $exp"; return; }
  mkdir -p runs/$exp/svg/real
  $TV vectorize $PRIM $in runs/$exp/svg/real --set inference.udf=$m --set inference.ndc=$NDC --set linetypes=true --set outputs.lines=true "$@" 2>&1 | grep -E "primitives|rror|Traceback" || true
  local want=1; [ -d "$in" ] && want=$(ls $in | grep -vc "\.csv$")
  local got=0 f b
  for f in runs/$exp/svg/real/*_lines.svg; do  # a drawing = <name>.svg + <name>_lines.svg (a name may itself end in _lines)
    b=${f%_lines.svg}; [ -s "$f" ] && [ -s "$b.svg" ] && got=$((got + 1))
  done
  echo "$exp: $got of $want SVG"; [ "$got" = "$want" ] && touch runs/$exp/DONE || echo "INCOMPLETE $exp"
}

if part poly; then
  echo "=== classical tracers $(date)"
  for thr in 45 75; do
    if [ ! -d runs/rt_skeleton_thr$thr ]; then
      tmp=runs/_rt_tmp; rm -rf $tmp
      $TV baselines configs/baselines.yaml $IN $tmp --variant real --set thr=0.$thr --set resize_to=1024 2>&1 | grep -E "images in|ERROR"
      for m in skeleton potrace; do mv $tmp/$m runs/rt_${m}_thr$thr; done; rm -rf $tmp
    fi
  done
  for e in base:$BASE ft:$FT v2:$V2 text:$TX; do echo "=== rt_${e%%:*} $(date)"; poly rt_${e%%:*} ${e#*:}; done
fi
if part lt_l1; then
  echo "=== line types, level 1 $(date)"
  vect rt_v2_lt_l1 $V2 $IN
  vect rt_text_lt_l1 $TX $IN
fi
if part full; then
  echo "=== full resolution with tiles $(date)"
  for n in Dessin_de_definition.png:dessin BASA-157K-1-901-57-Drawing_of_tunnel,_Septemvri-Dobrinishte_railway_station.JPG:basa57 \
           BASA-157K-1-901-58-Drawing_of_tunnel,_Septemvri-Dobrinishte_railway_station.JPG:basa58; do
    vect rt_full_${n##*:} $V2 "$IN/${n%:*}" --set inference.resize_to=0 --set inference.tile=512
  done
fi
if part lt_a; then
  echo "=== level 2 $(date)"
  vect rt_v2_lt_a $V2 $IN --set level2={}
fi
echo "=== all done $(date)"

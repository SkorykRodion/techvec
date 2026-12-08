#!/usr/bin/env bash
# The synthetic test sets: our method by stages, the stage-3 models, text masking, the other methods, the whole test
# part. Tables: scripts/tables/thesis_tables.sh. Parts, in order (ONLY=ours,methods runs only those):
#   ours      stages 1 polylines, 2 level 1 and its ablations, stroke seeds, 3 level 2 (l1 / a / b0 / b), 4 its
#             moves, 5 / 6 line types with level 1 / level 2 A:
#             runs <prefix>base_seed*, abl_*, l2full_*, l2no_*, lt_* for five sets of model and test set (below);
#             tbl:synth-results, tbl:ablation-l1, tbl:level2, tbl:timing, tbl:linetypes and the stroke seed table
#   lambda    level 2 over the primitive cost lambda (10 drawings per style): l2sweep_*, fig:lambda-sweep
#   timing    level 2 in one process (--workers 0, as vectorize and the service) on the median and p95 drawings of
#             each method's l2full run: timing1p_*, v3on3_timing1p_*, tbl:timing (needs the ours runs)
#   stage3    level 1 of every stage-3 model on both test sets (v1t_* / v3t_*): tbl:v3-results; text modes on the
#             v3 test (v3t_*_heur / _head / _himg): tbl:text-masking
#   text      text detection of the text head against the labels (runs/text_eval_*.csv, inputs of v3t_old from
#             stage3): tbl:text-detection
#   methods   skeleton (THR=0.75), potrace, upstream DeepSketch light / full and our level 1 on them:
#             tbl:methods-compare, tbl:detail-recall, tbl:topology
#   full      the main methods on the whole test part, one style per set: tbl:full-test
# Test sets: v1 = data/abc_ds_test (fixed set), v3 = data/abc_ds_v3_test (with text); 50 drawings per line style.
# Runs that exist are skipped. One GPU job at a time.
source "$(dirname "$0")/../_common.sh"
V1T=data/abc_ds_test
V3T=data/abc_ds_v3_test
WORKERS=${WORKERS:-4}      # CPU processes of level 2 (techvec level2 --workers)
fit() { [ -d runs/$2 ] || $TV fit $PRIM runs/$1 runs/$2 --workers 4 "${@:3}" 2>&1 | grep -v "it/s\]" | tail -1; }
# STAGES of a set, and of every set ONLY_STAGES (e.g. ONLY_STAGES=2,5 for the fast CPU / level-1 runs first)
has_stage() { [[ ",$STAGES," == *",$1,"* && ",${ONLY_STAGES:-$1}," == *",$1,"* ]]; }

# our method, stages 1-6, model $1 on test set $2, run names with prefix $3
ours() {
  local M=$1 DS=$2 X=$3 STAGES=$4 SEEDS=${5:-0}
  local B=runs/${X}base_seed0
  echo "=== ours: model $M, test set $DS, prefix '$X', stages $STAGES $(date)"
  if has_stage 1; then      # polylines (networks + stroke grouping); seeds 1, 2: start points of the grouping
    for seed in $SEEDS; do
      [ -d runs/${X}base_seed$seed/svg ] || $TV run $LINES --data $DS --exp ${X}base_seed$seed --limit 50 $(models $M) \
        --set inference.stroke_seed=$seed
    done
  fi
  if has_stage 2; then      # level 1 and its ablations (fitting only, CPU)
    fit ${X}base_seed0 ${X}abl_full
    fit ${X}base_seed0 ${X}abl_nobic --set fit.select=simplest
    fit ${X}base_seed0 ${X}abl_norelax --set fit.relax=0
    fit ${X}base_seed0 ${X}abl_nodouble --set fit.double=false
    fit ${X}base_seed0 ${X}abl_nomerge --set fit.merge=false
    fit ${X}base_seed0 ${X}abl_nosnap --set fit.snap_deg=0
    fit ${X}base_seed0 ${X}abl_tol0.75 --set fit.tol=0.75
    fit ${X}base_seed0 ${X}abl_tol2 --set fit.tol=2.0
    for seed in $SEEDS; do [ $seed = 0 ] || fit ${X}base_seed$seed ${X}abl_seed$seed; done
  fi
  if has_stage 3; then      # level 2 on the whole test set, the methods whose run is missing
    local todo="" m
    for m in ${L2:-l1 a b0 b}; do [ -d runs/${X}l2full_$m/svg ] || todo="$todo,$m"; done
    [ -z "$todo" ] || $TV level2 $PRIM --images $B/input --exp ${X}l2full --limit 50 --methods ${todo#,} \
      --workers $WORKERS $(models $M)
  fi
  if has_stage 4; then      # level 2 without each move (variant A, 10 drawings per style)
    local ALL="join,add,delete,collapse,merge,simplify" mv rest
    [ -d runs/${X}l2moves_all_a ] || $TV level2 $PRIM --images $B/input --exp ${X}l2moves_all --limit 10 --methods a \
      --workers $WORKERS $(models $M)
    for mv in join add delete collapse merge simplify; do
      rest=$(echo "$ALL" | tr ',' '\n' | grep -vx "$mv" | paste -sd,)
      [ -d runs/${X}l2no_${mv}_a ] || $TV level2 $PRIM --images $B/input --exp ${X}l2no_$mv --limit 10 --methods a \
        --workers $WORKERS --set level2={} --set "level2.moves=$rest" $(models $M)
    done
    [ -d runs/${X}l2no_moves_a ] || $TV level2 $PRIM --images $B/input --exp ${X}l2no_moves --limit 10 --methods l1,a \
      --workers $WORKERS --set level2={} --set level2.moves='""' $(models $M)
  fi
  local b
  if has_stage 5; then      # line types end to end, level 1
    for b in 1 2 3; do
      [ -d runs/${X}lt_l1/svg/$b ] || $TV vectorize $PRIM $B/input/$b runs/${X}lt_l1/svg/$b --set linetypes=true $(models $M)
    done
  fi
  if has_stage 6; then      # line types end to end, level 2 A
    for b in 1 2 3; do
      [ -d runs/${X}lt_a/svg/$b ] || $TV vectorize $PRIM $B/input/$b runs/${X}lt_a/svg/$b --set linetypes=true \
        --set level2={} $(models $M)
    done
  fi
}

if part ours; then
  # line type thresholds: on the training labels, independent of the model
  [ -f runs/linetypes_tune.csv ] || $TV linetypes --gt data/abc_ds_v2 --tune --limit 300 --out runs/linetypes_tune.csv
  ours $V2 $V1T ""      1,2,3,4,5,6 "0 1 2"     # the main model on the fixed set: every table
  ours $FT $V1T ft_     1,2                   # stage 1 (tbl:synth-results)
  L2="l1 a" ours $V2 $V3T v2on3_  1,2,3          # the main model on the set with text (level 2: l1, a)
  ours $TX $V1T v3_     1,2,3,4,5,6 "0 1 2"     # the text model
  ours $TX $V3T v3on3_  1,2,3
fi

if part lambda; then
  echo "=== lambda sweep $(date)"
  [ -d runs/l2sweep_b_lam64 ] || $TV level2 $PRIM --images runs/base_seed0/input --exp l2sweep --limit 10 \
    --lams 0.5,1,2,4,8,16,64 --workers $WORKERS $(models $V2)
fi

if part timing; then
  # the ours runs (WORKERS processes) give the same SVG, but a drawing's seconds grow with the CPU load
  echo "=== timing in one process $(date)"
  for t in "":$V2 v3on3_:$TX; do
    X=${t%%:*} M=${t#*:}
    [ -d runs/${X}timing1p_b/stats ] && continue
    tmp=runs/_timing_tmp; rm -rf $tmp
    uv run python scripts/tables/timing_single.py pick runs/${X}l2full --images runs/${X}base_seed0/input --out $tmp
    $TV level2 $PRIM --images $tmp --exp ${X}timing1p --workers 0 $(models $M)
    rm -rf $tmp
  done
fi

if part stage3; then
  latest() { ls -d models/*-"$1" | tail -1; }
  poly_prim() {  # exp test-set S1 S2 [--set ...]: polylines and level 1
    local exp=$1 ds=$2 m1=$3 m2=$4; shift 4
    [ -d runs/$exp/svg ] || $TV run $LINES --data $ds --exp $exp --limit 50 --set inference.udf=$m1 \
      --set inference.ndc=$m2 "$@" 2>&1 | grep -E "^\[|rror" || true
    fit $exp ${exp}_prim
  }
  echo "=== stage-3 models $(date)"
  for m in text:v3_text jitter:v3_text_jitter nohead:v3_nohead nocrop:v3_text_nocrop headcrop:v3_text_headcrop; do
    U=$(latest ${m#*:})/best_val_udf.pth
    poly_prim v1t_${m%%:*} $V1T $U $NDC
    poly_prim v3t_${m%%:*} $V3T $U $NDC
  done
  S2=$(latest ndc_v3)/best_val_ndc.pth; S2E=$(latest ndc_v3_edges)/best_val_ndc.pth
  poly_prim v1t_text_ndc $V1T $TX $S2
  poly_prim v3t_text_ndc $V3T $TX $S2
  poly_prim v1t_text_ndce $V1T $TX $S2E
  poly_prim v3t_text_ndce $V3T $TX $S2E
  echo "=== text modes on the set with text $(date)"
  poly_prim v3t_old $V3T $V2 $NDC
  poly_prim v3t_old_heur $V3T $V2 $NDC --set inference.text=heuristic
  poly_prim v3t_text_heur $V3T $TX $NDC --set inference.text=heuristic
  poly_prim v3t_text_head $V3T $TX $NDC --set inference.text=head
  poly_prim v3t_text_himg $V3T $TX $NDC --set inference.text=head_image
  poly_prim v3t_text_head_ndc $V3T $TX $S2 --set inference.text=head
  poly_prim v3t_text_himg_ndce $V3T $TX $S2E --set inference.text=head_image
fi

if part text; then
  echo "=== text detection $(date)"
  for m in text text_jitter text_nocrop text_headcrop; do
    U=$(ls -d models/*-v3_$m | tail -1)/best_val_udf.pth; m=${m#text_}
    [ -f runs/text_eval_$m.csv ] || $TV text-eval --gt $V3T --images runs/v3t_old/input --udf $U --limit 50 \
      --out runs/text_eval_$m.csv
  done
fi

if part methods; then
  THR=${THR:-0.75}
  for t in v1t v3t; do
    if [ $t = v1t ]; then DS=$V1T; IN=runs/v3_base_seed0/input; else DS=$V3T; IN=runs/v3on3_base_seed0/input; fi
    echo "=== $t: classical tracers $(date)"
    for m in skeleton potrace; do
      [ -d runs/cmp_${t}_$m/svg ] && continue
      tmp=runs/_cmp_tmp; rm -rf $tmp
      for b in 1 2 3; do
        $TV baselines configs/baselines.yaml $IN/$b $tmp --variant $b --set thr=$THR \
          --set $([ $m = potrace ] && echo skeleton || echo potrace)=null 2>&1 | grep -E "images in|ERROR" || true
      done
      mv $tmp/$m runs/cmp_${t}_$m; rm -rf $tmp
    done
    echo "=== $t: upstream DeepSketch $(date)"
    for w in light full; do
      e=cmp_${t}_deepsketch_$w
      [ -d runs/$e/svg ] || $TV run $LINES --data $DS --exp $e --limit 50 --set inference.udf=weights/deepsketch/udf_$w.pth \
        --set inference.ndc=weights/deepsketch/ndc_$w.pth 2>&1 | grep -E "^\[|rror" || true
      fit $e ${e}_prim
    done
  done
fi

if part full; then
  for t in v1:3:$V1T v3:1:$V3T; do
    IFS=: read -r s b DS <<< "$t"
    for e in v2:$V2 base:$BASE; do
      x=full_${s}_${e%%:*}
      echo "=== $x $(date)"
      [ -d runs/$x/svg ] || $TV run $LINES --data $DS --exp $x --variants $b $(models ${e#*:}) 2>&1 | grep -E "^\[|rror" || true
      fit $x ${x}_prim
    done
    if [ ! -d runs/full_${s}_skeleton ]; then
      tmp=runs/_full_tmp; rm -rf $tmp
      $TV baselines configs/baselines.yaml runs/full_${s}_v2/input/$b $tmp --variant $b --set potrace=null --set thr=0.75 \
        2>&1 | grep -E "ERROR|rror" || true
      mv $tmp/skeleton runs/full_${s}_skeleton; rm -rf $tmp
    fi
    echo "=== level 2 $s $(date)"
    [ -d runs/full_${s}_l2_a/stats ] || $TV level2 $PRIM --images runs/full_${s}_v2/input --exp full_${s}_l2 --methods a \
      --workers 4 $(models $V2) 2>&1 | grep -E "rror|->" || true
  done
fi
echo "=== all done $(date)"

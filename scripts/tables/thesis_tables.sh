#!/usr/bin/env bash
# Every table and figure of report_assets/ from runs/ and models/; the runs: scripts/experiments/*.sh, scripts/train.sh.
#   scripts/tables/thesis_tables.sh                 everything
#   ONLY=eval_summary_v2,timing scripts/tables/thesis_tables.sh
# A step whose runs are missing is skipped and keeps its previous output.
source "$(dirname "$0")/../_common.sh"
OUT=report_assets
mkdir -p $OUT
only() { [[ -z "${ONLY:-}" || ",$ONLY," == *",$1,"* ]]; }
have() { local r; for r in "$@"; do [[ -e runs/$r ]] || { echo "   skipped, missing runs/$r"; return 1; }; done; }

# metrics against the labels (CD, HD95, P/R/F@1,2, seg_ratio) -> $OUT/<name>.csv; EXTRA=--detail: small details
table() {   # name gt run...
  local name=$1 gt=$2; shift 2
  only $name || return 0; echo "== $name"; have "$@" || return 0
  $TV eval geometry --gt $gt --runs "${@/#/runs/}" --out $OUT/$name.csv ${EXTRA:-}
}
# connected junctions and false free ends (with the labels' own SVG as the ceiling)
topology() {
  local name=$1 gt=$2; shift 2
  only $name || return 0; echo "== $name"; have "$@" || return 0
  $TV eval topology --gt $gt --self --runs "${@/#/runs/}" --out $OUT/$name.csv
}
# side-by-side panels of the real drawings -> $OUT/<dir>/*.png, counts per drawing -> $OUT/<stats>
panels() {  # name dir stats run...
  local name=$1 dir=$2 stats=$3; shift 3
  only $name || return 0; echo "== $name"; have "$@" || return 0
  local tmp; tmp=$(mktemp -d)
  $TV compare --runs "${@/#/runs/}" --out $tmp --brush real
  mkdir -p $OUT/$dir && cp $tmp/*.png $OUT/$dir/ && cp $tmp/stats.csv $OUT/$stats && rm -rf $tmp
}
# seconds per stage and drawing (runs of techvec level2)
timing() {
  local name=$1; shift
  only $name || return 0; echo "== $name"; have "$@" || return 0
  uv run python scripts/tables/timing_table.py "${@/#/runs/}" --out $OUT/$name.csv
}
# line types end to end (runs of vectorize with linetypes) or, without runs, on the labels' geometry
linetypes() {
  local name=$1 gt=$2; shift 2
  only $name || return 0; echo "== $name"; have "$@" || return 0
  if (($#)); then $TV linetypes --gt $gt --out $OUT/$name.csv --runs "${@/#/runs/}"
  else $TV linetypes --gt $gt --out $OUT/$name.csv; fi
}

# ---- models of stages 1 and 2 (scripts/experiments/synthetic.sh ours, real.sh; scripts/train.sh) ----
table eval_summary_v2 data/abc_ds_test cmp_v1t_deepsketch_light ft_base_seed0 ft_abl_full base_seed0 abl_full
panels real_compare_v2 real stats.csv rt_base rt_ft rt_v2 rt_v2_prim
panels real_compare_methods real_methods stats_methods.csv \
  rt_potrace_thr75 rt_skeleton_thr75 rt_base rt_v2 rt_v2_prim rt_v2_lt_l1 rt_v2_lt_a
if only fit_stats; then    # primitive counts per drawing
  echo "== fit_stats"
  for r in ft_abl_full abl_full rt_ft_prim rt_v2_prim rt_text_prim; do cp runs/$r/fit_stats.csv $OUT/fit_stats_$r.csv; done
fi
if only training_curves; then   # per-epoch losses of the October runs; validation sets differ between v1 and v2
  echo "== training_curves"
  mkdir -p $OUT/train
  for m in models/D2026-10-1*/; do [[ -f $m/metrics.csv ]] && cp $m/metrics.csv $OUT/train/$(basename $m).csv; done
  uv run python scripts/tables/plot_training_curves.py models/D2026-10-11T11-07-39-abc_full models/D2026-10-12T16-30-22-abc_v2 \
    models/D2026-10-12T17-15-37-abc_v2_resume --out $OUT/training_curves.png
fi
if only level2_lambda_sweep; then   # level 2: accuracy vs number of primitives over lambda (scripts/tables/plot_lambda_sweep.py)
  echo "== level2_lambda_sweep"
  LAMS=(0.5 1 2 4 8 16 64)
  runs=(runs/l2sweep_l1 runs/l2sweep_b0)
  for m in a b; do for l in "${LAMS[@]}"; do runs+=(runs/l2sweep_${m}_lam$l); done; done
  $TV eval geometry --gt data/abc_ds_test --runs "${runs[@]}" --out $OUT/level2_lambda_sweep.csv
  uv run python scripts/tables/plot_lambda_sweep.py $OUT/level2_lambda_sweep.csv --exp l2sweep --lams "$(IFS=,; echo "${LAMS[*]}")" \
    --out $OUT/level2_lambda_sweep.png
fi

# ---- ablations with the current code (scripts/experiments/synthetic.sh ours), main model v2 ----
table ablation_level1 data/abc_ds_test base_seed0 abl_full abl_nobic abl_norelax abl_nodouble abl_nomerge abl_nosnap \
  abl_tol0.75 abl_tol2
table ablation_stroke_seed data/abc_ds_test base_seed0 base_seed1 base_seed2 abl_full abl_seed1 abl_seed2
table level2_full data/abc_ds_test l2full_l1 l2full_a l2full_b0 l2full_b
table ablation_level2_moves data/abc_ds_test l2no_moves_l1 l2moves_all_a l2no_moves_a l2no_join_a l2no_add_a \
  l2no_delete_a l2no_collapse_a l2no_merge_a l2no_simplify_a
timing timing l2full_l1 l2full_a l2full_b0 l2full_b
# thresholds: the best of runs/linetypes_tune.csv (chosen on the training labels)
linetypes linetypes_oracle data/abc_ds_v2_test
linetypes linetypes_end_to_end data/abc_ds_test lt_l1 lt_a
if only training_heads_v2; then
  echo "== training_heads_v2"
  uv run python scripts/tables/plot_training_curves.py models/D2026-10-11T11-07-39-abc_full \
    models/D2026-10-12T17-15-37-abc_v2_resume --heads --out $OUT/training_heads_v2.png
fi
if only training_heads_v3; then   # validation on a training hold-out
  echo "== training_heads_v3"
  uv run python scripts/tables/plot_training_curves.py models/*-v3_text models/*-v3_text_jitter models/*-v3_nohead \
    --heads --out $OUT/training_heads_v3.png
fi

# ---- the same with the text model (v3_: on the v1 test set, v3on3_: on the v3 test set; real drawings: real.sh) ----
table eval_summary_v3_v1test data/abc_ds_test base_seed0 abl_full v3_base_seed0 v3_abl_full
table eval_summary_v3_v3test data/abc_ds_v3_test v2on3_base_seed0 v2on3_abl_full v3on3_base_seed0 v3on3_abl_full
table ablation_level1_v3 data/abc_ds_test v3_base_seed0 v3_abl_full v3_abl_nobic v3_abl_norelax v3_abl_nodouble \
  v3_abl_nomerge v3_abl_nosnap v3_abl_tol0.75 v3_abl_tol2
table ablation_level1_v3on3 data/abc_ds_v3_test v3on3_base_seed0 v3on3_abl_full v3on3_abl_nobic v3on3_abl_norelax \
  v3on3_abl_nodouble v3on3_abl_nomerge v3on3_abl_nosnap v3on3_abl_tol0.75 v3on3_abl_tol2
table ablation_stroke_seed_v3 data/abc_ds_test v3_base_seed0 v3_base_seed1 v3_base_seed2 v3_abl_full v3_abl_seed1 \
  v3_abl_seed2
table level2_full_v3 data/abc_ds_test v3_l2full_l1 v3_l2full_a v3_l2full_b0 v3_l2full_b
table level2_full_v3on3 data/abc_ds_v3_test v3on3_l2full_l1 v3on3_l2full_a v3on3_l2full_b0 v3on3_l2full_b
table ablation_level2_moves_v3 data/abc_ds_test v3_l2no_moves_l1 v3_l2moves_all_a v3_l2no_moves_a v3_l2no_join_a \
  v3_l2no_add_a v3_l2no_delete_a v3_l2no_collapse_a v3_l2no_merge_a v3_l2no_simplify_a
if only timing_single; then   # tbl:timing: one process, median / p95 drawings (synthetic.sh timing)
  echo "== timing_single"
  for X in "" v3on3_; do
    have ${X}timing1p_b && uv run python scripts/tables/timing_single.py table runs/${X}l2full runs/${X}timing1p \
      --out $OUT/${X}timing_single.csv
  done
fi
timing timing_v3 v3_l2full_l1 v3_l2full_a v3_l2full_b0 v3_l2full_b
timing timing_v3on3 v3on3_l2full_l1 v3on3_l2full_a v3on3_l2full_b0 v3on3_l2full_b
linetypes linetypes_end_to_end_v3 data/abc_ds_test v3_lt_l1 v3_lt_a
panels real_compare_v3 real_v3 stats_v3.csv rt_v2 rt_v2_prim rt_text rt_text_prim

# ---- stage-3 models and text modes (scripts/experiments/synthetic.sh stage3, text) ----
# tbl:v3-results: every stage-3 variant on both test sets, polylines and level 1
S3=(text jitter nohead nocrop headcrop text_ndc text_ndce)
table stage3_v1test data/abc_ds_test $(for m in "${S3[@]}"; do echo v1t_$m v1t_${m}_prim; done)
table stage3_v3test data/abc_ds_v3_test $(for m in "${S3[@]}"; do echo v3t_$m v3t_${m}_prim; done)
# tbl:text-masking: text modes on the set with text (main model: v3t_old*, text model: v3t_text*), level 1
table text_masking data/abc_ds_v3_test v3t_old_prim v3t_old_heur_prim v3t_text_prim v3t_text_heur_prim \
  v3t_text_head_prim v3t_text_himg_prim v3t_text_head_ndc_prim v3t_text_himg_ndce_prim
# tbl:text-detection: summaries of techvec text-eval
if only text_detection; then
  echo "== text_detection"
  for f in runs/text_eval_*_summary.csv; do n=${f#runs/text_eval_}; cp $f $OUT/text_detection_$n; done
fi

# ---- other methods (scripts/experiments/synthetic.sh methods): classical tracers, upstream DeepSketch, ours ----
table methods_v1test data/abc_ds_test cmp_v1t_skeleton cmp_v1t_potrace cmp_v1t_deepsketch_light \
  cmp_v1t_deepsketch_light_prim cmp_v1t_deepsketch_full cmp_v1t_deepsketch_full_prim base_seed0 abl_full \
  l2full_a v3_base_seed0 v3_abl_full v3_l2full_a
table methods_v3test data/abc_ds_v3_test cmp_v3t_skeleton cmp_v3t_potrace cmp_v3t_deepsketch_light \
  cmp_v3t_deepsketch_light_prim cmp_v3t_deepsketch_full cmp_v3t_deepsketch_full_prim v2on3_base_seed0 \
  v2on3_abl_full v2on3_l2full_a v3on3_base_seed0 v3on3_abl_full v3on3_l2full_a
EXTRA=--detail table detail_v1test data/abc_ds_test cmp_v1t_skeleton cmp_v1t_potrace cmp_v1t_deepsketch_light \
  base_seed0 abl_full l2full_a v3_base_seed0 v3_abl_full v3_l2full_a
topology topology_v1test data/abc_ds_test cmp_v1t_skeleton cmp_v1t_potrace cmp_v1t_deepsketch_light base_seed0 \
  abl_full l2full_a v3_base_seed0 v3_abl_full v3_l2full_a
topology topology_v3test data/abc_ds_v3_test cmp_v3t_skeleton cmp_v3t_potrace cmp_v3t_deepsketch_light v2on3_base_seed0 \
  v2on3_abl_full v2on3_l2full_a v3on3_base_seed0 v3on3_abl_full v3on3_l2full_a
echo "-> $OUT/"

#!/usr/bin/env bash
# Panels of the real drawings for the thesis (fig:real-*, the comparison figure of chapter 1): report_assets/thesis_figs/{ch1_cmp,ch5_real,ch5_methods}_*.png
source "$(dirname "$0")/../_common.sh"
export CUDA_VISIBLE_DEVICES=""
OUT=report_assets/thesis_figs; mkdir -p $OUT
# panels: run=label (the labels are drawn in the figure)
PO="runs/rt_potrace_thr75=Potrace"; SK="runs/rt_skeleton_thr75=скелетизація"; BA="runs/rt_base=DeepSketch"
P_FT="runs/rt_ft=етап 1"; P_V2="runs/rt_v2=v2, ламані"; L1="runs/rt_v2_prim=v2, рівень 1"; L2="runs/rt_v2_lt_a=v2, рівень 2"
fig() {  # figure-prefix run=label...
  local pre=$1; shift
  for d in holes:TiposdeCotas break:Sackloch1 profile:Wickel_Profil2 hatch:Dessin_de_definition; do
    $TV compare --runs "$@" --names "${d#*:}" --out $OUT/.tmp > /dev/null
    mv $OUT/.tmp/"${d#*:}".png $OUT/${pre}_${d%%:*}.png
  done
  rm -rf $OUT/.tmp
}
fig ch1_cmp "$PO" "$SK" "$BA"
fig ch5_real "$P_FT" "$P_V2" "$L1" "$L2"
fig ch5_methods "$PO" "$SK" "$BA" "$L1" "$L2"
ls $OUT

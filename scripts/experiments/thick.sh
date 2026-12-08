#!/usr/bin/env bash
# Section «Лінії, товщі за навчальні»: lines wider than the training range (main model v2 was trained on 1-7 px).
# Parts (ONLY=...):
#   merged   tbl:thick, fig:thick-otwor: level 2 A without and with the option merged_field (off by default)
#              tk_thick_{v2,prim,a,amf}   data/abc_ds_thick_test: 50 views of the v1 test with lines of 8-10 px
#              tk_otwor_<kind>_{a,amf}    otwor of the Wikimedia set, not in its tables (the only drawing with lines
#                                         over 7.5 px)
#              tk_v3_amf                  150 rasters of the v3 test (without the option: v2on3_l2full_a)
#              tk_act_{a,amf}             the 8 fragments of ArchCAD thick (of 150) on which the option acts
#            both variants of a pair with the same workers (rounding) -> runs/thick_<set>.csv
#   text     the text model (trained on lines up to 10 px) on the same inputs, text head off:
#              tx_thick_{v3,prim,a}       polylines, level 1, level 2 A;  tx_otwor_{clean,scan}_a  level 2 A
#            -> runs/v3text_thick.csv, runs/v3text_otwor_{clean,scan}.csv (the text after tbl:thick)
# The CSVs are copied to report_assets/thick_lines/; the figure: scripts/tables/thick_lines_figure.py.
# One GPU job at a time.
source "$(dirname "$0")/../_common.sh"
ACT="0b0ad612-9b5a-419b-834c-1fdd277a29ee 4118902c-ad98-4f7e-a6e0-fa3a590b69e3 426d51b3-10f5-467c-b63f-91f94c39c246 5a3de474-423b-451a-b35c-766440d22cd1 7dfbff39-8942-468a-8511-eb45f091c920 84d5ea69-1806-4b5c-b637-4d065f9f0443 a49d2763-e0c1-4558-80ed-aeceda266670 c85ba27d-115a-44fe-a64d-5a9aa87cd030"
pick() {  # target folder, source folder of pngs, names
  local t=$1 s=$2; shift 2
  mkdir -p $t/1; for n in "$@"; do ln -sf "$(realpath $s/$n.png)" $t/1/; done
}
l2() {  # exp images [extra]: runs/<exp>
  local e=$1 im=$2; shift 2
  [ -d runs/$e ] || { $TV level2 $PRIM --images $im --exp tk_tmp --methods a --workers 4 $(models $V2) "$@" 2>&1 | grep -E "rror|->" || true; mv runs/tk_tmp_a runs/$e; }
}
if part merged; then
  echo "=== thick synthetic $(date)"
  [ -d data/abc_ds_thick_test ] || $TV raster configs/dataprep/abc_ds_thick_test.yaml --workers 4 2>&1 | grep -v "it/s" | tail -2
  [ -d runs/tk_thick_v2 ] || $TV run $LINES --data data/abc_ds_thick_test --exp tk_thick_v2 --variants 1 $(models $V2) 2>&1 | grep -E "^\[|rror" || true
  [ -d runs/tk_thick_prim ] || $TV fit $PRIM runs/tk_thick_v2 runs/tk_thick_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1
  l2 tk_thick_a runs/tk_thick_v2/input
  l2 tk_thick_amf runs/tk_thick_v2/input --set level2={} --set level2.merged_field=true
  $TV eval geometry --gt data/abc_ds_thick_test --detail --out runs/thick_synth.csv --runs runs/tk_thick_v2 runs/tk_thick_prim runs/tk_thick_a runs/tk_thick_amf 2>&1 | tail -6
  for k in clean scan; do
    echo "=== otwor $k $(date)"
    pick runs/tk_in_otwor_$k data/svg_gt_$k/png/1 otwor
    l2 tk_otwor_${k}_a runs/tk_in_otwor_$k
    l2 tk_otwor_${k}_amf runs/tk_in_otwor_$k --set level2={} --set level2.merged_field=true
    $TV eval geometry --gt data/svg_gt_$k --mask --detail --out runs/thick_otwor_$k.csv --runs runs/tk_otwor_${k}_a runs/tk_otwor_${k}_amf 2>&1 | tail -3
  done
  echo "=== ArchCAD thick $(date)"
  pick runs/tk_in_act data/archcad_thick/png/1 $ACT
  l2 tk_act_a runs/tk_in_act
  l2 tk_act_amf runs/tk_in_act --set level2={} --set level2.merged_field=true
  $TV eval geometry --gt data/archcad_thick --detail --out runs/thick_act.csv --runs runs/tk_act_a runs/tk_act_amf 2>&1 | tail -3
  echo "=== v3 $(date)"
  l2 tk_v3_amf runs/v2on3_base_seed0/input --set level2={} --set level2.merged_field=true
  $TV eval geometry --gt data/abc_ds_v3_test --detail --out runs/thick_v3.csv --runs runs/v2on3_l2full_a runs/tk_v3_amf 2>&1 | tail -3
fi

l2_tx() {  # exp images
  [ -d runs/$1/stats ] || { rm -rf runs/tx_tmp_a; $TV level2 $PRIM --images $2 --exp tx_tmp --methods a --workers 4 $(models $TX) 2>&1 | grep -E "rror|->" || true
                            mv runs/tx_tmp_a runs/$1; }
}
if part text; then
  echo "=== thick synthetic $(date)"
  [ -d runs/tx_thick_v3/svg ] || $TV run $LINES --data data/abc_ds_thick_test --exp tx_thick_v3 --variants 1 $(models $TX) 2>&1 | grep -E "^\[|rror" || true
  [ -d runs/tx_thick_prim ] || $TV fit $PRIM runs/tx_thick_v3 runs/tx_thick_prim --workers 4 2>&1 | grep -v "it/s\]" | tail -1
  l2_tx tx_thick_a runs/tx_thick_v3/input
  $TV eval geometry --gt data/abc_ds_thick_test --detail --out runs/v3text_thick.csv --runs runs/tk_thick_v2 runs/tk_thick_prim \
    runs/tk_thick_a runs/tk_thick_amf runs/tx_thick_v3 runs/tx_thick_prim runs/tx_thick_a 2>&1 | tail -9
  for k in clean scan; do
    echo "=== otwor $k $(date)"
    l2_tx tx_otwor_${k}_a runs/tk_in_otwor_$k
    $TV eval geometry --gt data/svg_gt_$k --mask --out runs/v3text_otwor_$k.csv --runs runs/tk_otwor_${k}_a runs/tk_otwor_${k}_amf \
      runs/tx_otwor_${k}_a 2>&1 | tail -4
  done
fi
echo "=== all done $(date)"

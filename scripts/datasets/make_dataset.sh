#!/usr/bin/env bash
# A synthetic dataset from its config: scripts/datasets/make_dataset.sh configs/dataprep/<dataset>.yaml
#   cad      (datagen env) STEP -> views/          if the config has a cad section (resumes: done models are skipped)
#   compose  views/ -> labels/, svg/               if it has a compose section
#   raster   labels/ -> png/, ann/, styles/        always (with raster.labels_from: new rasters for another dataset)
#   targets  svg/ -> keypt/, gt/                   for every split that has its own svg/ (not a link)
# WORKERS=6 by default; OVERWRITE=1 replaces the output of compose and raster. Extra arguments go to every step,
# e.g. --set cad.limit=10.
source "$(dirname "$0")/../_common.sh"
CFG=${1:?usage: scripts/datasets/make_dataset.sh configs/dataprep/<dataset>.yaml [args]}; shift
WORKERS=${WORKERS:-6}
OW=; [ "${OVERWRITE:-0}" = 1 ] && OW=--overwrite
NAME=$(basename "$CFG" .yaml)
has() { grep -q "^$1:" "$CFG"; }
if has cad; then
  echo "=== cad $(date)"
  $DATAGEN cad "$CFG" --workers $WORKERS "$@" 2>&1 | tee logs/cad_$NAME.log
fi
if has compose; then
  echo "=== compose $(date)"
  $TV compose "$CFG" --workers $WORKERS $OW "$@" 2>&1 | tee logs/compose_$NAME.log
fi
echo "=== raster $(date)"
$TV raster "$CFG" --workers $WORKERS $OW "$@" 2>&1 | tee logs/raster_$NAME.log
echo "=== targets $(date)"
$TV targets "$CFG" --workers $WORKERS "$@" 2>&1 | grep --line-buffered -v "^log" | tee logs/targets_$NAME.log
echo "=== done $(date)"

#!/usr/bin/env bash
# Every training run of the thesis, in order: scripts/train.sh [RUN ...] (default: all), RUN = configs/train/<RUN>.yaml.
#   baseline_full, abc_full       dataset v1: upstream udf_light with lr 0 (the reference), stage 1 from udf_light
#   baseline_v2, abc_v2, abc_v2_resume
#                                 dataset v2 (new raster styles): reference, stage 2 from abc_full, continued from its
#                                 last epoch: the main S1 model (abc_v2_resume.yaml resumes abc_v2 as it was named then)
#   v3_text, v3_text_jitter, v3_nohead, ndc_v3, ndc_v3_edges, v3_text_nocrop, v3_text_headcrop
#                                 dataset v3 (stage 3), all from abc_v2_resume: the text model, its variants (tbl:v3-results)
#                                 and S2 fine-tuned on the fields of v3_text; validation on the last 10 % of the training index
# Curves: tensorboard --logdir models; tables: scripts/tables/thesis_tables.sh training_*. One GPU job at a time.
source "$(dirname "$0")/_common.sh"
ALL=(baseline_full abc_full baseline_v2 abc_v2 abc_v2_resume v3_text v3_text_jitter v3_nohead ndc_v3 ndc_v3_edges
     v3_text_nocrop v3_text_headcrop)
for run in "${@:-${ALL[@]}}"; do
  cmd=train; [[ $run == ndc_* ]] && cmd=train-ndc
  # expandable_segments made the S2 runs fail with "CUDA driver error: device not ready" (WSL)
  alloc=expandable_segments:True; [[ $cmd == train-ndc ]] && alloc=
  echo "=== $run $(date)"
  PYTORCH_CUDA_ALLOC_CONF=$alloc $TV $cmd configs/train/$run.yaml 2>&1 | tr '\r' '\n' \
    | grep --line-buffered -v "it/s\]$" | tee logs/train_$run.log
done
echo "=== done $(date)"

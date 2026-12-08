#!/usr/bin/env bash
# Docker image of the web service with the main S1 model (default: v2, models/*-abc_v2_resume), the text-mode
# model (default: models/*-v3_text) and ndc_light.
#   scripts/service/build_docker.sh [udf.pth] [udf_text.pth]        -> image techvec:latest and techvec:<git commit>
# Test: docker run --rm --gpus all -p 7860:7860 techvec ; curl localhost:7860/health
source "$(dirname "$0")/../_common.sh"
UDF=${1:-$V2}
UDFT=${2:-$TX}
for f in "$UDF" "$UDFT"; do [ -f "$f" ] || { echo "no S1 weights: $f"; exit 1; }; done
mkdir -p weights/techvec
cp "$UDF" weights/techvec/udf.pth
cp "$UDFT" weights/techvec/udf_text.pth
printf 'udf %s\nudf_text %s\n' "$UDF" "$UDFT" > weights/techvec/SOURCE
TAG=$(git rev-parse --short HEAD)
docker build -t techvec:latest -t techvec:$TAG .
docker images techvec

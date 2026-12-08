# techvec

Vectorization of raster technical drawings. MIT, see [LICENSE](LICENSE).

## Weights

- `weights/techvec/udf.pth`, `udf_text.pth`: ours, in the repository.
- `weights/deepsketch/`: the pretrained DeepSketch models (`ndc_light.pth` is needed by every pipeline; `udf_light`,
  `udf_full`, `ndc_full` only for the comparison with DeepSketch). Download them from
  https://huggingface.co/waterheater/deepsketch, put `udf_light.pth`, `udf_full.pth`, `ndc_light.pth`, `ndc_full.pth`
  into `weights/deepsketch/` and convert them to our checkpoint format:

  ```bash
  uv run python tools/convert_checkpoints.py weights/deepsketch
  ```

## Data and models of the experiments

Not in the repository. `data/`: datasets built from the ABC dataset by `scripts/datasets/make_dataset.sh`.
`models/`: training runs made by `scripts/train.sh`.

## Code from DeepSketch

Part of `src/techvec/` comes from [Deep Sketch Vectorization](https://github.com/Nauhcnay/Deep-Sketch-Vectorization)
(MIT, see [LICENSE-DeepSketch](LICENSE-DeepSketch)).

| Origin | Modules |
|---|---|
| DeepSketch, moved almost unchanged | `model/blocks.py`, `udf_net.py`, `ndc_net.py`; `ndc/` (decode, grid, topology); `inference/keypoints.py`, `strokes.py`; `dataprep/targets/keypoints.py`, `ndc_targets.py`; `udf.py`; `io/svg.py`; `training/losses.py`, `visualize.py`; `vis.py` |
| DeepSketch, rewritten (same algorithm, new structure) | `inference/predictor.py`; `training/train_udf.py`, `dataset.py`, `augment.py`, `transforms.py`, `data.py`, `metrics.py`; `training/ndc_losses.py` |
| Ours, speed patches of DeepSketch code | `dataprep/targets/spatial_index.py` |
| Ours | everything else |

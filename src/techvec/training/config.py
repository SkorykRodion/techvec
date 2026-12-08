"""
Training configs: `techvec train CONFIG` (S1, UDFTrainConfig) and `techvec train-ndc CONFIG` (S2, NDCTrainConfig).
One YAML file describes one training run; configs/train/ has those of the thesis runs.

The run folder <models>/D<timestamp>-<name>/ gets config.yaml (the resolved config), metrics.csv, the checkpoints
(each with the config in "train") and, with log.tensorboard, tb/ (losses, metrics, the config as text).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from techvec.config import Config, check
from techvec.model.config import UDFModelConfig
from techvec.training.augment import AugmentConfig


@dataclass(frozen=True)
class DataConfig(Config):
    train: Path                    # dataset folder: png/<style>/, svg/, keypt/, gt/ (img_index.txt: train = first 90 %)
    val: Path | None = None        # separate validation dataset, all its images; None: the last 10 % of `train`
    patch: int = 128               # training crop, input px
    batch: int = 4
    workers: int = 4               # data loading processes (results do not depend on it with a seed)

    def __post_init__(self):
        check(self.patch > 0 and self.patch % 8 == 0 and self.batch > 0 and self.workers >= 0,
              "patch must be a positive multiple of 8, batch > 0, workers >= 0")


@dataclass(frozen=True)
class ValConfig(Config):
    every: int = 2                 # validate every N epochs (S2: and after the last one)
    repeat: int = 2                # fixed crops per image
    max_images: int = 300          # the first N images (0 = all)
    seed: int = 0                  # seed of the fixed crops
    workers: int = 2

    def __post_init__(self):
        check(self.every > 0 and self.repeat > 0 and self.max_images >= 0, "every, repeat must be > 0")


@dataclass(frozen=True)
class LogConfig(Config):
    """Optional loggers; metrics.csv is always written."""
    tensorboard: bool = False      # <run>/tb/: train / val losses and metrics per epoch, losses every 500 iterations
    wandb: bool = False            # Weights & Biases (upstream DeepSketch logging)
    wandb_entity: str | None = None
    wandb_project: str = "Deep Sketch Vectorization"


@dataclass(frozen=True)
class UDFTrainConfig(Config):
    """S1: image -> distance field + key point fields (+ text head)."""
    name: str                      # run folder suffix
    data: DataConfig
    epochs: int
    init: Path | None = None       # start from this S1 checkpoint; its model must equal `model` (text_head aside:
                                   # a new text head starts from scratch)
    resume: Path | None = None     # run folder: continue from its last_epoch_udf.pth (weights, optimizer, epoch)
    model: UDFModelConfig = UDFModelConfig()
    lr: float = 1e-5               # Adam, no decay
    text_lr: float = 1e-3          # learning rate of the text head
    bn_eval: bool = True           # BatchNorm in eval mode while training (upstream fine-tuning setting)
    seed: int | None = None        # reproducible: init, sample order, every augmentation draw; deterministic cuDNN
    dist_mode: Literal["l1", "l2"] = "l1"      # distance field loss (the light model was trained with l1)
    text_w: float = 0.1            # weight of the text loss
    text_crop_head_only: bool = False          # text-centred crops (augment.p_text_crop) train only the text head
    val: ValConfig = ValConfig()
    augment: AugmentConfig = AugmentConfig()
    log: LogConfig = LogConfig()

    def __post_init__(self):
        check(self.epochs > 0 and self.lr >= 0 and self.text_lr >= 0, "epochs must be > 0, lr >= 0")
        check(self.model.text_head or not (self.text_crop_head_only or self.augment.p_text_crop > 0),
              "text crops need model.text_head")


@dataclass(frozen=True)
class NDCTrainConfig(Config):
    """S2: fine-tuned on the distance fields of a frozen S1 (the architecture comes from `init`)."""
    name: str
    data: DataConfig
    epochs: int
    udf: Path                      # frozen S1 whose predicted fields are the input
    init: Path = Path("weights/deepsketch/ndc_light.pth")     # S2 to start from
    lr: float = 1e-5
    bn_eval: bool = True
    seed: int | None = None
    amp: bool = True               # bf16 autocast for S2 (~20x faster on 257 x 257 crops; losses stay fp32)
    p_gt: float = 0.0              # share of batches fed the exact field instead of S1's (upstream setting)
    keypt_w: float = 0.5           # weight of the point position loss
    keypt_teacher: Path | None = None          # S2 whose point positions are the point targets (edges: ours)
    text_mask: bool = False        # mask text cells of the field with S1's text head, as inference with text: head
    val_first: bool = False        # validate the initial network first (epoch -1)
    val: ValConfig = ValConfig()
    augment: AugmentConfig = AugmentConfig()
    log: LogConfig = LogConfig()

    def __post_init__(self):
        check(self.epochs > 0 and self.lr >= 0 and 0 <= self.p_gt <= 1, "epochs must be > 0, lr >= 0, p_gt in 0..1")

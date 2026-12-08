"""
Optional loggers of a training run (section `log` of the training config); metrics.csv is written regardless.

  TensorBoard   <run>/tb/: scalars train/<metric> and val/<metric> per epoch (the metrics.csv rows),
                iter/<loss> every few hundred iterations, the config as text.  `tensorboard --logdir models`
  wandb         Weights & Biases, as upstream DeepSketch logged it: losses, progress images
"""
from __future__ import annotations

from os.path import join

import numpy as np

from techvec.training.config import LogConfig


class TrainLog:
    def __init__(self, cfg: LogConfig, folder: str, name: str, config_yaml: str, config_dict: dict):
        self.tb = self.wandb = None
        if cfg.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(join(folder, "tb"))
            # markdown: indented = code block, keeps the YAML layout
            self.tb.add_text("config", "\n".join("    " + line for line in config_yaml.splitlines()))
        if cfg.wandb:
            import wandb
            wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity, name=name, config=config_dict)
            self.wandb = wandb

    def epoch(self, split: str, epoch: int, metrics: dict):
        """One metrics.csv row: {column: value}."""
        metrics = {k: float(v) for k, v in metrics.items() if v is not None}
        if self.tb is not None:
            for k, v in metrics.items():
                self.tb.add_scalar(f"{split}/{k}", v, epoch)
            self.tb.flush()
        if self.wandb is not None:
            self.wandb.log({f"{split}/{k}": v for k, v in metrics.items()} | {"epoch": epoch})

    def iteration(self, step: int, losses: dict):
        if self.tb is not None:
            for k, v in losses.items():
                self.tb.add_scalar(f"iter/{k}", float(v), step)
        if self.wandb is not None:
            self.wandb.log({k: float(v) for k, v in losses.items()}, step=step)

    def images(self, step: int, images: dict):
        """Progress images (wandb only): {title: HxWx3 array}."""
        if self.wandb is not None:
            self.wandb.log({k: self.wandb.Image(v.astype(np.uint8)) for k, v in images.items()}, step=step)

    def close(self):
        if self.tb is not None:
            self.tb.close()
        if self.wandb is not None:
            self.wandb.finish()

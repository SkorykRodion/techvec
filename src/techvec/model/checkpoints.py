"""
Checkpoints of the S1 (UDF) and S2 (NDC) networks:

    {"format": 2, "kind": "udf" | "ndc", "model": <UDFModelConfig | NDCModelConfig as dict>, "state_dict": ...,
     "epoch": int, "optimizer": <optimizer state> | None, "train": <training config as dict> | None, ...extra}

"model" alone rebuilds the network; "train" records how it was trained (the training settings; for the converted
checkpoints the old training arguments). The rest are extras, e.g. val_topo of best_val_udf.pth.
Upstream DeepSketch and our runs before December 2026 stored the training arguments instead ("param"); they were
converted once to this format.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from techvec.model.config import N_OUTPUTS, NDCModelConfig, UDFModelConfig
from techvec.model.ndc_net import CNN_2d_resnet
from techvec.model.udf_net import PyramidalNet

FORMAT = 2
MODEL_CONFIGS = {"udf": UDFModelConfig, "ndc": NDCModelConfig}


@dataclass
class Checkpoint:
    kind: str
    model: UDFModelConfig | NDCModelConfig
    state_dict: dict
    epoch: int = 0
    optimizer: dict | None = None
    train: dict | None = None
    extra: dict = field(default_factory=dict)


def build(model: UDFModelConfig | NDCModelConfig) -> torch.nn.Module:
    """A fresh network of this architecture."""
    if isinstance(model, UDFModelConfig):
        return PyramidalNet(n_classes=N_OUTPUTS, up_scale=model.up_scale, hourglass_channels=model.hourglass_channels,
                            hourglass_input_channels=model.hourglass_input_channels,
                            downsample_depth=model.downsample_depth, cardinality=model.cardinality,
                            back_bone=model.backbone, width=model.width, text_head=model.text_head)
    return CNN_2d_resnet("cpu", channels=model.channels, layers=list(model.layers), multi_scale=model.multi_scale,
                         batch_norm=model.batch_norm, drop_out=model.drop_out, coord_conv=model.coord_conv,
                         noisy=model.noisy, resnext_feature=model.resnext_feature, resnext_input=model.resnext_input)


def load(path) -> Checkpoint:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw.get("format") != FORMAT:
        raise ValueError(f"{path}: not a format {FORMAT} checkpoint")
    known = {"format", "kind", "model", "state_dict", "epoch", "optimizer", "train"}
    kind = raw["kind"]
    return Checkpoint(kind, MODEL_CONFIGS[kind].from_dict(raw["model"]), raw["state_dict"], raw.get("epoch", 0),
                      raw.get("optimizer"), raw.get("train"), {k: v for k, v in raw.items() if k not in known})


_DROP = object()


def plain(v):
    """Settings -> what torch.load(weights_only=True) reads back: Paths as str, other objects dropped."""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [x for x in map(plain, v) if x is not _DROP]
    if isinstance(v, dict):
        return {str(k): x for k, x in ((k, plain(x)) for k, x in v.items()) if x is not _DROP}
    return _DROP


def save(path, ckpt: Checkpoint):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "kind": ckpt.kind, "model": ckpt.model.to_dict(), "state_dict": ckpt.state_dict,
                "epoch": ckpt.epoch, "optimizer": ckpt.optimizer, "train": plain(ckpt.train), **plain(ckpt.extra)},
               path)


def load_network(path, kind: str):
    """Checkpoint -> (network with its weights, on the CPU, model config)."""
    ckpt = load(path)
    if ckpt.kind != kind:
        raise ValueError(f"{path}: a {ckpt.kind} checkpoint, expected {kind}")
    net = build(ckpt.model)
    net.load_state_dict(ckpt.state_dict)
    return net, ckpt.model


def load_udf(path) -> tuple[PyramidalNet, UDFModelConfig]:
    return load_network(path, "udf")


def load_ndc(path) -> tuple[CNN_2d_resnet, NDCModelConfig]:
    return load_network(path, "ndc")

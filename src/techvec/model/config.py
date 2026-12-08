"""
What a network is: its architecture and the fields it was trained to predict. Stored in every checkpoint, so a
checkpoint alone rebuilds its network (model.checkpoints.build).

The defaults are the upstream DeepSketch "light" networks (udf_light.pth, ndc_light.pth), which all our runs
fine-tune.
"""
from __future__ import annotations

from dataclasses import dataclass

from techvec.config import Config, check

N_OUTPUTS = 6       # S1 fields: topology, all points, end points, sharp turns, junctions, under-sampled regions


@dataclass(frozen=True)
class UDFModelConfig(Config):
    """S1: image -> distance field + key point fields (model.udf_net.PyramidalNet)."""
    up_scale: bool = True                  # output fields at 2x the input resolution
    hourglass_input_channels: int = 64
    hourglass_channels: int = 96           # 256 / 128 input channels: udf_full
    downsample_depth: int = 3
    cardinality: bool = True               # double ResNeXt cardinality in the first head
    backbone: str = "ResNet"
    width: int = 8                         # ResNeXt branch width
    text_head: bool = False                # extra head: text ink that is not on a line (dataset v3)
    dist_clip: float = 4.5                 # the distance field is clipped here and divided by it, input px
    dist_pt: float = 6.0                   # the same for the key point fields

    def __post_init__(self):
        check(self.dist_clip > 0 and self.dist_pt > 0, "dist_clip, dist_pt must be > 0")


@dataclass(frozen=True)
class NDCModelConfig(Config):
    """S2: distance field -> edge flags and points of the NDC grid (model.ndc_net.CNN_2d_resnet)."""
    channels: int = 64
    layers: tuple[int, ...] = (3, 6, 2)
    multi_scale: bool = True
    batch_norm: bool = True
    drop_out: bool = False
    coord_conv: bool = False
    noisy: bool = False
    resnext_feature: bool = False
    resnext_input: bool = False
    dist_clip: float = 4.5                 # clipping of the input field it was trained on, input px

    def __post_init__(self):
        check(len(self.layers) == 3, "layers must have 3 numbers")

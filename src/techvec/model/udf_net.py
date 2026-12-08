"""Distance-field + key-point network ("S1")."""

import torch.nn as nn

from techvec.model.blocks import BaseHeatmapModel
from techvec.model.blocks import Hourglass
from techvec.model.blocks import ResNextModule


class PyramidalNet(BaseHeatmapModel):
    def __init__(self, n_classes, 
        up_scale = False,
        hourglass_input_channels = 64, 
        hourglass_channels = 96, 
        downsample_depth = 3,
        cardinality = False,
        back_bone = "ResNet",
        width = 8,
        text_head = False):
        super(PyramidalNet, self).__init__(can_predict=True, can_classify=True)
        self.hourglass_input_channels = hourglass_input_channels
        self.up_scale = up_scale
        self.n_classes = n_classes
        self.hourglass_channels = hourglass_channels
        self.cardinality = cardinality
        self.width = width 
        self.inputconv = ResNextModule(inp_channels = 1, 
            out_channels=self.hourglass_input_channels,
            intermediate_channels = 16,
            cardinality = cardinality,
            width = self.width
            )
        
        # backbone network
        self.hourglass = Hourglass(
            inp_channels=self.hourglass_input_channels,
            out_channels=hourglass_channels,
            inside_channels=hourglass_channels,
            intermediate_channels=hourglass_channels,
            up_scale = up_scale,
            downsample_depth = downsample_depth,
            back_bone = back_bone
        )
        
        # we use leaky relu for better prediction topology result
        self.classheads = nn.ModuleList([
            ResNextModule(
                inp_channels=hourglass_channels, 
                out_channels=1, 
                intermediate_channels = 16,
                cardinality = cardinality if i == 0 else False,
                activation_function = nn.LeakyReLU(),
                width = self.width
                )
            for i in range(self.n_classes)
        ])
        # optional text head (dataset v3): per-pixel logit "text ink that is not a line", on the key point grid.
        # Separate from classheads so checkpoints without it load unchanged; ends in a plain conv (logits).
        self.text_head = nn.Sequential(
            ResNextModule(inp_channels=hourglass_channels, out_channels=8, intermediate_channels=16,
                          activation_function=nn.LeakyReLU(), width=self.width),
            nn.Conv2d(8, 1, kernel_size=1)) if text_head else None

    def forward_with_downscale_outs(self, x):
        # input
        x = nn.LeakyReLU()(self.inputconv(x))
        
        # backbone
        x_ras, x_udf = self.hourglass.forward_with_downscale_outs(x)

        # predict udf of keypoint and topology
        x_udf = self.classheads[0](x_udf)
        classes = [self.classheads[i](x_ras) for i in range(1, self.n_classes)]
        if self.text_head is not None:
            classes.append(self.text_head(x_ras))       # last: text logits
        return x_udf, classes

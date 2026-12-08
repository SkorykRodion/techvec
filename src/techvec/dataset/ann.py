"""Pixel values of the annotation label map ann/<variant>/<name>.png (one per raster, same size, uint8)."""
from enum import IntEnum


class AnnLabel(IntEnum):
    NONE = 0           # line ink or paper
    TEXT = 1           # text ink that is not on a line
    ARROW = 2          # filled arrowhead
    TEXT_ON_LINE = 3   # text ink over a line

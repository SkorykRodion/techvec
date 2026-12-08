"""Raster input helpers."""
from pathlib import Path

from PIL import Image

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def image_files(folder) -> list[Path]:
    """Images of a folder (not recursive), sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def to_gray(im: Image.Image) -> Image.Image:
    """Any PIL image -> mode 'L'. Transparent images (lines in the alpha channel, as our synthetic rasters and
    many exported PNGs) are put on white first; plain convert('L') would drop the alpha and give a blank image."""
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im.convert("RGB"), mask=im.getchannel("A"))
        im = bg
    if im.mode.startswith("I;16"):            # 16-bit TIFF / PNG: convert("L") would clip everything above 255 to white
        import numpy as np
        return Image.fromarray((np.asarray(im).astype(np.uint16) >> 8).astype(np.uint8))
    return im.convert("L")

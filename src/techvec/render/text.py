"""Text of annotations: fonts, the TextItem record and its rendering."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# free fonts (Cyrillic + Latin) found in the usual system folders; the list actually used is recorded in labels
FONT_GLOBS = ("dejavu/DejaVuSans*.ttf", "dejavu/DejaVuSerif*.ttf", "liberation/LiberationSans*.ttf",
              "liberation/LiberationSerif-*.ttf", "liberation/LiberationMono-*.ttf", "lato/Lato-*.ttf",
              "crosextra/Carlito-*.ttf", "urw-base35/NimbusSans*.otf", "urw-base35/URWGothic-*.otf",
              "linux-libertine/LinBiolinum_R*.otf")
FONT_DIRS = ("/usr/share/fonts/truetype", "/usr/share/fonts/opentype")


@dataclass
class TextItem:
    text: str
    font: str
    cap: float                 # cap height, px
    center: tuple              # centre of the cap-height box, px
    angle: float               # baseline direction, degrees, image coordinates (y down); -90 = reads bottom-up
    kind: str                  # dimension / label / note / title
    width: float = 0.0         # baseline length, px

    def corners(self):
        a = math.radians(self.angle)
        u, n = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)])   # baseline, up
        c, hw, hh = np.asarray(self.center, float), self.width / 2, self.cap * 0.75
        return [list(map(float, c + su * hw * u + sn * hh * n)) for su, sn in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def to_dict(self):
        return {"text": self.text, "font": Path(self.font).name, "cap": round(self.cap, 2),
                "center": [round(v, 2) for v in self.center], "angle": round(self.angle, 2), "kind": self.kind,
                "width": round(self.width, 2), "corners": [[round(v, 2) for v in p] for p in self.corners()]}


@lru_cache(maxsize=1)
def fonts():
    out = []
    for d in FONT_DIRS:
        for g in FONT_GLOBS:
            out += sorted(str(p) for p in Path(d).glob(g))
    return sorted(set(out))


def font_path(name):
    """Font file name as recorded in labels -> path on this machine."""
    for f in fonts():
        if Path(f).name == name:
            return f
    raise FileNotFoundError(f"font {name} not found in " + ", ".join(FONT_DIRS))


@lru_cache(maxsize=256)
def _font(path, px):
    return ImageFont.truetype(path, max(4, int(round(px))))


@lru_cache(maxsize=64)
def cap_ratio(path):
    """Cap height / font size of a font (measured on «H»)."""
    f = _font(path, 200)
    b = f.getbbox("H", anchor="ls")
    return max(0.3, (b[3] - b[1]) / 200)


def text_width(text, font, cap):
    return _font(font, cap / cap_ratio(font)).getlength(text) if text else 0.0


def render_text(item: TextItem, ss: int):
    """(L image of the text at ss x scale, top-left offset in ss px) for pasting onto an ss x canvas."""
    px = item.cap * ss / cap_ratio(item.font)
    f = _font(item.font, px)
    capss = item.cap * ss
    wid = f.getlength(item.text)
    pad = int(capss * 0.8) + 2
    W, H = int(wid + 2 * pad), int(capss + 2 * pad)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((pad, pad + capss), item.text, font=f, fill=255, anchor="ls")
    im = im.rotate(-item.angle, resample=Image.BICUBIC, expand=True)
    # the cap box centre was the image centre before rotation, and rotation with expand keeps it centred
    cx, cy = item.center[0] * ss, item.center[1] * ss
    return im, (int(round(cx - im.width / 2)), int(round(cy - im.height / 2)))

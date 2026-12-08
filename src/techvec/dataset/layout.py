"""
Where files of a synthetic dataset live. A drawing is named <model id>_<view>, the same in every folder.

    views/<name>.json           raw 2D edges of one view in model units (`techvec cad`, schema.ViewRecord)

    <split>/svg/<name>.svg      vector target: polylines (M / L) of the lines in the target (`techvec compose`)
    <split>/labels/<name>.json  the drawing as vectors in px: primitives, annotations, canvas (schema.Labels)
    <split>/png/<v>/<name>.png  raster variant v (1, 2, ...): RGBA, ink coverage in alpha (`techvec raster`)
    <split>/ann/<v>/<name>.png  annotation label map of variant v (ann.AnnLabel), only drawings with annotations
    <split>/styles/<v>/<name>.json  the drawn style of variant v: widths and dashes per primitive, regime, scan
    <split>/keypt/<name>.npz    key points (`techvec targets`)
    <split>/gt/<name>.npz       NDC targets (`techvec targets`)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def drawing_name(model_id: str, view: str) -> str:
    return f"{model_id}_{view}"


@dataclass(frozen=True)
class ViewsLayout:
    root: Path

    def view(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))


@dataclass(frozen=True)
class DatasetLayout:
    root: Path

    @property
    def svg_dir(self) -> Path:
        return self.root / "svg"

    @property
    def labels_dir(self) -> Path:
        return self.root / "labels"

    @property
    def keypt_dir(self) -> Path:
        return self.root / "keypt"

    @property
    def gt_dir(self) -> Path:
        return self.root / "gt"

    def svg(self, name: str) -> Path:
        return self.svg_dir / f"{name}.svg"

    def labels(self, name: str) -> Path:
        return self.labels_dir / f"{name}.json"

    def png(self, variant: int, name: str) -> Path:
        return self.root / "png" / str(variant) / f"{name}.png"

    def ann(self, variant: int, name: str) -> Path:
        return self.root / "ann" / str(variant) / f"{name}.png"

    def style(self, variant: int, name: str) -> Path:
        return self.root / "styles" / str(variant) / f"{name}.json"

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.labels_dir.glob("*.json"))

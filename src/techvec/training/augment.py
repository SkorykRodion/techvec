"""
Training augmentation as data: sample the parameters, then apply them deterministically.

    cfg = AugmentConfig(background=True, jpeg=True)  # what may happen and how often (section `augment` of a training config)
    params = sample_params(cfg, rng, brushes)      # one concrete draw for one sample
    sample = apply_geometry(sample, params, ...)    # transpose / flips / rotation / crop
    img = apply_appearance(img, params, cfg)       # background, JPEG          (numpy, before tensor)
    img = apply_pixel_jitter(img, params)          # autocontrast, brightness  (tensor)

`apply_*` use no global random state; choices that depend on the data (crop window from the rotated edge maps,
paper texture noise of image size) are resolved from sub-seeds stored in AugmentParams, so the same params
always give the same sample. Defaults reproduce the upstream DeepSketch augmentation.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import torchvision.transforms.functional as TF
from PIL import Image

from techvec.config import Config
from techvec.training.transforms import (crop_edge, crop_keypt_map, crop_path, flip_edge, flip_img, flip_keypt_map,
                                         flip_path, random_bbox, rotate_img, rotate_pts)

# raster style whose backgrounds are kept light (upstream rule; our datasets have styles 1-3)
LIGHT_BACKGROUND_BRUSH = "7"


@dataclass(frozen=True)
class AugmentConfig(Config):
    # geometry
    p_transpose: float = 0.5
    p_flip: float = 0.5               # each of the two flips
    p_rotate: float = 0.5
    max_angle: int = 30               # degrees; angle ~ uniform integer in [-max_angle, max_angle]
    p_junction_crop: float = 0.8      # crop: prefer windows that contain a junction
    p_text_crop: float = 0.0          # crop: prefer windows that contain text (rasters with a text channel only)
    # paper background (raster with lines in the alpha channel composited on it)
    background: bool = False
    p_background: float = 0.95        # otherwise plain white
    tone_min: int = 50                # background tone ~ U[tone_min, tone_max); LIGHT_BACKGROUND_BRUSH: from 175
    tone_max: int = 209
    paper_max: int = 245              # paper base ~ U[tone, paper_max)
    texture_sigma: tuple[int, int] = (1, 5)     # noise amplitude ~ U[lo, hi)
    turbulence: tuple[int, int] = (5, 10)       # noise scale steps ~ U[lo, hi)
    # compression
    jpeg: bool = False
    p_jpeg: float = 0.98
    jpeg_quality: tuple[int, int] = (35, 95)    # ~ U[lo, hi)
    # pixel jitter (upstream turns it on exactly when neither background nor JPEG is)
    pixel_jitter: bool = False
    p_autocontrast: float = 0.5
    max_brightness: float = 0.15      # brightness factor ~ U[1 - b, 1 + b]


@dataclass(frozen=True)
class AugmentParams:
    brush: str                        # raster style folder
    transpose: bool
    flip_x: bool
    flip_y: bool
    rotate: bool
    angle: int                        # degrees, used if rotate
    crop_seed: int                    # crop window is chosen from the transformed edge maps with this seed
    paper: bool                       # textured background (else white)
    tone: int
    paper_tone: int
    texture_sigma: int
    turbulence: int
    texture_seed: int
    jpeg_quality: int | None          # None: no compression
    autocontrast: bool
    brightness: float | None          # None: no pixel jitter
    text_crop: bool = False           # crop window chosen around text


def _seed(rng):
    return int(rng.integers(0, 2 ** 31))


def sample_params(cfg: AugmentConfig, rng: np.random.Generator, brushes) -> AugmentParams:
    brush = sorted(brushes)[int(rng.integers(len(brushes)))]
    lo = 175 if brush == LIGHT_BACKGROUND_BRUSH else cfg.tone_min
    tone = int(rng.integers(lo, cfg.tone_max))
    jitter = cfg.pixel_jitter
    return AugmentParams(
        brush=brush,
        transpose=bool(rng.random() < cfg.p_transpose),
        flip_x=bool(rng.random() < cfg.p_flip),
        flip_y=bool(rng.random() < cfg.p_flip),
        rotate=bool(rng.random() < cfg.p_rotate),
        angle=int(rng.integers(-cfg.max_angle, cfg.max_angle + 1)),
        crop_seed=_seed(rng),
        paper=bool(cfg.background and rng.random() < cfg.p_background),
        tone=tone,
        paper_tone=int(rng.integers(tone, cfg.paper_max)),
        texture_sigma=int(rng.integers(*cfg.texture_sigma)),
        turbulence=int(rng.integers(*cfg.turbulence)),
        texture_seed=_seed(rng),
        jpeg_quality=int(rng.integers(*cfg.jpeg_quality)) if cfg.jpeg and rng.random() < cfg.p_jpeg else None,
        autocontrast=bool(jitter and rng.random() < cfg.p_autocontrast),
        brightness=float(rng.uniform(1 - cfg.max_brightness, 1 + cfg.max_brightness)) if jitter else None,
        # drawn only when enabled, so the parameters of older configurations do not change
        text_crop=bool(rng.random() < cfg.p_text_crop) if cfg.p_text_crop > 0 else False,
    )


# ---------------------------------------------------------------------------- geometry


@dataclass
class Sample:
    """Everything that moves with the image. Points are (x, y); maps are on the target grid (gsize)."""
    img: np.ndarray            # (H, W[, 4]) raster, lines in alpha if 4 channels
    pts_path: np.ndarray       # (2n, 2) line segment end points of the vector target
    pts_list: list             # key points: [all, end points, sharp turns, junctions]
    edge_maps: np.ndarray      # (h, w, 2) NDC edge flags
    pt_map: np.ndarray         # (h, w, 2) NDC point positions
    usm: np.ndarray            # (h, w) under-sampled region mask
    skel: np.ndarray           # (h, w) skeleton
    canvas_size: tuple         # (H, W) of img


def apply_geometry(s: Sample, p: AugmentParams, cfg: AugmentConfig, gsize, patch_size) -> Sample:
    """Transpose, flips, rotation, then crop to patch_size (crop always happens). Modifies arrays in place."""
    img, pts_path, pts_list = s.img, s.pts_path, s.pts_list
    edge_maps_np, pt_map, usm_np, skel_np, canvas_size = s.edge_maps, s.pt_map, s.usm, s.skel, s.canvas_size
    if p.transpose:
        h, w = canvas_size
        canvas_size = [w, h]
        img = img.transpose((1, 0)) if len(img.shape) == 2 else img.transpose((1, 0, 2))
        skel_np = skel_np.transpose((1, 0))
        usm_np = usm_np.transpose((1, 0))
        edge_maps_np = edge_maps_np.transpose((1, 0, 2))
        edge_maps_np[..., [0, 1]] = edge_maps_np[..., [1, 0]]
        pts_path[..., [0, 1]] = pts_path[..., [1, 0]]
        pt_map = pt_map.transpose((1, 0, 2))
        pt_map[..., [0, 1]] = pt_map[..., [1, 0]]
        for i in range(len(pts_list)):
            if len(pts_list[i]) > 0:
                pts_list[i][..., [0, 1]] = pts_list[i][..., [1, 0]]
    if p.flip_x:   # vertical flip (along the x axis)
        img = flip_img(img, 'x')
        skel_np = flip_img(skel_np, 'x')
        pts_path = flip_path(pts_path, 'x', canvas_size)
        edge_maps_np = flip_edge(edge_maps_np, axis = 'x')
        pt_map = flip_keypt_map(pt_map, 'x', canvas_size, 'xy')
        usm_np = np.flip(usm_np, axis = 0)
        for i in range(len(pts_list)):
            pts_list[i] = flip_path(pts_list[i], 'x', canvas_size, index = 'xy')
    if p.flip_y:   # horizontal flip
        img = flip_img(img, 'y')
        skel_np = flip_img(skel_np, 'y')
        pts_path = flip_path(pts_path, 'y', canvas_size)
        for i in range(len(pts_list)):
            pts_list[i] = flip_path(pts_list[i], 'y', canvas_size, index = 'xy')
        edge_maps_np = flip_edge(edge_maps_np, axis = 'y')
        pt_map = flip_keypt_map(pt_map, 'y', canvas_size, 'xy')
        usm_np = np.flip(usm_np, axis = 1)
    if p.rotate:
        angd = p.angle
        img = rotate_img(img, -angd)
        usm_np = rotate_img((~usm_np).astype(int) * 255, -angd) < 200
        skel_np = rotate_img(skel_np.astype(float), -angd)
        pts_path = rotate_pts(pts_path, canvas_size, angd, index = 'xy')
        for i in range(len(pts_list)):
            pts_list[i] = rotate_pts(pts_list[i], canvas_size, angd, index = 'xy')
        # after rotation these are no longer valid NDC edge maps: only used to choose the crop
        edge_maps_x = rotate_img((~edge_maps_np[..., 0]).astype(int) * 255, -angd) < 200
        edge_maps_y = rotate_img((~edge_maps_np[..., 1]).astype(int) * 255, -angd) < 200
        edge_maps_np = np.stack((edge_maps_x, edge_maps_y), axis = -1)

    # crop (always): window with edges, preferably with a junction
    prefer, p_prefer = pts_list[-1], cfg.p_junction_crop
    if p.text_crop and img.ndim == 3 and img.shape[2] == 5:
        ys, xs = np.nonzero(img[..., 4] > 127)
        if len(xs):
            step = max(1, len(xs) // 200)
            prefer, p_prefer = np.stack([xs[::step] + 0.5, ys[::step] + 0.5], axis=1), 1.0
    bbox, _ = random_bbox(np.random.default_rng(p.crop_seed), canvas_size, gsize, patch_size, edge_maps_np,
                          prefer, udf_mode = gsize == 0.5, p_junction = p_prefer)
    assert all(int(v * gsize) == v * gsize for v in bbox)
    bbox_real = tuple(int(v * gsize) for v in bbox)
    pts_path, new_end_pt = crop_path(pts_path, bbox_real, canvas_size, mode = 'path')
    img = crop_edge(img, bbox_real)
    skel_np = crop_edge(skel_np, bbox)
    edge_maps_np = crop_edge(edge_maps_np, bbox)
    pt_map = crop_keypt_map(pt_map, bbox, gsize)
    usm_np = crop_edge(usm_np, bbox)
    # lines cut by the window end at its border: new end points
    if len(new_end_pt) > 0:
        pts_list[1] = new_end_pt if len(pts_list[1]) == 0 else np.concatenate((pts_list[1], new_end_pt), axis = 0)
        pts_list[0] = new_end_pt if len(pts_list[0]) == 0 else np.concatenate((pts_list[0], new_end_pt), axis = 0)
    for i in range(len(pts_list)):
        pts_list[i] = crop_path(pts_list[i], bbox_real, canvas_size)
    return Sample(img, pts_path, pts_list, edge_maps_np, pt_map, usm_np, skel_np, (patch_size, patch_size))


# ---------------------------------------------------------------------------- appearance


def paper_texture(rng, size, base, sigma, turbulence):
    """Gray paper-like texture: noise patterns from coarse to fine added to a flat `base` tone.
    https://stackoverflow.com/questions/51646185/how-to-generate-a-paper-like-background-with-opencv"""
    import cv2
    result = np.full((size, size, 1), base, np.uint8).astype(float)
    k = size ** (1 / turbulence)
    i, ratio = 0, size
    while ratio > 1:
        ratio = max(1, int(size / (k ** i)))
        n = max(1, int(size / ratio))
        noise = rng.normal(0, sigma, (n, n, 1))
        if ratio >= 1:
            noise = cv2.resize(noise, dsize=(size, size), interpolation=cv2.INTER_LINEAR)
        result += noise.reshape((size, size, 1))
        i += 1
    return np.clip(result, 0, 255).astype(np.uint8)


def composite_background(img, p: AugmentParams):
    """(H, W, 4) raster with lines in the alpha channel -> (H, W) gray on paper texture or white."""
    h, w, _ = img.shape
    img_rgb = img[:, :, 0:3]
    alpha = img[:, :, 3]
    alpha[alpha == 255] = 0          # 255 = area uncovered by rotation (lines were capped at 254 on load)
    alpha = np.expand_dims(alpha, -1).astype(float) / 255
    if p.paper:
        edge = max(h, w)
        bg = paper_texture(np.random.default_rng(p.texture_seed), edge, p.paper_tone, p.texture_sigma,
                           p.turbulence)[:h, :w, ...]
    else:
        bg = np.ones((h, w, 1)) * 255
    return (img_rgb * alpha + bg * (1 - alpha)).mean(axis = -1)


def jpeg_compress(img_np, quality):
    img = Image.fromarray(img_np).convert('RGB')
    buf = BytesIO()
    img.save(buf, "JPEG", quality=quality, optimice=True)
    buf.seek(0)
    return np.array(Image.open(buf).convert('L'))


def apply_appearance(img, p: AugmentParams):
    """Background (only for rasters with an alpha channel), then JPEG compression."""
    if img.ndim == 3 and img.shape[2] == 4:
        img = composite_background(img, p)
    if p.jpeg_quality is not None:
        img = jpeg_compress(img, p.jpeg_quality)
    return img


def apply_pixel_jitter(img_tensor, p: AugmentParams):
    """Autocontrast and brightness on the (1, H, W) image tensor in [0, 1]."""
    if p.autocontrast:
        img_tensor = TF.autocontrast(img_tensor)
    if p.brightness is not None:
        img_tensor = TF.adjust_brightness(img_tensor, p.brightness)
    return img_tensor

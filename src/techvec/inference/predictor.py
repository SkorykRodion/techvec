"""
Raster image -> vector strokes with the UDF and NDC networks.

    vec = Vectorizer(InferenceConfig(udf="models/.../best_val_udf.pth"))
    result = vec("drawing.png")          # path, PIL image or 2D uint8 array
    result.strokes                       # list of svgpathtools Paths, canvas result.canvas_size

Stages (methods of Vectorizer, each returns what the next one needs):
  load_image          grayscale, optional down-scaling, crop to a multiple of 8
  predict_distance    UDF network: distance field, key point fields, under-sampled mask -> key points
  predict_lines       NDC network: distance field -> edge / point maps -> line segments
  repair_topology     "USM surgery": re-route lines in under-sampled regions using key points
  group_strokes       segments -> strokes (graph traversal) -> optional RDP simplification

Large drawings: cfg.tile runs both networks tile by tile (each with tile_margin of context, only the core of its
output kept) and stitches the maps; both are fully convolutional, so the result is that of the whole image at once
and the GPU memory stays that of one tile. This does not change the resolution: cfg.resize_to decides it. Topology
repair and stroke grouping then run once on the stitched maps.

Only computation: files are written by pipeline / runs (`techvec vectorize`, `techvec run`).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from os import path

import cv2
import numpy as np
import torch
from PIL import Image
from svgpathtools import Line

from techvec.inference.config import AUTO_TILE, TILE_AUTO, InferenceConfig
from techvec.inference.keypoints import detect_keypoints, udf_filter
from techvec.inference.strokes import ramerDouglas, simplify_graph
from techvec.io.image import to_gray
from techvec.model.checkpoints import load_ndc, load_udf
from techvec.ndc.decode import init_base_coord, map_to_lines, pre_to_map
from techvec.ndc.topology import refine_topology

__all__ = ["TILE_AUTO", "InferenceConfig", "Networks", "Prepared", "Vectorization", "Vectorizer"]


@dataclass
class Prepared:
    """An image ready for the networks."""
    tensor: torch.Tensor                   # 1 x 1 x H x W, float in [0, 1], on the device
    image: np.ndarray                      # the same as H x W uint8
    frame: tuple                           # (h, w) of the output canvas: 2x the resized image before the crop
    scale: tuple                           # (y, x) canvas units per pixel of the original image
    text_boxes: list | None = None         # text found by the heuristic (text: heuristic), network input px


@dataclass
class Vectorization:
    """Result for one image. Coordinates of lines / strokes are in the output canvas (2x network input)."""
    name: str
    strokes: list                          # svgpathtools Path per stroke
    canvas_size: tuple                     # (h, w) of the output SVG: 2x the resized image BEFORE the crop to a
                                           # multiple of 8 (the crop drops at most 7 px at the right / bottom), so
                                           # canvas / original image size is the true scale (fit, eval, DXF)
    input_size: tuple                      # (h, w) of the network input (after resize / crop)
    keypoints: dict                        # {type: (n, 2) array (x, y)}, network input coordinates
    raw_lines: np.ndarray                  # NDC lines before topology repair, (2n, 2), network input coords
    lines: np.ndarray                      # lines after topology repair
    usm_applied: np.ndarray = None
    usm_uncertain: np.ndarray = None
    image: np.ndarray = None               # network input, gray uint8 (h, w)
    distance: np.ndarray = None            # distance field (2h + 1, 2w + 1), canvas units, node (i, j) = point (j, i)
    distance_clip: float = None            # its clipping distance, canvas units
    text_boxes: list = None                # masked text, (x0, y0, x1, y1) in network input px
    text_mask: np.ndarray = None           # text head: text cells (2h, 2w) bool
    timings: dict = field(default_factory=dict)
    scale: tuple = (2.0, 2.0)              # (y, x) canvas units per pixel of the original image (resize, then crop
                                           # to a multiple of 8: the crop does not change it, the canvas size would)


def to_numpy(t):
    """Detach a tensor to a squeezed numpy array; anything else is returned unchanged."""
    try:
        return t.detach().cpu().numpy().squeeze()
    except BaseException:
        return t


def lines_to_segments(lines):
    """(2n, 2) array of segment end points (x, y) -> svgpathtools Lines, zero-length segments dropped.

    In memory equivalent of lines_to_svg() + open_svg_flatten() (the SVG round trip the old CLI did).
    """
    segs = []
    for i in range(0, len(lines) // 2 * 2, 2):
        start = complex(float(lines[i][0]), float(lines[i][1]))
        end = complex(float(lines[i + 1][0]), float(lines[i + 1][1]))
        if start != end:
            segs.append(Line(start, end))
    return segs


@dataclass
class Networks:
    """The loaded networks of an InferenceConfig (udf, ndc, text_udf) on its device. Loading is the slow part, so
    one Networks may serve many Vectorizers with different settings (the web service)."""
    udf_net: torch.nn.Module
    udf_model: object               # model.config.UDFModelConfig
    ndc_net: torch.nn.Module
    ndc_model: object               # model.config.NDCModelConfig
    text_net: torch.nn.Module       # S1 whose text head finds the text: udf_net unless cfg.text_udf

    @classmethod
    def load(cls, cfg: InferenceConfig, loaded: dict | None = None) -> Networks:
        """loaded: {(weights, device): (net, model config)} of networks already in memory; new ones are added."""
        loaded = {} if loaded is None else loaded

        def get(weights, load):
            key = (str(weights), cfg.device)
            if key not in loaded:
                if not path.exists(weights):
                    raise FileNotFoundError(weights)
                net, model = load(weights)
                loaded[key] = (net.to(cfg.device).eval(), model)
            return loaded[key]

        udf_net, udf_model = get(cfg.udf, load_udf)
        ndc_net, ndc_model = get(cfg.ndc, load_ndc)
        text_net = get(cfg.text_udf, load_udf)[0] if cfg.text_udf else udf_net
        return cls(udf_net, udf_model, ndc_net, ndc_model, text_net)


class Vectorizer:
    def __init__(self, cfg: InferenceConfig | None = None, nets: Networks | None = None):
        """cfg: the settings, fixed for the life of the object. nets: networks loaded for cfg already (Networks.load
        with the same udf, ndc, text_udf and device); default: load them. cfg.text_udf: a second S1 model whose
        text head finds the text for text head / head_image, while cfg.udf draws the field (e.g. a model trained
        without the text head, which keeps faint dashed lines)."""
        self.cfg = cfg or InferenceConfig()
        nets = nets or Networks.load(self.cfg)
        self.udf_net, self.udf_model = nets.udf_net, nets.udf_model
        self.ndc_net, self.ndc_model = nets.ndc_net, nets.ndc_model
        self.text_net = nets.text_net

    @property
    def device(self):
        return self.cfg.device

    # ------------------------------------------------------------------ stages

    def load_image(self, image) -> Prepared:
        """Path / PIL image / 2D array -> the network input and the frame of the output canvas."""
        if isinstance(image, (str, os.PathLike)):
            img_np = np.array(to_gray(Image.open(image)))
        elif isinstance(image, Image.Image):
            img_np = np.array(to_gray(image))
        else:
            img_np = np.asarray(image)
            if img_np.ndim == 3:
                img_np = img_np.mean(axis=-1)
        h, w = img_np.shape
        h0, w0 = h, w
        text_boxes = None
        if self.cfg.text == "heuristic":
            from techvec.inference.text import find_text
            boxes, mask = find_text(img_np)
            img_np = img_np.copy()
            img_np[mask] = 255
            text_boxes = boxes
        long_side = max(h, w)
        if self.cfg.resize_to and long_side > self.cfg.resize_to:
            ratio = self.cfg.resize_to / long_side
            h, w = int(h * ratio), int(w * ratio)
            img_np = cv2.resize(img_np.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
            if text_boxes:
                text_boxes = [tuple(round(v * ratio, 2) for v in b) for b in text_boxes]
        scale = (2.0 * h / h0, 2.0 * w / w0)          # canvas = 2x input; before the crop below
        frame = (2 * h, 2 * w)
        h, w = h // 8 * 8, w // 8 * 8
        img_np = img_np[:h, :w].astype(np.uint8)
        if img_np.size == 0 or img_np.min() == img_np.max():
            raise ValueError("blank image (single colour); nothing to vectorize")
        img = torch.FloatTensor(img_np / 255).unsqueeze(0).unsqueeze(0).to(self.device)
        return Prepared(img, img_np, frame, scale, text_boxes)

    def tile_for(self, H, W):
        """Tile size for a network input of H x W px; 0 = the whole image at once. Automatic: a tile with its context
        on both sides is the largest input the networks see, so smaller images need no tiles (the memory need is
        about 10 GB per Mpx, 3.5-4.3 GB for tiles of 512)."""
        t, m = self.cfg.tile, self.cfg.tile_margin
        if t == TILE_AUTO:
            return AUTO_TILE if H * W > (AUTO_TILE + 2 * m) ** 2 else 0
        return t if t and max(H, W) > t else 0

    @staticmethod
    def _tiles(n, t):
        """Core ranges [a, b) of tiles of t px along an axis of n input px."""
        return [(a, min(a + t, n)) for a in range(0, n, t)]

    def _free_cache(self):
        """Edge tiles differ in size, so the caching allocator keeps adding blocks (tile 512 on a 1848 x 1368 drawing:
        4.4 GB used, 12.5 GB reserved on an 8 GB card; WSL then spills into system RAM). Release them after each tile."""
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    def _udf_tiled(self, img, t, net=None):
        """UDF network over tiles: same outputs as forward_with_downscale_outs, stitched on the CPU."""
        net = net or self.udf_net
        _, _, H, W = img.shape
        m = self.cfg.tile_margin
        topo = torch.zeros((1, 1, 2 * H + 1, 2 * W + 1))
        outs = [torch.zeros((1, 1, 2 * H, 2 * W)) for _ in range(5 + int(net.text_head is not None))]
        for r0, r1 in self._tiles(H, t):
            for c0, c1 in self._tiles(W, t):
                y0, y1, x0, x1 = max(0, r0 - m), min(H, r1 + m), max(0, c0 - m), min(W, c1 + m)
                with torch.no_grad():
                    f, o = net.forward_with_downscale_outs(img[..., y0:y1, x0:x1])
                dy, dx = 2 * (r0 - y0), 2 * (c0 - x0)
                hh, ww = 2 * (r1 - r0), 2 * (c1 - c0)
                topo[..., 2 * r0:2 * r1 + 1, 2 * c0:2 * c1 + 1] = f[..., dy:dy + hh + 1, dx:dx + ww + 1].cpu()
                for full, part in zip(outs, o):
                    full[..., 2 * r0:2 * r1, 2 * c0:2 * c1] = part[..., dy:dy + hh, dx:dx + ww].cpu()
                del f, o
                self._free_cache()
        return topo, outs

    def _ndc_tiled(self, field, gsizes, tile):
        """NDC network over tiles of the field (nodes (2H+1, 2W+1)) -> edge maps and point maps per cell (2H, 2W)."""
        _, _, NH, NW = field.shape
        Hc, Wc = NH - 1, NW - 1
        t, m = 2 * tile, 2 * self.cfg.tile_margin
        edge = pt = None
        for r0 in range(0, Hc, t):
            r1 = min(r0 + t, Hc)
            for c0 in range(0, Wc, t):
                c1 = min(c0 + t, Wc)
                y0, y1, x0, x1 = max(0, r0 - m), min(Hc, r1 + m), max(0, c0 - m), min(Wc, c1 + m)
                win = field[..., y0:y1 + 1, x0:x1 + 1].to(self.device)
                with torch.no_grad():
                    e, p = self.ndc_net.forward(win, gsizes)
                if edge is None:
                    edge = torch.zeros((1, e.shape[1], Hc, Wc))
                    pt = torch.zeros((1, p.shape[1], Hc, Wc))
                dy, dx = r0 - y0, c0 - x0
                edge[..., r0:r1, c0:c1] = e[..., dy:dy + r1 - r0, dx:dx + c1 - c0].cpu()
                pt[..., r0:r1, c0:c1] = p[..., dy:dy + r1 - r0, dx:dx + c1 - c0].cpu()
                del e, p, win
                self._free_cache()
        return edge, pt

    def predict_distance(self, img):
        """UDF network -> (distance field tensor for NDC, under-sampled mask, key points in input coords, text boxes
        and text mask of the text head modes or None)."""
        _, _, H, W = img.shape
        tiled = self.tile_for(H, W)
        # the text model goes first: with a separate one, only its text head is used
        first = self.text_net if self.cfg.text in ("head", "head_image") else self.udf_net
        if tiled:
            udf_topo, outs = self._udf_tiled(img, tiled, first)
        else:
            with torch.no_grad():
                udf_topo, outs = first.forward_with_downscale_outs(img)
        text_boxes = text_mask = None
        if self.cfg.text == "head" and first is not self.udf_net:
            logits = outs[5] if len(outs) > 5 else None
            if tiled:
                udf_topo, outs = self._udf_tiled(img, tiled)
            else:
                with torch.no_grad():
                    udf_topo, outs = self.udf_net.forward_with_downscale_outs(img)
            outs = list(outs[:5]) + ([logits] if logits is not None else [])
        if self.cfg.text == "head_image":
            if len(outs) < 6:
                raise ValueError("--text head_image needs a UDF model trained with a text head")
            m = to_numpy(torch.sigmoid(outs[5])).reshape(2 * H, 2 * W) > self.cfg.text_thr  # cells
            from scipy import ndimage
            px = ndimage.binary_dilation(m.reshape(H, 2, W, 2).any(axis=(1, 3)), iterations=1)
            text_mask = m
            lab, _ = ndimage.label(ndimage.binary_dilation(px, iterations=3))
            text_boxes = [(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
                                for sl in ndimage.find_objects(lab) if sl is not None]
            img = img.clone()
            img[0, 0][torch.from_numpy(px).to(img.device)] = 1.0
            if tiled:
                udf_topo, outs = self._udf_tiled(img, tiled)
            else:
                with torch.no_grad():
                    udf_topo, outs = self.udf_net.forward_with_downscale_outs(img)
        udf_all, udf_end, udf_sharp, udf_junc, udf_usm = outs[:5]
        if self.cfg.text == "head":
            if len(outs) < 6:
                raise ValueError("--text head needs a UDF model trained with a text head")
            # usm too: otherwise text cells stay "under-sampled" and repair_topology draws the letters back in
            udf_topo, (udf_all, udf_end, udf_sharp, udf_junc, udf_usm), text_mask, text_boxes = self.mask_text_head(
                outs[5], udf_topo, [udf_all, udf_end, udf_sharp, udf_junc, udf_usm])
        udf_all, udf_end, udf_sharp, udf_junc, usm = (to_numpy(x) for x in (udf_all, udf_end, udf_sharp, udf_junc, udf_usm))
        thr = self.cfg.usm_thr
        usm_mask = (usm.clip(0, 1) < thr) | (udf_all.clip(0, 1) < thr / 3)
        # udf_filter clears isolated weak minima (in place)
        fields = [udf_filter(udf_end), udf_filter(udf_sharp), udf_filter(udf_junc)]
        # key points are found on the 2x output grid, the rest of the pipeline works on the input grid
        keypoints = {k: v / 2 for k, v in detect_keypoints(fields).items()}
        return udf_topo, usm_mask, keypoints, text_boxes, text_mask

    def mask_text_head(self, logits, udf_topo, fields):
        """Text head -> mask; the distance field, key point and under-sampling fields read "nothing here" on text cells
        (normalised value 1 = clipping distance). -> (field, fields, text mask, text boxes of the connected text
        regions in input px)."""
        from scipy import ndimage
        m = to_numpy(torch.sigmoid(logits)) > self.cfg.text_thr            # (2H, 2W)
        m = ndimage.binary_dilation(m, iterations=1)
        mt = torch.from_numpy(m)[None, None]
        node = torch.zeros(udf_topo.shape, dtype=torch.bool)
        for dy in (0, 1):                                                      # node touches up to 4 cells
            for dx in (0, 1):
                node[..., dy:dy + m.shape[0], dx:dx + m.shape[1]] |= mt
        udf_topo = udf_topo.clone()
        udf_topo[node.to(udf_topo.device)] = 1.0
        out = []
        for f in fields:
            f = f.clone()
            f[mt.to(f.device)] = 1.0
            out.append(f)
        # words: text regions merged across letter gaps (about a letter height), as boxes in input px
        lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=6))
        boxes = [(sl[1].start / 2, sl[0].start / 2, sl[1].stop / 2, sl[0].stop / 2)
                 for sl in ndimage.find_objects(lab) if sl is not None]
        return udf_topo, out, m, boxes

    def predict_lines(self, udf_topo):
        """NDC network -> (line map x, line map y, point map, edge maps, line segments)."""
        if self.udf_model.dist_clip != self.ndc_model.dist_clip:
            udf_topo = (udf_topo * self.udf_model.dist_clip).clip(0, self.ndc_model.dist_clip) / self.ndc_model.dist_clip
        else:
            udf_topo = udf_topo.clip(0, 1)
        gsizes = [0.5] if self.udf_model.up_scale else [1]
        base_coord = init_base_coord(udf_topo[..., :-1, :-1], udf_topo.device, gsizes)
        H2, W2 = udf_topo.shape[-2] - 1, udf_topo.shape[-1] - 1
        tiled = self.tile_for(H2 // 2, W2 // 2) if self.udf_model.up_scale else self.tile_for(H2, W2)
        if tiled:
            edge_maps, pt_map = self._ndc_tiled(udf_topo, gsizes, tiled)
            base_coord = base_coord.cpu()
        else:
            with torch.no_grad():
                edge_maps, pt_map = self.ndc_net.forward(udf_topo.to(self.device), gsizes)
        pt_map = to_numpy((pt_map + base_coord).squeeze().permute(1, 2, 0))
        edge_maps = edge_maps.permute(0, 2, 3, 1)[..., :-1].squeeze()
        edge_x, edge_y, _ = pre_to_map(edge_maps)
        edge_xy = torch.stack((edge_x, edge_y), dim=-1)
        lines, linemap_x, linemap_y, edge_xy = map_to_lines(to_numpy(edge_xy), pt_map, refine=self.cfg.refine_edges)
        return linemap_x, linemap_y, pt_map, edge_xy, lines

    def repair_topology(self, edge_xy, pt_map, usm_mask, linemap_x, linemap_y, keypoints):
        lines, _, usm_applied, usm_uncertain = refine_topology(
            to_numpy(edge_xy), pt_map, usm_mask, linemap_x, linemap_y, keypoints,
            down_rate=self.cfg.down_rate, downsample=True, full_auto_mode=True)
        return lines, usm_applied != 0, usm_uncertain

    def group_strokes(self, lines, keypoints):
        """Segments (output canvas coords) -> list of stroke Paths."""
        strokes, _ = simplify_graph(lines_to_segments(lines), keypoints, mode="hybird", skip_len=self.cfg.skip_len,
                                    seed=self.cfg.stroke_seed)
        if self.cfg.rdp:
            strokes = ramerDouglas(strokes, self.cfg.rdp_eps)
        return strokes

    # ------------------------------------------------------------------ all stages

    def __call__(self, image, name=None) -> Vectorization:
        if name is None:
            name = path.splitext(path.basename(image))[0] if isinstance(image, (str, os.PathLike)) else "image"
        t = {}
        t0 = time.time()
        prep = self.load_image(image)
        h, w = prep.image.shape
        udf_topo, usm_mask, keypoints, head_boxes, text_mask = self.predict_distance(prep.tensor)
        clip = 2 * self.udf_model.dist_clip                # field step is half an input pixel = one canvas unit
        distance = to_numpy(udf_topo).astype(np.float32) * clip
        linemap_x, linemap_y, pt_map, edge_xy, raw_lines = self.predict_lines(udf_topo)
        t["networks"] = time.time() - t0
        t1 = time.time()
        lines, usm_applied, usm_uncertain = self.repair_topology(edge_xy, pt_map, usm_mask, linemap_x, linemap_y,
                                                                  keypoints)
        t["topology"] = time.time() - t1
        t1 = time.time()
        strokes = self.group_strokes(lines * 2, keypoints)
        t["strokes"] = time.time() - t1
        t["total"] = time.time() - t0
        text_boxes = head_boxes if self.cfg.text in ("head", "head_image") else prep.text_boxes
        return Vectorization(name=name, strokes=strokes, canvas_size=prep.frame, input_size=(h, w),
                             keypoints=keypoints, raw_lines=raw_lines, lines=lines, usm_applied=usm_applied,
                             usm_uncertain=usm_uncertain, image=prep.image, distance=distance,
                             distance_clip=clip, text_boxes=text_boxes, text_mask=text_mask,
                             timings=t, scale=prep.scale)

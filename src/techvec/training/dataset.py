"""
Training dataset for the UDF network: raster + targets -> one augmented patch per item.

Dataset folder: png/<brush>/<name>.png (rasters per style), svg/<name>.svg (vector target),
gt/<name>.npz (key points, NDC maps; `techvec targets`), img_index.txt (list of names; first 90 % = train).

Optional ann/<brush>/<name>.png (dataset v3, dataset/ann.py): annotation label map; its AnnLabel.TEXT pixels
(text ink not on a line) are the target of the text head. It travels with the raster through every geometric
transform as a fifth image channel. Without it the text target is empty and marked invalid (no text loss).

Item k = round * n + i: image i, augmentation drawn from Generator((seed, round, i)). For training the sampler
puts the epoch into `round`; for validation `round` is the repeat number. seed=None: fresh entropy per item.
"""
from os import listdir
from os.path import exists, isdir, join, splitext

import copy
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset
from tqdm import tqdm

from techvec.dataset.ann import AnnLabel
from techvec.io.svg import open_svg_flatten, path_to_pts
from techvec.udf import lines_to_udf_fast
from techvec.training.augment import (AugmentConfig, Sample, apply_appearance, apply_geometry, apply_pixel_jitter,
                                      sample_params)


class SketchyDataset(Dataset):
    def __init__(self, img_dir, re_idx = False, patch_size = 256, up_scale = False, dist_clip = 8.5, dist_ndc = 3,
                 is_train = True, dist_pt = 3, augment: AugmentConfig = None, seed = None, repeat = 1):
        self.is_train = is_train
        self.grid_size = [1, 0.5]
        self.up_scale = up_scale
        self.augment = augment or AugmentConfig()
        self.seed = seed
        self.repeat = repeat
        self.path_index = join(img_dir, "img_index.txt")
        self.path_gt = join(img_dir, "gt")
        self.path_svg = join(img_dir, "svg")
        self.path_train = join(img_dir, "png")
        self.path_ann = join(img_dir, "ann")
        self.brushes = sorted(b for b in listdir(self.path_train)
                              if "_" not in b and isdir(join(self.path_train, b)) and b.isnumeric())
        self.dist_clip = dist_clip
        self.dist_ndc = dist_ndc
        self.dist_pt = dist_pt
        if not exists(self.path_index) or re_idx:
            print("Log:\tcan't find index file of the dataset or force re-index enabled, start to re-index")
            self.re_index()
        else:
            with open(self.path_index, "r") as f:
                self.img_list = [img.strip("\n") for img in f.readlines()]
        idx = int(len(self.img_list) * 0.9)
        self.img_list = self.img_list[:idx] if is_train else self.img_list[idx:]
        self.patch_size = patch_size
        self.kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]).astype(np.uint8)

    def re_index(self):
        """Images present in every brush folder and with a gt file, in random order -> img_index.txt."""
        print("Log:\tscaning %s..." % self.brushes)
        train_list1 = []
        for b in self.brushes:
            scaned_img = listdir(join(self.path_train, b))
            if len(train_list1) == 0:
                train_list1 = copy.deepcopy(scaned_img)
            else:
                for i in range(len(train_list1) - 1, -1, -1):
                    s = train_list1[i]
                    if s not in scaned_img or ".png" not in s:
                        train_list1.pop(i)
        gt_list = listdir(self.path_gt)
        train_list2 = [s for s in tqdm(train_list1) if splitext(s)[0] + ".npz" in gt_list]
        np.random.default_rng(0).shuffle(train_list2)
        with open(self.path_index, "w") as f:
            f.write("\n".join(train_list2))
        self.img_list = train_list2

    def __len__(self):
        return len(self.img_list) * self.repeat

    # ------------------------------------------------------------------ augmentation draw

    def rng_for(self, k):
        rnd, i = divmod(k, len(self.img_list))
        rng = np.random.default_rng([self.seed, rnd, i]) if self.seed is not None else np.random.default_rng()
        return rng, i

    def params_for(self, k):
        """The augmentation parameters item k uses (deterministic if the dataset is seeded)."""
        rng, _ = self.rng_for(k)
        return sample_params(self.augment, rng, self.brushes)

    # ------------------------------------------------------------------ item

    def load(self, i, brush):
        """Raster of style `brush` + vector target + gt maps of image i, untransformed."""
        gidx = 1 if self.up_scale else 0
        img = cv2.imread(join(self.path_train, brush, self.img_list[i]), cv2.IMREAD_UNCHANGED)
        if img.shape[2] == 4:
            # alpha 255 is reserved for the area uncovered by rotation (made transparent later)
            img[..., 3][img[..., 3] == 255] = 254
        ann = join(self.path_ann, brush, self.img_list[i])
        self._has_text = exists(ann)
        if self._has_text and img.ndim == 3 and img.shape[2] == 4:
            lab = cv2.imread(ann, cv2.IMREAD_UNCHANGED)
            img = np.concatenate([img, ((lab == AnnLabel.TEXT) * 254).astype(np.uint8)[..., None]], axis=-1)
        paths, canvas_size = open_svg_flatten(join(self.path_svg, self.img_list[i].replace('.png', '.svg')))
        pts, _ = path_to_pts(paths)
        gts = np.load(join(self.path_gt, self.img_list[i].replace(".png", ".npz")).strip("\n"), allow_pickle = True)
        end_pt = np.array(gts['end_point'][gidx])
        sharp_pt = np.array(gts['sharp_turn'][gidx])
        t_pt = np.array(gts['T'][gidx])
        x_pt = np.array(gts['X'][gidx])
        star_pt = np.array(gts['star'][gidx])
        edge_x, edge_y = gts["edge_x"][gidx], gts["edge_y"][gidx]
        pts_list = [cat_all_pts([end_pt, sharp_pt, t_pt, x_pt, star_pt]), end_pt, sharp_pt,
                    cat_all_pts([t_pt, x_pt, star_pt])]
        assert img.shape[:2] == canvas_size
        return Sample(img, pts, pts_list, np.stack((edge_x, edge_y), axis = -1), gts["pt_map"][gidx],
                      gts["under_sampled"][gidx], np.logical_or(edge_x, edge_y).astype(int), canvas_size)

    def __getitem__(self, k):
        rng, i = self.rng_for(k)
        p = sample_params(self.augment, rng, self.brushes)
        gsize = self.grid_size[1 if self.up_scale else 0]
        s = apply_geometry(self.load(i, p.brush), p, self.augment, gsize, self.patch_size)
        text = None
        if s.img.ndim == 3 and s.img.shape[2] == 5:
            # text channel: > half after interpolation, and not in the area uncovered by rotation (alpha 255)
            text = (s.img[..., 4] > 127) & (s.img[..., 3] != 255)
            s.img = np.ascontiguousarray(s.img[..., :4])
        img = apply_appearance(s.img, p)
        out = self.targets(img, s, gsize, p)
        k = int(round(1 / gsize))                    # text target on the key point grid (2x input if up_scale)
        hw = (self.patch_size * k, self.patch_size * k)
        if text is None:
            out["text"] = torch.zeros((1,) + hw)
            out["text_valid"] = torch.tensor(0.0)
        else:
            t = np.kron(text.astype(np.float32), np.ones((k, k), np.float32)) if k > 1 else text.astype(np.float32)
            out["text"] = torch.from_numpy(t[None, :hw[0], :hw[1]].copy())
            out["text_valid"] = torch.tensor(1.0)
        out["text_crop"] = torch.tensor(float(p.text_crop))   # window was centred on text (--text_crop)
        return out

    def targets(self, img, s: Sample, gsize, p):
        """Augmented patch -> input tensor + training targets (distance fields, masks, NDC maps)."""
        edge_maps_x = s.edge_maps[:, :, 0].squeeze()
        edge_maps_y = s.edge_maps[:, :, 1].squeeze()
        edge_maps_np = edge_maps_x + 2 * edge_maps_y
        size_real = (int(self.patch_size / gsize), int(self.patch_size / gsize))
        if len(s.pts_path) == 0:
            # should not happen (the crop prefers windows with edges); keep training going
            print("Warning:\tempty patch, please check if the image is blank")
            udf_np = np.ones((size_real[0] + 1, size_real[1] + 1)) * self.dist_clip
        else:
            udf_np, _ = lines_to_udf_fast(s.pts_path, size_real, gsize)
        # under-sampled regions as a distance field too
        udf_usm_np = cv2.distanceTransform(1 - s.usm.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        stroke_mask_np = udf_np <= self.dist_clip
        edge_maps_xy = np.logical_or(edge_maps_x, edge_maps_y)
        edge_mask_np = cv2.dilate(edge_maps_xy.astype(np.uint8), self.kernel, iterations = 1).astype(bool)
        pt_mask1_np = (udf_np <= self.dist_pt)[:-1, :-1]
        usm_mask_np = udf_usm_np <= self.dist_pt * 1.5

        img = apply_pixel_jitter(to_tensor((img / 255).copy()).float(), p)
        udf_np = (udf_np.clip(0, self.dist_clip) / self.dist_clip).clip(0, 1)
        udf_usm_np = (udf_usm_np.clip(0, self.dist_pt * 1.5) / self.dist_pt * 1.5).clip(0, 1)
        udf = to_tensor(udf_np.copy()).float()
        topo_mask = to_tensor(stroke_mask_np.copy()).bool()
        edge_mask = to_tensor(edge_mask_np.copy()).bool()
        pt_mask1 = to_tensor(pt_mask1_np.copy()).float()
        usm_mask = to_tensor(usm_mask_np.copy()).bool()
        edge_map = to_tensor(edge_maps_np.copy()).float()
        pt_map = to_tensor(s.pt_map.copy()).float()
        udf_usm = to_tensor(udf_usm_np.copy()).float()
        skel = to_tensor(s.skel.copy()).float()
        udf_all_pt, gt_all_pt, coord_all_pt, mask_all_pt = self.pt_to_tensor(s.pts_list[0], size_real, gsize)
        udf_end_pt, gt_end_pt, coord_end_pt, mask_end_pt = self.pt_to_tensor(s.pts_list[1], size_real, gsize)
        udf_sharp_pt, gt_sharp_pt, coord_sharp_pt, mask_sharp_pt = self.pt_to_tensor(s.pts_list[2], size_real, gsize)
        udf_junc_pt, gt_junc_pt, coord_junc_pt, mask_junc_pt = self.pt_to_tensor(s.pts_list[3], size_real, gsize)
        return {
            'img': img,
            'udfs': [udf, udf_all_pt, udf_end_pt, udf_sharp_pt, udf_junc_pt],
            'udf_masks': [topo_mask, pt_mask1, mask_all_pt, mask_end_pt, mask_sharp_pt, mask_junc_pt],
            'udf_gts': [gt_all_pt, gt_end_pt, gt_sharp_pt, gt_junc_pt],
            'ndc_gts': [edge_map, pt_map, udf_usm, skel],
            'ndc_mask': [edge_mask, usm_mask],
            'coords': [coord_all_pt, coord_end_pt, coord_sharp_pt, coord_junc_pt],
        }

    # ------------------------------------------------------------------ key point targets

    def pt_to_tensor(self, keypt, canvas_size, gsize):
        mask_clip = self.dist_pt
        udf_pt, gt, coord = pt_to_udf(keypt, canvas_size, self.dist_pt, gsize)
        mask_pt = np.zeros_like(udf_pt) if (udf_pt == 0).all() else udf_pt < mask_clip
        udf_pt = udf_pt.clip(0, mask_clip) / mask_clip
        udf_pt = torch.FloatTensor(np.expand_dims(udf_pt, axis = -1).copy()).permute(2, 0, 1)
        gt = torch.Tensor(np.expand_dims(gt, axis = -1).copy()).permute(2, 0, 1)
        coord = torch.FloatTensor(coord.copy()).permute(2, 0, 1)
        mask_pt = torch.Tensor(np.expand_dims(mask_pt, axis = -1).copy()).permute(2, 0, 1).to(bool)
        return udf_pt, gt, coord, mask_pt


def cat_all_pts(pts):
    pts = [p for p in pts if len(p) > 0]
    return np.concatenate(pts, axis = 0) if len(pts) > 0 else pts


def to_tensor(img_np):
    return T.ToTensor()(img_np)


def pt_to_udf(pt, canvas_size, dist_clip, gsize):
    """Key points (x, y) -> (distance field, boolean point map, exact coordinates per cell) on the target grid."""
    h, w = canvas_size
    xs = np.arange(0, w) + 0.5
    ys = np.arange(0, h) + 0.5
    yy, xx = np.meshgrid(ys, xs, indexing = 'ij')
    coord = np.stack((yy, xx), axis = -1)
    if len(pt) == 0:
        udf = np.ones((h, w)) * dist_clip
        gt = np.zeros((h, w), dtype = bool)
    else:
        pt = pt / gsize
        pt_i = pt.copy().astype(int)
        pt_c = pt.copy()
        pt_i[pt_i[:, 0] >= w, 0] = w - 1
        pt_i[pt_i[:, 1] >= h, 1] = h - 1
        pt_i[:, [0, 1]] = pt_i[:, [1, 0]]
        gt = np.zeros((h, w), dtype = bool)
        gt[tuple(pt_i.T.astype(int))] = True
        pt_c[:, [0, 1]] = pt_c[:, [1, 0]]
        for idx in range(len(pt_i)):
            i, j = pt_i[idx]
            coord[i, j, ...] = pt_c[idx]
        # the scale of the field does not matter for local-maximum key point extraction
        udf = cv2.distanceTransform(1 - gt.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * gsize
        coord = coord * gsize
    return udf, gt, coord

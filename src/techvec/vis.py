"""Debug / training visualisations."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from techvec.inference.keypoints import KEYPOINT_TYPES, detect_keypoints

# drawing colours per key point type (RGB): end point green, sharp turn red, junction blue
KEYPOINT_COLORS = {"end_point": (0, 255, 0), "sharp_turn": (255, 0, 0), "junc": (0, 0, 255)}


def udf_to_hm(udf):
    return 255 - udf.clip(0, 1).squeeze() * 255


def blend_heatmaps(img, hm, alpha = 0.3):
    # visualize the heatmap
    hm = cv2.applyColorMap(hm.astype(np.uint8), cv2.COLORMAP_HOT)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    # blend sketch and heatmap
    res = (img * (1 - alpha) + hm * alpha)
    return res.astype(np.uint8)


def draw_cross(res, cd, color):
    if len(cd) > 0:
        cd = cd.copy()
        # this function need hw format!
        cd[:, (0, 1)] = cd[:, (1, 0)]
        cd_center = tuple(cd.T)
        res[cd_center] = color
    return res


def blend_skeletons(skel_gt, skel_pre, alpha = 0.5, usm_mode = False):
    green = np.array([0, 255, 0])
    red = np.array([255, 0, 0])
    blue = np.array([0, 0, 255])
    black = np.array([0, 0, 0])
    white = np.array([255, 255, 255])
    if usm_mode:
        usm, usm_gt = skel_pre
        if len(skel_gt.shape) == 2:
            svg_img = np.expand_dims(skel_gt, axis = -1).repeat(3, axis = -1)
        else:
            assert len(skel_gt.shape) == 3
            svg_img = skel_gt
        usm_img = np.array([white, red])
        usm_gt_img = np.array([white, blue])
        usm_img = usm_img[usm]
        usm_gt_img = usm_gt_img[usm_gt]
        h, w, _ = svg_img.shape
        usm_gt_img = cv2.resize(usm_gt_img, (w, h), interpolation = cv2.INTER_NEAREST)
        usm_img = cv2.resize(usm_img, (w, h), interpolation = cv2.INTER_NEAREST)
        svg_img = (svg_img * alpha  + usm_gt_img * (1 - alpha))
        svg_img = (svg_img * alpha  + usm_img * (1 - alpha))
        return svg_img.astype(np.uint8)
    else:
        skel_gt_img = np.array([white, black])
        skel_pre_img = np.array([white, green])
        skel_gt_img = skel_gt_img[skel_gt]
        skel_pre_img = skel_pre_img[skel_pre]
        return (skel_gt_img * alpha  + skel_pre_img * (1 - alpha)).astype(np.uint8)


def overlay_keypoints(sketch, udfs, udf_all=None, max_points=1000):
    """Detect key points in `udfs` and draw them on `sketch` (optionally over a heatmap of `udf_all`).

    Returns (image, keypoints) like detect_keypoints. Former plot_udf_coord_numpy.
    """
    assert isinstance(udfs, list)
    res = sketch.copy()
    if udf_all is not None:
        res = blend_heatmaps(res, udf_to_hm(udf_all))
    keypoints = detect_keypoints(udfs, max_points)
    for name in KEYPOINT_TYPES[:len(udfs)]:
        res = draw_cross(res, keypoints[name], np.array(KEYPOINT_COLORS[name]))
    return res, keypoints


def draw_keypoints(img, keypoints, input_size):
    """Draw key points (network input coordinates) as crosses on an image of any size."""
    colors = {"sharp_turn": np.array([0, 255, 0]), "end_point": np.array([255, 0, 0]), "junc": np.array([0, 0, 255])}
    h, w = input_size
    hh, ww = img.shape[0], img.shape[1]
    ratio = hh / h
    assert abs(ratio - ww / w) < 1
    for key, value in keypoints.items():
        cd = (value * ratio).astype(int)
        if len(cd) > 0:
            cd[cd[:, 0] >= ww] = ww - 1
            cd[cd[:, 1] >= hh] = hh - 1
        img = draw_cross(img, cd, colors[key])
    return img


def lines_image(lines, size):
    """(2n, 2) segment end points (x, y) -> white RGB image of `size` (h, w) with the segments in black."""
    h, w = size
    img = np.full((h, w, 3), 255, np.uint8)
    for a, b in zip(lines[0::2], lines[1::2]):
        cv2.line(img, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), (0, 0, 0), 1,
                 cv2.LINE_AA)
    return img


def save_debug_files(res, out_dir, name):
    """Intermediate results of one Vectorization: NDC lines before / after topology repair (SVG), strokes in random
    colours, the network input, and the repaired regions with the key points (PNG)."""
    from techvec.io.svg import lines_to_svg, write_strokes_svg
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = res.input_size
    lines_to_svg(res.raw_lines * 2, w * 2, h * 2, str(out_dir / f"{name}_raw.svg"))
    lines_to_svg(res.lines * 2, w * 2, h * 2, str(out_dir / f"{name}_refine.svg"))
    write_strokes_svg(res.strokes, res.canvas_size, out_dir / f"{name}_strokes.svg", colors="random")
    Image.fromarray(cv2.resize(res.image, (w * 2, h * 2), interpolation=cv2.INTER_AREA)).save(out_dir / f"{name}.png")
    usm = blend_skeletons(lines_image(res.raw_lines * 2, (h * 2, w * 2)),
                          (res.usm_applied.astype(int), (res.usm_uncertain != 0).astype(int)), usm_mode=True)
    usm = draw_keypoints(usm, res.keypoints, res.input_size)
    Image.fromarray(usm.astype(np.uint8)).save(out_dir / f"{name}_usm.png")

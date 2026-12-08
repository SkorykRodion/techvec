"""Key points from the predicted distance field / heatmaps."""

from skimage.feature import peak_local_max
import cv2
import numpy as np



def get_coords_from_heatmap(heatmap, dist = 2, pt_num = 50, thr_rel = 0.5, debug = False):
    '''
    Given,
        heatmap, 2D numpy array that could be a heatmap or a unsigned distance filed
            the rest parameters are not suggested to change, at least they work pretty well under current
            dectection task...
    Return,
        the keypoint extracted from the given input
    '''
    if debug:
        print("Log:\tgetting coords from UDF")

    # peak the local maximum from the heatmap, this is another candidate set of real keypoints
    coords = peak_local_max(heatmap, min_distance=dist, exclude_border = False, threshold_rel = thr_rel)
    if len(coords) > pt_num:
        coords = coords[np.argsort(heatmap[tuple(coords.T)])[-pt_num:]]
    if len(coords) > 0:
        coords[:, [0, 1]] = coords[:, [1, 0]]
    
    if debug:
        print("Log:\tDone")

    return coords


def to_img_coord(hm, dist = 2, pt_num = 50, thr_rel = 50):
    hm = hm.clip(0, 255)
    ### this output is xy ###
    cd = get_coords_from_heatmap(hm, dist, pt_num, thr_rel)
    return cd    


def udf_filter(udf, thr = 0.99):
    udf = udf.clip(0, 1)
    udf_mask = udf < thr
    res_mask = np.zeros(udf_mask.shape).astype(bool)
    _, regs = cv2.connectedComponents(udf_mask.astype(np.uint8), connectivity = 4)
    for r in np.unique(regs):
        if r == 0: continue
        m = regs == r
        if udf[m].min() > 0.1:
            res_mask[m] = True
    udf[res_mask] = 1
    return udf


KEYPOINT_TYPES = ("end_point", "sharp_turn", "junc")
KEYPOINT_THRESHOLDS = (0.8, 0.8, 0.5)   # relative peak threshold per type


def detect_keypoints(udfs, max_points=1000, names=KEYPOINT_TYPES, thresholds=KEYPOINT_THRESHOLDS):
    """Key point coordinates (x, y) from per-type distance fields: local maxima of 1 - udf.

    udfs: list of 2D arrays in [0, 1], one per type, in the order of `names`.
    Returns {name: (n, 2) int array}.
    """
    assert len(udfs) <= len(names)
    return {names[i]: to_img_coord(255 - udfs[i].clip(0, 1) * 255, pt_num=max_points, thr_rel=thresholds[i])
            for i in range(len(udfs))}

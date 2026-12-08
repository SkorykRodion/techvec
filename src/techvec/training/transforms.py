"""Low-level geometric operations on training samples: images, edge / point maps, SVG point arrays.

Randomness only through an explicit numpy Generator (crop window choice); see augment.py for what is applied when."""

import numpy as np
from scipy.ndimage import rotate
from svgpathtools import Line


def flip_edge(edge_map, axis):
    '''
    flip numpy array along given axis, the input edge map should has shape like (H, W, 2)
    the last channel stores the edge flag along different 
    '''
    edge_map_x = edge_map[:, :, 0]
    edge_map_y = edge_map[:, :, 1]
    if axis == 'x':
        # flip along x-aixs
        edge_map_x = np.flip(edge_map_x, axis = 0)
        edge_map_y = np.flip(edge_map_y, axis = 0)
        # but move y along y-axis!
        # this is based on how you understand the flip and roll
        edge_map_x = np.roll(edge_map_x, 1, axis = 0) 
        res = np.stack((edge_map_x, edge_map_y), axis = -1)
    elif axis == 'y':
        # flip along y-aixs
        edge_map_x = np.flip(edge_map_x, axis = 1)
        edge_map_y = np.flip(edge_map_y, axis = 1)
        # but move x along y-axis!
        edge_map_y = np.roll(edge_map_y, 1, axis = 1) 
        res = np.stack((edge_map_x, edge_map_y), axis = -1)
    else:
        raise ValueError("not supported mode %s!"%axis)
    return res


def flip_keypt_map(keypt_map, axis, canvas_size, index = 'xy'):
    h, w = canvas_size
    # move image center to 0, 0
    h_offset, w_offset = get_hw_offset((0, 0, h, w))
    offset = np.array([[[w_offset, h_offset]]])

    # convert ij index to xy
    if index == 'ij':
        keypt_map[:,:,[0, 1]] = keypt_map[:,:,[1, 0]]
    else:
        if index != 'xy':
            raise ValueError("index mode should only be xy or ij")

    # move origin point to the center of the canvas
    # res = keypt_map[:-1, :-1, ...]
    res = keypt_map
    res = res - offset

    if axis == 'y' :
        res[:, :, 0] = res[:, :, 0] * -1
        res = np.flip(res, axis = 1)
        # res = np.roll(res, -1, axis = 1)
    elif axis == 'x':
        res[:, :, 1] = res[:, :, 1] * -1
        res = np.flip(res, axis = 0)
        # res = np.roll(res, -1, axis = 0)
    else:
        raise ValueError("unsupported axis %s!"%axis)

    # move image center back
    res += offset
    # keypt_map[:-1, :-1, ...] = res
    
    if index == 'ij':
        res[:,:,[0, 1]] = res[:,:,[1, 0]]
    return res


def _window_sums(edge, size):
    """patch: sums of edge[i:i+size, j:j+size] for all valid (i, j) via an integral image."""
    ii = np.zeros((edge.shape[0] + 1, edge.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = np.cumsum(np.cumsum(edge.astype(np.int64), axis=0), axis=1)
    return ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]


def random_bbox(rng, canvas_size, gsize = 1, bbox_size = 256, edge_maps = None, junc_pts = None, udf_mode = False,
                p_junction = 0.8):
    """
    patch: vectorised replacement for upstream's per-pixel scan (the original). Same selection rules:
    candidate windows on a jittered sparse grid (the original's random `visited` blocks), keep windows
    that contain edges (3 conditions as before), prefer windows with junctions (p = 0.8), otherwise
    sample from the denser half. The original scanned every position in a Python loop, which took
    seconds per sample on 0.5 px grids and made data loading the training bottleneck.
    """
    bbox_size += 1
    h, w = canvas_size
    if bbox_size >= h or bbox_size >= w:
        raise ValueError("input image should not smaller than the bounding box")
    edge = np.logical_or(edge_maps[:, :, 0], edge_maps[:, :, 1])
    h, w = edge.shape
    assert h == int(canvas_size[0] / gsize)
    assert w == int(canvas_size[1] / gsize)
    if udf_mode:
        bbox_size = int((bbox_size - 1) / gsize) + 1
    H, W = h - bbox_size + 1, w - bbox_size + 1
    s_full = _window_sums(edge, bbox_size)            # (H, W)
    s_less = _window_sums(edge, bbox_size - 1)        # (H + 1, W + 1)
    # jittered sparse grid of candidate anchors, step ~ U[search_step/16, search_step/8)
    search_step = min(h - bbox_size, w - bbox_size)
    lo = max(1, int(search_step / 16)); hi = max(lo + 1, int(search_step / 8))
    step = int(rng.integers(lo, hi))
    ii = np.arange(rng.integers(0, step), H, step)
    jj = np.arange(rng.integers(0, step), W, step)
    I, J = np.meshgrid(ii, jj, indexing="ij")
    I, J = I.ravel(), J.ravel()
    I_, J_ = I - (I % 2), J - (J % 2)
    ok = (s_full[I, J] > 0) & (s_less[I, J] > 0) & (s_less[I_, J_] > 0)
    anchors = np.stack([I[ok], J[ok]], axis=1)
    flag_nums = s_full[I[ok], J[ok]]
    have_juncs = np.zeros(len(anchors), dtype=bool)
    if junc_pts is not None and len(junc_pts) > 0 and len(anchors) > 0:
        pts = np.asarray(junc_pts, dtype=float).reshape(-1, 2)   # (x, y) in image coordinates
        eps = 1e-3
        top = anchors[:, :1] * gsize; left = anchors[:, 1:] * gsize
        bottom = (anchors[:, :1] + bbox_size) * gsize; right = (anchors[:, 1:] + bbox_size) * gsize
        inside = ((pts[None, :, 0] >= left - eps) & (pts[None, :, 0] <= right + eps) &
                  (pts[None, :, 1] >= top - eps) & (pts[None, :, 1] <= bottom + eps))
        have_juncs = inside.any(axis=1)
    if len(anchors) == 0:
        i, j = h - bbox_size, w - bbox_size
        anchors = np.array([[i, j]])
        flag_nums = np.array([edge[i:i+bbox_size, j:j+bbox_size].sum()])
        have_juncs = np.array([False])
    idxs = np.argsort(flag_nums, kind="stable")
    if have_juncs.any() and rng.random() < p_junction:
        idxs = np.intersect1d(np.where(have_juncs)[0], idxs)
    else:
        idxs = idxs[int(len(anchors) / 2):]
    top, left = (int(v) for v in anchors[rng.choice(idxs)])
    if udf_mode:
        if top % 2 != 0: top -= 1
        if left % 2 != 0: left -= 1
    bottom = top + bbox_size
    right = left + bbox_size
    return (top, left, bottom - 1, right - 1), (top, left, bottom, right)


def crop_edge(edge_map, bbox):
    top, left, bottom, right = bbox
    return edge_map[top:bottom, left:right, ...]


def crop_keypt_map(keypt_map, bbox, gsize):
    '''
    Given:
        keypt_map:  A float numpy array with shape (h, w, 2), it stores the 
                    keypoint location in each grid, the locaion of the format
                    (x, y)
        bbox:       A list or tuple that contains the bounding box
    '''
    top, left, bottom, right = bbox
    offset = np.array([[[left * gsize, top * gsize]]])
    res = keypt_map[top:bottom, left:right, ...]
    res = res - offset
    return res


def get_hw_offset(bbox):
    h_min, w_min, h_max, w_max = bbox
    h = h_max - h_min
    w = w_max - w_min
    h_offset = h_min + h / 2
    w_offset = w_min + w / 2
    return h_offset, w_offset


def get_rotate_matrix(ang):
    '''assume ang are degrees'''
    # convert ang from degree to radian
    assert abs(ang) <= 360
    ang = (ang / 360 ) * np.pi *+ 2
    return np.array([[np.cos(ang), -np.sin(ang)],[np.sin(ang), np.cos(ang)]])


def flip_path(pts, axis, canvas_size, index = 'xy'):
    h, w = canvas_size
    h_offset, w_offset = get_hw_offset((0, 0, h, w))

    if index == 'xy':
        offset = np.array([[w_offset, h_offset]])
    elif index == 'ij':
        offset = np.array([[h_offset, w_offset]])
    else:
        raise ValueError("index mode should only be xy or ij")
    if len(pts) == 0:
        return pts
    else:
        res = pts - offset
        if (axis == 'x' and index == 'ij') or (axis == 'y' and index == 'xy'):
            res[:, 0] = res[:, 0] * -1
        elif (axis == 'y' and index == 'ij') or (axis == 'x' and index == 'xy'):
            res[:, 1] = res[:, 1] * -1
        else:
            raise ValueError("unsupported axis %s!"%axis)
        res += offset
        return res


def rotate_pts(pts, canvas_size, ang, index = 'xy'):
    M = get_rotate_matrix(ang)
    h, w = canvas_size
    h_offset, w_offset = get_hw_offset((0, 0, h, w))
    offset = np.array([[w_offset, h_offset]])
    if index == 'ij':
        pts[:, [0, 1]] = pts[:, [1, 0]]
    else:
        if index != 'xy':
            raise ValueError("index mode should only be xy or ij")
    if len(pts) == 0:
        return pts
    else:
        res = pts - offset
        res = np.matmul(M, res.T).T
        res = res + offset
        if index == 'ij':
            res[:, [0, 1]] = res[:, [1, 0]]
        return res


def crop_path(pts, bbox, canvas_size, mode = 'keypt', index = 'xy'):
    top, left, bottom, right = bbox
    h, w = canvas_size
    if len(pts) == 0:
        return pts
    if bottom > h or right > w:
    
        raise ValueError("invalid bounding box")
    if mode == 'keypt':
        eps = 1e-3
        if index == 'xy':
            mask1 = np.logical_and(pts[:, 0] >= left - eps, pts[:, 0] <= right + eps)
            mask2 = np.logical_and(pts[:, 1] >= top - eps, pts[:, 1] <= bottom + eps)
            offset = np.array([[left, top]])
        elif index == 'ij':
            mask1 = np.logical_and(pts[:, 1] >= left - eps, pts[:, 1] <= right + eps)
            mask2 = np.logical_and(pts[:, 0] >= top - eps, pts[:, 0] <= bottom + eps)
            offset = np.array([[top, left]])
        else:
            raise ValueError("index mode should only be xy or ij")
        mask = np.logical_and(mask1, mask2)
        pts_cropped = pts[mask]
        if len(pts_cropped) > 0:
            return pts_cropped - offset
        else:
            return pts_cropped
    elif mode == 'path':
        # this function will only support Line
        offset = np.array([[left, top]])
        pts_crop = []
        end_pts = []
        for i in range(0, len(pts), 2):
            start_pt = pts[i]
            end_pt = pts[i + 1]
            if index == 'ij':
                pts[:, [0, 1]] = pts[:, [1, 0]]
            if index == 'xy' or index == 'ij':
                # pick up the point out of the bounding box
                f1 = pts[i][0] < left
                f2 = pts[i][0] > right
                f3 = pts[i][1] < top
                f4 = pts[i][1] > bottom
                assert (f1 and f2) == False
                assert (f3 and f4) == False
                mask_x1 = np.logical_or(f1, f2)
                mask_y1 = np.logical_or(f3, f4)
                f1 = pts[i + 1][0] < left
                f2 = pts[i + 1][0] > right
                f3 = pts[i + 1][1] < top
                f4 = pts[i + 1][1] > bottom
                assert (f1 and f2) == False
                assert (f3 and f4) == False
                mask_x2 = np.logical_or(f1, f2)
                mask_y2 = np.logical_or(f3, f4)
            else:
                raise ValueError("index mode should only be xy or ij")
            mask_pt1 = mask_x1 or mask_y1
            mask_pt2 = mask_x2 or mask_y2

            # if all two points out of bbox, test if the whole path is also out of bbox
            keep = False
            if mask_pt1 or mask_pt2:
                if (pts[i] == pts[i + 1]).all(): continue
                line0 = Line(complex(*pts[i]), complex(*pts[i+1]))
                line_da = Line(complex(*(left, top)), complex(*(right, top)))
                line_ab = Line(complex(*(left, top)), complex(*(left, bottom)))
                line_bc = Line(complex(*(left, bottom)), complex(*(right, bottom)))
                line_cd = Line(complex(*(right, bottom)), complex(*(right, top)))
                status0 = np.array([len(line0.intersect(line_da)), len(line0.intersect(line_ab)), len(line0.intersect(line_bc)), len(line0.intersect(line_cd))])
                status0_sum = status0.sum()
                status1 = np.array([line0.intersect(line_da), line0.intersect(line_ab), line0.intersect(line_bc), line0.intersect(line_cd)], dtype = object)
                if status0_sum == 2:
                    keep = True
                    new_endpt_t = status1[status0 != 0]
                    start_new = line0.point(new_endpt_t[0][0][0])
                    end_new = line0.point(new_endpt_t[1][0][0])
                    pts[i] = [start_new.real, start_new.imag]
                    pts[i + 1] = [end_new.real, end_new.imag]
                    end_pts.append((start_new.real, start_new.imag))
                    end_pts.append((end_new.real, end_new.imag))
                if status0_sum == 1:
                    keep = True
                    new_endpt_t = status1[status0 != 0]
                    new_pt = line0.point(new_endpt_t[0][0][0])
                    if mask_pt1:
                        pts[i] = [new_pt.real, new_pt.imag]
                    else:
                        pts[i + 1] = [new_pt.real, new_pt.imag]
                    end_pts.append((new_pt.real, new_pt.imag))
            # if only one points or no points out of bbox, keep this path to the crop list
            else:
                keep = True
                if mask_pt1:
                    end_pts.append(pts[i])
                if mask_pt2:
                    end_pts.append(pts[i + 1])

            # record current path if it is labeled
            if keep:
                pts_crop.append(pts[i])
                pts_crop.append(pts[i + 1])

        pts_crop = np.array(pts_crop)
        end_pts = np.array(end_pts)

        if len(pts_crop) > 0:
            pts_crop = pts_crop - offset
            if index == 'ij':
                pts_crop[:, [0, 1]] = pts_crop[:, [1, 0]]
        
        return pts_crop, end_pts
    else:
        raise ValueError("unsupported mode %s!"%mode)


def flip_img(img, axis):
    """axis 'x': flip rows (vertical flip), 'y': flip columns."""
    if axis == 'x':
        axis = 0
    elif axis == 'y':
        axis = 1
    else:
        raise ValueError("Invalid axis format!")
    return np.flip(img, axis = axis)


def rotate_img(img, ang):
    """Rotate about the centre by `ang` degrees, same size, uncovered area filled with 255."""
    return rotate(img, ang, reshape = False, cval = 255.0, order = 3, prefilter = False)

"""Shared operations on NDC grids: masks, kernels, down-sampling, line maps."""

from scipy.signal import convolve2d
import cv2
import numpy as np

from techvec.io.svg import compute_dist_M


def get_pt_mask(edge_map_x, edge_map_y):
    edge_map_x = edge_map_x.astype(bool)
    edge_map_y = edge_map_y.astype(bool)
    grid_mask_x = roll_edge(edge_map_x, -1, 'x').astype(int) + edge_map_x.astype(int)
    grid_mask_y = roll_edge(edge_map_y, -1, 'y').astype(int) + edge_map_y.astype(int)
    grid_mask_all = (grid_mask_x.astype(bool) | grid_mask_y.astype(bool)).astype(float)
    return grid_mask_x.astype(int), grid_mask_y.astype(int), grid_mask_all


def get_valence_np(edge_map_x, edge_map_y):
    edge_map_x = edge_map_x.astype(bool)
    edge_map_y = edge_map_y.astype(bool)
    valence_x, valence_y, pt_mask = get_pt_mask(edge_map_x, edge_map_y)

    # sum up all valences for each grid
    valence_map = valence_x + valence_y
    assert valence_map.max() <= 4

    # should we adjust the counter numbers accrodingly?
    return valence_map, pt_mask


def align_keypt(pt_map, key_pts, valence_map, val, pt_type, idx_to_keypts, thr = 1.5):
    ndc_pts = pt_map[np.where(valence_map == val)].reshape(-1, 2)
    if len(ndc_pts) == 0:
        return key_pts
    pt_idxs = np.array(np.where(valence_map == val)).T # idx are in (i, j) format
    
    # compute distance matrix between to point groups
    # row is the key points
    # column is the ndc grid points
    M_dist = compute_dist_M(ndc_pts, key_pts)
    
    # for each DC vertex, find the closest keypoint
    # M_idx = np.argsort(M_dist, axis = 0)
    M_idx = np.argmin(M_dist, axis = 0)
    # assert ( M_idx[0,:] == np.argmin(M_dist, axis = 0) ).all()

    # get the closest distance for each keypoint
    ndc_pts_update = []
    match_idx = M_dist[M_idx, np.arange(M_dist.shape[1])]
    for i in range(len(match_idx)):
        # update point type map if we find one match
        if match_idx[i] < thr:
            ndc_idx = M_idx[i]
            pt_type[tuple(pt_idxs[ndc_idx].T)] = val
            # this key point is save as (x, y) format
            idx_to_keypts[tuple(pt_idxs[ndc_idx].T)] = key_pts[i]
            ndc_pts_update.append(pt_map[tuple(pt_idxs[ndc_idx].T)])
    return np.array(ndc_pts_update)


def gen_sample_idx(size, ratio, head = True, offset = 0):
    # location could be: head/tail
    assert size % ratio == 0
    if head:
        return np.arange(0 + offset, size, ratio)
    else:
        return np.arange(ratio - (1 + offset), size, ratio)


def roll_by_axis(array, shift = -1, axis = 'x'):
    assert len(array.shape) == 2
    assert shift < 0
    arr = array.copy()
    if axis == 'x':
        arr[0:abs(shift), :] = False
        return np.roll(arr, shift, axis = 0)
    elif axis == 'y':
        arr[:, 0:abs(shift)] = False
        return np.roll(arr, shift, axis = 1)
    else:
        raise ValueError("Axis should only be 'x' or 'y' while get %s"%axis)


def apply_kernel_biase(kernel, axis, size):
    if axis == 'x':
        mask = np.zeros(kernel.shape).astype(bool)
        mask[:, 0:int(size/2)] = True
        kernel[mask] = kernel[mask] * 2
    elif axis == 'y':
        mask = np.zeros(kernel.shape).astype(bool)
        mask[0:int(size/2), :] = True
        kernel[mask] = kernel[mask] * 2
    else:
        assert axis is None
    return kernel


# https://stackoverflow.com/questions/56948729/how-to-create-a-triangle-kernel-in-python
def triangle_kernel(size = 9, biased = None):
    r = np.arange(size)
    kernel1d = (size + 1 - np.abs(r - r[::-1])) / 2
    kernel2d = np.outer(kernel1d, kernel1d)
    kernel2d = apply_kernel_biase(kernel2d, biased, size)
    kernel2d = kernel2d / kernel2d.sum()
    return kernel2d


def downsample_by_axis(in_array, ratio = 2, axis = 'all', return_sum = True, head = True):
    h, w = in_array.shape[0], in_array.shape[1]
    assert h % ratio == 0
    assert w % ratio == 0
    h_new = int(h / ratio)
    w_new = int(w / ratio)
    if axis == 'all':
        down_all = in_array.reshape(h, w_new, ratio).transpose(0,2,1).reshape(h_new, ratio ** 2, w_new).transpose(0,2,1)
        return down_all.sum(axis = -1) if return_sum else down_all
    elif axis == 'x':
        # np.arange(0, h, ratio)
        down_x = in_array[gen_sample_idx(h, ratio, head), :].reshape(h_new, w_new, ratio)
        return down_x.sum(axis = 2) if return_sum else down_x
    elif axis == 'y':
        # np.arange(0, w, ratio)
        down_y = in_array[:, gen_sample_idx(w, ratio, head)].reshape(h_new, ratio, w_new)
        return down_y.sum(axis = 1) if return_sum else down_y
    else:
        raise ValueError("axis could only be one of ['all', 'x', 'y'] but not %s"%axis)


def expand_xy(array, mode = 'xy'):
    if mode == 'x':
        array_ = roll_by_axis(array, axis = 'x')
    elif mode == 'y':
        array_ = roll_by_axis(array, axis = 'y')
    elif mode == 'xy':
        array_ = roll_by_axis(array, axis = 'x') | roll_by_axis(array, axis = 'y')
    else:
        raise ValueError("expand mode only support one of the following options: 'x', 'y', 'xy' while got mode %s"%s)  # noqa: F821  upstream bug, branch never taken
    return array | array_


def get_downsampled_idx(h, w, ratio):
    iis = np.arange(h)
    jjs = np.arange(w)
    iiv, jjv = np.meshgrid(iis, jjs, indexing = 'ij')
    iiv = downsample_by_axis(iiv, ratio, return_sum = False)
    jjv = downsample_by_axis(jjv, ratio, return_sum = False)
    return iiv.flatten(), jjv.flatten()


def _cat_pts(arrs):
    """patch: np.concatenate of polylines that tolerates an empty selection -> (N, 2) float array"""
    arrs = [np.asarray(a, dtype=float).reshape(-1, 2) for a in arrs]
    return np.concatenate(arrs, axis=0) if arrs else np.zeros((0, 2))


def downsample_all(edge_map_x, edge_map_y, pt_map, usm, valence_map, pt_type, lines_map_x = None, 
    lines_map_y = None, ratio = 2, return_lines = True):
    kernel = triangle_kernel(size = 3)
    assert edge_map_x.shape == edge_map_y.shape
    assert edge_map_x.shape == usm.shape
    assert edge_map_x.shape == (pt_map.shape[0], pt_map.shape[1])
    h, w = edge_map_x.shape
    assert h % ratio == 0
    assert w % ratio == 0
    h_down = int(h / ratio)
    w_down = int(w / ratio)
    # expand usm to algin to its downsized version
    usm_pre_down = downsample_by_axis(usm, ratio, 'all') # USM from prediction
    # Image.fromarray(usm.astype(bool)).save("usm_pre_2x.png")
    usm_pre_down = usm_pre_down > 0 # we DON'T need to extend USM maps from the prediction, it has already done so.
    # Image.fromarray(usm_pre_down).save("usm_pre.png")
    # sample edge map along x-axis
    x_down = downsample_by_axis(edge_map_x, ratio, 'x')
    edge_x_down = x_down >= 1
    # edge_x_down = downsample_edge(edge_map_x, edge_map_y, 'x', ratio)
    # edge_x_down = downsample_by_shift(edge_map_x, axis = 'x', ratio = ratio)
    # edge_x_down = downsample_by_conv(edge_map_x, kernel, axis = 'x', ratio = ratio)
    # sample edge map along y-axis
    y_down = downsample_by_axis(edge_map_y, ratio, 'y')
    edge_y_down = y_down >=1
    # edge_y_down = downsample_edge(edge_map_x, edge_map_y, 'y', ratio)
    # edge_y_down = downsample_by_shift(edge_map_y, axis = 'y', ratio = ratio)
    # edge_y_down = downsample_by_conv(edge_map_y, kernel, axis = 'y', ratio = ratio)
    ## compute all USM brought by the downsampling
    valence_down = downsample_by_axis(valence_map, ratio, 'all', return_sum = False)
    pt_type_down = downsample_by_axis(pt_type, ratio, 'all', return_sum = False)
    top_down = x_down
    bottom_down = roll_by_axis(x_down, axis = 'x')
    left_down = y_down
    right_down = roll_by_axis(y_down, axis = 'y')
    # consider any grid contains more than 1 endpoints, or 1 endpoint with any other keypoints as under sampled region 
    usm_valence1 = ((pt_type_down == 1).sum(axis = -1) >= 1)
    usm_valence2 = (pt_type_down == 2).all(axis = -1)
    usm_left_down = (left_down > 1) | usm_valence1 & ~usm_valence2
    usm_top_down = (top_down > 1) | usm_valence1 & ~usm_valence2
    usm_bottom_down = (bottom_down > 1) | usm_valence1 & ~usm_valence2
    usm_right_down = (right_down > 1) | usm_valence1 & ~usm_valence2
    # usm_left_down = left_down > 1
    # usm_top_down = top_down > 1
    # usm_bottom_down = bottom_down > 1
    # usm_right_down = right_down > 1
    usm_4way_down = ((top_down >= 1).astype(int) + (bottom_down >= 1).astype(int) + 
        (left_down >= 1).astype(int) + (right_down >= 1).astype(int)) == 4
    usm_xy_down = (top_down + left_down) > 1
    # make sure the boundary of USM won't contain any under sampling cases
    usm_top_down = expand_xy(usm_top_down, 'x')
    usm_left_down = expand_xy(usm_left_down, 'y')
    usm_4way_down = expand_xy(usm_4way_down, 'xy')
    usm_downsample = usm_left_down | usm_right_down | usm_top_down | usm_bottom_down | usm_4way_down | usm_xy_down
    # check every USM region if it is really contains important structure (contain keypoints)
    usm_ = cv2.resize(usm_downsample.astype(np.uint8), (w, h), interpolation = cv2.INTER_NEAREST).astype(bool)
    _, regions = cv2.connectedComponents(usm_.astype(np.uint8), connectivity = 4)
    for r in np.unique(regions):
        if r == 0: continue
        r_mask = regions == r
        # drop current USM region if it doesn't contain any keypoint or it is too large
        if (pt_type[r_mask] > 0).sum() == 0:
          r_mask = cv2.resize(r_mask.astype(np.uint8), (w_down, h_down), interpolation = cv2.INTER_NEAREST)
          usm_downsample[r_mask] = False
    # Image.fromarray(usm_downsample).save("usm_down.png")
    usm_down = usm_pre_down | usm_downsample
    # usm_down = usm_pre_down
    ## sample pt map
    '''
    this will be kind of difficult...
    so we will need to have a new key point map and a new dual contouring reconstruction method
    '''
    # generate the resmaple idx
    # setting the edge flag by USM
    if return_lines:
        edge_x_down[usm_down] = False
        edge_y_down[usm_down] = False
        # the logic here is really annoying!
        # get line mask
        line_mask = cv2.resize(usm_down.astype(np.uint8), (w, h), interpolation = cv2.INTER_NEAREST).astype(bool)
        usm_down_x = (expand_xy(usm_down, 'x') | usm_down).copy()
        usm_down_y = (expand_xy(usm_down, 'y') | usm_down).copy()
        line_mask_x = cv2.resize(usm_down_x.astype(np.uint8), (w, h), interpolation = cv2.INTER_NEAREST).astype(bool)
        line_mask_y = cv2.resize(usm_down_y.astype(np.uint8), (w, h), interpolation = cv2.INTER_NEAREST).astype(bool)
        line_mask_x_base = line_mask_x.copy()
        line_mask_y_base = line_mask_y.copy()
        line_mask_x[gen_sample_idx(h, ratio, True), :] = False
        line_mask_y[:, gen_sample_idx(w, ratio, True)] = False
        line_mask = line_mask_x | line_mask_y | line_mask
        line_mask_x = line_mask | line_mask_y_base
        line_mask_y = line_mask | line_mask_x_base
        # Image.fromarray(line_mask_x).save("line_mask_x.png")
        # Image.fromarray(line_mask_y).save("line_mask_y.png")
        # Image.fromarray(line_mask).save("line_mask.png")
    ## compute downsampled center point map
    # generate center point map of each super grid
    # edge_x_down_ = edge_x_down.copy()
    # edge_x_down_[0,...] = False
    # edge_y_down_ = edge_y_down.copy()
    # edge_y_down_[..., 0] = False
    # pt_mask_center_ = edge_x_down|np.roll(edge_x_down_, shift = -1, axis = 0)|edge_y_down|np.roll(edge_y_down_, shift=-1, axis=1)
    pt_mask_center_2x = valence_map > 0
    pt_mask_center_2x_v1 = valence_map == 1
    pt_mask_center_2x_v3 = valence_map > 2
    pt_count_center = downsample_by_axis(pt_mask_center_2x, ratio)
    pt_mask_center = pt_count_center > 0 

    pt_count_center_v1 = downsample_by_axis(pt_mask_center_2x_v1, ratio)
    pt_mask_center_v1 = pt_count_center_v1 > 0
    
    pt_count_center_v1[pt_count_center_v1 == 0] = 1
    pt_map_masked_2x = pt_map * (pt_mask_center_2x)[..., np.newaxis]
    pt_map_masked_2x_v1 = pt_map * (pt_mask_center_2x_v1)[..., np.newaxis]
    iiv, jjv = get_downsampled_idx(h, w, ratio)
    
    pt_mask_center_v3 = downsample_by_axis(pt_mask_center_2x_v3, ratio) > 0
    pt_mask_center_v1 = np.logical_xor(pt_mask_center_v1, pt_mask_center_v3) & pt_mask_center_v1
    pt_map_down_center_v1 = pt_map_masked_2x_v1[(iiv, jjv)].reshape(-1, ratio**2, 2).sum(axis = 1).reshape(h_down, w_down, -1) / pt_count_center_v1[...,np.newaxis]
    pt_count_center[~pt_mask_center] = 1
    pt_map_down_center = pt_map_masked_2x[(iiv, jjv)].reshape(-1, ratio**2, 2).sum(axis = 1).reshape(h_down, w_down, -1) / pt_count_center[...,np.newaxis]
    pt_map_down_center = pt_map_down_center * (~pt_mask_center_v1)[..., np.newaxis] + pt_map_down_center_v1 * pt_mask_center_v1[..., np.newaxis]
    
    # pt_mask_center_add = (np.logical_xor(pt_mask_center_, pt_mask_center.astype(bool)) & pt_mask_center_)|(np.logical_xor(pt_mask_center_, pt_mask_center.astype(bool)) & pt_mask_center)
    # pt_map_down_center_add = pt_map[(iiv, jjv)].reshape(-1, ratio**2, 2).mean(axis = 1).reshape(h_down, w_down, -1) * pt_mask_center_add[...,np.newaxis]
    # pt_map_down_center = pt_map_down_center + pt_map_down_center_add
    if return_lines:
        # update top point maps
        pt_mask_top_2x = edge_map_x
        pt_map_top = pt_map * (pt_mask_top_2x)[..., np.newaxis]
        pt_mask_top = downsample_by_axis(pt_mask_top_2x, ratio, axis = 'x', head = True)
        pt_mask_top[pt_mask_top == 0] = 1
        pt_map_down_top = pt_map_top[gen_sample_idx(h, ratio, True), :, ...].reshape(h_down, w_down, ratio, 2).sum(axis = 2) / pt_mask_top[...,np.newaxis]
        # update left point maps
        pt_mask_left_2x = edge_map_y
        pt_map_left = pt_map * (pt_mask_left_2x)[..., np.newaxis]
        pt_mask_left = downsample_by_axis(pt_mask_left_2x, ratio, axis = 'y', head = True)
        pt_mask_left[pt_mask_left == 0] = 1
        pt_map_down_left = pt_map_left[:, gen_sample_idx(w, ratio, True), ...].reshape(h_down, ratio,w_down, 2).transpose(0,2,1,3).sum(axis = 2) / pt_mask_left[...,np.newaxis]
        # update bottom point maps
        pt_mask_bottom_2x = roll_by_axis(edge_map_x, axis = 'x')
        pt_map_bottom = pt_map * (pt_mask_bottom_2x)[..., np.newaxis]
        pt_mask_bottom = downsample_by_axis(pt_mask_bottom_2x, ratio, axis = 'x', head = False)
        pt_mask_bottom[pt_mask_bottom == 0] = 1
        pt_map_down_bottom = pt_map_bottom[gen_sample_idx(h, ratio, False), :, ...].reshape(h_down, w_down, ratio, 2).sum(axis = 2) / pt_mask_bottom[...,np.newaxis]    
        # update right point maps
        pt_mask_right_2x = roll_by_axis(edge_map_y, axis = 'y')
        pt_map_right = pt_map * (pt_mask_right_2x)[..., np.newaxis]
        pt_mask_right = downsample_by_axis(pt_mask_right_2x, ratio, axis = 'y', head = False)
        pt_mask_right[pt_mask_right == 0] = 1
        pt_map_down_right = pt_map_right[:, gen_sample_idx(w, ratio, False), ...].reshape(h_down, ratio, w_down, 2).transpose(0,2,1,3).sum(axis = 2) / pt_mask_right[...,np.newaxis]
        # extract the polylines need to be reserved
        
        l1 = lines_map_x[line_mask_x]
        l1 = _cat_pts(l1[l1 != False])
        l2 = lines_map_y[line_mask_y]
        l2 = _cat_pts(l2[l2 != False])
        lines_reserved = np.concatenate((l1, l2), axis = 0)
        
        # lines_to_svg(lines_reserved, 512, 512, "line_reserved.svg")
        # reconstruct from the downsampled UDF
        edge_map_down = cut_branch(np.stack((edge_x_down, edge_y_down), axis = -1))
        edge_x_down = edge_map_down[..., 0]
        edge_y_down = edge_map_down[..., 1]
        usm_down = expand_xy(usm_down)
        lines_down = []
        for i in range(h_down):
            for j in range(w_down):
                # test x-axis direction
                if edge_x_down[i][j] and i != 0:
                    # at the top USM boundary
                    if usm_down[i - 1][j] == False and usm_down[i][j] and (pt_map_down_center[i - 1][j] != pt_map_down_top[i][j]).any():
                        lines_down.append(pt_map_down_center[i - 1][j])
                        lines_down.append(pt_map_down_top[i][j])
                    # at the bottom USM boundary
                    elif usm_down[i - 1][j] and usm_down[i][j] == False and (pt_map_down_bottom[i - 1][j] != pt_map_down_center[i][j]).any():
                        lines_down.append(pt_map_down_bottom[i - 1][j])
                        lines_down.append(pt_map_down_center[i][j])
                    # no USM boudnary
                    elif usm_down[i - 1][j] == False and usm_down[i][j] == False and (pt_map_down_center[i - 1][j] != pt_map_down_center[i][j]).any():
                        lines_down.append(pt_map_down_center[i - 1][j])
                        lines_down.append(pt_map_down_center[i][j])
                    elif usm_down[i - 1][j] and usm_down[i][j] and (pt_map_down_bottom[i - 1][j] != pt_map_down_top[i][j]).any():
                        lines_down.append(pt_map_down_bottom[i - 1][j])
                        lines_down.append(pt_map_down_top[i][j])    
                if edge_y_down[i][j] and j != 0: # edge map y
                    # at the left USM boundary
                    if usm_down[i][j - 1] == False and usm_down[i][j] and (pt_map_down_center[i][j - 1] != pt_map_down_left[i][j]).any():
                        lines_down.append(pt_map_down_center[i][j - 1])
                        lines_down.append(pt_map_down_left[i][j])
                    # at the right USM boundary
                    elif usm_down[i][j - 1] and usm_down[i][j] == False and (pt_map_down_right[i][j - 1] != pt_map_down_center[i][j]).any():
                        lines_down.append(pt_map_down_right[i][j - 1])
                        lines_down.append(pt_map_down_center[i][j])
                    # no USM boudnary
                    elif usm_down[i][j - 1] == False and usm_down[i][j] == False and (pt_map_down_center[i][j - 1] != pt_map_down_center[i][j]).any():
                        lines_down.append(pt_map_down_center[i][j - 1])
                        lines_down.append(pt_map_down_center[i][j])
                    elif usm_down[i][j - 1] and usm_down[i][j] and (pt_map_down_right[i][j - 1] != pt_map_down_left[i][j]).any():
                        lines_down.append(pt_map_down_right[i][j - 1])
                        lines_down.append(pt_map_down_left[i][j])
        # combine all results and return
        # patch: either part can be empty (np.array([]) is 1-D) -> keep everything as (N, 2) points
        lines_down = np.asarray(lines_down, dtype=float).reshape(-1, 2)
        # lines_to_svg(lines_down, 512, 512, "line_down.svg")
        # lines_res = lines_down
        lines_res = np.concatenate((lines_reserved, lines_down), axis = 0)
        line = lines_down

        return lines_res
    else:
        return edge_x_down, edge_y_down, usm_down, pt_map_down_center


def roll_edge(edge, shift, axis):
    assert len(edge.shape) == 2
    assert shift != 0
    edge_ = edge.copy().astype(bool)
    if axis == 'x':
        if shift > 0:
            edge_[-shift:, :] = False
        else:
            edge_[:-shift, :] = False
        return np.roll(edge_, shift = shift, axis = 0)
    elif axis == 'y':
        if shift > 0:
            edge_[:, -shift:] = False
        else:
            edge_[:, :-shift] = False
        return np.roll(edge_, shift = shift, axis = 1)
    else:
        raise ValueError("axis could only be x or y but got %s"%axis)


def logical_minus(a, b):
    assert a.shape == b.shape
    assert a.dtype == bool
    assert b.dtype == bool
    return a^b&a


def cut_branch(edge_map):
    edge_x = edge_map[..., 0]
    edge_y = edge_map[..., 1]
    cross_k = np.array([[0,1,0],[1,1,1],[0,1,0]]).astype(np.uint8)
    val_map, _ = get_valence_np(edge_x, edge_y)
    end_map = val_map == 1
    junc_map = val_map > 2
    branch_map = convolve2d(end_map.astype(float), cross_k, mode = 'same', boundary = 'fill', fillvalue = 0) > 0
    branch_map = branch_map & junc_map
    branch_map = cv2.dilate(branch_map.astype(np.uint8), cross_k, iterations = 1 ) > 0
    branch_map = branch_map & end_map
    edge_x_ = logical_minus(edge_x, branch_map)
    edge_y_ = logical_minus(edge_y, branch_map)
    branch_map_ = logical_minus(branch_map, edge_x | edge_y)
    edge_x = logical_minus(edge_x_, roll_edge(branch_map_, 1, 'x'))
    edge_y = logical_minus(edge_y_, roll_edge(branch_map_, 1, 'y'))
    return np.stack((edge_x, edge_y), axis = -1)


def linemap_to_lines(lines_map_x, lines_map_y):
    lines_x = lines_map_x[np.where(lines_map_x != False)]
    lines = []
    if len(lines_x) > 0:
        lines_x = np.concatenate(lines_x)
        lines.append(lines_x)
    lines_y = lines_map_y[np.where(lines_map_y != False)]
    if len(lines_y) > 0:
        lines_y = np.concatenate(lines_y)
        lines.append(lines_y)
    if len(lines) == 2:
        lines = np.concatenate((lines_x, lines_y), axis = 0)
    elif len(lines) ==1:
        lines = lines[0]
    else:
        raise ValueError("irregular line maps!")
    return lines.reshape(-1, 2)


def pt_num(pt):
    if len(pt.shape) == 1:
        return 0 if pt.shape[0] == 0 else 1
    if len(pt.shape) == 2: 
        return len(pt)

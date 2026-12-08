"""Unsigned distance field from line segments."""

import edge_distance_aabb
import numpy as np


def lines_to_udf_fast(pts, canvas_size, grid_size):
    '''
    Given:
        pts, 2N x 2 array, contains start/end point pairs of polylines
        canvas_size, 2 x 1 tuple, (height, width) of the target canvas
    Return:
        udf, h+1 x w+1 array, the unsigned distance field computed based on the given polyline
        grad, h+1 x w+1 x 2 array, the corresponding gradient map
    we assume the vector image and raster image has the same canvas size, so when converting from image domain
    to dual contouring domain we need to expand each pixel/grid into 4 distance sampling points. That is why
    increasing the height and width by 1 and shift the coordinate by half of the grid size when we generate the xs ys 
    '''
    h, w  = canvas_size
    hg = int(h * grid_size)
    wg = int(w * grid_size)
    xs = np.linspace(start = 0, stop = wg, num = w + 1)
    ys = np.linspace(start = 0, stop = hg, num = h + 1)
    pts_grid = np.stack(np.meshgrid(xs, ys, indexing='xy'), axis = -1).reshape(-1, 2)
    pts_grid = np.ascontiguousarray(pts_grid)
    line_segments = np.arange( pts.shape[0] ).reshape(-1,2)
    line_segments = np.ascontiguousarray(line_segments)
    pts = np.ascontiguousarray(pts)
    udf, closest_pt = edge_distance_aabb.AABBDistances( pts_grid, pts, line_segments )
    
    # compute the gradient
    pts_grid = pts_grid.reshape(h + 1, w + 1, 2)
    closest_pt = closest_pt.reshape(h + 1, w + 1, 2)
    grad = (pts_grid - closest_pt)
    norm_len = np.sqrt((grad * grad).sum(axis = -1, keepdims = True))
    eps = 1e-10
    norm_len[norm_len < eps] = eps
    grad = grad / norm_len
    
    return udf.reshape(h + 1, w + 1),  grad


def distances_to_edges(pts, edges):
    """Distances and unit gradients from points to line segments.

    pts: 2 x N (x, y of N points); edges: M x 2 x 2 (two end points per segment).
    -> (distances M x N, gradients M x 2 x N: from the nearest point of each segment towards the point, 0 where the
    point lies on the segment)."""
    pts = np.asarray(pts, float)
    edges = np.asarray(edges, float)
    N = pts.shape[0]
    assert len(pts.shape) == 2 and pts.shape[0] == N
    assert edges.shape[-2] == 2 and edges.shape[-1] == N

    # p: point, a / b: end points. t = dot(p - a, b - a) / |b - a|^2 < 0: nearest is a; > 1: b; else the projection
    p_a = pts[np.newaxis, ...] - edges[..., :, 0, :, np.newaxis]          # edges x coords x points
    p_b = pts[np.newaxis, ...] - edges[..., :, 1, :, np.newaxis]
    b_a = edges[..., :, 1, :] - edges[..., :, 0, :]                       # edges x coords
    d = b_a / (b_a ** 2).sum(-1)[..., np.newaxis]
    d_ = b_a / np.sqrt((b_a ** 2).sum(-1)[..., np.newaxis])               # unit direction
    assert b_a.shape == d.shape
    cond = (p_a * d[..., np.newaxis]).sum(-2)                             # t, edges x points
    cond_ = (p_a * d_[..., np.newaxis]).sum(-2)                           # t * |b - a|
    assert cond.shape[-2:] == (edges.shape[-3], pts.shape[-1])
    cond_lt_zero = cond < 0
    cond_gt_one = cond > 1

    # nearest point p' = a + dot(p - a, d_) * d_, replaced by a / b outside the segment
    p_prime = edges[..., :, 0, :, np.newaxis] + cond_[:, np.newaxis, :] * d_[..., np.newaxis]
    p_prime[ cond_lt_zero[:, np.newaxis, :].repeat(2, axis = 1) ] = edges[...,:,0,:][..., np.newaxis].repeat(pts.shape[1], axis = 2)[cond_lt_zero[:, np.newaxis, :].repeat(2, axis = 1)]
    p_prime[ cond_gt_one[:, np.newaxis, :].repeat(2, axis = 1) ] = edges[...,:,1,:][..., np.newaxis].repeat(pts.shape[1], axis = 2)[cond_gt_one[:, np.newaxis, :].repeat(2, axis = 1)]
    gradients = pts[np.newaxis, ...] - p_prime
    distancesSqr = (gradients ** 2).sum(-2)
    distancesSqr[cond_lt_zero] = (p_a ** 2).sum(-2)[cond_lt_zero]
    distancesSqr[cond_gt_one] = (p_b ** 2).sum(-2)[cond_gt_one]
    distances = np.sqrt(distancesSqr, distancesSqr)                       # in place
    # zero distance: zero gradient instead of nan
    nan_mask = distances == 0
    if nan_mask.sum() > 0:
        distances_ = distances.copy()
        distances_[nan_mask] = 1
        gradients = (gradients * (1 - nan_mask.astype(float))[:, np.newaxis, :]) / distances_[:, np.newaxis, :]
    else:
        gradients = gradients / distances[:, np.newaxis, :]
    return distances, gradients

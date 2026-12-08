"""Fast box / segment queries used when building NDC targets."""

from aabbtree import AABB
from aabbtree import AABBTree
from svgpathtools import Line
import cv2
import numpy as np


class FastOverlap:
    """
    [patch: fast AABB queries] Drop-in for AABBTree.overlap_values(box) with default arguments
    (DFS, open overlap, unique=True), returning the same values in the same order:
      * DFS pruning never reorders leaves, so the result = overlapping leaves in left-first leaf order;
      * open overlap: leaf.min < query.max and query.min < leaf.max on every axis;
      * unique=True drops a pair whose box equals the box of an earlier pair (box equality, not value).
    Grid edge boxes are degenerate in one axis, so the leaves crossing a whole grid row/column
    are computed once and reused for every box on that row/column.
    """

    def __init__(self, tree):
        lims, vals = [], []
        stack = [tree]
        while stack:  # iterative left-first DFS over leaves
            n = stack.pop()
            if n.is_leaf:
                if n.aabb is not None and n.aabb.limits is not None:
                    lims.append(tuple(tuple(l) for l in n.aabb.limits)); vals.append(n.value)
            else:
                stack.append(n.right); stack.append(n.left)
        self.vals, self.keys = vals, lims
        a = np.array([[l[0][0], l[0][1], l[1][0], l[1][1]] for l in lims], dtype=float).reshape(-1, 4)
        self.x0, self.x1, self.y0, self.y1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        self.rows, self.cols = {}, {}

    def overlap_values(self, box):
        (qx0, qx1), (qy0, qy1) = box.limits
        if qy0 == qy1:
            idx = self.rows.get(qy0)
            if idx is None:
                idx = self.rows[qy0] = np.nonzero((self.y0 < qy1) & (qy0 < self.y1))[0]
            sel = idx[(self.x0[idx] < qx1) & (qx0 < self.x1[idx])]
        elif qx0 == qx1:
            idx = self.cols.get(qx0)
            if idx is None:
                idx = self.cols[qx0] = np.nonzero((self.x0 < qx1) & (qx0 < self.x1))[0]
            sel = idx[(self.y0[idx] < qy1) & (qy0 < self.y1[idx])]
        else:
            sel = np.nonzero((self.x0 < qx1) & (qx0 < self.x1) & (self.y0 < qy1) & (qy0 < self.y1))[0]
        if len(sel) < 2:
            return [self.vals[i] for i in sel]
        out, seen = [], set()
        for i in sel:
            k = self.keys[i]
            if k in seen:
                continue
            seen.add(k); out.append(self.vals[i])
        return out


def _overlap_values(bbtree, box):
    fo = getattr(bbtree, "_fast_overlap", None)
    if fo is None:
        fo = bbtree._fast_overlap = FastOverlap(bbtree)
    return fo.overlap_values(box)


def fast_intersect(edge_line, seg):
    """
    [patch: fast intersections] Same arithmetic, in the same order, as svgpathtools Line.intersect
    for the Line-Line case (bbox reject, asserts, 2x2 solve, np.isclose(denom, 0) == |denom| <= 1e-8),
    without numpy calls on scalars. Results are bit-identical; other segment types fall back.
    """
    if type(seg) is not Line or type(edge_line) is not Line:
        return edge_line.intersect(seg)
    s0, s1, q0, q1 = edge_line.start, edge_line.end, seg.start, seg.end
    a0, a1, b0, b1 = s0.real, s1.real, s0.imag, s1.imag
    c0, c1, d0, d1 = q0.real, q1.real, q0.imag, q1.imag
    if min(c0, c1) > max(a0, a1) or max(c0, c1) < min(a0, a1):
        return []
    if min(d0, d1) > max(b0, b1) or max(d0, d1) < min(b0, b1):
        return []
    assert q1 != q0 and s1 != s0
    assert not (s0 == q0 and s1 == q1)
    denom = ((a1 - a0)*(d0 - d1) -
             (b1 - b0)*(c0 - c1))
    if abs(denom) <= 1e-8:
        return []
    t1 = (c0*(b0 - d1) -
          c1*(b0 - d0) -
          a0*(d0 - d1))/denom
    t2 = -(a1*(b0 - d0) -
           a0*(b1 - d0) -
           c0*(b0 - b1))/denom
    if 0 <= t1 <= 1 and 0 <= t2 <= 1:
        return [(t1, t2)]
    return []


def active_cells(paths, xs, ys, pad = 2):
    """
    [patch: sparse GT] Boolean (h, w) mask of grid cells within `pad` cells of any path.
    Cells far from every stroke can have no intersections, so skipping them leaves the
    ground truth unchanged while avoiding millions of pure-Python AABB/intersection calls.
    """
    h, w = len(ys) - 1, len(xs) - 1
    gx, gy = xs[1] - xs[0], ys[1] - ys[0]
    step = min(gx, gy) / 4
    mask = np.zeros((h, w), dtype=bool)
    for seg in paths:
        n = max(2, int(np.ceil(seg.length() / step)) + 1)
        t = np.linspace(0, 1, n)
        try:
            z = np.asarray(seg.points(t))
        except Exception:
            z = np.array([seg.point(tt) for tt in t])
        ci = np.clip(((z.imag - ys[0]) / gy).astype(int), 0, h - 1)
        cj = np.clip(((z.real - xs[0]) / gx).astype(int), 0, w - 1)
        mask[ci, cj] = True
    if pad > 0:
        k = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
    return mask


def build_grid_box(xs, ys, active = None):
    '''
    each item (pixel) is seemed as an edge box, the edge flag is bounded to the
    bottom-right corner of each box like:
      __y__ __y__      
     |     |      
     x     x     ...
     |     | 
      ...    ...

    please note that x-edge flag and y-edge flag are stored in seperate array
    '''
    edge_boxes_x, edge_boxes_y = build_query_box_edge(xs, ys, active = active)
    assert edge_boxes_x.shape == edge_boxes_y.shape
    assert edge_boxes_x.shape[0] == len(ys) - 1
    assert edge_boxes_x.shape[1] == len(xs) - 1
    coord_x, coord_y = np.meshgrid(xs, ys, indexing = 'xy')
    pts = np.stack((coord_x, coord_y), axis = -1).reshape(-1, 2)
    return edge_boxes_x, edge_boxes_y, pts


def build_aabbtree_from_path(paths):
    # Build an axis-aligned bounding box tree for the segments.
    bbtree = AABBTree()
    for path_index, p in enumerate(paths):
        xmin, xmax, ymin, ymax = p.bbox()
        bbtree.add(AABB([(xmin, xmax), (ymin, ymax)]), (path_index, p))
    return bbtree


def build_query_box_edge(xs, ys, edge_size = 0, active = None):
    # record the start, end point and aabb box of each edge
    h, w = len(ys) - 1, len(xs) - 1
    edge_boxes_x = np.zeros((h, w, 2)).astype(bool).astype(object)
    for y in range(h):
        for x in range(w):
            if active is not None and not active[y, x]: continue  # patch: sparse GT
            # limits = [(xmin, xmax),
            #           (ymin, ymax),
            #           (zmin, zmax),
            #           ...]
            xmin = xs[x]; xmax = xs[x + 1]
            ymin = ys[y] - edge_size / 2; ymax = ys[y] + edge_size / 2
            box = AABB([(xmin, xmax), (ymin, ymax)])
            edge_x = Line(complex(*(xs[x], ys[y])), complex(*(xs[x + 1], ys[y])))
            edge_boxes_x[y][x][0] = box
            edge_boxes_x[y][x][1] = edge_x

    edge_boxes_y = np.zeros((h, w, 2)).astype(bool).astype(object)
    for y in range(h):
        for x in range(w):
            if active is not None and not active[y, x]: continue  # patch: sparse GT
            xmin = xs[x] - edge_size / 2; xmax = xs[x] + edge_size / 2
            ymin = ys[y]; ymax = ys[y + 1]
            box = AABB([(xmin, xmax), (ymin, ymax)])
            edge_y = (Line(complex(*(xs[x], ys[y])), complex(*(xs[x], ys[y + 1]))))
            edge_boxes_y[y][x][0] = box
            edge_boxes_y[y][x][1] = edge_y
        
    return edge_boxes_x, edge_boxes_y

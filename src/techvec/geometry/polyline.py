"""Polyline utilities (pure numpy)."""
import numpy as np


def rdp_mask(M, epsilon):
    """Ramer-Douglas-Peucker: boolean mask of the points to keep.

    Same result as rdp.rdp_iter (the `rdp` package, which the pipeline used before) bit for bit: same
    traversal, same tie-breaking (first point of maximal distance, strict >) and the same floating point
    operations for the distance, but computed for all points of a segment at once instead of one Python call
    per point (that was ~20 % of the CPU time of inference).
    """
    M = np.asarray(M)
    n = len(M)
    keep = np.ones(n, dtype=bool)
    if n < 3:
        return keep
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e - s < 2:
            continue
        start, end = M[s], M[e]
        pts = M[s + 1:e]
        if np.all(np.equal(start, end)):
            # degenerate chord (closed stroke): plain distance; kept per point to match np.linalg.norm exactly
            d = np.array([np.linalg.norm(p - start) for p in pts])
        else:
            a = end - start
            b = start - pts
            c = a[0] * b[:, 1]          # np.cross for 2-D vectors: a0 * b1, then -= a1 * b0
            c -= a[1] * b[:, 0]
            d = np.divide(np.abs(np.sqrt(c * c)), np.linalg.norm(a))   # norm of a 0-d value = sqrt(c * c)
        i = int(np.argmax(d))
        if d[i] > epsilon:
            idx = s + 1 + i
            stack.append((s, idx))
            stack.append((idx, e))
        else:
            keep[s + 1:e] = False
    return keep


def rdp(M, epsilon):
    """Simplified polyline (see rdp_mask)."""
    M = np.asarray(M)
    return M[rdp_mask(M, epsilon)]

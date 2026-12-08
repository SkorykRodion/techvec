"""Dashed and dash-dot lines: a polyline cut into pieces by a pattern of lengths along the arc."""
from __future__ import annotations

import math


def pattern_polyline(pts, pattern, phase: float = 0.0):
    """Pieces of a polyline drawn by a pattern of arc lengths [dash, gap, dash, gap, ...], e.g. dash-dot
    [dash, gap, dot, gap]; phase shifts the pattern start back along the line. Returns a list of polylines."""
    out, cur, pos, on, k = [], [], -phase, True, 0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        t = 0.0
        while t < seg:
            period = pattern[k % len(pattern)]
            left = period - pos
            step = min(left, seg - t)
            if step <= 0:
                pos, on, k = 0.0, not on, k + 1
                continue
            a = (x0 + (x1 - x0) * t / seg, y0 + (y1 - y0) * t / seg)
            b = (x0 + (x1 - x0) * (t + step) / seg, y0 + (y1 - y0) * (t + step) / seg)
            if on:
                if not cur:
                    cur.append(a)
                cur.append(b)
            t += step
            pos += step
            if pos >= period - 1e-9:
                if on and len(cur) >= 2:
                    out.append(cur)
                cur, pos, on, k = [], 0.0, not on, k + 1
    if on and len(cur) >= 2:
        out.append(cur)
    return out

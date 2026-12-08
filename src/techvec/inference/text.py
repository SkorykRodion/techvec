"""
Text regions on a drawing, found without OCR: letter-sized ink components grouped into words.

    boxes, mask = find_text(gray)          # gray: uint8 (H, W); boxes: [(x0, y0, x1, y1)], mask: bool (H, W)

Text is not geometry: vectorised, every letter becomes a handful of short arcs and lines, and its gaps can look
like a dash pattern. Masking it before the networks removes that noise; the boxes are kept (DXF layer TEXT) for a
later OCR step.

  1. Ink components (8-connected). A letter candidate is small (height between min_h and max_h, a share of the
     image), not a line (both sides at least min_side px, aspect below max_aspect) and not almost empty or solid.
  2. Candidates are grouped into words: similar heights (ratio below 1.8), overlapping vertically, horizontal gap
     below gap_k x height. A word needs at least min_chars letters, or one compact letter well away from other
     ink (an isolated view label such as "A").
  3. The mask covers the components of every word (not their whole box, so lines passing nearby stay).

Letters that touch a line are part of that line's component and are not found (dimension text written on the
dimension line, for example); that needs a learned detector.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def find_text(gray, ink_thr=128, min_h=4, max_h_frac=0.06, max_aspect=6.0, min_side=2, gap_k=0.9,
              min_chars=2, isolate_k=1.5):
    ink = np.asarray(gray) < ink_thr
    H, W = ink.shape
    lab, n = ndimage.label(ink, structure=np.ones((3, 3)))
    if n == 0:
        return [], np.zeros_like(ink)
    objs = ndimage.find_objects(lab)
    area = ndimage.sum(ink, lab, index=np.arange(1, n + 1))
    max_h = max(min_h + 1, max_h_frac * max(H, W))
    cand = []
    for i, sl in enumerate(objs):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (min_h <= h <= max_h) or min(h, w) < min_side or w > 2.5 * h:
            continue
        if max(h, w) / max(min(h, w), 1) > max_aspect:
            continue
        fill = area[i] / (h * w)
        if not (0.08 <= fill <= 0.85):
            continue
        cand.append((i + 1, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    if not cand:
        return [], np.zeros_like(ink)
    # group into words (union-find over pairs of neighbouring candidates)
    C = np.array([c[1:] for c in cand], float)
    hgt = C[:, 3] - C[:, 1]
    parent = list(range(len(cand)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    order = np.argsort(C[:, 0])
    for ii, a in enumerate(order):
        for b in order[ii + 1:]:
            if C[b, 0] - C[a, 2] > gap_k * max(hgt[a], hgt[b]):
                break
            if max(hgt[a], hgt[b]) / min(hgt[a], hgt[b]) > 1.8:
                continue
            ov = min(C[a, 3], C[b, 3]) - max(C[a, 1], C[b, 1])
            if ov < 0.5 * min(hgt[a], hgt[b]):
                continue
            parent[find(a)] = find(b)
    groups = {}
    for k in range(len(cand)):
        groups.setdefault(find(k), []).append(k)
    big = np.zeros(n + 1, bool)                       # components that are not letter-sized: line work
    big[1:] = True
    big[[c[0] for c in cand]] = False
    big_mask = big[lab]
    boxes, keep = [], []
    for members in groups.values():
        x0, y0 = C[members, 0].min(), C[members, 1].min()
        x1, y1 = C[members, 2].max(), C[members, 3].max()
        if len(members) < min_chars:
            # a single letter only when no line work is near it (else it is likely an arrow head, a small
            # circle or a piece of a broken line)
            m = isolate_k * (y1 - y0)
            ys, xs = slice(max(0, int(y0 - m)), int(y1 + m) + 1), slice(max(0, int(x0 - m)), int(x1 + m) + 1)
            if big_mask[ys, xs].any():
                continue
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
        keep += [cand[k][0] for k in members]
    sel = np.zeros(n + 1, bool)
    sel[keep] = True
    return boxes, sel[lab]

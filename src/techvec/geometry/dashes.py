"""
Dashed lines the networks left in pieces: chains of strokes that one primitive explains and whose ink is classified
as a dash pattern (geometry.linetype, no regularity check) -> one primitive with that line type.

    pieces, linetypes, stats = bridge_dashes(pieces, ink, s, tol_px)

Thin dashes are usually bridged by the network already (the training targets draw hidden edges as continuous
centre lines); thick dashes have long gaps and arrive as separate strokes. Straight, curved and closed alike:

  1. Free ends: stroke ends with no other stroke within node_eps (ends at junctions or corners are not dashes).
  2. Each free end is continued along its own direction and curvature (a circle fitted to the last `end_len` px of
     the stroke, or a straight line when that is flatter than the tolerance) for up to `max_gap` px.
  3. Two free ends link when each is the other's best candidate: the other end lies near the continuation
     (tol + spread x distance along it) and points back along it (angle below max_angle). Linking only proposes;
     step 4 verifies.
  4. Linked strokes form chains (a chain that returns to its start is closed). Inside a chain whole strokes are
     dashes; at its two ends only the piece next to the gap is (stroke grouping often joins the first dash to the
     solid line it starts from, at a corner); the rest of those strokes stays. A chain of at least `min_strokes`
     units is replaced if one primitive explains all its points within tol (closed: free circle; open: line, arc
     or cubic with the chain's outer ends, lowest BIC) and the ink along that primitive reads as a dash pattern
     (geometry.linetype). The gaps are not part of the fit: the field there is high, which is why the energy of
     level 2 does not bridge them. A free outer end of an open chain is first extended along the fitted line / arc
     to the next stroke within max_gap (a dashed line usually ends on another edge, its last gap included).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from techvec.config import Config
from techvec.geometry.linetype import classify_curve
from techvec.geometry.primitives import (arc_samples, bez, bic, fit_arc, fit_circle_free, fit_cubic, fit_line,
                                         poly_len, resample)

PATTERNED = ("dashed", "dashdot", "dashdotdot")


@dataclass(frozen=True)
class DashConfig(Config):
    max_gap: float = 25.0       # longest gap bridged, image px
    end_len: float = 12.0       # stroke length used for the end direction / curvature, image px
    max_angle: float = 45.0     # max angle between the continuation and the partner's direction, degrees
    spread: float = 0.3         # lateral deviation allowed per px of gap, on top of tol
    node_eps: float = 1.5       # an end closer than this to another stroke is not free, image px
    min_strokes: int = 2        # strokes in a chain; the pattern check needs two gaps, see the extension below
    sigma: float = 0.5          # noise level for BIC, image px


def piece_points(m, Q, step):
    a, b = Q[0], Q[-1]
    if m["type"] == "L":
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        return a + np.linspace(0, 1, n)[:, None] * (b - a)
    if m["type"] == "A":
        return arc_samples(m["c"], m["r"], m["a0"], m["span"], max(3, int(abs(m["span"]) * m["r"] / step) + 1))
    c = m["ctrl"]
    return bez(c, np.linspace(0, 1, max(3, int(poly_len(c) / step) + 1)))


def stroke_points(pieces, step):
    pts = [piece_points(m, Q, step) for m, Q in pieces]
    return np.concatenate([pts[0]] + [p[1:] for p in pts[1:]])


def continuation(P, end_len, max_gap, tol, step):
    """Points beyond the last point of P (ordered towards that end), following its direction and curvature."""
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[::-1], axis=0), axis=1))])
    tail = P[::-1][L <= end_len][::-1]                 # last end_len of the stroke, ordered towards the end
    if len(tail) < 2:
        tail = P[-2:]
    e = tail[-1]
    t = tail[-1] - tail[0]
    t = t / max(np.linalg.norm(t), 1e-9)
    s = np.arange(step, max_gap + step, step)
    nrm = np.array([-t[1], t[0]])
    sag = (tail - tail[0]) @ nrm                       # signed departure from the chord
    bent = sag[np.argmax(np.abs(sag))] if len(tail) else 0.0
    # curvature only from an end that is visibly curved: on a straight piece (a short dash fitted as a line) the
    # free circle is undetermined and may even bend the wrong way
    if len(tail) >= 5 and abs(bent) >= 0.3 * step:
        circ = fit_circle_free(tail)
        chord = np.linalg.norm(tail[-1] - tail[0])
        if circ is not None and circ["d"].max() <= tol and circ["r"] < 50 * max(chord, 1.0) \
                and np.sign((circ["c"] - tail[0]) @ nrm) == np.sign(bent):
            c, r = circ["c"], circ["r"]
            # flat enough to be a line: the arc departs from its tangent by less than tol over max_gap
            if max_gap ** 2 / (2 * r) > tol:
                v = e - c
                a0 = math.atan2(v[1], v[0])
                sgn = np.sign(v[0] * t[1] - v[1] * t[0]) or 1.0     # direction of travel around c
                ang = a0 + sgn * s / r
                C = np.stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)], 1)
                T = np.stack([-np.sin(ang), np.cos(ang)], 1) * sgn
                return C, T, s
    return e + s[:, None] * t, np.repeat(t[None], len(s), 0), s


def extend_ends(U, kind, m, chain, ends_set, P, tree, owner, max_gap, tol, step):
    """Free outer ends of an open chain -> moved along the fitted line / arc onto the next stroke within max_gap
    (a point of another stroke within tol of the continuation). Returns U with the new end points, or U itself."""
    in_chain = {k for k, _ in chain}
    (k0, e0), (k1, e1) = chain[0], chain[-1]
    out = [U]
    for end, free, sign in ((U[0], (k0, e0) in ends_set, -1), (U[-1], (k1, 1 - e1) in ends_set, 1)):
        if not free:
            continue
        sv = np.arange(step, max_gap + step, step)
        if kind == "L":
            t = (U[-1] - U[0]) / max(np.linalg.norm(U[-1] - U[0]), 1e-9) * sign
            C = end + sv[:, None] * t
        else:
            c, rr = m["c"], m["r"]
            a = math.atan2(end[1] - c[1], end[0] - c[0])
            dirn = np.sign(m["span"]) * sign
            ang = a + dirn * sv / rr
            C = np.stack([c[0] + rr * np.cos(ang), c[1] + rr * np.sin(ang)], 1)
        hit = None
        for i, q in enumerate(C):
            near = [j for j in tree.query_ball_point(q, tol) if owner[j] not in in_chain]
            if near:
                hit = q
                break
        if hit is not None:
            out = [hit[None], *out] if sign < 0 else [*out, hit[None]]
    return U if len(out) == 1 else np.concatenate(out)


def bridge_dashes(all_pieces, ink, s, tol_px, cfg: DashConfig | None = None, r=None):
    """all_pieces: geometry.fit format, canvas units; s: canvas units per image px; ink: (H, W) in [0, 1] of the
    image. Returns (pieces, linetypes, stats): linetypes has the same nesting, LineType for the bridged strokes and
    None elsewhere (to be classified as usual)."""
    from techvec.geometry.fit import is_circle
    cfg = cfg or DashConfig()
    tol = tol_px * s
    step = 0.5 * s
    r = tol_px + 1.0 if r is None else r
    strokes = [k for k, p in enumerate(all_pieces) if not is_circle(p)]
    stats = {"free_ends": 0, "links": 0, "chains": 0, "bridged": 0, "strokes_merged": 0}
    if len(strokes) < cfg.min_strokes:
        return all_pieces, [[None] * len(p) for p in all_pieces], stats
    P = {k: stroke_points(all_pieces[k], step) for k in strokes}
    owner = np.concatenate([np.full(len(P[k]), k) for k in strokes])
    tree = cKDTree(np.concatenate([P[k] for k in strokes]))
    # 1. free ends: (stroke, 0 = start / 1 = end)
    ends = []
    for k in strokes:
        if poly_len(P[k]) < 2 * s:
            continue
        for side in (0, 1):
            pt = P[k][0] if side == 0 else P[k][-1]
            near = tree.query_ball_point(pt, cfg.node_eps * s)
            if all(owner[j] == k for j in near):
                ends.append((k, side))
    stats["free_ends"] = len(ends)
    if len(ends) < 2:
        return all_pieces, [[None] * len(p) for p in all_pieces], stats
    pos = np.array([P[k][0] if sd == 0 else P[k][-1] for k, sd in ends])
    # outward direction of each end (from the stroke towards the gap)
    out = []
    for k, sd in ends:
        Q = P[k] if sd == 1 else P[k][::-1]
        tail = Q[-max(2, int(cfg.end_len / 0.5)):]
        d = tail[-1] - tail[0]
        out.append(d / max(np.linalg.norm(d), 1e-9))
    out = np.array(out)
    end_tree = cKDTree(pos)
    ends_set = set(ends)
    cos_max = math.cos(math.radians(cfg.max_angle))
    # 2-3. best partner of every free end along its continuation
    best = {}
    for i, (k, sd) in enumerate(ends):
        Q = P[k] if sd == 1 else P[k][::-1]
        C, T, sv = continuation(Q, cfg.end_len * s, cfg.max_gap * s, tol, step)
        cand = [j for j in end_tree.query_ball_point(pos[i], cfg.max_gap * s + tol) if ends[j][0] != k]
        score = []
        for j in cand:
            dd = np.linalg.norm(C - pos[j], axis=1)
            q = int(np.argmin(dd))
            # the partner must lie on the continuation and point back along it
            # (the deviation allowed grows with the gap: a short dash on a gentle curve is often fitted as a line
            # and carries no curvature; the single-primitive fit below is the strict test)
            if dd[q] <= tol + cfg.spread * sv[q] and -out[j] @ T[q] >= cos_max:
                score.append((dd[q] + 0.05 * sv[q], j))
        if score:
            best[i] = min(score)[1]
    link = {i: j for i, j in best.items() if best.get(j) == i}
    stats["links"] = len(link) // 2
    # 4. chains of strokes
    partner = {}                                      # (stroke, side) -> (stroke, side)
    for i, j in link.items():
        partner[ends[i]] = ends[j]
    used = set()
    chains = []
    for k in strokes:
        if k in used:
            continue
        # walk back to the start of the chain containing k
        start, side_in, seen = k, 0, {k}
        while (start, side_in) in partner:
            nk, nside = partner[(start, side_in)]
            if nk in seen:
                break
            seen.add(nk)
            start, side_in = nk, 1 - nside
        chain, cur, enter = [], start, side_in        # enter: the side we come in through
        closed = False
        while True:
            chain.append((cur, enter))
            used.add(cur)
            exit_ = (cur, 1 - enter)
            if exit_ not in partner:
                break
            nk, nside = partner[exit_]
            if nk == start:
                closed = True
                break
            if nk in used:
                break
            cur, enter = nk, nside
        if len(chain) >= cfg.min_strokes:
            chains.append((chain, closed))
    stats["chains"] = len(chains)
    trimmed = {}                                      # stroke -> pieces kept (end piece of a chain removed)
    replaced, new_strokes = set(), []
    sigma2 = (cfg.sigma * s) ** 2

    def end_piece_points(k, side):
        """Points of the piece of stroke k at `side`, ordered from the stroke's inside towards that end."""
        pcs = all_pieces[k]
        m, Q = pcs[-1] if side == 1 else pcs[0]
        pts = piece_points(m, Q, step)
        return pts if side == 1 else pts[::-1]

    for chain, closed in chains:
        parts = []
        for i, (k, enter) in enumerate(chain):
            whole = P[k] if enter == 0 else P[k][::-1]
            if closed or 0 < i < len(chain) - 1 or len(all_pieces[k]) == 1:
                parts.append(whole)
            elif i == 0:                              # leave through side 1 - enter: only the piece at that side
                parts.append(end_piece_points(k, 1 - enter))
            else:                                     # entered through `enter`: the piece there, towards the inside
                parts.append(end_piece_points(k, enter)[::-1])
        U = np.concatenate(parts)
        if not closed and np.linalg.norm(U[0] - U[-1]) <= 2 * cfg.node_eps * s:
            closed = True                             # the last dash touches the first one (no gap there)
        U = resample(U, s) if not closed else U
        models = []
        if closed:
            circ = fit_circle_free(U)
            if circ is not None and circ["d"].max() <= tol:
                models.append(("circle", circ, arc_samples(circ["c"], circ["r"], 0.0, 2 * math.pi,
                                                             max(16, int(2 * math.pi * circ["r"] / step)))))
        else:
            a, b = U[0], U[-1]
            for fit in (fit_line, fit_arc, fit_cubic):
                m = fit(U, a, b, s)
                if m is not None and m["d"].max() <= tol:
                    models.append((m["type"], m, piece_points(m, np.array([a, b]), step)))
            models.sort(key=lambda x: bic(x[1], sigma2))
        if not models:
            continue
        kind, m, S = models[0]
        if not closed and kind in ("L", "A"):
            U2 = extend_ends(U, kind, m, chain, ends_set, P, tree, owner, cfg.max_gap * s, tol, step)
            if U2 is not U:
                U = U2
                m2 = (fit_line if kind == "L" else fit_arc)(U, U[0], U[-1], s)
                if m2 is not None and m2["d"].max() <= tol:
                    m, S = m2, piece_points(m2, np.array([U[0], U[-1]]), step)
        lt = classify_curve(ink, S / s, r)
        if lt.kind not in PATTERNED:
            continue
        for i, (k, enter) in enumerate(chain):
            if closed or 0 < i < len(chain) - 1 or len(all_pieces[k]) == 1:
                replaced.add(k)
            else:
                side = 1 - enter if i == 0 else enter
                pcs = trimmed.get(k, all_pieces[k])
                trimmed[k] = pcs[:-1] if side == 1 else pcs[1:]
        piece = [("circle", m)] if kind == "circle" else [(m, np.array([U[0], U[-1]]))]
        new_strokes.append((piece, [lt]))
        stats["bridged"] += 1
        stats["strokes_merged"] += len(chain)
    all_pieces = [trimmed.get(k, p) for k, p in enumerate(all_pieces)]
    replaced |= {k for k, p in enumerate(all_pieces) if not p}
    pieces = [p for k, p in enumerate(all_pieces) if k not in replaced] + [p for p, _ in new_strokes]
    lts = [[None] * len(p) for k, p in enumerate(all_pieces) if k not in replaced] + [lt for _, lt in new_strokes]
    return pieces, lts, stats

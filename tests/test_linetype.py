"""geometry.linetype on synthetic profiles and a drawn raster."""
import numpy as np
from PIL import Image, ImageDraw

from techvec.geometry.linetype import classify_curve, classify_profile, ink_from_image

STEP = 0.5


def pattern(runs, repeat, lead=3.0, tail=3.0):
    """Ink profile: off `lead` px, (on, off, on, off, ...) runs in px repeated, off `tail` px."""
    seq = [0.0] * int(lead / STEP)
    for _ in range(repeat):
        for k, L in enumerate(runs):
            seq += [1.0 if k % 2 == 0 else 0.0] * int(round(L / STEP))
    return np.array(seq + [0.0] * int(tail / STEP))


def test_continuous():
    assert classify_profile(pattern([60.0], 1), STEP).kind == "continuous"


def test_dashed_measures_dash_gap_period():
    lt = classify_profile(pattern([8.0, 3.0], 8), STEP)
    assert lt.kind == "dashed"
    assert abs(lt.dash - 8.0) <= 0.5 and abs(lt.gap - 3.0) <= 0.5 and abs(lt.period - 11.0) <= 0.5


def test_dashdot_and_dashdotdot():
    assert classify_profile(pattern([16.0, 2.0, 1.0, 2.0], 6), STEP).kind == "dashdot"
    assert classify_profile(pattern([16.0, 2.0, 1.0, 2.0, 1.0, 2.0], 6), STEP).kind == "dashdotdot"


def test_one_gap_is_uncertain():
    assert classify_profile(pattern([20.0, 3.0, 20.0], 1), STEP).kind == "uncertain"


def test_crossing_does_not_break_pattern():
    """A crossing fills one gap: two dashes merge, the pattern is still dashed with the right dash."""
    prof = pattern([8.0, 3.0], 10)
    i = int((3.0 + 3 * 11.0 + 8.0) / STEP)          # the gap after the 4th dash
    prof[i:i + int(3.0 / STEP)] = 1.0
    lt = classify_profile(prof, STEP)
    assert lt.kind == "dashed" and abs(lt.dash - 8.0) <= 0.5


def test_irregular_gaps_are_continuous():
    """With the regularity check (off by default: on the training labels it costs more recall than it saves)."""
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(12):
        runs += [float(rng.uniform(1, 25)), float(rng.uniform(1, 6))]
    assert classify_profile(pattern(runs, 1), STEP, max_cv_dash=0.45, max_cv_gap=0.6).kind == "continuous"


def test_raster_dashed_line():
    img = Image.new("L", (200, 60), 255)
    dr = ImageDraw.Draw(img)
    x = 10.0
    while x < 190:
        dr.line([(x, 30), (min(x + 9, 190), 30)], fill=0, width=2)
        x += 13
    dr.line([(10, 10), (190, 10)], fill=0, width=2)
    ink = ink_from_image(img)
    lt = classify_curve(ink, np.array([[8.0, 31.0], [192.0, 31.0]]), r=1.5)
    assert lt.kind == "dashed" and abs(lt.period - 13.0) <= 1.0
    assert classify_curve(ink, np.array([[8.0, 11.0], [192.0, 11.0]]), r=1.5).kind == "continuous"


# ---------------------------------------------------------------------------- bridging dashes (geometry.dashes)

from techvec.geometry.dashes import bridge_dashes
from techvec.geometry.primitives import arc_samples, fit_arc


def dashed_scene(curve, dash, gap, width=4, size=(240, 240), solid=None):
    """Raster with a thick dashed curve (curve(t) for arc length t) and the dashes as separate fitted pieces."""
    img = Image.new("L", size, 255)
    dr = ImageDraw.Draw(img)
    pieces, t, L = [], 0.0, curve(None)
    while t + 2 < L:
        t1 = min(t + dash, L)
        P = np.array([curve(u) for u in np.linspace(t, t1, max(4, int(t1 - t) + 1))])
        dr.line([tuple(p) for p in P], fill=0, width=width)
        m = fit_arc(P, P[0], P[-1], 1.0)
        pieces.append([(m if m is not None and m["d"].max() < 0.5 else {"type": "L"}, P)])
        t = t1 + gap
    if solid is not None:
        dr.line(solid, fill=0, width=width)
        pieces.append([({"type": "L"}, np.array(solid, float))])
    return ink_from_image(img), pieces


def circle_curve(c, r):
    return lambda u: 2 * np.pi * r if u is None else c + r * np.array([np.cos(u / r), np.sin(u / r)])


def test_bridge_dashed_circle():
    ink, pieces = dashed_scene(circle_curve(np.array([120.0, 120.0]), 60.0), 22, 9)
    out, lts, st = bridge_dashes(pieces, ink, 1.0, 1.25)
    circles = [(p, lt) for p, lt in zip(out, lts) if p[0][0] == "circle"]
    assert len(circles) == 1, st
    m = circles[0][0][0][1]
    assert abs(m["r"] - 60.0) < 1.0 and np.linalg.norm(m["c"] - 120.0) < 1.0
    assert circles[0][1][0].kind == "dashed"


def test_bridge_dashed_arc():
    c, r = np.array([120.0, 200.0]), 110.0
    arc = lambda u: 0.55 * np.pi * r if u is None else c + r * np.array([np.cos(np.pi * 1.2 + u / r),
                                                                        np.sin(np.pi * 1.2 + u / r)])
    ink, pieces = dashed_scene(arc, 20, 8)
    out, lts, st = bridge_dashes(pieces, ink, 1.0, 1.25)
    assert st["bridged"] == 1 and len(out) == 1, st
    m = out[0][0][0]
    assert m["type"] == "A" and abs(m["r"] - r) < 2.0 and lts[0][0].kind == "dashed"


def test_bridge_line_ends_on_edge():
    """Dashed line whose last gap ends on a solid edge: bridged up to that edge."""
    ink, pieces = dashed_scene(lambda u: 150.0 if u is None else np.array([20.0 + u, 100.0]), 26, 10,
                               solid=[(190.0, 40.0), (190.0, 160.0)])
    out, lts, st = bridge_dashes(pieces, ink, 1.0, 1.25)
    assert st["bridged"] == 1, st
    new = [p for p, lt in zip(out, lts) if lt[0] is not None][0]
    a, b = new[0][1][0], new[0][1][-1]
    assert abs(max(a[0], b[0]) - 190.0) < 2.0


def test_no_bridge_for_two_collinear_lines():
    """Two solid collinear lines with one gap are not a dash pattern."""
    img = Image.new("L", (240, 120), 255)
    dr = ImageDraw.Draw(img)
    segs = [np.array([[10.0, 60.0], [100.0, 60.0]]), np.array([[115.0, 60.0], [230.0, 60.0]])]
    for P in segs:
        dr.line([tuple(p) for p in P], fill=0, width=4)
    out, lts, st = bridge_dashes([[({"type": "L"}, P)] for P in segs], ink_from_image(img), 1.0, 1.25)
    assert st["bridged"] == 0 and len(out) == 2


def test_mixed_profile_splits():
    """Solid edge continued by a dashed extension line: one primitive, split at the transition."""
    prof = np.r_[pattern([8.0, 3.0], 5, tail=0.0)[:-1], np.ones(int(80 / STEP))]
    lt = classify_profile(prof, STEP)
    assert lt.kind == "mixed" and len(lt.parts) == 2
    (f0, f1, q1), (g0, g1, q2) = lt.parts
    assert q1.kind == "dashed" and q2.kind == "continuous" and abs(f1 - g0) < 1e-9
    assert abs(f1 * len(prof) * STEP - (3 + 5 * 11 - STEP)) < 1.0      # where the solid part starts


def test_solid_edge_with_one_dash_each_side_is_continuous():
    prof = np.r_[np.zeros(6), np.ones(16), np.zeros(6), np.ones(300), np.zeros(6), np.ones(16), np.zeros(6)]
    assert classify_profile(prof, STEP).kind == "continuous"


def test_two_solid_parts_with_a_break_are_continuous():
    """A dimension line broken by its letter: solid, short piece, solid. Continuous with the regularity check; with
    the default thresholds (chosen on synthetic labels, which have no dimension text) this needs text masking (inference.text: heuristic): the
    letter removed leaves one gap, too little evidence for a pattern."""
    prof = np.r_[np.zeros(4), np.ones(195), np.zeros(10), np.ones(27), np.zeros(6), np.ones(192), np.zeros(4)]
    assert classify_profile(prof, STEP, max_cv_dash=0.45, max_cv_gap=0.6, solid_periods=2.0).kind == "continuous"
    masked = np.r_[np.zeros(4), np.ones(195), np.zeros(43), np.ones(192), np.zeros(4)]
    assert classify_profile(masked, STEP).kind in ("continuous", "uncertain")      # uncertain -> continuous

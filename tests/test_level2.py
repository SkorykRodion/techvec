"""Level 2 (geometry.prim_graph, geometry.energy, geometry.decompose) on exact synthetic distance fields."""
import math

import numpy as np
import pytest

from techvec.geometry.decompose import DecomposeConfig, decompose
from techvec.geometry.energy import DistanceField, EnergyConfig, optimize, refine, Energy, merged_field
from techvec.geometry.prim_graph import Prim, PrimGraph, level1_model, point_np
from techvec.geometry.primitives import arc_samples

CLIP = 9.0


def field_of(g: PrimGraph, shape=(160, 200)):
    """Exact clipped distance field of g on the canvas grid (node (i, j) = point (j, i))."""
    ys, xs = np.mgrid[:shape[0], :shape[1]]
    X = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    d, _, _ = g.project(X, CLIP, spacing=0.25)
    return np.minimum(d, CLIP).reshape(shape)


def drawing():
    """A frame with a T junction and an arc: nodes 0-3 corners, 4 a point on the bottom line."""
    nodes = np.array([[30., 30], [170, 30], [170, 130], [30, 130], [100, 130], [100, 70]])
    prims = [Prim("L", 0, 1), Prim("L", 1, 2), Prim("L", 2, 3), Prim("L", 3, 0),
             Prim("A", 5, 4, np.array([1.0]))]
    g = PrimGraph(nodes, prims)
    g.attach[4] = (2, 0.5)                     # the arc ends on the bottom line
    return g.sync()


def max_dev(g_true, g):
    """Two-sided max distance between the drawings."""
    S, _, _ = g.samples(0.5)
    T, _, _ = g_true.samples(0.5)
    return max(g_true.project(S)[0].max(), g.project(T)[0].max())


def test_arc_roundtrip():
    c, r = np.array([5.0, 3.0]), 7.0
    for a0, span in [(0.3, 2.0), (1.0, -4.5), (-2.0, 0.01)]:
        S = arc_samples(c, r, a0, span, 11)
        P = point_np("A", S[0], S[-1], np.array([span]), np.linspace(0, 1, 11))
        assert np.abs(P - S).max() < 1e-9
        m = level1_model("A", S[0], S[-1], np.array([span]))
        assert np.abs(m["c"] - c).max() < 1e-6 and abs(m["r"] - r) < 1e-6
        assert abs((m["a0"] - a0 + math.pi) % (2 * math.pi) - math.pi) < 1e-9


@pytest.mark.parametrize("kind,p", [("L", []), ("A", [1.2]), ("C", [3.0, 5, -2, 4])])
def test_split_keeps_curve(kind, p):
    g = PrimGraph(np.array([[0.0, 0], [10, 0]]), [Prim(kind, 0, 1, np.array(p, float))])
    g2 = g.copy()
    g2.split(0, 0.37)
    assert len(g2.prims) == 2 and max_dev(g, g2) < 0.01


def test_attach_follows_split():
    g = drawing()
    before = g.nodes[4].copy()
    g.split(2, 0.25)                           # the host line is split before the attachment point
    g.sync()
    assert np.allclose(g.nodes[4], before)


def test_optimize_recovers_shifted_nodes():
    g_true = drawing()
    f = DistanceField(field_of(g_true), CLIP)
    g = g_true.copy()
    g.nodes[:4] += np.array([[1.5, -1.0], [-1.0, 1.2], [1.3, 0.8], [-0.7, -1.4]])
    g.prims[4].p = np.array([0.7])
    g.sync()
    E = Energy(f, EnergyConfig(), 1.0)
    e0 = E.data(g)
    optimize(g, E)
    assert E.data(g) < 0.05 * e0
    assert max_dev(g_true, g) < 0.3


def test_refine_merges_and_joins():
    """Over-split, disconnected input: refine merges collinear pieces and reconnects the free ends."""
    g_true = drawing()
    f = DistanceField(field_of(g_true), CLIP)
    nodes = np.array([[30., 30], [100, 30], [170, 30], [170, 130], [30, 130], [30, 30.5],
                      [100, 128.5], [100, 70]])
    g = PrimGraph(nodes, [Prim("L", 0, 1), Prim("L", 1, 2), Prim("L", 2, 3), Prim("L", 3, 4),
                          Prim("L", 4, 5), Prim("A", 7, 6, np.array([1.0]))])
    out, st = refine(g, f, EnergyConfig(), 1.0)
    assert len(out.prims) == 5, st
    assert st["dangling"] == 0
    assert max_dev(g_true, out) < 0.5


def test_decompose_from_field():
    g_true = drawing()
    f = DistanceField(field_of(g_true), CLIP)
    g, st = decompose(f, 1.0, DecomposeConfig())
    assert max_dev(g_true, g) < 2.0
    out, _ = refine(g, f, EnergyConfig(), 1.0)
    assert max_dev(g_true, out) < 0.5
    assert len(out.prims) <= 7


def test_collapse_keeps_attachments_valid():
    """Collapsing a short primitive also removes a duplicate between the same nodes; a T junction on a primitive
    later in the list must be renumbered with it (was an IndexError in sync)."""
    from techvec.geometry.energy import move_collapse
    g_true = drawing()
    f = DistanceField(field_of(g_true), CLIP)
    g = g_true.copy()
    a = g.add_node([170.0, 33.0])                  # short spur 1 -> a and a duplicate of it
    g.prims[1:1] = [Prim("L", 1, a), Prim("L", 1, a)]
    g.prims[3].a = a                               # the right edge now starts at a
    g.attach = {4: (4, 0.5)}                       # bottom line moved from index 2 to 4
    g.sync()
    st = {"collapse": 0}
    out = move_collapse(g, Energy(f, EnergyConfig(), 1.0), st)
    assert st["collapse"] >= 1
    for n, (k, t) in out.attach.items():
        assert k < len(out.prims)
    out.sync()
    # the arc still ends on the bottom line (a stale index would put it on another primitive)
    T = [n for n in out.attach]
    assert len(T) == 1 and abs(out.nodes[T[0]][1] - 130.0) < 0.5 and abs(out.nodes[T[0]][0] - 100.0) < 2.0


def test_workers_give_the_same(monkeypatch):
    """level2 --workers: results in the order of the files and equal to one process."""
    import torch
    from techvec.evaluation import level2
    from techvec.geometry.decompose import DecomposeConfig
    from techvec.geometry.energy import EnergyConfig
    g = drawing()
    part = {"pieces": g.to_pieces(), "distance": field_of(g), "clip": CLIP, "canvas": (160, 200), "px": 2.0, "prims": 5,
            "fit_s": 0.0, "timings": {"total": 0.0}}
    monkeypatch.setattr(level2, "network_part", lambda f, *_: dict(part))
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        r = [list(level2.run_images(["a", "b", "c"], None, None, {"": EnergyConfig()}, DecomposeConfig(), ["l1", "a"], w))
             for w in (0, 2)]
    finally:
        torch.set_num_threads(n)
    assert [x[0] for x in r[1]] == ["a", "b", "c"]
    for x, y in zip(*r):
        assert x[2]["a"][1]["prims"] == y[2]["a"][1]["prims"]
        assert len(x[2]["a"][0]) == len(y[2]["a"][0])
        assert str(x[2]["a"][0]) == str(y[2]["a"][0])


def test_merged_field_keeps_the_middle_line():
    """A line thicker than the training range: the field has two valleys, 5 canvas px from the axis. Level 1 merged
    them into the axis; on the raw field move_add sees the edges as missing lines, on merged_field nothing; a line
    crossing the band (and the field away from it) is left as it was."""
    L = lambda a, b: Prim("L", a, b)
    edges = PrimGraph(np.array([[30., 75], [170, 75], [30, 85], [170, 85], [100, 30], [100, 130]]),
                      [L(0, 1), L(2, 3), L(4, 5)]).sync()
    f = field_of(edges)
    l1 = PrimGraph(np.array([[30., 80], [170, 80], [100, 30], [100, 130]]), [L(0, 1), L(2, 3)]).sync()
    x = np.arange(30.0, 171)
    removed = np.r_[np.c_[x, np.full(len(x), 75.0)], np.c_[x, np.full(len(x), 85.0)]]
    strokes = [np.array([[30., 80], [170, 80]]), np.array([[100., 30], [100, 130]])]
    u = merged_field(f, CLIP, removed, strokes, 2.0)
    assert u[80, 60] < 0.5 and abs(u[75, 60] - 5) < 0.6 and abs(u[85, 60] - 5) < 0.6
    assert u[75, 100] < 0.5
    assert np.array_equal(u[100:], f[100:])
    # what move_add traces: valley nodes farther than tol from level 1
    missed = [int(np.isinf(l1.project(DistanceField(v, CLIP).valley_nodes(1.0), 2.5)[0]).sum()) for v in (f, u)]
    assert missed[0] > 200 and missed[1] == 0
    g_new, st_new = refine(l1, DistanceField(u, CLIP), EnergyConfig(), 2.0)
    assert st_new["add"] == 0
    assert max_dev(l1, g_new) < 1.0
    assert merged_field(f, CLIP, np.zeros((0, 2)), strokes, 2.0) is f


def test_flat_loop_is_not_a_circle():
    from techvec.geometry.primitives import fit_circle_free
    t = np.linspace(0, 2 * np.pi, 60)
    assert fit_circle_free(np.c_[50 + 20 * np.cos(t), 50 + 20 * np.sin(t)]) is not None
    y = np.r_[np.linspace(0, 100, 50), np.linspace(100, 0, 50)]       # there and back along a slightly bent line
    assert fit_circle_free(np.c_[50 + 1e-3 * (y - 50) ** 2, y]) is None

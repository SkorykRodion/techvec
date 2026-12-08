"""Topology metric: known figures, known defects."""
import numpy as np

from techvec.evaluation.topology import EPS, evaluate, free_ends, gt_junctions, resample

# a square (4 corners) with a bar between two sides (2 T junctions)
SQ = [[(10, 10), (50, 10)], [(50, 10), (50, 50)], [(50, 50), (10, 50)], [(10, 50), (10, 10)], [(10, 30), (50, 30)]]


def curves(segs):
    return [resample(s) for s in segs]


def score(segs):
    g = curves(SQ)
    return evaluate(curves(segs), gt_junctions(g), {e: free_ends(g, e) for e in EPS})


def test_perfect():
    r = score(SQ)
    assert (r["junctions"], r["cov"], r["conn@0.5"], r["false_ends@0.5"]) == (6, 6, 6, 0)


def test_same_figure_other_structure():
    loop = [(10, 10), (50, 10), (50, 50), (10, 50), (10, 10)]
    r = score([loop, [(10, 30), (30, 30)], [(30, 30), (50, 30)]])
    assert (r["conn@0.5"], r["false_ends@0.5"]) == (6, 0)


def test_gap_at_corner():
    r = score([[(12, 10), (50, 10)]] + SQ[1:])
    assert (r["cov"], r["conn@1"]) == (6, 5)
    assert r["false_ends@1"] == 2


def test_gap_in_the_middle():
    r = score([[(10, 10), (28, 10)], [(31, 10), (50, 10)]] + SQ[1:])
    assert (r["conn@1"], r["false_ends@1"]) == (6, 2)


def test_spurious_branch():
    r = score(SQ + [[(10, 20), (4, 20)]])
    assert (r["conn@1"], r["false_ends@1"]) == (6, 1)


def test_missing_line_is_not_a_gap():
    r = score(SQ[:4])
    assert (r["cov"], r["conn@1"], r["false_ends@1"]) == (4, 4, 0)


def test_empty():
    r = score([])
    assert (r["cov"], r["conn@1"], r["ends@1"]) == (0, 0, 0)

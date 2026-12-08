"""Circles and arcs keep their geometry through the SVG text. A full circle is written as two half turns, where
rounding of the radius against the chord shifts the centre by sqrt(r^2 - (chord / 2)^2)."""
import math

import numpy as np
import pytest
from svgpathtools import parse_path

from techvec.io.svg import primitives_to_svg
import re


def points(all_pieces, n=400):
    svg = primitives_to_svg(all_pieces, "2048", "2048", (0.0, 0.0, 2048.0, 2048.0), 2.0)
    path = parse_path(re.search(r' d="([^"]+)"', svg).group(1))
    z = np.array([path.point(t) for t in np.linspace(0, 1, n)])
    return np.stack([z.real, z.imag], 1)


@pytest.mark.parametrize("seed", range(20))
def test_full_circle(seed):
    rng = np.random.default_rng(seed)
    c, r = rng.uniform(900, 1100, 2), rng.uniform(5, 1000)
    d = np.hypot(*(points([[("circle", {"c": c, "r": r})]]) - c).T)
    assert np.abs(d - r).max() < 0.01


@pytest.mark.parametrize("deg", [60, 175, 179.9, 180.1, 185, 300])
@pytest.mark.parametrize("r", [10, 100, 1000])
def test_arc(deg, r):
    span, c, a0 = math.radians(deg), np.array([1023.4567, 511.1234]), 0.3217
    P = c + r * np.stack([np.cos(a0 + np.linspace(0, span, 9)), np.sin(a0 + np.linspace(0, span, 9))], 1)
    d = np.hypot(*(points([[({"type": "A", "r": r, "span": span}, P)]]) - c).T)
    assert np.abs(d - r).max() < 0.1

"""Reading and writing SVG line drawings (DeepSketch conventions)."""

import math
import re
import xml.etree.ElementTree as ET
from os import path

import numpy as np
from svgpathtools import CubicBezier, Line, Path, QuadraticBezier, svg2paths, wsvg
from svgpathtools.document import flattened_paths


def get_line_approximation(paths, sample_dist = None, subdivide = 4, mode = 'line'):
    '''
    Given:
        paths, list of svg elements with length of N
        subdivide, a int to decide use how many lines to approximate each curve.
    Return:
        paths_arrpox, list of svg Lines, the approximation of input svg graph with length of M
        invert_idx, M x 1 array, mapping approximate line index to svg path index
        inver_type, M x 1 array, mapping approximate line type back to svg path element type
        edges, M x 2 list, record all start and end point of each line
    '''
    paths_approx = []
    invert_idx = []
    invert_type = []
    edges = []
    pts = []
    for i, p in enumerate(paths):
        if mode == 'line':
            if type(p) is Line:
                paths_approx.append(p)
                invert_idx.append(i)
                edges.append(((p.start.real, p.start.imag), (p.end.real, p.end.imag)))
                invert_type.append("Line")
            # evently split the curve into 4 pieces
            elif type(p) is CubicBezier or isinstance(p, QuadraticBezier):
                if sample_dist is not None:
                    subdivide = int(p.length() / sample_dist)
                    subdivide = 1 if subdivide == 0 else subdivide
                else:
                    assert isinstance(subdivide, int)
                ts = np.linspace(0, 1, num = subdivide)
                for j in range(len(ts) - 1):
                    start = p.point(ts[j])
                    end = p.point(ts[j + 1])
                    paths_approx.append(Line(start, end))
                    invert_idx.append(i)
                    edges.append(((start.real, start.imag), (end.real, end.imag)))
                    invert_type.append("CubicBezier")
            else:
                raise ValueError(f"Unsupported path type {type(p)}")

        elif mode == 'pt':
            assert sample_dist is not None
            subdivide = int(p.length() / sample_dist)
            subdivide = 1 if subdivide == 0 else subdivide
            ts = np.linspace(0, 1, num = subdivide)
            pts.extend(p.point(t) for t in ts)
        else:
            raise ValueError(f"Unsupported mode {mode}")

    if mode == 'line':
        return paths_approx, np.array(invert_idx), np.array(invert_type), edges
    if mode == 'pt':
        return pts
    return None


def open_svg_flatten(path_to_svg):
    """-> (segments of every path with the transforms applied, without empty ones; (height, width))."""
    root = ET.parse(path_to_svg).getroot()
    try:
        flatpaths = flattened_paths(root)
    except Exception:  # noqa: BLE001  anything flattened_paths cannot read: no transforms
        flatpaths, _ = svg2paths(path_to_svg)
    paths = [seg for p in flatpaths for seg in p
             if seg.start is not None and seg.end is not None and seg.length() != 0]
    try:
        h = int(root.attrib['height'].strip("px"))
        w = int(root.attrib['width'].strip("px"))
    except (KeyError, ValueError):
        h = int(float(root.attrib['viewBox'].split(" ")[3].strip("px")))
        w = int(float(root.attrib['viewBox'].split(" ")[2].strip("px")))

    return paths, (h, w)


def path_to_pts(paths):
    seg_idx = 0
    nplist = []
    path_index = []
    for p in paths:            # other segment types are skipped
        if type(p) is Line:
            zs, kind = (p.start, p.end), "Line"
        elif type(p) is CubicBezier:
            zs, kind = (p.start, p.control1, p.control2, p.end), "CubicBezier"
        else:
            continue
        nplist += [(z.real, z.imag) for z in zs]
        seg_idx += len(zs)
        path_index.append((seg_idx, kind))
    return np.array(nplist), path_index


def pts_to_path(pts, path_index = None):
    paths = []
    path_start_idx = 0
    if path_index is None:
        assert len(pts) % 2 == 0
        for i in range(0, len(pts), 2):
            start = complex(*pts[i])
            end = complex(*pts[i + 1])
            paths.append(Line(start, end))
    else:
        for path_end_idx, path_type in path_index:
            path_list = pts[path_start_idx: path_end_idx, :]
            if path_type == "Line":
                assert len(path_list) == 2
                start = complex(*path_list[0])
                end = complex(*path_list[1])
                paths.append(Line(start, end))
            elif path_type == "CubicBezier":
                assert len(path_list) == 4
                start = complex(*path_list[0])
                ctrl1 = complex(*path_list[1])
                ctrl2 = complex(*path_list[2])
                end = complex(*path_list[3])
                paths.append(CubicBezier(start, ctrl1, ctrl2, end))
            else:
                raise ValueError(f"Unsupported path type {path_type}")
            path_start_idx = path_end_idx
    return paths


def resize_path(paths, re_scale, offset = 0):
    '''
    Given,
        paths, list contains all svg paths
        re_scale, list with size (1, 2) which contains the re-scaling factor for x and y axis
    Return,
        paths, list contains re-scaled svg paths
    '''
    assert len(re_scale) == 2
    if re_scale[0] != 1 or re_scale[1] != 1:
        pts, path_index = path_to_pts(paths)
        pts = resize_pts(pts, re_scale[0], re_scale[1], offset)
        res = pts_to_path(pts, path_index)
    else:
        res = paths
    return res


def resize_pts(pts, x_scale, y_scale, offset = 0):
    M = np.array([[x_scale, 0], [0, y_scale]])
    pts = np.matmul(pts, M) + offset
    return pts


def compute_dist_M(pt1, pt2):
    return np.sqrt(((pt1[:,np.newaxis, :] - pt2[np.newaxis, :, :])**2).sum(axis = -1).astype(float))


def lines_to_svg(lines, canvas_w, canvas_h, svg_path = None, indexing = 'xy', paths2Drawing = False):
    # coordinates in lines are y (height), x (width)
    paths_ = Path()
    # assume lines is numpy array
    _, dims = lines.shape
    # skip if the lines array is not correct
    if dims != 2: return False
    for i in range(0, int(len(lines)//2*2), 2):
        # but svg requires coordinate like x (width), y (height)!
        if indexing == 'ij':
            start = complex(*(lines[i][1], lines[i][0]))
            end = complex(*(lines[i+1][1], lines[i+1][0]))
        elif indexing == "xy":
            start = complex(*(lines[i][0], lines[i][1]))
            end = complex(*(lines[i+1][0], lines[i+1][1]))
        else:
            raise ValueError(f"Unsupported indexing method {indexing}")
        if start != end:
            paths_.append(Line(start, end))
    if len(paths_) > 0:
        stroke_widths = [0.5]*len(paths_)
        attributes = [{"fill":'none', "stroke":"#000000", "stroke-width":'1', "stroke-linecap":"round"}] * len(paths_)
        if paths2Drawing:
            return wsvg(
                paths_, 
                stroke_widths = stroke_widths, 
                dimensions = (canvas_w, canvas_h), 
                filename = svg_path, 
                attributes = attributes,
                paths2Drawing = True).tostring()
        else:
            assert svg_path is not None
            wsvg(
                paths_, 
                stroke_widths = stroke_widths, 
                dimensions = (canvas_w, canvas_h),
                attributes = attributes, 
                filename = svg_path)
    return path.exists(svg_path)


# ---------------------------------------------------------------------------- primitives (geometry.fit) <-> SVG


def _num(v):
    m = re.match(r"\s*([0-9.eE+-]+)", str(v)) if v is not None else None
    return float(m.group(1)) if m else None


def svg_frame(svg_file):
    """(width attr, height attr, (x0, y0, vw, vh) viewBox) of an SVG file."""
    root = ET.parse(svg_file).getroot()
    w, h = _num(root.get("width")), _num(root.get("height"))
    vb = root.get("viewBox")
    if vb:
        x0, y0, vw, vh = [float(t) for t in re.split(r"[ ,]+", vb.strip())[:4]]
    else:
        x0, y0, vw, vh = 0.0, 0.0, w, h
    return root.get("width") or str(vw), root.get("height") or str(vh), (x0, y0, vw, vh)


def paths_to_polylines(paths, step):
    """svgpathtools Paths -> list of (n, 2) arrays, one per continuous subpath; curves sampled every `step`."""
    out = []
    for p in paths:
        for sub in p.continuous_subpaths():
            pts = []
            for seg in sub:
                if type(seg).__name__ == "Line":
                    z = [seg.start, seg.end]
                else:
                    n = max(2, int(seg.length(error=1e-3) / step) + 1)
                    z = [seg.point(t) for t in np.linspace(0, 1, n)]
                for q in (z if not pts else z[1:]):
                    pts.append((q.real, q.imag))
            if len(pts) >= 2:
                out.append(np.array(pts))
    return out


def read_polylines(svg_file, step):
    from svgpathtools import Document
    return paths_to_polylines(Document(str(svg_file)).paths(), step)


def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def fmt_arc(v):
    """Arc radii and end points: near a half turn the centre depends on sqrt(r^2 - (chord / 2)^2), so 0.01 of
    rounding moved the centre of an R = 491 px circle by 1.6 px."""
    return f"{v:.6f}".rstrip("0").rstrip(".")


def piece_cmd(m, b, f=fmt):
    """f: number format; fmt_arc when the path holds an arc, so that arc start points are precise too."""
    if m["type"] == "L":
        return f"L {f(b[0])} {f(b[1])}"
    if m["type"] == "A":
        r, span = m["r"], m["span"]
        large = 1 if abs(span) > math.pi else 0
        sweep = 1 if span > 0 else 0
        return f"A {fmt_arc(r)} {fmt_arc(r)} 0 {large} {sweep} {fmt_arc(b[0])} {fmt_arc(b[1])}"
    c = m["ctrl"]
    return "C " + " ".join(f"{f(p[0])} {f(p[1])}" for p in (c[1], c[2], b))


def primitives_to_svg(all_pieces, width, height, viewbox, stroke_width, linetypes=None, px=1.0):
    """Output of geometry.fit.fit_polylines -> SVG text with M/L/A/C paths (editable in Inkscape).

    linetypes (geometry.linetype, same nesting): patterned pieces get stroke-dasharray with the measured dash and
    gap (px = SVG units per image pixel); a stroke whose pieces differ in line type is split into one path per run."""
    x0, y0, vw, vh = viewbox
    paths = []

    def dash_attr(lt):
        if lt is None or lt.kind not in ("dashed", "dashdot", "dashdotdot") or lt.dash <= 0:
            return ""
        d, g = lt.dash * px, max(lt.gap, 0.5) * px
        pat = {"dashed": [d, g], "dashdot": [d, g, 0.01, g], "dashdotdot": [d, g, 0.01, g, 0.01, g]}[lt.kind]
        return ' stroke-dasharray="' + " ".join(fmt(v) for v in pat) + '"'

    for si, pieces in enumerate(all_pieces):
        lts = linetypes[si] if linetypes is not None else [None] * len(pieces)
        if len(pieces) == 1 and pieces[0][0] == "circle":
            m = pieces[0][1]
            # rounded first, so that the chord is exactly 2 r in the file
            cx, cy, r = round(m["c"][0], 3), round(m["c"][1], 3), round(m["r"], 3)
            f = fmt_arc
            paths.append(f'<path d="M {f(cx + r)} {f(cy)} A {f(r)} {f(r)} 0 1 1 {f(cx - r)} {f(cy)} '
                         f'A {f(r)} {f(r)} 0 1 1 {f(cx + r)} {f(cy)}"{dash_attr(lts[0])}/>')
            continue
        i = 0
        while i < len(pieces):
            j = i + 1
            while j < len(pieces) and dash_attr(lts[j]) == dash_attr(lts[i]):
                j += 1
            f = fmt_arc if any(m["type"] == "A" for m, _ in pieces[i:j]) else fmt
            d = f"M {f(pieces[i][1][0][0])} {f(pieces[i][1][0][1])}"
            for m, P in pieces[i:j]:
                d += " " + piece_cmd(m, P[-1], f)
            paths.append(f'<path d="{d}"{dash_attr(lts[i])}/>')
            i = j
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="{fmt(x0)} {fmt(y0)} {fmt(vw)} {fmt(vh)}">\n'
            f'<g fill="none" stroke="black" stroke-width="{fmt(stroke_width)}" stroke-linecap="round" '
            f'stroke-linejoin="round">\n' + "\n".join(paths) + "\n</g>\n</svg>\n")


def write_strokes_svg(strokes, canvas_size, svg_path, colors=None):
    """Strokes (svgpathtools Paths) -> SVG. colors=None: black (the result); "random": one random colour per
    stroke (shows how lines were grouped into strokes)."""
    h, w = canvas_size
    if colors == "random":
        cs = [tuple(c) for c in np.random.randint(0, 255, size=(len(strokes), 3))]
        wsvg(strokes, colors=cs, stroke_widths=[2] * len(strokes), dimensions=(w, h), filename=str(svg_path))
        return
    attributes = [{"fill": "none", "stroke": "#000000", "stroke-width": "1", "stroke-linecap": "round"}] * len(strokes)
    wsvg(strokes, stroke_widths=[0.5] * len(strokes), dimensions=(w, h), filename=str(svg_path), attributes=attributes)

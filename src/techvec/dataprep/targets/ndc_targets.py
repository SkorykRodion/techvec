"""NDC training targets (edge flags, point maps, under-sampled maps) from vector SVG."""

from PIL import Image
from multiprocessing import Pool
from os import path
from svgpathtools import Path
from svgpathtools import wsvg
import ctypes
import multiprocessing
import numpy as np

from techvec.io.svg import get_line_approximation
from techvec.io.svg import open_svg_flatten
from techvec.io.svg import resize_path
from techvec.dataprep.targets.spatial_index import _overlap_values
from techvec.dataprep.targets.spatial_index import active_cells
from techvec.dataprep.targets.spatial_index import build_aabbtree_from_path
from techvec.dataprep.targets.spatial_index import build_grid_box
from techvec.dataprep.targets.spatial_index import fast_intersect
from techvec.udf import distances_to_edges
from techvec.udf import lines_to_udf_fast


def query_keypt_by_bbox(keypt_svg, bbox, re_scale):
    A, C = bbox
    left, top = A
    right, bottom = C
    keypts = []
    if keypt_svg is not None:
        end_points = filter_pts(keypt_svg["end_point"] * re_scale, left, top, right, bottom)
        sharp_turns = filter_pts(keypt_svg["sharp_turn"] * re_scale, left, top, right, bottom)
        t_junctions = filter_pts(keypt_svg["t_junction"] * re_scale, left, top, right, bottom)
        x_junctions = filter_pts(keypt_svg["x_junction"] * re_scale, left, top, right, bottom)
            
        if len(end_points) > 0:
            keypts.append(end_points)
        if len(sharp_turns) > 0:
            keypts.append(sharp_turns)
        if len(t_junctions) > 0:
            keypts.append(t_junctions)
        if len(x_junctions) > 0:
            keypts.append(x_junctions)
        if len(keypts) > 0:
            avg_pt = np.concatenate(keypts, axis = 0)
            if len(avg_pt.shape) > 1:
                avg_pt = avg_pt.mean(axis = 0)
        else:
            avg_pt = []

        # end_points = np.array(end_points)
        # sharp_turns = np.array(sharp_turns)
        # t_junctions = np.array(t_junctions)
        # x_junctions = np.array(x_junctions)
        # star_junctions = np.array(star_junctions)
        # if len(end_points.shape) == 1:
        #     end_points = end_points[np.newaxis, ...]
        # if len(sharp_turns.shape) == 1:
        #     sharp_turns = sharp_turns[np.newaxis, ...]
        # if len(t_junctions.shape) == 1:
        #     t_junctions = t_junctions[np.newaxis, ...]
        # if len(x_junctions.shape) == 1:
        #     x_junctions = x_junctions[np.newaxis, ...]
        # if len(star_junctions.shape) == 1:
        #     star_junctions = star_junctions[np.newaxis, ...]
    else:
        end_points = []
        sharp_turns = []
        t_junctions = []
        x_junctions = []
        star_junctions = []
        avg_pt = []
    
    
    return end_points, sharp_turns, t_junctions, x_junctions, avg_pt


def filter_pts(pts, left, top, right, bottom, eps = 0):
    if len(pts) == 0:
        return []
    mask_x = np.logical_and(pts[:, 0] >= max(0, left - eps), pts[:, 0] <= right + eps)
    mask_y = np.logical_and(pts[:, 1] >= max(0, top - eps), pts[:, 1] <= bottom + eps)
    res_mask = np.logical_and(mask_x, mask_y)
    if len(res_mask.shape) == 1:
        res_mask = np.repeat(res_mask[..., np.newaxis], 2, axis = -1)
    res = pts[res_mask].reshape(-1, 2)
    # if len(res) > 0:
    #     res = np.unique(pts[res_mask], axis = 0)
    # if len(res.shape) == 1:
    #     res = res[np.newaxis, ...]
    return res


def avg_pts(pts):
    if len(pts.shape) > 1:
        return pts.mean(axis = 0)
    else:
        return pts


def get_edge_flags(paths, pts, keypt_svg, map_size, edge_boxes_x, edge_boxes_y, edge_map_x, edge_map_y, bbtree, edge_flag_mask, multi_grid_sizes = False, active = None):   
    # get current map size
    h, w = map_size
    scaling = 5

    # grid lines for visualization
    grid_lines = Path()
    '''
    For each grid, it will be stored like:
    A ____0____ D
     |         |
     |         |
     1         3
     |         |
      ____2____
    B           C
    '''
    # array for recording how many polylines segment with current edge box (grid)
    intersect_per_grid = np.zeros((h, w, 4)).astype(bool).astype(object)
    # compute edge flag
    for i in range(h):
        for j in range(w):
            # if i == 59 and j == 225:
            #     import pdb
            #     pdb.set_trace()
            if multi_grid_sizes == False:
                i1 = i * scaling
                i2 = (i + 1) * scaling 
                j1 = j * scaling
                j2 = (j + 1) * scaling

            # test x flags
            if edge_boxes_x[i][j][0] != False:
                assert len(edge_boxes_x[i][j]) == 2
                edge_box_x = edge_boxes_x[i][j][0]
                edge_line_x = edge_boxes_x[i][j][1]
                stroke_found = []
                stroke_temp = []
                # find AABB hit result of each edge box
                for path_index, p in _overlap_values(bbtree, edge_box_x):  # patch
                    for t1, t2 in fast_intersect(edge_line_x, p):  # patch
                        # we found a intersection point, else skip current edge
                        if t1 >= 0 and t1 <= 1:
                            if edge_map_x[i][j] == False:
                                edge_map_x[i][j] = True
                            if multi_grid_sizes == False:
                                if edge_flag_mask[i1, j1 + 1: j2].all() == False:
                                    edge_flag_mask[i1, j1 + 1: j2] = True
                            stroke_found.append((path_index, t2))
                            stroke_temp.append(path_index)

                '''
                if one edge intersect with the same in even times (first come out then
                come back eventually), that means the stroke is probably straight and 
                is quite close to the edge box boundary, so the intersection could be 
                generated by overlapping rather than two stroke with clearly oppisite 
                directions. Therefore, it very likely NOT a sharp turn and we should 
                not record it.
                '''
                if len(np.unique(stroke_temp)) == 1 and len(stroke_temp) % 2 == 0:
                    edge_map_x[i][j] = False
                    if multi_grid_sizes == False:
                        edge_flag_mask[i1, j1 + 1: j2] = False
                # else record all poly lines that intersected with current edge box
                else:
                    for path_index, t2 in stroke_found:
                        push_or_add(intersect_per_grid[i][j], 0, (path_index, t2))
                        if i > 0:
                            push_or_add(intersect_per_grid[i - 1][j], 2, (path_index, t2))

                # here 3 controls the density of edge lines for visualization, draw one line every two rows/columns
                if i % 3 == 0: 
                    grid_lines.append(edge_line_x)

            # test y flags, the logical is exactly the same
            if edge_boxes_y[i][j][0] != False:
                assert len(edge_boxes_y[i][j]) == 2
                edge_box_y = edge_boxes_y[i][j][0]
                edge_line_y = edge_boxes_y[i][j][1]
                stroke_found = []
                stroke_temp = []
                for path_index, p in _overlap_values(bbtree, edge_box_y):  # patch
                    for t1, t2 in fast_intersect(edge_line_y, p):  # patch
                        if t1 >= 0 and t1 <= 1:
                            if edge_map_y[i][j] == False:
                                edge_map_y[i][j] = True
                            if multi_grid_sizes == False:
                                if edge_flag_mask[i1+1: i2, j1].all() == False:
                                    edge_flag_mask[i1+1: i2, j1] = True
                            stroke_found.append((path_index, t2))
                            stroke_temp.append(path_index)
                if len(np.unique(stroke_temp)) == 1 and len(stroke_temp) % 2 == 0:
                    edge_map_y[i][j] = False
                    if multi_grid_sizes == False:
                        edge_flag_mask[i1+1: i2, j1] = False
                else:
                    for path_index, t2 in stroke_found:
                        push_or_add(intersect_per_grid[i][j], 1, (path_index, t2))
                        if i > 0:
                            push_or_add(intersect_per_grid[i][j - 1], 3, (path_index, t2))

                if j % 3 == 0:
                    grid_lines.append(edge_line_y)


    

    '''
    Compute the center point, the ambiguous map and the keypoint maps
    '''
    keypt_center = np.zeros((h, w, 2)).astype(float)
    under_sampled_map = np.zeros((h, w)).astype(bool)
    pts = pts.reshape((h + 1, w + 1, 2)) # we will also need to iterate all vertex coordinates as well
    pt_map = np.ones((h, w, 2)) * -1 # the intersection point with negative coordinates is not allowed in our case
    
    '''
        we will refine the keypoint from svg if they are provided,
        the ground truth key point will be different accroding to the resolution 
        of the UDF, lower UDF resolution will merge more keypoints.
    '''
    keypt_sharp_turn = []
    keypt_endpoint = []
    keypt_T = []
    keypt_X = []
    keypt_star = []
    # iterate over each edge box (grid)
    '''
        For each grid, it will be stored like:
        A ____0____ D
         |         |
         |         |
         1         3
         |         |
          ____2____
        B           C
    '''
    for i in range(h):
        for j in range(w):
            # get the vertex coordinate
            A = pts[i][j]
            B = pts[i+1][j]
            C = pts[i+1][j+1]
            D = pts[i][j+1]
            center_point = (A + B + C + D) / 4
            if active is not None and not active[i, j]:  # patch: sparse GT, no strokes nearby
                pt_map[i][j] = center_point
                continue
            # if i == 59 and j == 225:
            #     import pdb
            #     pdb.set_trace()
            end_points, sharp_turns, t_junctions, x_junctions, avg_pt = query_keypt_by_bbox(keypt_svg, (A, C), 1)
            if keypt_svg is not None:
                has_end_pt = len(end_points) > 0
                has_sharp_turn = len(sharp_turns) > 0
                has_t_junction = len(t_junctions) > 0
                has_x_junction = len(x_junctions) > 0
                has_keypt = np.array([has_end_pt, has_sharp_turn, has_t_junction, has_x_junction], dtype=object).any()
            else:
                has_end_pt = False
                has_sharp_turn = False
                has_t_junction = False
                has_x_junction = False
                has_keypt = False

            # if reaches to the last row or the last column, there is no need to check key point anymore.
            if i == h - 1 or j == w - 1:
                pt_map[i][j] = center_point
                continue
            
            # check the edge intersection status
            has_intersect_path = intersect_per_grid[i][j] != False
            intersect_edge_idx = np.where(has_intersect_path)[0]
            valence = has_intersect_path.sum()
            
            # no intersection, no additional check needed
            if valence == 0:
                pt_map[i][j] = center_point
                continue
            # 1 edge has intersection, this indicates an endpoint or a sharp turn point
            # the logic will be:
            # if query result is not empty and the keypoint type matches the valence, record
            # if query result is not empty but the keypoint type doesn't match the valence, average then record
            # if not query result, compute the center point
            elif valence == 1:
                intersect_paths = intersect_per_grid[i][j][intersect_edge_idx[0]]
                if has_keypt:
                    center_point = avg_pt
                else:
                    center_point = get_avg_endpt(intersect_paths, paths, (A, C))
                if len(intersect_paths) == 1:
                    if has_end_pt:
                        center_point = avg_pts(end_points)
                        keypt_endpoint.append(center_point)
                    else:
                        keypt_endpoint.append(center_point)
                elif len(intersect_paths) == 2:
                    update_undersampled_map(under_sampled_map, i, j, h, w, intersect_edge_idx, intersect_per_grid)
                    if has_sharp_turn:
                        center_point = avg_pts(sharp_turns)
                        keypt_sharp_turn.append(center_point)
                    else:
                        keypt_sharp_turn.append(center_point)
                elif len(intersect_paths) > 2:
                    update_undersampled_map(under_sampled_map, i, j, h, w, intersect_edge_idx, intersect_per_grid)
                    keypt_star.append(center_point)

            # either an indermediate point or a sharp turn point
            elif valence == 2:
                strokes1 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[0]]:
                    strokes1.append(pidx)
                strokes2 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[1]]:
                    strokes2.append(pidx)

                strokes = np.array([len(strokes1), len(strokes2)])
                strokes_idx = np.unique(np.concatenate((strokes1, strokes2)))

                is_undersampled = (strokes > 1).any()
                if is_undersampled:
                    update_undersampled_map(under_sampled_map, i, j, h, w, intersect_edge_idx, intersect_per_grid)
                
                common_strokes = np.intersect1d(strokes1, strokes2)
                # if there exists a common stroke, current grid doesn't contain any keypoint
                if len(common_strokes) > 0:
                    if has_t_junction and is_undersampled:
                        center_point = avg_pts(t_junctions)
                        keypt_T.append(center_point)
                    else:
                        # always choose the first stroke
                        common_stroke = common_strokes[0]
                        min_dist, _ = paths[common_stroke].radialrange(complex(*center_point))
                        dist, t = min_dist
                        # assert dist < 0.75 # distance should always smaller than sqrt(2)/2
                        closest_pt = paths[common_stroke].point(t)
                        center_point = np.array([closest_pt.real, closest_pt.imag])
                        clip_pt(center_point, (A, C))
                # things will become a little bit complex here
                # we need more context to tell if this is a sharp turn or just indermediate point
                else:
                    if has_sharp_turn:
                        center_point = avg_pts(sharp_turns)
                        keypt_sharp_turn.append(center_point)
                    elif has_keypt: 
                        center_point = avg_pt
                        if is_undersampled:
                            keypt_star.append(avg_pt)
                    else:
                        center_point = find_center_point(strokes_idx, center_point, paths, (A, C))
                        
            # T-junction
            elif valence == 3:
                strokes1 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[0]]:
                    strokes1.append(pidx)
                strokes2 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[1]]:
                    strokes2.append(pidx)
                strokes3 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[2]]:
                    strokes3.append(pidx)

                strokes = np.array([len(strokes1), len(strokes2), len(strokes3)])
                strokes_idx = np.unique(np.concatenate((strokes1, strokes2, strokes3)))

                is_undersampled = (strokes > 1).any()
                if has_t_junction:
                    center_point = avg_pts(t_junctions)
                elif has_x_junction:
                    center_point = avg_pts(x_junctions)
                elif has_keypt:
                    center_point = avg_pt
                else:
                    center_point = find_center_point(strokes_idx, center_point, paths, (A, C))
                
                if is_undersampled:
                    update_undersampled_map(under_sampled_map, i, j, h, w, intersect_edge_idx, intersect_per_grid)
                if has_keypt:
                    if is_undersampled:
                        keypt_star.append(center_point)
                    else:
                        keypt_T.append(center_point)
                    
            # X-junction
            elif valence == 4:
                strokes1 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[0]]:
                    strokes1.append(pidx)
                strokes2 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[1]]:
                    strokes2.append(pidx)
                strokes3 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[2]]:
                    strokes3.append(pidx)
                strokes4 = []
                for pidx, _ in intersect_per_grid[i][j][intersect_edge_idx[3]]:
                    strokes4.append(pidx)

                strokes = np.array([len(strokes1), len(strokes2), len(strokes3), len(strokes4)])
                strokes_idx = np.unique(np.concatenate((strokes1, strokes2, strokes3, strokes4)))
                is_undersampled = (strokes > 1).any() or has_keypt == False

                if has_x_junction:
                    center_point = avg_pts(x_junctions)
                elif has_keypt:
                    center_point = avg_pt
                else:
                    center_point = find_center_point(strokes_idx, center_point, paths, (A, C))

                if is_undersampled:
                    update_undersampled_map(under_sampled_map, i, j, h, w, intersect_edge_idx, intersect_per_grid)
                if has_keypt:
                    if is_undersampled:
                        keypt_star.append(center_point)
                    else:
                        keypt_X.append(center_point)

        

            if A[0] > center_point[0]:
                print("Warning:\tfind point coordinates underflow, which should no smaller than %f but got %f"%(A[0], center_point[0]))
                center_point[0] = A[0]
            if A[1] > center_point[1]:
                print("Warning:\tfind point coordinates underflow, which should no smaller than %f but got %f"%(A[1], center_point[1]))
                center_point[1] = A[1]

            
            if C[0] < center_point[0]:
                print("Warning:\tfind point coordinates overflow, which should no larger than %f but got %f"%(C[0], center_point[0]))
                center_point[0] = C[0]
            if C[1] < center_point[1]:
                print("Warning:\tfind point coordinates overflow, which should no larger than %f but got %f"%(C[1], center_point[1]))
                center_point[1] = C[1]                
            pt_map[i][j] = center_point
    return pt_map, under_sampled_map, keypt_endpoint, keypt_sharp_turn, keypt_T, keypt_X, keypt_star


def svg_to_gt(svg, keypt = None, shorter_size = None, re_scale = None, offset = 0, approx = False, compute_udf = False, multi_grid_sizes = False):
    '''
    Given, 
        svg, string as the path to svg file
        shorter_size, int as the shorter length of the target UDF map, if it is not None,
            we will resize the svg path to the target size before we start to compute UDF
    Return,
        dist, numpy array the unsigned distance field
    '''
    DEBUG = False
    print("log:\topening %s"%svg)
    paths, (h, w) = open_svg_flatten(svg)
    if keypt is not None:
        print("log:\topening %s"%keypt)
        keypt_svg = {k: np.asarray(v) for k, v in np.load(keypt).items()}  # patch: NpzFile re-reads + decompresses on every [key] access (was ~70% of runtime)
    else:
        print("warning:\tThe keypoint coordinates from SVG is not provided, now the code will still run for debug, however, DO NOT use the output as the ground truth for training!")
        keypt_svg = None

    ## resize and add offset
    '''
    but when generating the ground truth, we should not apply any scaling 
    otherwise there could be a mismatch between the raster/vector image and UDF and edge flags
    '''
    if shorter_size is None and re_scale is None:
        re_scale = 1.0
    elif shorter_size is not None and re_scale is None:
        # this branch is not correct, DON'T USE THIS!
        re_scale = shorter_size / h if h <= w else shorter_size / w
        h = shorter_size if h <= w else int(re_scale * h + 0.5) + 2 * offset
        w = shorter_size if w <= h else int(re_scale * w + 0.5) + 2 * offset
    elif re_scale is None:
        re_scale = 1.0
    else:
        h = int(h * re_scale + 0.5)
        w = int(w * re_scale + 0.5)
    paths = resize_path(paths, [re_scale, re_scale], offset)

    # debug for svg resize code
    '''
    if DEBUG and re_scale != 1:
        wsvg(paths, stroke_widths = [0.5]*len(paths), dimensions = (w, h), filename = svg.replace(".svg", "_%d.svg"%shorter_size))
    '''
    
    ## init edge map
    '''
    h, w here should still be in image domain
    '''
    if multi_grid_sizes:
        h2 = int(h * 2) # sub-pixel
        w2 = int(w * 2)
        hs = [h, h2]
        ws = [w, w2]
        gs = [1, 0.5] # grid size

    dims = np.array([h, w])
    edge_map_x = np.zeros(dims).astype(bool)
    edge_map_y = np.zeros(dims).astype(bool)
    if multi_grid_sizes:
        dims2 = np.array([h2, w2]).astype(int)
        edge_map_x2 = np.zeros(dims2).astype(bool)
        edge_map_y2 = np.zeros(dims2).astype(bool)
        edge_maps_xs = [edge_map_x, edge_map_x2]
        edge_maps_ys = [edge_map_y, edge_map_y2]
    
    ## construct coordinates along x, y axis with multi-resolution
    '''
    xs, ys should be dual contouring points (UDF domain), therefore its dimension should increased
    by 1 based on dimension in the image domain
    '''
    xs = np.linspace(start = 0, stop = w, num = w + 1) 
    ys = np.linspace(start = 0, stop = h, num = h + 1)
    if multi_grid_sizes:
        # 2 x 2 grid
        assert w % 2 == 0
        assert h % 2 == 0
        xs2 = np.linspace(start = 0, stop = w, num = int(w2 + 1)) 
        ys2 = np.linspace(start = 0, stop = h, num = int(h2 + 1))
        xss = [xs, xs2]
        yss = [ys, ys2]

    ## generate edges that are used as UDF computation
    paths_approx, invert_idx, invert_type, edges = get_line_approximation(paths, subdivide = 8)
    # if DEBUG:
    #     wsvg(paths_approx, stroke_widths = [0.5]*len(paths_approx), dimensions = (w, h), filename = svg.replace(".svg", "_approx.svg"))

    bbtree = build_aabbtree_from_path(paths)    
    active1 = active_cells(paths, xs, ys)  # patch: sparse GT
    edge_boxes_x, edge_boxes_y, pts = build_grid_box(xs, ys, active = active1)
    if multi_grid_sizes:
        active2 = active_cells(paths, xss[1], yss[1])
        actives = [active1, active2]
        edge_boxes_x2, edge_boxes_y2, pts2 = build_grid_box(xss[1], yss[1], active = active2)
        edge_boxes_xs = [edge_boxes_x, edge_boxes_x2]
        edge_boxes_ys = [edge_boxes_y, edge_boxes_y2]
        ptss = [pts, pts2]

    ## compute UDF, but since we compute UDF on the fly during training, so let's skip this step
    def get_udf(paths, h, w):
        # DON'T use the gradient map in the output result, it is NOT accurate!
        print("Log:\tgenerating accurate UDF")
        def get_acc_distance(distances, p_idx, pt_idx, path, pt):
            dist, _ = path.radialrange(complex(*(pt)))
            distances[p_idx][pt_idx] = dist[0]
        # https://stackoverflow.com/questions/5549190/is-shared-readonly-data-copied-to-different-processes-for-multiprocessing/5550156#5550156
        shared_array_base = multiprocessing.Array(ctypes.c_double, len(paths) * w * h)
        distances = np.ctypeslib.as_array(shared_array_base.get_obj())
        distances = distances.reshape(len(paths), w * h)
        # distances = np.zeros((len(paths), w * h))
        args_acc_udf = []
        for p_idx in range(len(paths)):
            for pt_idx in range(w * h):
                # radialrange returns the tuples (d_min, t_min) and (d_max, t_max)
                args_acc_udf.append((distances, p_idx, pt_idx, paths[p_idx], pts[pt_idx]))
        with Pool(processes=8) as pool:
            pool.starmap(get_acc_distance, args_acc_udf)
        udf = np.sort(distances, axis = 0)[0, :].reshape((h, w))
        gradients = np.zeros((h, w, 2))
        del distances
        return udf, gradients
    def get_udf_fast(edges, pts, h, w, gs, mode = 'v0'):
        # print("Log:\tgenerating UDF")
        '''
        find the closest path of each point
        '''        
        # this really uses crazy mount of RAM!
        # DON'T set resize greater than 512 if you don't have your RAM greater than 32GB!
        if mode == 'v0':
            udf, gradient = lines_to_udf_fast(np.asarray(edges, float).reshape(-1, 2), (h, w), gs)
        else:
            distances, gradients = distances_to_edges(pts.T, edges)
            dist_idx = np.argsort(distances, axis = 0)[0, :]
            gradient = np.take_along_axis(gradients, dist_idx[np.newaxis, np.newaxis, ...], axis = 0).squeeze().T.reshape(h, w, 2)
            udf = np.take_along_axis(distances, dist_idx[np.newaxis, ...], axis = 0).squeeze().T.reshape(h, w)
            if DEBUG:
                udf = np.sort(distances, axis = 0)[0, :].reshape((h, w))
                Image.fromarray(udf.astype(np.uint8)).save(svg.replace(".svg", "_udf_approx.png"))
            num_paths, num_grid_vertices = distances.shape
            assert num_grid_vertices == w * h
            del distances # release the RAM ASAP
        return udf, gradient
    if compute_udf:
        if DEBUG:
            print("log:\tcomputing UDF")
        if approx:
            if multi_grid_sizes:
                udf = []
                for hh, ww in zip(hs, ws):
                    udf_, _ = get_udf(paths, hh, ww)
                    udf.append(udf_)
            else:
                udf, gradient = get_udf(paths, h, w)
        else:    
            if multi_grid_sizes:
                udf = []
                for i, s in enumerate(zip(hs, ws)):
                    hh, ww = s
                    udf_, _ = get_udf_fast(edges, pts, int(hh), int(ww), gs[i])
                    udf_[udf_ >= 5] = 5
                    udf.append(udf_)
            else:
                udf, gradient = get_udf_fast(edges, pts, h, w, 1)
    else:
        udf = None

    # upscale the edge flag mask for better visualization result
    scaling = 5
    edge_flag_mask = np.zeros((h * scaling, w * scaling)).astype(bool)
    if multi_grid_sizes:
        edge_flag_mask2 = np.zeros((h2 * scaling, w2 * scaling)).astype(bool)
        edge_flag_masks = [edge_flag_mask, edge_flag_mask2]

    '''
    compute ground truth edge flags 
    '''
    if multi_grid_sizes:
        pt_map = []
        under_sampled_map = []
        keypt_endpoint = []
        keypt_sharp_turn = []
        keypt_T = []
        keypt_X = []
        keypt_star = []
        for i in range(len(gs)):
            if DEBUG:
                print("log:\tgenerating edge flag ground truth with grid size %d"%gs[i])
            pt_map_, under_sampled_map_, keypt_endpoint_, keypt_sharp_turn_, keypt_T_, keypt_X_, keypt_star_ =\
                get_edge_flags(paths, ptss[i], keypt_svg, (hs[i], ws[i]), edge_boxes_xs[i], edge_boxes_ys[i], 
                    edge_maps_xs[i], edge_maps_ys[i], bbtree, edge_flag_masks[i], active = actives[i])
            pt_map.append(pt_map_)
            under_sampled_map.append(under_sampled_map_)
            keypt_endpoint.append(keypt_endpoint_)
            keypt_sharp_turn.append(keypt_sharp_turn_)
            keypt_T.append(keypt_T_)
            keypt_X.append(keypt_X_)
            keypt_star.append(keypt_star_)
        edge_map_x = edge_maps_xs
        edge_map_y = edge_maps_ys
    else:
        if DEBUG:
            print("Log:\tgenerating edge flag ground truth")
        pt_map, under_sampled_map, keypt_endpoint, keypt_sharp_turn, keypt_T, keypt_X, keypt_star =\
            get_edge_flags(paths, pts, keypt_svg, (h, w), edge_boxes_x, edge_boxes_y, edge_map_x, edge_map_y, bbtree, edge_flag_mask, active = active1)

    if DEBUG and multi_grid_sizes == False:
        Image.fromarray(edge_flag_mask).save(svg.replace(".svg", "_edge_flag.png")) 
        Image.fromarray(under_sampled_map).save(svg.replace(".svg", "_under_sampled_map.png")) 
        # wsvg(grid_lines, stroke_widths = [0.5], colors = ["green"], dimensions = (w, h), filename = svg.replace(".svg", "_grid_lines.svg"))
        pts = [complex(*(pt[0], pt[1])) for pt in keypt_endpoint]
        pt_num = len(pts)
        if pt_num > 0:
            wsvg(node_radii=[0.5]*pt_num, nodes=pts, dimensions = (w, h),
                     node_colors=["red"]*pt_num, filename=svg.replace(".svg", "_1_endpt.svg"))

        pts = [complex(*(pt[0], pt[1])) for pt in keypt_sharp_turn]
        pt_num = len(pts)
        if pt_num > 0:
            wsvg(node_radii=[0.5]*pt_num, nodes=pts, dimensions = (w, h),
                     node_colors=["green"]*pt_num, filename=svg.replace(".svg", "_2_sharp.svg"))

        pts = [complex(*(pt[0], pt[1])) for pt in keypt_T]
        pt_num = len(pts)
        if pt_num > 0:
            wsvg(node_radii=[0.5]*pt_num, nodes=pts, dimensions = (w, h),
                     node_colors=["purple"]*pt_num, filename=svg.replace(".svg", "_3_T.svg"))

        pts = [complex(*(pt[0], pt[1])) for pt in keypt_X]
        pt_num = len(pts)
        if pt_num > 0:
            wsvg(node_radii=[0.5]*pt_num, nodes=pts, dimensions = (w, h),
                     node_colors=["blue"]*pt_num, filename=svg.replace(".svg", "_4_X.svg"))

        pts = [complex(*(pt[0], pt[1])) for pt in keypt_star]
        pt_num = len(pts)
        if pt_num > 0:
            wsvg(node_radii=[0.5]*pt_num, nodes=pts, dimensions = (w, h),
             node_colors=["blue"]*pt_num, filename=svg.replace(".svg", "_5_star.svg"))

    keypt_endpoint = np.array(keypt_endpoint, dtype=object)
    keypt_sharp_turn = np.array(keypt_sharp_turn, dtype=object)
    keypt_T = np.array(keypt_T, dtype=object)
    keypt_X = np.array(keypt_X, dtype=object)
    keypt_star = np.array(keypt_star, dtype=object)

    return udf, edge_map_x, edge_map_y, pt_map, under_sampled_map, keypt_endpoint, keypt_sharp_turn, keypt_T, keypt_X, keypt_star


def update_undersampled_map(under_sampled_map, i, j, h, w, intersect_edge_idx, intersect_per_grid):
    under_sampled_map[i][j] = True
    if 0 in intersect_edge_idx and i > 0:
        if len(intersect_per_grid[i][j][0]) > 1:
            under_sampled_map[i - 1][j] = True
    if 1 in intersect_edge_idx and j > 0:
        if len(intersect_per_grid[i][j][1]) > 1:
            under_sampled_map[i][j - 1] = True
    if 2 in intersect_edge_idx and i < h - 1:
        if len(intersect_per_grid[i][j][2]) > 1:
            under_sampled_map[i + 1][j] = True
    if 3 in intersect_edge_idx and j > 0:
        if len(intersect_per_grid[i][j][3]) > 1:
            under_sampled_map[i][j + 1] = True

    # if this grid is on one of the 4 corner of a cross shape flag, we need to label all left 3 grids
    # cause this will make the refine problem easier
    # at bottom right
    if 0 in intersect_edge_idx and 1 in intersect_edge_idx:
        # get top left gird intersection status
        has_intersect_path = intersect_per_grid[i - 1][j - 1] != False
        intersect_edge_topleft_idx = np.where(has_intersect_path)[0]
        if 2 in intersect_edge_topleft_idx and 3 in intersect_edge_topleft_idx:
            under_sampled_map[i - 1][j] = True
            under_sampled_map[i][j - 1] = True
            under_sampled_map[i - 1][j - 1] = True
    # at bottom left
    if 0 in intersect_edge_idx and 3 in intersect_edge_idx:
        # get top left gird intersection status
        has_intersect_path = intersect_per_grid[i - 1][j + 1] != False
        intersect_edge_topright_idx = np.where(has_intersect_path)[0]
        if 1 in intersect_edge_topright_idx and 2 in intersect_edge_topright_idx:
            under_sampled_map[i - 1][j] = True
            under_sampled_map[i][j + 1] = True
            under_sampled_map[i - 1][j + 1] = True
    # at top left
    if 2 in intersect_edge_idx and 3 in intersect_edge_idx:
        has_intersect_path = intersect_per_grid[i + 1][j + 1] != False
        intersect_edge_bottomright_idx = np.where(has_intersect_path)[0]    
        if 0 in intersect_edge_bottomright_idx and 1 in intersect_edge_bottomright_idx:
            under_sampled_map[i][j + 1] = True
            under_sampled_map[i + 1][j] = True
            under_sampled_map[i + 1][j + 1] = True
    # at top right
    if 1 in intersect_edge_idx and 2 in intersect_edge_idx:
        has_intersect_path = intersect_per_grid[i + 1][j - 1] != False
        intersect_edge_bottomleft_idx = np.where(has_intersect_path)[0]
        if 0 in intersect_edge_bottomleft_idx and 3 in intersect_edge_bottomleft_idx:
            under_sampled_map[i][j - 1] = True
            under_sampled_map[i + 1][j] = True
            under_sampled_map[i + 1][j - 1] = True


def find_center_point(strokes_idx, center_point, paths, bbox):
    res = []
    A, C = bbox
    l, t = A; r, b = C
    for idx in strokes_idx:
        min_dist, _ = paths[idx].radialrange(complex(*center_point))
        dist, t0 = min_dist
        # assert dist < 0.75
        pt = paths[idx].point(t0)
        res.append((pt.real, pt.imag))
    res = np.array(res).mean(axis = 0)
    res[0] = res[0].clip(l, r)
    res[1] = res[1].clip(t, b)
    return res


def get_avg_endpt(intersect_paths, paths, bbox):
    center_points = []
    for pidx, t2 in intersect_paths:
        t2 = 0 if t2 < 0.5 else 1
        center_point = paths[pidx].point(t2)
        center_point = np.array([center_point.real, center_point.imag])
        center_points.append(center_point)
    center_point = np.array(center_points).mean(axis = 0)
    center_point = clip_pt(center_point, bbox)
    return center_point    


def clip_pt(pt, bbox):
    A, C = bbox
    l, t = A; r, b = C
    pt[0] = pt[0].clip(l, r)
    pt[1] = pt[1].clip(t, b)
    return pt


def push_or_add(edges, eidx, pidx):
    if edges[eidx] == False:
        edges[eidx] = [pidx]
    else:
        if pidx not in edges[eidx]:
            edges[eidx].append(pidx)


def svg_to_gt_batch(svg_path, keypt_path, save_path, size = None, re_scale = None, offset = 0, approx = False, compute_udf = False, multi_grid_sizes = False):
    try:
        p, svg = path.split(svg_path)
        if path.exists(path.join(save_path, svg.replace(".svg", ".npz"))): return
        udf, edge_map_x, edge_map_y, pt_map, under_sampled_map, keypt_endpoint, keypt_sharp_turn, keypt_T, keypt_X, keypt_star \
            = svg_to_gt(svg_path, keypt_path, size, re_scale, offset, approx, compute_udf, multi_grid_sizes)
        
        print("log:\tsaving to %s"%str(path.join(save_path, svg.replace(".svg", ".npz"))))
        def _obj(lst):
            # patch: lists of arrays with different shapes (1px and 0.5px grids) must be saved as
            # object arrays explicitly; NumPy >= 1.24 no longer does this implicitly and raises.
            if not isinstance(lst, (list, tuple)):
                return lst
            arr = np.empty(len(lst), dtype=object)
            for i, x in enumerate(lst):
                arr[i] = x
            return arr
        np.savez_compressed(path.join(save_path, svg.replace(".svg", ".npz")), 
            udf = _obj(udf), edge_x = _obj(edge_map_x), edge_y = _obj(edge_map_y), pt_map = _obj(pt_map),
            under_sampled = _obj(under_sampled_map), end_point = _obj(keypt_endpoint),
            sharp_turn = _obj(keypt_sharp_turn), T = _obj(keypt_T), X = _obj(keypt_X), star = _obj(keypt_star))
    except Exception as e:
        print("log:\tunsupport SVG, skip current file: %s: %s"%(type(e).__name__, e))  # patch: show the reason
    return 0

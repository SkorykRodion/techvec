"""Repair of under-sampled regions ("USM surgery") using predicted key points."""

from svgpathtools import Line
import copy
import cv2
import numpy as np
import time

from techvec.ndc.grid import align_keypt
from techvec.ndc.grid import downsample_all
from techvec.ndc.grid import get_valence_np
from techvec.ndc.grid import linemap_to_lines
from techvec.ndc.grid import pt_num


def refine_topology(edge_map, pt_map, under_sampled_map, lines_map_x, 
    lines_map_y, keypts, 
    tensor_input = False, 
    down_rate = 2, 
    downsample = True, 
    manual = False,
    full_auto_mode = False):
    '''
    lines_map_x, line_map_y will be inplace modified
    '''
    kernel = np.array([[1, 1, 1],[1, 1, 1],[1, 1, 1]], dtype = np.uint8)
    if tensor_input:
        assert manual == False
        edge_map = edge_map.squeeze().to(bool).detach().cpu().numpy()
        pt_map = pt_map.squeeze().detach().cpu().numpy()
        under_sampled_map = under_sampled_map.squeeze().to(bool).detach().cpu().numpy()
    h, w = edge_map.shape[0], edge_map.shape[1]
    long_side = h if h > w else w
    ## register keypoints to pt map
    edge_map_x = edge_map[..., 0]
    edge_map_y = edge_map[..., 1]

    valence_map, pt_mask = get_valence_np(edge_map_x, edge_map_y)
    pt_type = np.zeros(valence_map.shape)
    idx_to_keypts = {}

    # align key points and update them back to dict
    if manual == False:
        keypts['end_point'] = align_keypt(pt_map, keypts['end_point'], valence_map, 1, pt_type, idx_to_keypts, 3.5)
        keypts['sharp_turn'] = align_keypt(pt_map, keypts['sharp_turn'], valence_map, 2, pt_type, idx_to_keypts, 3.5)
        # some times there could exists T or X junction but with just valence 2 vertexs
        align_keypt(pt_map, keypts['junc'], valence_map, 2, pt_type, idx_to_keypts)
        keypts['junc'] = align_keypt(pt_map, keypts['junc'], valence_map, 3, pt_type, idx_to_keypts, 3.5)
    # for the predicted keypoints, they should have been aligned, 
    # for the new keypoint, they are user input, should be accurate
    # therefore, there is no need to do the alignment
    # else:
    #     align_keypt(pt_map, keypts['end_point'], valence_map, 1, pt_type, idx_to_keypts, 3.5)
    #     align_keypt(pt_map, keypts['sharp_turn'], valence_map, 2, pt_type, idx_to_keypts, 3.5)
    #     align_keypt(pt_map, keypts['junc'], valence_map, 2, pt_type, idx_to_keypts)
    #     align_keypt(pt_map, keypts['junc'], valence_map, 3, pt_type, idx_to_keypts, 3.5)

    # remove possible holes
    if manual == False:
        _, regions_raw = cv2.connectedComponents(under_sampled_map.astype(np.uint8), connectivity = 4)
        under_sampled_map = cv2.dilate( under_sampled_map.astype(np.uint8), kernel, iterations = 1 )
        under_sampled_map = cv2.erode( under_sampled_map.astype(np.uint8), kernel, iterations = 1 )
        # split under sampled map into individual regions
        _, regions = cv2.connectedComponents(under_sampled_map.astype(np.uint8), connectivity = 4)
    else:
        regions = under_sampled_map

    under_sampled_map_applied = np.zeros(under_sampled_map.shape).astype(int)
    under_sampled_map_uncertain = np.zeros(under_sampled_map.shape).astype(int)

    # for each region reconstruct the topology
    if len(np.unique(regions)) == 1: 
        lines = linemap_to_lines(lines_map_x, lines_map_y)
        return lines, {}, under_sampled_map, under_sampled_map_uncertain
    
    # record current region need usm surgery
    refined_lines = []
    refined_dict = {}
    # pixels of every region in one pass (row-major within a region, like np.where(regions == idx));
    # all per-region work below touches only these pixels / a small crop instead of the full grid
    pixels = region_pixels(regions)
    valence_nonzero = valence_map != 0
    usm_bool = under_sampled_map.astype(bool)
    for idx in np.unique(regions):
        if idx == 0: continue # skip background
        ys, xs = pixels[idx]
        # skip if the USM is too large or it connect two USM regions
        if manual == False:
            r = np.unique(regions_raw[ys, xs])
            r = r[r!=0]
            if (len(ys) > long_side / 50) or len(r) > 1:
                continue
        # get the connection points from the given region
        connection_pts = find_connection_points(valence_nonzero, pt_map, (ys, xs), usm_bool)
        if connection_pts == False: continue
        # update the region topology; extra_cells: grid cells outside the region it also changes
        extra_cells = []
        applied, added_lines = update_line_maps(lines_map_x, lines_map_y, pt_map, pt_mask, pt_type, connection_pts,
            (ys, xs), refined_lines, idx_to_keypts, extra_cells, manual, keypts, full_auto_mode)
        if applied is not None:
            target = under_sampled_map_applied if applied else under_sampled_map_uncertain
            target[ys, xs] = idx
            for i, j in extra_cells:
                target[i, j] = idx
            if applied:
                refined_dict[idx] = added_lines

    # it is unsafe to downsample SVG under manual mode, cause now the USM is probably not complete
    if downsample:
        start = time.time()
        lines = downsample_all(edge_map_x, edge_map_y, pt_map, regions != 0, 
            valence_map, pt_type, lines_map_x, lines_map_y, ratio = down_rate)
        end = time.time()
        print("log:\tdual contouring downsampling finished in %.2f seconds"%(end-start))
    else:
        lines = linemap_to_lines(lines_map_x, lines_map_y)    

    if len(refined_lines) > 0:
        assert len(refined_lines) % 2 == 0
        for i in range(len(refined_lines)-1, -1, -2):
            if len(refined_lines[i].shape) < 1 or len(refined_lines[i - 1].shape) < 1:
                refined_lines.pop(i)
                refined_lines.pop(i-1)
        refined_lines = np.stack(refined_lines, axis = 0)
        if len(refined_lines) > 0:
            lines = np.concatenate((lines, refined_lines), axis = 0)
    return lines, refined_dict, under_sampled_map_applied, under_sampled_map_uncertain


def connect_usm_pts(connection_pts, pt, added_lines):
    assert pt_num(pt) == 1
    for i in range(len(connection_pts)):
        added_lines.append(connection_pts[i][0])
        added_lines.append(pt)


def update_line_maps(lines_map_x, lines_map_y, pt_map, pt_mask, pt_type, connection_pts, 
        region, refined_lines, idx_to_keypts, 
        usm_updated = None, 
        manual = False, 
        keypts = None,
        full_auto_mode = False):
    # this is a inplace function!
    # rebuild the topology inside this region
    # get the region valence
    valence = len(connection_pts)
    added_lines = []
    ys, xs = region      # pixels of the region (row-major)
    if manual and full_auto_mode == False:
        assert keypts is not None
        mask = np.zeros(pt_type.shape, dtype = bool)
        mask[ys, xs] = True
        end, sharp, junc, avg_pt = query_keypt_by_region_no_alginment(keypts, mask, pt_map, pt_mask)
    else:
        end, sharp, junc, avg_pt = query_keypt_by_region(pt_type, (ys, xs), idx_to_keypts, pt_map, pt_mask)
    manual = manual or full_auto_mode
    need_update = False
    if valence == 0: 
        return None, None
    # end point
    elif valence == 1:
        if pt_num(end) == 1 and (pt_num(junc) == 0 or manual):
            connect_usm_pts(connection_pts, end, added_lines)
            need_update = True
    elif valence == 2:
        need_update = True
        if pt_num(sharp) == 1 and (pt_num(end) == 0 or manual):
            connect_usm_pts(connection_pts, sharp, added_lines)
        elif pt_num(junc) == 1 and (pt_num(end) == 0 or manual):
            connect_usm_pts(connection_pts, junc, added_lines)
        elif pt_num(end) >= 1 and pt_num(sharp) >= 1 and pt_num(junc) >=1:
            s = sharp if pt_num(sharp) == 1 else sharp[0]
            connect_usm_pts(connection_pts, s, added_lines)
        elif pt_num(sharp) > 1:
            need_update = False
        elif pt_num(end) > 0 and manual == False:
            need_update = False
        elif manual:
            added_lines.append(connection_pts[0][0])
            added_lines.append(connection_pts[1][0])
        else:
            need_update = False

    # T, Y junction
    elif valence == 3:
        need_update = True
        if pt_num(junc) == 1 and (pt_num(end) == 0 or manual):
            connect_usm_pts(connection_pts, junc, added_lines)
        elif pt_num(sharp) == 1 and (pt_num(end) == 0 or manual):
            connect_usm_pts(connection_pts, sharp, added_lines)
        elif pt_num(end) >= 1 and pt_num(sharp) >= 1 and pt_num(junc) >=1:
            j = junc if pt_num(junc) == 1 else junc[0]
            connect_usm_pts(connection_pts, j, added_lines)
        elif pt_num(junc) > 1:
            need_update = False
        elif len(end) > 0 and manual == False:
            need_update = False
        elif manual:
            # for i in range(len(connection_pts)):
            #     added_lines.append(connection_pts[i][0])
            #     added_lines.append(avg_pt)
            dir_matrix = get_direction_matrix(connection_pts)
            assert (3, 3) == dir_matrix.shape
            pt_idx01 = np.unravel_index(np.argmax(dir_matrix), dir_matrix.shape)
            assert len(pt_idx01) == 2
            pt_idx2 = [i for i in [0, 1, 2] if i not in pt_idx01]
            pt0 = connection_pts[pt_idx01[0]][0]
            pt1 = connection_pts[pt_idx01[1]][0]
            pt2 = connection_pts[pt_idx2[0]][0]
            pt3 = (pt0 + pt1) / 2
            added_lines.append(pt0)
            added_lines.append(pt1)
            added_lines.append(pt2)
            added_lines.append(pt3)
        else:
            need_update = False

    # X junction
    elif valence == 4:
        need_update = True
        if pt_num(junc) == 1 and (len(end) == 0 or manual):
            connect_usm_pts(connection_pts, junc, added_lines)
        elif pt_num(sharp) == 1 and (pt_num(end) == 0 or manual):
            connect_usm_pts(connection_pts, sharp, added_lines)
        elif pt_num(end) >= 1 and pt_num(sharp) >= 1 and pt_num(junc) >=1:
            j = junc if pt_num(junc) == 1 else junc[0]
            connect_usm_pts(connection_pts, j, added_lines)
        elif (pt_num(junc) > 1 or len(end) > 0) and manual == False:
            need_update = False
        elif manual:
            try:
                tans_edge = []
                # let's emumerate all possible connections here
                # (0, 1), (2, 3)
                line0 = Line(complex(*connection_pts[0][0]), complex(*connection_pts[1][0]))
                line1 = Line(complex(*connection_pts[2][0]), complex(*connection_pts[3][0]))
                tans_edge.append(line0.unit_tangent(0))
                tans_edge.append(line1.unit_tangent(0))
                # (1, 2), (0, 3)
                line0 = Line(complex(*connection_pts[1][0]), complex(*connection_pts[2][0]))
                line1 = Line(complex(*connection_pts[0][0]), complex(*connection_pts[3][0]))
                tans_edge.append(line0.unit_tangent(0))
                tans_edge.append(line1.unit_tangent(0))
                # (0, 2), (1, 3)
                line0 = Line(complex(*connection_pts[0][0]), complex(*connection_pts[2][0]))
                line1 = Line(complex(*connection_pts[1][0]), complex(*connection_pts[3][0]))
                tans_edge.append(line0.unit_tangent(0))
                tans_edge.append(line1.unit_tangent(0))
                tans_stroke = []
                for i in range(4):
                    tans_stroke.append(connection_pts[i][1])
                dir_matrix = np.zeros((6, 4))
                for i in range(6):
                    for j in range(4):
                        dir_matrix[i][j] = complex_dot(tans_edge[i], tans_stroke[j])
                dir_matrix = dir_matrix.mean(axis = 1).squeeze()
                parallel_idx = np.argsort(dir_matrix)
                group_list = [((0, 1), (2, 3)), ((1, 2), (0, 3)), ((0, 2), (1, 3))]

                if parallel_idx[-1] == 0 and dir_matrix[1] > 0.9 or parallel_idx[-1] == 1 and dir_matrix[0] > 0.9:
                    group_a = group_list[0][0]
                    group_b = group_list[0][1]

                elif parallel_idx[-1] == 2 and dir_matrix[3] > 0.9 or parallel_idx[-1] == 3 and dir_matrix[2] > 0.9:
                    group_a = group_list[1][0]
                    group_b = group_list[1][1]

                elif parallel_idx[-1] == 4 and dir_matrix[5] > 0.9 or parallel_idx[-1] == 5 and dir_matrix[4] > 0.9:
                    group_a = group_list[2][0]
                    group_b = group_list[2][1]
                update_x_junction(connection_pts, group_a, group_b, added_lines)    
            except:
                for i in range(len(connection_pts)):
                    added_lines.append(connection_pts[i][0])
                    added_lines.append(avg_pt)
        else:
            need_update = False

    # valence > 4:
    else:
        need_update = True
        if pt_num(junc) == 1 and (len(end) == 0 or manual):
            connect_usm_pts(connection_pts, junc, added_lines)
        elif pt_num(end) >= 1 and pt_num(sharp) >= 1 and pt_num(junc) >=1:
            j = junc if pt_num(junc) == 1 else junc[0]
            connect_usm_pts(connection_pts, j, added_lines)
        elif (pt_num(junc) > 1 or len(end) > 0) and manual == False:
            need_update = False
        elif manual:
            for i in range(len(connection_pts)):
                added_lines.append(connection_pts[i][0])
                added_lines.append(avg_pt)
        else:
            need_update = False
            
    # reset all edge flags in the under sampled region
    if need_update:
        cpt_coord = np.stack((ys, xs), axis = 1)
        h, w = lines_map_x.shape[0], lines_map_x.shape[1]
        for idx in range(len(cpt_coord)):
            i, j = cpt_coord[idx]
            lines_map_x[i][j] = False
            lines_map_y[i][j] = False
        for k in range(len(connection_pts)):
            i, j, edge = connection_pts[k][2]
            if edge == 2: # bottom
                lines_map_x[i][j] = False
            if edge == 3: # right
                lines_map_y[i][j] = False
            if usm_updated is not None:
                usm_updated.append((i, j))
        assert len(added_lines) > 0
        assert len(added_lines) % 2 == 0
        for i in range(len(added_lines)):
            refined_lines.append(added_lines[i])
    
    return need_update, added_lines


def update_x_junction(connection_pts, group_a, group_b, refined_lines):
    idx0, idx1 = group_a
    idx2, idx3 = group_b
    pt0 = connection_pts[idx0][0]
    pt1 = connection_pts[idx1][0]
    pt2 = connection_pts[idx2][0]
    pt3 = connection_pts[idx3][0]
    done = False
    if (pt0 != pt1).any() and (pt2 != pt3).any(): 
        line1 = Line(complex(*pt0), complex(*pt1))
        line2 = Line(complex(*pt2), complex(*pt3))
        if len(line1.intersect(line2)) == 0:
            refined_lines.append(pt0)
            refined_lines.append(pt1)
            refined_lines.append(pt2)
            refined_lines.append(pt3)
            done = True
    if (pt0 != pt3).any() and (pt2 != pt1).any() and not done: 
        line1 = Line(complex(*pt0), complex(*pt3))
        line2 = Line(complex(*pt2), complex(*pt1))
        if (len(line1.intersect(line2)) == 0):
            refined_lines.append(pt0)
            refined_lines.append(pt3)
            refined_lines.append(pt2)
            refined_lines.append(pt1)


def get_direction_matrix(connection_pts):
    tans = []
    size = len(connection_pts)
    for i in range(size):
        tans.append(connection_pts[i][1])
    dir_matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(i + 1, size):
            dir_matrix[i][j] = complex_dot(tans[i], tans[j])
    return dir_matrix


def complex_dot(a, b):
    a_np = np.array((a.real, a.imag))
    b_np = np.array((b.real, b.imag))
    return abs(np.dot(a_np, b_np))


def region_pixels(regions):
    """{label: (ys, xs)} for every label of a label map, pixels in row-major order (one stable sort)."""
    h, w = regions.shape
    flat = regions.ravel()
    order = np.argsort(flat, kind = "stable")
    labels, starts = np.unique(flat[order], return_index = True)
    ends = np.append(starts[1:], len(order))
    return {lab: np.divmod(order[a:b], w) for lab, a, b in zip(labels, starts, ends)}


def region_contours(ys, xs, shape):
    """cv2.findContours of the region mask, computed on a crop with a 1 px margin (offset back to image
    coordinates): same contours as on the full mask, without touching the whole grid."""
    h, w = shape
    y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, h)
    x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, w)
    mask = np.zeros((y1 - y0, x1 - x0), dtype = np.uint8)
    mask[ys - y0, xs - x0] = 255
    cnt, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE, offset = (int(x0), int(y0)))
    return cnt


def find_connection_points(pt_grid_map, pt_map, region, under_sampled_map):
    # let's just find the connection points only in this function
    # region: (ys, xs) pixels of the region
    # the coordinate in cnt is xy, not ij!
    assert pt_grid_map.shape[0] == pt_map.shape[0] and pt_grid_map.shape[1] == pt_map.shape[1]
    h, w = pt_grid_map.shape[0], pt_grid_map.shape[1]
    # get the coords of region boundary
    cnt = region_contours(region[0], region[1], (h, w))
    if len(cnt) != 1: return False
    cnt = cnt[0].squeeze(axis = 1)
    connection_pts = []
    for idx in range(len(cnt)):
        j, i = cnt[idx]
        if i == 0 or j == 0: continue
        if i > h -5 or j > w - 5: continue # skip if it is too close to right and bottom
        if pt_grid_map[i][j] == False: continue

        # find if there exists poly lines coming from (top, left, bottom, right)
        ef = get_edge_flag_per_grid(pt_grid_map, i, j) # ef is edge flag that indicate if poly line exists
        # find if the (top, left, bottom, right) of current location also has under sampling flag
        # this could be useful to tell if we are on a boundary
        uf = get_under_sampled_flag_per_grid(under_sampled_map, i, j) # usm flag
        # find the direction that has the edge coming and is outside the USM
        cpf = np.logical_and(ef, np.logical_not(uf))# connection points flag
        # connection_pts = [start point, line tangent at break point, coord, where to connect]
        '''
        where to connect:
            0: top
            1: left
            2: bottom
            3: right
        '''
        if cpf.any():
            con_pt_idx = np.where(cpf)[0]
            end_pt = pt_map[i][j] # why we need this?
            if 0 in con_pt_idx:
                start_pt0 = pt_map[i - 1][j]
                connection_pts.append((start_pt0, Line(complex(*start_pt0), complex(*end_pt)).unit_tangent(0), (i-1, j, 0)))
            if 1 in con_pt_idx:
                start_pt1 = pt_map[i][j - 1]
                connection_pts.append((start_pt1, Line(complex(*start_pt1), complex(*end_pt)).unit_tangent(0), (i, j-1, 1)))
            if 2 in con_pt_idx:
                start_pt2 = pt_map[i + 1][j]
                connection_pts.append((start_pt2, Line(complex(*start_pt2), complex(*end_pt)).unit_tangent(0), (i+1, j, 2)))
            if 3 in con_pt_idx:
                start_pt3 = pt_map[i][j + 1]
                connection_pts.append((start_pt3, Line(complex(*start_pt3), complex(*end_pt)).unit_tangent(0), (i, j+1, 3)))

    return connection_pts


def get_edge_flag_per_grid(edge_map, i, j):
    edge0 = edge_map[i-1][j] # top
    edge1 = edge_map[i][j-1] # left
    edge2 = edge_map[i+1][j] # bottom
    edge3 = edge_map[i][j+1] # right
    return np.array([edge0, edge1, edge2, edge3])


def get_under_sampled_flag_per_grid(under_sampled_map, i, j):
    un0 = under_sampled_map[i-1][j] # unsampled neighbour
    un1 = under_sampled_map[i][j-1]
    un2 = under_sampled_map[i+1][j]
    un3 = under_sampled_map[i][j+1]
    return np.array([un0, un1, un2, un3])


def get_avg_pt(pt_map, pt_region):
    if pt_region.sum() > 0:
        pts = pt_map[np.where(pt_region)].reshape(-1, 2)
        return pts.mean(axis = 0)
    else:
        return []


def query_coord_by_region(region, keypts, key):
    keypt_map = np.zeros(region.shape).astype(bool)
    keypt_coord = keypts[key]
    h, w  = region.shape
    # set overflow coords
    keypt_coord[np.where(keypt_coord[..., 0] >= h)[0], 0] = h - 1
    keypt_coord[np.where(keypt_coord[..., 1] >= w)[0], 1] = w - 1
    keypt_map[tuple(keypt_coord.T)] = True
    keypt = (np.array(np.where(keypt_map & region)).T / 2) 
    keypt[..., (0, 1)] = keypt[..., (1, 0)]
    return keypt.squeeze()


def query_keypt_by_region_no_alginment(keypts, region, pt_map, pt_mask):
    ## re-scale the keypoint coordination and converte them into int coordinations are in (x, y) format
    keypts = copy.deepcopy(keypts) # we don't want to change the input
    for key in keypts:
        keypts[key] = ((keypts[key] + 0.5) * 2).astype(int)
    ## get average points of current region
    region_pt = np.logical_and(region, pt_mask)
    avg_pt = get_avg_pt(pt_map, region_pt)
    
    ## query keypoints covered by region
    end = query_coord_by_region(region, keypts, 'end_point')
    sharp = query_coord_by_region(region, keypts, 'sharp_turn')
    junc = query_coord_by_region(region, keypts, 'junc')
    return np.array(end), np.array(sharp), np.array(junc), avg_pt


def query_keypt_by_region(pt_type, region, idx_to_keypts, pt_map, pt_mask):
    # region: (ys, xs) pixels of the region, row-major
    """Key point positions (NDC grid points) of each type inside `region`, and the mean grid point of the region.

    Works on the region's pixels only: they come in row-major order, like the np.where calls of the original
    full-image version, so the selected points, their order and the means are identical (the full-image version
    was ~10 % of inference time).
    """
    ys, xs = region
    types = pt_type[ys, xs]

    def match(val):
        sel = types == val
        if not sel.any():
            return []
        pts = pt_map[ys[sel], xs[sel]]          # = choose_pt for every grid point of this type
        return pts if len(pts) > 1 else pts[0]

    end, sharp, junc = match(1), match(2), match(3)
    in_pt = pt_mask[ys, xs].astype(bool)
    avg_pt = pt_map[ys[in_pt], xs[in_pt]].reshape(-1, 2).mean(axis = 0) if in_pt.any() else []
    return np.array(end), np.array(sharp), np.array(junc), avg_pt

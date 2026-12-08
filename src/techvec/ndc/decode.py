"""Network output -> edge / point maps -> line segments."""

from scipy.ndimage import correlate
from scipy.signal import convolve2d
from skimage.morphology import skeletonize
from torch.nn import functional as F
import cv2
import numpy as np
import torch

from techvec.ndc.grid import align_keypt
from techvec.ndc.grid import cut_branch
from techvec.ndc.grid import downsample_all
from techvec.ndc.grid import get_valence_np
from techvec.ndc.grid import logical_minus
from techvec.ndc.grid import roll_edge


def init_base_coord(pt_map, device, gsizes):
    '''
    Given:
        pt_map, batch x 2 x height x width tensor, stores the center point of each UDF grid
        device, string which should be "cuda" or "cpu", decide where to store this base coord map
    Action:
        return base_coord
    Note:
        height and width from the corresponding UDF's shape, remember that 4 UDF points forms on grid
        therefore the point map size should always be height -1 and width -1
    '''
    b, _, h, w = pt_map.shape
    base_coord = []
    for gsize in gsizes:
        gsize = float(gsize)
        hg = int(h * gsize)
        wg = int(w * gsize)
        assert hg == h * gsize
        assert wg == w * gsize
        xs = torch.linspace(start = gsize / 2, end = wg - gsize / 2, steps = w) 
        ys = torch.linspace(start = gsize / 2, end = hg - gsize / 2, steps = h)
        xx, yy = torch.meshgrid(xs, ys, indexing = 'xy')
        base_coord.append(torch.stack((xx, yy), dim = -1).unsqueeze(0).permute(0, 3, 1, 2))
    base_coord = torch.cat(base_coord, dim = 0)
    return base_coord.to(device)


def pre_to_map(edge_pre, stroke_mask = None):
    '''
    Given:
        edge_pre:   A int tensor with shape (b, h, w, 4) or (b, h, w, 1), the last dimension stores the edge flags, 
                    this function support both the edge values from network prediction tensor or the ground truth tensor 
                    , but only the first tensor format will not block the gradient

                    the value defination of edge flag ground truth:
                    0: None, 1: edge flag along x-axis, 2: edge flag along y-axis, 3: edge flag along both axis
                    
                    PLEASE NOTE: the edge flag along x-axis will produce a polyline in y-axis direction! cause the polyline will
                    go across the grid edge. this could be kind of confusing...
    Return:
        edge_map_x: A float tensor with shape (b, h, w, 1), the edge flag along x-axis
        edge_map_y: A float tensor with shape (b, h, w, 1), the edge flag along y-axis
        edge_map:   A float tensor with shape (b, h, w, 4), the full edge flag in one hot vector format
    '''
    softmax = torch.nn.Softmax(dim = -1)
    relu = torch.nn.ReLU()

    # check which type of the edge flag is
    c = edge_pre.shape[-1]
    if c == 4:
        edge_map_temp = softmax(edge_pre)
        edge_mask = edge_map_temp.argmax(dim = -1)
        edge_mask = F.one_hot(edge_mask, num_classes=4)
        
        # https://discuss.pytorch.org/t/encounter-the-runtimeerror-one-of-the-variables-needed-for-gradient-computation-has-been-modified-by-an-inplace-operation/836
        # push the choosen value (the edge flag prediction) greater than 1 and the rest less than 0
        edge_map_temp = (edge_map_temp + 2) * edge_mask +  edge_map_temp * (1 - edge_mask)
        edge_map_temp = edge_map_temp - 1
        
        # we have to do this to avoid inplace tensor assignment
        edge_map = torch.clamp(relu(edge_map_temp), min = 0, max = 1)
        edge_map_x = edge_map[...,1] + edge_map[...,3]
        edge_map_y = edge_map[...,2] + edge_map[...,3]

    
    elif c == 2:
        edge_mask = (torch.sigmoid(edge_pre) > 0.5).float()
        edge_prediction = torch.sigmoid(edge_pre)
        edge_prediction = (edge_prediction + 1) * edge_mask + (edge_prediction - 1) * (1 - edge_mask)
        edge_map = torch.clamp(relu(edge_prediction), min = 0, max = 1)
        edge_map_x = edge_map[...,0]
        edge_map_y = edge_map[...,1]
    
    else:
        # generate edges from GT, this branch will break the gradient
        assert c == 1
        edge_map = edge_pre.squeeze(dim = -1).long()
        edge_map_x = torch.logical_or((edge_map == 1), (edge_map == 3)).float()
        edge_map_y = torch.logical_or((edge_map == 2), (edge_map == 3)).float()
        edge_map = F.one_hot(edge_map, num_classes = 4).float()
    
    if stroke_mask is not None:
        edge_map_x = edge_map_x * stroke_mask.squeeze().long()
        edge_map_y = edge_map_y * stroke_mask.squeeze().long()
    return edge_map_x, edge_map_y, edge_map


def pre_to_lines(edge_pre, keypt_map, edge_mask = None):
    '''
    Given:
        edge_pre:   A float tensor with shape (h, w, 4) or (h, w, 1) as the edge prediction value 
                    or ground truth edge flags
        keypt_map:  A float tensor with shape (h, w, 2), the last dimension stores the coordinates 
                    of center points of each grid, the fromat of each coordinate should be (x, y)
    Return:
        res:        A float tensor with shape (k, 2), it stores the start and end point of each line
                    reconstruction, so the k should always satisfy k % 2 == 0
    '''    
    # todo: also return a valence map that indicate all segement point's valence
    assert len(edge_pre.shape) == 3
    h, w, c = edge_pre.shape
    assert c % 2 == 0 or c == 1
    edge_map_x, edge_map_y, _ = pre_to_map(edge_pre, edge_mask)

    # reconstruct all lines that intersect with edges along x-axis
    lines_v = [] 
    for i in range(1, h):
        line_mask = edge_map_x[i, :].unsqueeze(-1).unsqueeze(0).expand(2, w, 2)
        if line_mask.sum() > 0 and line_mask.sum()%4 == 0:
            line_pts = keypt_map[i - 1:i + 1, :, :] * line_mask
            # here the keypoint sequence is A1, B1, C1, ... A2, B2, C2, ...
            pt_mask = line_mask.mean(dim = (0, 2)).bool().unsqueeze(0).expand(2, -1)
            temp = line_pts[pt_mask].view(-1, 1).split(2)
            idx = int(len(temp) / 2)
            line_pts_s = torch.stack(temp[:idx], dim = 0)
            line_pts_e = torch.stack(temp[idx:], dim = 0)
            line_pts_n = torch.stack([line_pts_s, line_pts_e], dim = 1)
            lines_v.append(line_pts_n.reshape(-1, 2))

    # reconstruct all lines that intersect with edges along y-axis
    lines_h = []
    for i in range(1, w):
        # get the ith line mask, edge_map_y should always has shape h x w
        line_mask = edge_map_y[:, i].unsqueeze(-1).unsqueeze(-1).expand(h, 2, 2)
        if line_mask.sum() > 0 and line_mask.sum()%4 == 0:
            line_pts = keypt_map[:, i - 1:i + 1, :] * line_mask
            pt_mask = line_mask.mean(dim = (1, 2)).bool()
            lines_h.append(line_pts[pt_mask].reshape(-1, 2))
    
    # return the results
    res = lines_h + lines_v
    try:
        return torch.cat(res)
    except:
        return None


def downsample_ndc(edge_map, pt_map, keypts, usm, lines_map_x, lines_map_y, down_rate = 4):
    edge_map_x = edge_map[..., 0]
    edge_map_y = edge_map[..., 1]

    valence_map, pt_mask = get_valence_np(edge_map_x, edge_map_y)
    pt_type = np.zeros(valence_map.shape)
    idx_to_keypts = {}
    
    align_keypt(pt_map, keypts['end_point'], valence_map, 1, pt_type, idx_to_keypts, 3.5)
    align_keypt(pt_map, keypts['sharp_turn'], valence_map, 2, pt_type, idx_to_keypts, 3.5)
    align_keypt(pt_map, keypts['junc'], valence_map, 2, pt_type, idx_to_keypts)
    align_keypt(pt_map, keypts['junc'], valence_map, 3, pt_type, idx_to_keypts, 3.5)

    lines = downsample_all(edge_map_x, edge_map_y, pt_map, usm, 
            valence_map, pt_type, lines_map_x, lines_map_y, ratio = down_rate)

    return lines


def map_to_lines(edge_map, keypt_map, tensor_input = False, refine = False):
    '''
    import pickle
    with open("map_to_lines.pickle","wb") as f: pickle.dump( ( edge_map, keypt_map, tensor_input, refine ),  f )
    with open('map_to_lines_test.py','w') as f: print( """from utils.ndc_tools import map_to_lines
import pickle
args = pickle.load( open('map_to_lines.pickle','rb') )
import time
start = time.time()
map_to_lines( *args )
print( time.time() - start, "seconds" )
""", file = f )
    print( "map_to_lines_test.py" )
    '''
    
    '''
    Given:
        edge_map:   A boolean array with shape (h, w, 2)
        keypt_map:  A float array with shape (h, w, 2)
    Return:
        lines:          A float array with shape (k, 2), stores the start and end point of each
                        line reconstruction in a compact way
        lines_map_x:    A float array with shape (h, w , 2), stores the lines intersect with each
                        grid edge along x-axis in a sparse way
        lines_map_y:    A float array with shape (h, w , 2), stores the lines intersect with each
                        grid edge along y-axis in a sparse way
    '''
    if tensor_input:
        edge_map = edge_map.squeeze().detach().to(bool).cpu().numpy()
        keypt_map = keypt_map.squeeze().detach().cpu().numpy()
    h, w, _= edge_map.shape
    # remove tiny lines in the edge map, DON'T use this flag when training the network!
    if refine:
        edge_map = edge_map.astype(bool)
        # cut small branch
        edge_map = cut_branch(edge_map)
        skel = remove_stray(edge_map[..., 0]|edge_map[..., 1])
        '''
            below function are still experimental, and may still buggy
        '''
        # remove repeat (adjacent) strokes
        skel = edge_map[..., 0] | edge_map[..., 1]
        skel = remove_parallel(skel, edge_map)
        edge_map = fill_edge_hole(edge_map & skel[..., np.newaxis])
        edge_map = cut_branch(edge_map & skel[..., np.newaxis])
        

    assert edge_map.shape[0] == keypt_map.shape[0] and edge_map.shape[1] == keypt_map.shape[1]
    
    '''
    lines_map_x = np.zeros((h, w)).astype(object)
    lines_map_y = np.zeros((h, w)).astype(object)
    # it is not possible to record dual contouring lines along y-axis at the 1st row
    # and also not possbile to record dc lines along x-axis at the 1st column
    for i in range(h):
        for j in range(w):
            if edge_map[i][j][0] and i != 0: # edge map x
                if (keypt_map[i - 1][j] == keypt_map[i][j]).all() == False:
                    s = keypt_map[i - 1][j]
                    e = keypt_map[i][j]
                    # if (s > 1e-2).all() or (e > 1e-2).all():
                    #     lines_map_x[i][j] = (s, e)
                    lines_map_x[i][j] = (s, e)
            if edge_map[i][j][1] and j != 0: # edge map y
                if (keypt_map[i][j - 1] == keypt_map[i][j]).all() == False:
                    s = keypt_map[i][j - 1]
                    e = keypt_map[i][j]
                    # if (s > 1e-2).all() or (e > 1e-2).all():
                    #     lines_map_y[i][j] = (s, e)
                    lines_map_y[i][j] = (s, e)
    
    return linemap_to_lines(lines_map_x, lines_map_y), lines_map_x, lines_map_y, edge_map
    '''
    
    # Get all the True i,j locations.
    # We don't want the first row/column, so skip them in the `where` and offset the resulting row/column indices.
    wherex_left = np.where( edge_map[1:,:,0] )
    wherex_right = ( wherex_left[0] + 1, wherex_left[1] )
    wherey_up = np.where( edge_map[:,1:,1] )
    wherey_down = ( wherey_up[0], wherey_up[1] + 1 )
    
    # Allocate space for the line-segments x 2 (start and end) x 2 (x and y) data
    line_segments = np.zeros( ( len(wherex_left[0]) + len(wherey_up[0]), 2, 2 ), dtype = keypt_map.dtype )
    # Fill it.
    line_segments[ :len(wherex_left[0]), 0, : ] = keypt_map[ wherex_left ]
    line_segments[ :len(wherex_left[0]), 1, : ] = keypt_map[ wherex_right ]
    line_segments[ len(wherex_left[0]):, 0, : ] = keypt_map[ wherey_up ]
    line_segments[ len(wherex_left[0]):, 1, : ] = keypt_map[ wherey_down ]
    # Extract zero-length segments
    line_segments = line_segments[ ( line_segments[:,0,:] != line_segments[:,1,:] ).any( axis = 1 ) ]
    lines = line_segments.reshape( -1, 2 )
    # assert ( lines == linemap_to_lines(lines_map_x, lines_map_y) ).all()
    
    # Make 2D object array from the data.
    # This would be better as a np.ma.MaskedArray, but there are a lot of places in the code to change.
    lines_map_x2 = np.zeros((h, w)).astype(object)
    lines_map_y2 = np.zeros((h, w)).astype(object)
    xmask = ( keypt_map[ wherex_left ] != keypt_map[ wherex_right ] ).any( axis = 1 )
    lines_map_x2[ wherex_right[0][xmask], wherex_right[1][xmask] ] = list(zip( keypt_map[ wherex_left ][xmask], keypt_map[ wherex_right ][xmask] ))
    ymask = ( keypt_map[ wherey_up ] != keypt_map[ wherey_down ] ).any( axis = 1 )
    lines_map_y2[ wherey_down[0][ymask], wherey_down[1][ymask] ] = list(zip( keypt_map[ wherey_up ][ymask], keypt_map[ wherey_down ][ymask] ))
    # assert ( np.where(lines_map_x)[0] == np.where(lines_map_x2)[0] ).all()
    # assert ( np.where(lines_map_x)[1] == np.where(lines_map_x2)[1] ).all()
    # assert ( np.where(lines_map_y)[0] == np.where(lines_map_y2)[0] ).all()
    # assert ( np.where(lines_map_y)[1] == np.where(lines_map_y2)[1] ).all()
    # assert ( lines_map_y[ np.where(lines_map_y) ][0] == lines_map_y2[ np.where(lines_map_y2) ][0] ).all()
    # assert ( np.array( lines_map_x[ np.where(lines_map_x) ][0] ) == np.array( lines_map_x2[ np.where(lines_map_x) ][0] ) ).all()
    # assert ( np.array( lines_map_x[ np.where(lines_map_x) ][1] ) == np.array( lines_map_x2[ np.where(lines_map_x) ][1] ) ).all()
    # assert ( np.array( lines_map_y[ np.where(lines_map_y) ][0] ) == np.array( lines_map_y2[ np.where(lines_map_y) ][0] ) ).all()
    # assert ( np.array( lines_map_y[ np.where(lines_map_y) ][1] ) == np.array( lines_map_y2[ np.where(lines_map_y) ][1] ) ).all()
    lines_map_x = lines_map_x2
    lines_map_y = lines_map_y2
    
    return lines, lines_map_x, lines_map_y, edge_map


def remove_stray(skel, thr = 6):
    _, edge_regions = cv2.connectedComponents(skel.astype(np.uint8), connectivity = 8)
    mask = np.zeros(skel.shape).astype(bool)
    for r in np.unique(edge_regions):
        if r == 0: continue
        m = edge_regions == r
        if m.sum() < thr: mask[m] = True
    skel = skel & ~mask
    return skel


def remove_parallel(skel, edge_map, stray_thr = 6):
    skel = skeletonize(skel)
    # remove stray short lines 
    skel = remove_stray(skel, stray_thr)
    # fill 8-way connection of -45 degree diagonal to 4 way conncection
    skel_4way = logical_minus(roll_edge(skel, -1, 'x'), skel) & roll_edge(skel, 1, 'y')
    skel = skel | skel_4way
    skel = np.repeat(skel[..., np.newaxis], 2, axis = -1)
    # the rest edge labels could still exist 8-way connections, need to check this again
    skel_ = edge_map & skel
    skel_ = skel_[..., 0] | skel_[..., 1]
    skel_4way = logical_minus(roll_edge(skel_, -1, 'x'), skel_)
    skel_4way = roll_edge(roll_edge(skel_4way, -1, 'y'), 1, 'x') & roll_edge(skel_, 1, 'x')
    skel = skel_ | skel_4way
    return skel


def fill_edge_hole(edge_map):
    edge_x = edge_map[..., 0]
    edge_y = edge_map[..., 1]
    # fill holes in matched lines
    kernel_x_hole = np.array([[-1, 1, -1], [-1, -1, -1], [-1, 1, -1]])
    kernel_y_hole = np.array([[-1, -1, -1], [1, -1, 1], [-1, -1, -1]])
    hole_x = convolve2d(edge_x, kernel_x_hole, mode = 'same', boundary = 'fill', fillvalue = 0) == 2
    hole_y = convolve2d(edge_y, kernel_y_hole, mode = 'same', boundary = 'fill', fillvalue = 0) == 2
    edge_x = edge_x | hole_x
    edge_y = edge_y | hole_y
    '''
    fill holes in mismatched lines:
    case1:
    -------
           -------
    -------
         -------
    case2:
    |
    |
      |
      |

    |
    | |
    | |
      |
   
    '''

    kernel_xy1_hole = np.array([[1, -1, 0], [1, -1, 0], [-1, 1, 0]])
    kernel_xy2_hole = np.array([[-1, 1, 0], [-1, 1, 0], [1, -1, 0]])
    kernel_yx1_hole = np.array([[1, 1, -1], [-1, -1, 1], [0, 0, 0]])
    kernel_yx2_hole = np.array([[-1, -1, 1], [1, 1, -1], [0, 0, 0]])
    kernel_yx1_overlap = np.array([[1, 1, -1], [-1, 1, 1], [0, 0, 0]])
    kernel_yx2_overlap = np.array([[-1, -1, 1], [1, 1, 1], [0, 0, 0]])
    kernel_xy1_overlap = np.array([[1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    kernel_xy2_overlap = np.array([[-1, 1, 0], [-1, 1, 0], [1, 1, 0]])
    hole_y1 = correlate(edge_x.astype(int), kernel_xy1_hole, mode = 'constant') == 3
    hole_y2 = correlate(edge_x.astype(int), kernel_xy2_hole, mode = 'constant') == 3
    hole_y3 = correlate(edge_x.astype(int), kernel_xy1_overlap, mode = 'constant') == 4
    hole_y4 = correlate(edge_x.astype(int), kernel_xy2_overlap, mode = 'constant') == 4
    hole_x1 = correlate(edge_y.astype(int), kernel_yx1_hole, mode = 'constant') == 3
    hole_x2 = correlate(edge_y.astype(int), kernel_yx2_hole, mode = 'constant') == 3
    hole_x3 = correlate(edge_y.astype(int), kernel_yx1_overlap, mode = 'constant') == 4
    hole_x4 = correlate(edge_y.astype(int), kernel_yx2_overlap, mode = 'constant') == 4
    edge_x = logical_minus( edge_x | hole_x1 | hole_x2 | hole_x3 | hole_x4, roll_edge(hole_y4, 1, 'x') | hole_y3)
    edge_y = logical_minus( edge_y | hole_y1 | hole_y2 | hole_y3 | hole_y4, roll_edge(hole_x4, 1, 'y') | hole_x3)
    # remove connection between adjacent 2 t-junctions
    val_map, _ = get_valence_np(edge_map[..., 0], edge_map[..., 1])
    kernel_tt_x = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 0]])
    kernel_tt_y = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0]])
    branch_x = correlate((val_map >= 3).astype(int), kernel_tt_x, mode = 'constant') == 2
    branch_y = correlate((val_map >= 3).astype(int), kernel_tt_y, mode = 'constant') == 2
    edge_x = logical_minus(edge_x, branch_x)
    edge_y = logical_minus(edge_y, branch_y)
    return np.stack((edge_x, edge_y), axis = -1)

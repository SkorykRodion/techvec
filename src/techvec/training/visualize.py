"""Training progress images (predicted vs target maps and key points)."""

import cv2
import numpy as np

from techvec.vis import overlay_keypoints


def vis_batch(img, pre, gt, gsize, mask = None, blend = None, img_num = 8, add_all_pts = False):
    _, _, h, w = img.shape
    size_real = (int(w / gsize), int(h / gsize))
    assert len(pre) == len(gt)
    # assert len(img) == len(pre)
    if len(pre) > 1:
        usms_pre = pre[-1]
        usms_gt = gt[-1]
        pre = pre[:-1]
        gt = gt[:-1]

    imgs_np = img.detach().cpu().numpy()
    # tensor to numpy for all
    # for i in range(len(pre)):
    #     pre[i] = pre[i].squeeze(1).detach().cpu().numpy()
    #     gt[i] = gt[i].squeeze(1).detach().cpu().numpy()
    # select the first 8 samples to visualize
    # for each sample in this batch
    res = []
    keypts_pre = {}
    keypts_gt = {}
    for i in range(img_num if img_num <= (len(img)) else len(img)):
        # get img as numpy array
        img_np = imgs_np[i].squeeze()
        img_np = img_np * 255
        img_np = cv2.resize(img_np, size_real, interpolation = cv2.INTER_AREA)
        img_np = np.expand_dims(img_np, axis = -1).repeat(3, axis = -1)
        img_org_np = img_np.copy()
        if mask is not None:
            mask_np = mask[i].squeeze().astype(float)
            mask_np[mask_np == 0] = 0.5
            mask_np = mask_np * 255
            mask_np = np.expand_dims(mask_np, axis = -1).repeat(3, axis = -1)
            img_np = img_np * 0.7 + mask_np * 0.3

        # get input udfs
        udfs_pre = []
        udfs_gt = []
        # for each type udf 
        for j in range(len(pre)):
            udfs_pre.append(pre[j][i].squeeze())
            udfs_gt.append(gt[j][i].squeeze())
        pre_udf = blend[0][i].squeeze() # topology or all pt prediction
        gt_udf = blend[1][i].squeeze() # topology or all pt ground truth
        if add_all_pts:
            usm_pre = usms_pre[i].squeeze()
            usm_gt = usms_gt[i].squeeze()
            gt_np, keypt_gt = overlay_keypoints(img_org_np, udfs_gt, usm_gt)
            pre_np, keypt_pre = overlay_keypoints(img_org_np, udfs_pre, usm_pre)
            all_pre = pre_udf
            all_np, _ = overlay_keypoints(img_org_np, [all_pre], all_pre)
            img_np = add_title(img_np, "Input", org = (0, 20), fontScale = 0.5, thickness = 1)
            gt_np = add_title(gt_np, "GT Keypoint + GT USM", org = (0, 20), fontScale = 0.5, thickness = 1)
            all_np = add_title(all_np, "Pre keypt + Heatmap", org = (0, 20), fontScale = 0.5, thickness = 1)
            pre_np = add_title(pre_np, "Pre keypt/cls + Pre USM", org = (0, 20), fontScale = 0.5, thickness = 1)
            res.append(np.concatenate((img_np, gt_np, all_np, pre_np), axis = 0))    
        else:
            gt_np, keypt_gt = overlay_keypoints(img_org_np, udfs_gt, gt_udf)
            pre_np, keypt_pre = overlay_keypoints(img_org_np, udfs_pre, pre_udf)
            img_np = add_title(img_np, "Input", org = (0, 20), fontScale = 0.5, thickness = 1)
            gt_np = add_title(gt_np, "GT UDF", org = (0, 20), fontScale = 0.5, thickness = 1)
            pre_np = add_title(pre_np, "Pre UDF", org = (0, 20), fontScale = 0.5, thickness = 1)
            res.append(np.concatenate((img_np, gt_np, pre_np), axis = 0))
        for key in keypt_pre:
            if key not in keypts_pre:
                keypts_pre[key] = [keypt_pre[key]]
            else:
                keypts_pre[key].append(keypt_pre[key])
            if key not in keypts_gt:
                keypts_gt[key] = [keypt_gt[key]]
            else:
                keypts_gt[key].append(keypt_gt[key])
    res = np.concatenate(res, axis = 1)
    return res, keypts_pre, keypts_gt


def add_title(img, text, org = (0, 100), fontScale = 2, color = (0, 0, 255), thickness = 1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    img = cv2.putText(img, text, org, font, fontScale, color, thickness, cv2.LINE_AA) 
    return img

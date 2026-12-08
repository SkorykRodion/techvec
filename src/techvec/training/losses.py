"""Losses for the UDF network."""

import torch


def dist_loss(pre, gt, mask, pt_mode = False, dist_mode = 'l1', loss_mode = 'idx'):
    # compute loss map
    if dist_mode == 'l1':
        weights = [0.1, 0.3, 1] if loss_mode == 'idx' else [0.01, 1, 10]
        loss_map = torch.abs(gt - pre)
    elif dist_mode == 'l2':
        weights = [0.1, 0.5, 1] if loss_mode == 'idx' else [0.1, 5, 10]
        loss_map = torch.square(gt - pre)
    else:
        raise ValueError("distance type could only be 'l1' or 'l2'.")
    # prepear loss mask
    '''
        mask1 should always contains mask2, mask2 gives more accurate
        location where the ground truth label is
    '''
    mask1, mask2 = mask
    assert mask1.shape == mask2.shape
    mask1_out = torch.logical_not(mask1)
    mask12 = torch.logical_xor(mask1, mask2)
    mask1_out = mask1_out.to(bool)
    mask12 = mask12.to(bool)
    mask2 = mask2.to(bool)
    mask1 = mask1.to(bool)
    if pt_mode:
        masks = [mask1_out, mask12, mask2]
    else: 
        weights = [0.1, 1] if loss_mode == 'idx' else [0.01, 1]
        masks = [mask1_out, mask1]
    # compute loss
    return apply_mask_loss(loss_map, masks, weights, loss_mode)


def apply_mask_loss(loss_map, masks, weights, loss_mode = 'idx'):
    mask_num = 0
    loss = 0
    if loss_mode == 'idx':
        for i in range(len(masks)):
            if masks[i].sum() > 0:
                loss = loss + loss_map[masks[i]].mean() * weights[i]
                mask_num += 1
        return loss / min(1, mask_num)
    elif loss_mode == 'multi':
        mask = 0
        for i in range(len(masks)):
            mask = mask + masks[i] * weights[i]
        return (loss_map * mask).mean()
    else:
        raise ValueError("invailid loss mode, only 'idx' and 'multi' is supported")


def loss_total(
        pre,
        gt,
        masks,
        to_numpy_inplace=False,
        dist_mode='l2',
        loss_mode='idx'):
    losses = []
    mask_topo = masks[0].clone()
    assert len(pre) == len(gt)
    assert len(pre) == len(masks) - 1
    for i in range(len(pre)):
        # compute topolgy UDF loss
        if i == 0:
            losses.append((dist_loss(pre[i],
                                     gt[i],
                                     [mask_topo,
                                      mask_topo],
                                     pt_mode=False,
                                     dist_mode=dist_mode,
                                     loss_mode=loss_mode)).unsqueeze(0))
        # else compute point UDF loss
        else:
            losses.append(0.1 * (dist_loss(pre[i],
                                           gt[i],
                                           [masks[-1],
                                            masks[i]],
                                           pt_mode=True,
                                           dist_mode=dist_mode,
                                           loss_mode=loss_mode)).unsqueeze(0))
        if to_numpy_inplace:
            pre[i] = pre[i].detach().cpu().numpy()
            gt[i] = gt[i].detach().cpu().numpy()
            masks[i] = masks[i].detach().cpu().numpy()
    masks[-1] = masks[-1].detach().cpu().numpy()
    return torch.sum(torch.cat(losses, dim=0)) / len(losses), losses


def text_loss(logits, target, valid, pos_weight=3.0):
    """Text head: binary cross-entropy (positives weighted, text is a few % of the pixels) + soft Dice, over the
    samples that have text labels (valid = 1). Returns (loss, (intersection, union, target pixels) at logit 0)."""
    import torch.nn.functional as F
    v = valid.view(-1).bool()
    if not v.any():
        z = logits.sum() * 0.0
        return z, (0.0, 0.0, 0.0)
    lg, tg = logits[v], target[v].to(logits.dtype)
    bce = F.binary_cross_entropy_with_logits(lg, tg, pos_weight=torch.tensor(pos_weight, device=lg.device))
    p = torch.sigmoid(lg)
    dice = 1 - (2 * (p * tg).sum() + 1) / (p.sum() + tg.sum() + 1)
    with torch.no_grad():
        pred = lg > 0
        t = tg > 0.5
        stats = (float((pred & t).sum()), float((pred | t).sum()), float(t.sum()))
    return bce + dice, stats

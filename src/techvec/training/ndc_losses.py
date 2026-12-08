"""
Losses of the NDC network ("S2"), ported from upstream DeepSketch (utils/ndc_loss.py, utils/focal_loss.py;
deprecated/s2_training/) with only the parts the pretrained ndc_light configuration used:

  edge      softmax focal loss over the 4 edge-flag classes per cell (none / x / y / both), masked weights
            (far from strokes 0.02, near strokes and on strokes 1; review terms for false positives / negatives)
  skel      sigmoid focal loss on the 5th channel ("cell has an edge"), weight 0.001
  valence   difference of the counts of cells with valence 0..4 (prediction vs target), weight 1e-5
  keypt     squared error of the point position inside each cell that carries a stroke, weight 0.5

ndc_light was trained with: focal, review, review_all, skel, valence (method "valence"), keypt (its checkpoint
param). Behaviour is unchanged, except the mutable default argument of sigmoid_loss (it grew on every call).
"""
import torch
from torch.nn import functional as F

from techvec.ndc.decode import pre_to_map


def apply_weights(ce_loss, masks, weights, reduction="mean"):
    assert len(masks) == len(weights)
    loss, n = 0, 0
    for m, w in zip(masks, weights):
        if m.sum() > 0:
            v = ce_loss[m] * w
            loss = loss + (v.mean() if reduction == "mean" else v.sum())
            n += 1
    return loss / max(n, 1)


def softmax_focal_loss(inputs, targets, mask, gamma=5.0, focal=True, review=True, review_all=True):
    """inputs (k, 4) logits, targets (k,) in 0..3, mask (k,) bool near strokes."""
    inputs = inputs.float()
    p = F.softmax(inputs, dim=-1)
    ce = F.cross_entropy(inputs, targets, reduction="none")
    arg = p.argmax(dim=-1)
    p_target = p[torch.arange(p.size(0)), arg]
    correct = (arg == targets).float()
    p_t = p_target * correct + (1 - p_target) * (1 - correct)
    loss = ce * (1 - p_t) ** gamma if focal else ce
    wrong = arg != targets
    on = targets != 0
    masks = [~mask, mask ^ on, on]
    weights = [0.02, 1, 1]
    if review_all:
        masks.append(~mask & wrong)
        weights.append(0.005)
    if review:
        masks.append(mask & wrong)
        weights.append(0.01)
    return apply_weights(loss, masks, weights)


def sigmoid_loss(inputs, targets, mask, review=True, review_all=True, weights=(0.02, 1, 1), focal=True):
    inputs, targets = inputs.float(), targets.float()
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p = torch.sigmoid(inputs)
    if focal:
        p_t = p * targets + (1 - p) * (1 - targets)
        ce = ce * (1 - p_t) ** 2
    pos = targets.bool()
    neg = ~pos
    mask = mask | pos
    masks = [~mask, mask ^ pos, pos]
    weights = list(weights)
    pos_pre = p > 0.5
    pos_wrong = pos & ~pos_pre
    if review_all:
        masks.append(pos_pre & neg & ~mask)
        weights.append(0.005)
    if review:
        masks.append((pos_pre & neg & mask) | pos_wrong)
        weights.append(0.01)
    return apply_weights(ce, masks, weights)


def prediction_acc(edge_pre, edge_gt):
    """edge_pre (k, 4) logits, edge_gt (k,) 0..3 -> recall of strokes cells, specificity of empty cells."""
    arg = edge_pre.argmax(dim=-1)
    on = edge_gt != 0
    pos = ((arg == edge_gt) & on).sum() / on.sum().clamp(min=1)
    neg = ((arg == 0) & ~on).sum() / (~on).sum().clamp(min=1)
    return pos, neg


def loss_edge(edge_pre, edge_gt, edge_mask):
    """edge_pre (b, 5, h, w), edge_gt (b, 1, h, w) 0..3, edge_mask (b, 1, h, w) -> (edge loss, skel loss, accs)."""
    mask = edge_mask.flatten().bool()
    gt = edge_gt.permute(0, 2, 3, 1).flatten().long()
    pre = edge_pre.permute(0, 2, 3, 1).reshape(-1, 5)
    loss = softmax_focal_loss(pre[:, :4], gt, mask)
    loss_z = sigmoid_loss(pre[:, 4], gt != 0, mask)
    return loss, loss_z, prediction_acc(pre[:, :4].detach(), gt)


def grid_mask(edge_x, edge_y):
    mx = torch.ones(edge_x.shape, device=edge_x.device)
    mx[:, 0, :] = 0
    gx = torch.roll(edge_x, shifts=-1, dims=1) * mx
    my = torch.ones(edge_y.shape, device=edge_y.device)
    my[:, :, 0] = 0
    gy = torch.roll(edge_y, shifts=-1, dims=2) * my
    return gx, gy, ((gx.bool() | edge_x.bool()) | (gy.bool() | edge_y.bool())).float()


def valence_counts(edge_x, edge_y, edge_mask):
    gx, gy, _ = grid_mask(edge_x, edge_y)
    v = (edge_x.squeeze() + edge_y.squeeze() + gx.squeeze() + gy.squeeze()) * edge_mask.squeeze()
    m = edge_mask.squeeze().bool()
    return [(v[(v == k) & m]).sum() for k in range(5)]


def valence_loss(edge_pre, edge_gt, edge_mask):
    pre = edge_pre.permute(0, 2, 3, 1)
    gt = edge_gt.permute(0, 2, 3, 1)
    px, py, _ = pre_to_map(pre[..., :-1])
    gx = (gt == 1).long() + (gt == 3).long()
    gy = (gt == 2).long() + (gt == 3).long()
    cp, cg = valence_counts(px, py, edge_mask), valence_counts(gx, gy, edge_mask)
    return sum(torch.abs(a - b) / pre.shape[0] for a, b in zip(cp, cg)) / 5


def loss_keypt(pt_pre, pt_gt, edge_gt):
    ex, ey, _ = pre_to_map(edge_gt.permute(0, 2, 3, 1))
    _, _, gm = grid_mask(ex, ey)
    pos = gm.bool().unsqueeze(1).repeat(1, 2, 1, 1)
    return apply_weights(torch.square(pt_pre - pt_gt), [pos, ~pos], [1, 0.05])


def ndc_loss(edge_pre, pt_pre, edge_gt, pt_gt, edge_mask, keypt_w=0.5):
    """Total as ndc_light was trained: edge + 0.001 skel + 1e-5 valence + 0.5 keypt. Returns (total, parts)."""
    edge, skel, (acc_pos, acc_neg) = loss_edge(edge_pre, edge_gt, edge_mask)
    val = valence_loss(edge_pre, edge_gt, edge_mask)
    kp = loss_keypt(pt_pre, pt_gt, edge_gt)
    total = edge + 0.001 * skel + 1e-5 * val + keypt_w * kp
    return total, {"edge": edge.detach(), "skel": skel.detach(), "valence": torch.as_tensor(val).detach(),
                   "keypt": kp.detach(), "acc_pos": acc_pos, "acc_neg": acc_neg}

"""
Fine-tuning of the NDC network ("S2") on the distance fields our S1 actually predicts: `techvec train-ndc`.

Upstream trained S2 on exact distance fields from the vector targets (noise level 0). At inference it gets S1's
prediction instead, which is smoother, offset at junctions and noisy on hatching and text. Here every training
crop goes through the frozen S1 first (same augmentation as S1 training, same normalisation as the predictor),
and S2 learns to decode that field into the target edge flags and points of the crop.

    s2_input()       S1 forward -> field for S2 (optionally text-masked as at inference with text: head)
    train / validate per epoch -> metrics.csv (edge / skel / valence / keypt losses, stroke-cell recall,
                     empty-cell specificity), best_val_ndc.pth by validation loss

Config: training.config.NDCTrainConfig. Run folder: <models>/D<timestamp>-<name>/ (same layout as `techvec train`).
Losses: training/ndc_losses.py.
"""
import os
from datetime import datetime
from os.path import join
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from techvec.config import command_line
from techvec.model.checkpoints import Checkpoint, load_ndc, load_udf, save
from techvec.ndc.decode import init_base_coord
from techvec.training.config import NDCTrainConfig
from techvec.training.data import load_data, seed_everything, to_device
from techvec.training.logger import TrainLog
from techvec.training.ndc_losses import ndc_loss

COLS = ["epoch", "split", "n", "total", "edge", "skel", "valence", "keypt", "acc_pos", "acc_neg"]


def s2_input(udf_net, udf_model, ndc_model, img, text_mask=False, text_thr=0.5):
    """Frozen S1 -> normalised field for S2 (as Vectorizer.predict_lines does)."""
    with torch.no_grad():
        topo, outs = udf_net.forward_with_downscale_outs(img)
        if text_mask and len(outs) > 5:
            m = torch.sigmoid(outs[5]) > text_thr                       # (b, 1, 2p, 2p) cells
            m = torch.nn.functional.max_pool2d(m.float(), 3, 1, 1) > 0  # one cell of dilation, as the predictor
            node = torch.nn.functional.pad(m.float(), (0, 1, 0, 1)) + torch.nn.functional.pad(m.float(), (1, 0, 1, 0))
            topo = torch.where(node > 0, torch.ones_like(topo), topo)
        if udf_model.dist_clip != ndc_model.dist_clip:
            topo = (topo * udf_model.dist_clip).clip(0, ndc_model.dist_clip) / ndc_model.dist_clip
        return topo.clip(0, 1)


def batch_loss(udf_net, udf_model, ndc_net, ndc_model, data, cfg, teacher):
    img = data["img"]
    edge_gt, pt_gt, _, _ = data["ndc_gts"]
    edge_mask, _ = data["ndc_mask"]
    field = s2_input(udf_net, udf_model, ndc_model, img, cfg.text_mask)
    if cfg.p_gt > 0 and np.random.random() < cfg.p_gt:               # exact field (upstream setting)
        field = data["udfs"][0].clip(0, 1)
    gsizes = [0.5]
    with torch.autocast("cuda", torch.bfloat16, enabled=cfg.amp and field.is_cuda):
        edge_pre, pt_pre = ndc_net.forward(field, gsizes)
    edge_pre, pt_pre = edge_pre.float(), pt_pre.float()
    h, w = edge_gt.shape[-2:]
    edge_pre, pt_pre = edge_pre[..., :h, :w], pt_pre[..., :h, :w]
    base = init_base_coord(pt_gt, pt_gt.device, gsizes)
    pt_target = pt_gt - base
    if teacher is not None:                  # point positions: upstream S2's own prediction on the same field
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=cfg.amp and field.is_cuda):
            _, pt_t = teacher.forward(field, gsizes)
        pt_target = pt_t.float()[..., :h, :w]
    return ndc_loss(edge_pre, pt_pre, edge_gt, pt_target, edge_mask, cfg.keypt_w)


def write_row(path, epoch, split, sums, n):
    m = {k: v / max(n, 1) for k, v in sums.items()}
    with open(path, "a") as f:
        f.write("%d,%s,%d,%s\n" % (epoch, split, n, ",".join("%.6f" % m[k] for k in COLS[3:])))
    print("log:\t[%s] epoch %d  " % (split, epoch) + "  ".join("%s %.4f" % (k, m[k]) for k in COLS[3:]))
    return m


def run_epoch(nets, loader, cfg, device, teacher, optimizer=None):
    udf_net, udf_model, ndc_net, ndc_model = nets
    train = optimizer is not None
    ndc_net.train(train and not cfg.bn_eval)
    sums, n = {k: 0.0 for k in COLS[3:]}, 0
    bar = tqdm(loader, ncols=150)
    for data in bar:
        data = to_device(data, device)
        with torch.set_grad_enabled(train):
            loss, parts = batch_loss(udf_net, udf_model, ndc_net, ndc_model, data, cfg, teacher)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        sums["total"] += float(loss)
        for k, v in parts.items():
            sums[k] += float(v)
        n += 1
        bar.set_description("loss %.4f edge %.4f acc+ %.3f acc- %.4f" % (
            float(loss), float(parts["edge"]), float(parts["acc_pos"]), float(parts["acc_neg"])))
    return sums, n


def frozen(net, device):
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def train(cfg: NDCTrainConfig, models: Path = Path("models")) -> str:
    if cfg.seed is not None:
        seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    udf_net, udf_model = load_udf(cfg.udf)
    udf_net = frozen(udf_net, device)
    ndc_net, ndc_model = load_ndc(cfg.init)
    ndc_net = ndc_net.to(device)
    teacher = frozen(load_ndc(cfg.keypt_teacher)[0], device) if cfg.keypt_teacher else None
    d, v = cfg.data, cfg.val
    kw = dict(patch_size=d.patch, dist_pt=udf_model.dist_pt, dist_clip=udf_model.dist_clip,
              up_scale=udf_model.up_scale, augment=cfg.augment)
    train_loader = load_data(d.train, d.batch, num_workers=d.workers, is_train=True, seed=cfg.seed, **kw)
    val_loader = load_data(d.val or d.train, d.batch, num_workers=v.workers, is_train=False,
                           use_all=d.val is not None, repeat=v.repeat, max_images=v.max_images, seed=v.seed, **kw)
    optimizer = optim.Adam(ndc_net.parameters(), lr=cfg.lr, weight_decay=1e-8)
    folder = join(str(models), datetime.now().strftime("D%Y-%m-%dT%H-%M-%S") + "-" + cfg.name)
    os.makedirs(folder)
    config_yaml = cfg.to_yaml(header=command_line())
    Path(folder, "config.yaml").write_text(config_yaml)
    log = TrainLog(cfg.log, folder, cfg.name, config_yaml, cfg.to_dict())
    csv = join(folder, "metrics.csv")
    with open(csv, "w") as f:
        f.write(",".join(COLS) + "\n")
    nets = (udf_net, udf_model, ndc_net, ndc_model)
    best = float("inf")
    if cfg.val_first:
        sums, n = run_epoch(nets, val_loader, cfg, device, teacher)
        m = write_row(csv, -1, "val", sums, n)
        log.epoch("val", -1, m)
        best = m["total"]
    for epoch in range(cfg.epochs):
        if cfg.seed is not None:
            train_loader.sampler.set_epoch(epoch)
        sums, n = run_epoch(nets, train_loader, cfg, device, teacher, optimizer)
        log.epoch("train", epoch, write_row(csv, epoch, "train", sums, n))
        ckpt = Checkpoint("ndc", ndc_model, ndc_net.state_dict(), epoch, optimizer.state_dict(), cfg.to_dict())
        save(join(folder, "last_epoch_ndc.pth"), ckpt)
        if epoch % v.every == 0 or epoch == cfg.epochs - 1:
            sums, n = run_epoch(nets, val_loader, cfg, device, teacher)
            m = write_row(csv, epoch, "val", sums, n)
            log.epoch("val", epoch, m)
            if m["total"] < best:
                best = m["total"]
                save(join(folder, "best_val_ndc.pth"), ckpt)
                print("log:\tnew best val %.5f at epoch %d -> best_val_ndc.pth" % (best, epoch))
    log.close()
    return folder


def add_arguments(ap):
    ap.add_argument("--models", type=Path, default=Path("models"), help="run folders go here")


def main():
    from techvec.config import parse_args
    cfg, args = parse_args(NDCTrainConfig, __doc__, add_arguments)
    torch.multiprocessing.set_start_method("spawn")
    train(cfg, args.models)

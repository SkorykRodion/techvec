"""
Fine-tuning of the UDF network ("S1"): `techvec train CONFIG` (training.config.UDFTrainConfig).

    setup()             data loaders, network (optionally initialised from `init`), optimizer, run folder, resume
    train_epoch()       one pass over the training set; progress images every VIS_EVERY iterations
    save_checkpoints()  last_epoch_udf.pth every epoch, epochNNNN_udf.pth every 5 epochs
    validate()          fixed validation crops -> metrics.csv, best_val_udf.pth

Run folder: <models>/D<timestamp>-<name>/ with config.yaml, metrics.csv, *.pth, results/*.png and, with
log.tensorboard, tb/. With a seed the run is reproducible (independent of data.workers).
"""
import os
from dataclasses import dataclass, field, replace
from datetime import datetime
from os.path import join
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from PIL import Image
from tqdm import tqdm

from techvec.config import command_line
from techvec.model.checkpoints import Checkpoint, build, load, save
from techvec.model.config import N_OUTPUTS
from techvec.training.config import UDFTrainConfig
from techvec.training.data import load_data, seed_everything, to_device
from techvec.training.logger import TrainLog
from techvec.training.losses import loss_total, text_loss
from techvec.training.metrics import MetricsCSV
from techvec.training.visualize import vis_batch

VIS_EVERY = 3000          # training iterations between progress images
LOG_EVERY = 500           # training iterations between logged losses (TensorBoard / wandb)
LOSS_NAMES = ("topo", "all", "end", "sharp", "junc", "usm", "text")   # text: only with model.text_head


@dataclass
class TrainRun:
    cfg: UDFTrainConfig
    device: str
    net: torch.nn.Module
    optimizer: torch.optim.Optimizer
    train_loader: torch.utils.data.DataLoader
    val_loader: torch.utils.data.DataLoader
    folder: str
    metrics: MetricsCSV
    log: TrainLog
    epoch_start: int = 0
    iteration: int = 0
    best: dict = field(default_factory=lambda: {"topo": float("inf"), "epoch": -1})
    text_stats: tuple = (0.0, 0.0, 0.0)       # (intersection, union, target pixels) of the last batch

    @property
    def gsize(self):
        return 0.5 if self.cfg.model.up_scale else 1

    @property
    def vis_images(self):
        return min(8, self.cfg.data.batch)


# ---------------------------------------------------------------------------- setup


def load_init(cfg: UDFTrainConfig) -> Checkpoint:
    """`init`: fine-tune from pretrained weights (model only, fresh optimizer, epoch 0). Its model must be the one
    of the config, apart from the text head (a new one starts from scratch)."""
    ckpt = load(cfg.init)
    if replace(ckpt.model, text_head=cfg.model.text_head) != cfg.model:
        a, b = ckpt.model.to_dict(), cfg.model.to_dict()
        diff = {k: (a[k], b[k]) for k in a if k != "text_head" and a[k] != b[k]}
        raise SystemExit(f"{cfg.init}: model differs from the config (checkpoint, config): {diff}")
    print("log:\tfine-tuning from %s (pretrained epoch %s)" % (cfg.init, ckpt.epoch))
    return ckpt


def save_udf(run: TrainRun, name: str, epoch: int, **extra):
    save(join(run.folder, name), Checkpoint("udf", run.cfg.model, run.net.state_dict(), epoch,
                                            run.optimizer.state_dict(), run.cfg.to_dict(), extra))


def setup(cfg: UDFTrainConfig, models: Path) -> TrainRun:
    if cfg.seed is not None:
        seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_init = load_init(cfg) if cfg.init else None
    m, d, v = cfg.model, cfg.data, cfg.val
    print("log:\taugmentation %s" % cfg.augment)
    data_kw = dict(patch_size=d.patch, dist_pt=m.dist_pt, dist_clip=m.dist_clip, up_scale=m.up_scale,
                   augment=cfg.augment)
    train_loader = load_data(d.train, d.batch, num_workers=d.workers, is_train=True, seed=cfg.seed, **data_kw)
    val_loader = load_data(d.val or d.train, d.batch, num_workers=v.workers, is_train=False,
                           use_all=d.val is not None, repeat=v.repeat, max_images=v.max_images, seed=v.seed,
                           **data_kw)

    net = build(m).to(device)
    if ckpt_init is not None:
        missing, unexpected = net.load_state_dict(ckpt_init.state_dict, strict=False)
        bad = [k for k in missing if not k.startswith("text_head.")] + list(unexpected)
        if bad:
            raise RuntimeError("init checkpoint does not fit the network: %s" % bad[:10])
        if missing:
            print("log:\ttext head initialised from scratch (%d tensors)" % len(missing))
    # Adam, no learning-rate decay; a new text head learns from scratch at its own (larger) rate
    head = [p for n, p in net.named_parameters() if n.startswith("text_head.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("text_head.")]
    groups = [{"params": rest}] + ([{"params": head, "lr": cfg.text_lr}] if head else [])
    optimizer = optim.Adam(groups, lr=cfg.lr, weight_decay=1e-8)

    folder = join(str(models), datetime.now().strftime("D%Y-%m-%dT%H-%M-%S") + "-" + cfg.name)
    os.makedirs(folder)
    print("log:\tsaving checkpoints and metrics.csv to %s" % folder)
    config_yaml = cfg.to_yaml(header=command_line())
    Path(folder, "config.yaml").write_text(config_yaml)
    run = TrainRun(cfg, device, net, optimizer, train_loader, val_loader, folder,
                   MetricsCSV(join(folder, "metrics.csv"), text=m.text_head),
                   TrainLog(cfg.log, folder, cfg.name, config_yaml, cfg.to_dict()))

    # resume: continue from <resume>/last_epoch_udf.pth (model, optimizer, epoch)
    if cfg.resume:
        path = join(cfg.resume, "last_epoch_udf.pth")
        print("Log\tloading %s" % path)
        ckpt = load(path)
        net.load_state_dict(ckpt.state_dict)
        optimizer.load_state_dict(ckpt.optimizer)
        run.epoch_start = ckpt.epoch
    return run


# ---------------------------------------------------------------------------- one batch


def forward_and_loss(run: TrainRun, data, keep_numpy):
    """Forward pass + loss. keep_numpy=True: loss_total also turns predictions / targets / masks into numpy
    arrays in place (needed for the progress images)."""
    img = data["img"]
    udf, udf_all, udf_end, udf_sharp, udf_junc = data["udfs"]
    mask_topo, pt_mask1, mask_all, mask_end, mask_sharp, mask_junc = data["udf_masks"]
    _, _, usm_gt, _ = data["ndc_gts"]
    _, usm_mask = data["ndc_mask"]
    udf_topo_pre, outs = run.net.forward_with_downscale_outs(img)
    all_pre, end_pre, sharp_pre, junc_pre, usm_pre = outs[:5]
    text_pre = outs[5] if len(outs) > 5 else None
    pres = [udf_topo_pre, all_pre, end_pre, sharp_pre, junc_pre, usm_pre]
    gts = [udf, udf_all, udf_end, udf_sharp, udf_junc, usm_gt]
    masks = [mask_topo, mask_all, mask_end, mask_sharp, mask_junc, usm_mask, pt_mask1]
    scale, vis_img = 1.0, img
    if run.cfg.text_crop_head_only and "text_crop" in data:
        # text-centred windows train the text head only: field and key point losses over the other samples
        keep = data["text_crop"] < 0.5
        if keep.any():
            pres, gts, masks = ([x[keep] for x in xs] for xs in (pres, gts, masks))
            vis_img = img[keep]
        else:                                       # whole batch text-centred: field losses computed, weight 0
            scale = 0.0
    loss, losses = loss_total(pres, gts, masks, to_numpy_inplace=keep_numpy, dist_mode=run.cfg.dist_mode)
    loss = loss * scale
    if text_pre is not None:
        lt, stats = text_loss(text_pre, data["text"], data["text_valid"])
        loss = loss + run.cfg.text_w * lt
        losses = list(losses) + [lt.detach().unsqueeze(0)]
        run.text_stats = stats
    return vis_img, loss, losses, pres, gts, masks


def save_progress_images(run: TrainRun, img, pres, gts, masks, prefix):
    """<folder>/results/<prefix>_<iteration>_{topo,pt}.png: topology field and key points, prediction vs target."""
    pres[0], gts[0], masks[0] = pres[0][..., :-1, :-1], gts[0][..., :-1, :-1], masks[0][..., :-1, :-1]
    res_topo, _, _ = vis_batch(img, pres[:1], gts[:1], run.gsize, masks[0], blend=[pres[0], gts[0]],
                               img_num=run.vis_images)
    res_pt, _, _ = vis_batch(img, pres[2:], gts[2:], run.gsize, blend=[pres[1], gts[1]],
                             img_num=run.vis_images, add_all_pts=True)
    os.makedirs(join(run.folder, "results"), exist_ok=True)
    Image.fromarray(res_pt.astype(np.uint8)).save(join(run.folder, "results", f"{prefix}_{run.iteration}_pt.png"))
    Image.fromarray(res_topo.astype(np.uint8)).save(join(run.folder, "results", f"{prefix}_{run.iteration}_topo.png"))
    return res_topo, res_pt


def describe(losses):
    return ", ".join(f"{n}: {float(v):.4f}" for n, v in zip(LOSS_NAMES, losses))


def n_losses(run):
    return N_OUTPUTS + int(run.cfg.model.text_head)


# ---------------------------------------------------------------------------- epochs


def train_epoch(run: TrainRun, epoch):
    if run.cfg.seed is not None:
        run.train_loader.sampler.set_epoch(epoch)
    # bn_eval keeps BatchNorm in eval mode while training (upstream setting, used for all our fine-tuning)
    if run.cfg.bn_eval:
        print("log:\ttraining UDF network with eval() mode")
        run.net.eval()
    else:
        print("log:\ttraining UDF network")
        run.net.train()
    p_bar = tqdm(run.train_loader, ncols=175)
    for data in p_bar:
        vis = run.iteration % VIS_EVERY == 0
        img, loss, losses, pres, gts, masks = forward_and_loss(run, to_device(data, run.device), keep_numpy=vis)
        run.optimizer.zero_grad()
        loss.backward()
        run.optimizer.step()
        p_bar.set_description(describe(losses))
        run.metrics.add(losses)
        if vis:
            res_topo, res_pt = save_progress_images(run, img, pres, gts, masks, "train")
            run.log.images(run.iteration, {"keypoint": res_pt, "topology": res_topo})
        if run.iteration % LOG_EVERY == 0:
            run.log.iteration(run.iteration, {n: float(v) for n, v in zip(LOSS_NAMES, losses)})
        run.iteration += 1
    run.log.epoch("train", epoch, run.metrics.write(epoch, "train") or {})
    run.metrics.reset()


def save_checkpoints(run: TrainRun, epoch):
    if epoch % 5 == 0:
        save_udf(run, "epoch%04d_udf.pth" % epoch, epoch)
    save_udf(run, "last_epoch_udf.pth", epoch)


def validate(run: TrainRun, epoch):
    print("Log:\tstarting validation")
    run.net.eval()
    sums, n = np.zeros(n_losses(run)), 0
    inter = union = 0.0
    res_topo = res_pt = None
    p_bar = tqdm(run.val_loader, ncols=175)
    for data in p_bar:
        with torch.no_grad():
            img, _, losses, pres, gts, masks = forward_and_loss(run, to_device(data, run.device), keep_numpy=n == 0)
            sums += [x.item() for x in losses]
            if run.cfg.model.text_head:
                inter += run.text_stats[0]
                union += run.text_stats[1]
        p_bar.set_description(describe(losses))
        if n == 0:   # progress images of the first batch
            res_topo, res_pt = save_progress_images(run, img, pres, gts, masks, "val")
        n += 1
    m = run.metrics.write(epoch, "val", sums, n, text_iou=inter / union if union else None)
    if m is not None and m["topo"] < run.best["topo"]:   # best checkpoint by validation topology loss
        run.best.update(topo=float(m["topo"]), epoch=epoch)
        save_udf(run, "best_val_udf.pth", epoch, val_topo=run.best["topo"])
        print("log:\tnew best val topo %.5f at epoch %d -> best_val_udf.pth" % (run.best["topo"], epoch))
    if m is not None:
        run.log.epoch("val", epoch, m)
        run.log.images(run.iteration, {"keypoint val": res_pt, "topology val": res_topo})


def train(cfg: UDFTrainConfig, models: Path = Path("models")) -> TrainRun:
    run = setup(cfg, models)
    for epoch in range(run.epoch_start, cfg.epochs):
        print("Log:\tstarting epoch %d" % epoch)
        train_epoch(run, epoch)
        save_checkpoints(run, epoch)
        if epoch % cfg.val.every == 0:
            validate(run, epoch)
    run.log.close()
    return run


# ---------------------------------------------------------------------------- CLI


def add_arguments(ap):
    ap.add_argument("--models", type=Path, default=Path("models"), help="run folders go here")


def main():
    from techvec.config import parse_args
    cfg, args = parse_args(UDFTrainConfig, __doc__, add_arguments)
    torch.multiprocessing.set_start_method("spawn")
    train(cfg, args.models)

"""
Text masking against the v3 labels: `techvec text-eval`.

For every test raster (the white-background inputs of a run folder, or the dataset rasters) both
detectors are scored against ann/<brush>/<name>.png (1 = text ink not on a line, 3 = text ink over a line):

  head        S1 text head (--udf, a model trained with --text_head): sigmoid > thr, as the predictor uses it
  heuristic   inference/text.find_text (letter-sized components grouped into words)

  pixel P / R / IoU   against label 1 (text ink that may be removed); label 3 pixels are neither required nor
                      penalised (they are line ink as well)
  word recall         share of the labelled words (labels "annotations.texts") with at least half of their
                      text pixels found
  word recall, touching  the same for words whose ink touches a line (any label-3 pixel): the case the rule-based
                      masking cannot handle
  line loss           share of the target lines' length (vector targets, every 0.5 px) under the predicted mask:
                      what masking would remove from real geometry

Output: per-image CSV (--out) and a summary table printed and written next to it (<out>_summary.csv).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from techvec.config import save_config
from techvec.dataset.ann import AnnLabel
from techvec.inference.text import find_text


def head_mask(net, gray, device, thr=0.5):
    """(H, W) uint8 -> text mask at input resolution (any of the 2x2 head cells over threshold)."""
    H, W = gray.shape
    h, w = H // 8 * 8, W // 8 * 8
    x = torch.FloatTensor(gray[:h, :w] / 255.0)[None, None].to(device)
    with torch.no_grad():
        _, outs = net.forward_with_downscale_outs(x)
    p = torch.sigmoid(outs[5])[0, 0].cpu().numpy() > thr          # (2h, 2w)
    m = p.reshape(h, 2, w, 2).any(axis=(1, 3))
    full = np.zeros((H, W), bool)
    full[:h, :w] = m
    return full


def line_samples(lab):
    pts = []
    for p in lab["primitives"]:
        if not p.get("in_gt"):
            continue
        q = np.asarray(p["pts"], float)
        for a, b in zip(q[:-1], q[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def score(mask, label, lab, samples):
    text = label == AnnLabel.TEXT
    either = text | (label == AnnLabel.TEXT_ON_LINE)
    tp = (mask & text).sum()
    fp = (mask & ~either).sum()
    fn = (~mask & text).sum()
    r = {"px_precision": tp / max(tp + fp, 1), "px_recall": tp / max(tp + fn, 1),
         "px_iou": tp / max(tp + fp + fn, 1), "text_px": int(text.sum())}
    words = lab.get("annotations", {}).get("texts", [])
    hit = hit_t = n_t = 0
    for t in words:
        poly = Image.new("1", (label.shape[1], label.shape[0]), 0)
        ImageDraw.Draw(poly).polygon([tuple(c) for c in t["corners"]], fill=1)
        box = np.asarray(poly)
        tw = box & text
        found = tw.sum() > 0 and (mask & tw).sum() >= 0.5 * tw.sum()
        hit += found
        if (box & (label == AnnLabel.TEXT_ON_LINE)).any():
            n_t += 1
            hit_t += found
    r.update(words=len(words), words_found=hit, words_touching=n_t, words_touching_found=hit_t)
    if len(samples):
        xi = np.clip(np.round(samples[:, 0]).astype(int), 0, mask.shape[1] - 1)
        yi = np.clip(np.round(samples[:, 1]).astype(int), 0, mask.shape[0] - 1)
        r["line_loss"] = float(mask[yi, xi].mean())
    else:
        r["line_loss"] = 0.0
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="dataset with labels/ and ann/<brush>/ (v3 test)")
    ap.add_argument("--images", default=None,
                    help="folder with <brush>/<name>.png inputs on white (runs/<exp>/input); default: the dataset "
                         "rasters composited on white")
    ap.add_argument("--udf", default=None, help="S1 checkpoint with a text head (method 'head')")
    ap.add_argument("--brushes", default="1,2,3")
    ap.add_argument("--limit", type=int, default=0, help="at most N images per brush")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    gt = Path(a.gt)
    net = None
    if a.udf:
        from techvec.model.checkpoints import load_udf
        net, model = load_udf(a.udf)
        if not model.text_head:
            raise SystemExit(f"{a.udf} has no text head")
        net = net.to(a.device).eval()
    rows = []
    for b in a.brushes.split(","):
        files = sorted((gt / "ann" / b).glob("*.png"))
        if a.images:                                  # only drawings that are among the inputs
            files = [f for f in files if (Path(a.images) / b / f.name).exists()]
        if a.limit:
            files = files[:a.limit]
        for f in files:
            lab = json.loads((gt / "labels" / (f.stem + ".json")).read_text())
            label = np.asarray(Image.open(f))
            if a.images:
                gray = np.asarray(Image.open(Path(a.images) / b / f.name).convert("L"))
            else:
                im = Image.open(gt / "png" / b / f.name)
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im.convert("RGB"), mask=im.getchannel("A"))
                gray = np.asarray(bg.convert("L"))
            samples = line_samples(lab)
            methods = {"heuristic": find_text(gray)[1]}
            if net is not None:
                methods["head"] = head_mask(net, gray, a.device, a.thr)
            for m, mask in methods.items():
                rows.append({"brush": b, "name": f.stem, "method": m, **score(mask, label, lab, samples)})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_config(out.parent, a, name=out.stem + ".config.yaml")
    summary = []
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == m]
        withtext = [r for r in rr if r["text_px"] > 0]
        s = {"method": m, "images": len(rr),
             "px_precision": np.mean([r["px_precision"] for r in withtext]),
             "px_recall": np.mean([r["px_recall"] for r in withtext]),
             "px_iou": np.mean([r["px_iou"] for r in withtext]),
             "word_recall": sum(r["words_found"] for r in rr) / max(sum(r["words"] for r in rr), 1),
             "word_recall_touching": sum(r["words_touching_found"] for r in rr) /
             max(sum(r["words_touching"] for r in rr), 1),
             "words": sum(r["words"] for r in rr), "words_touching": sum(r["words_touching"] for r in rr),
             "line_loss": np.mean([r["line_loss"] for r in rr]),
             "false_px_no_text": np.mean([r["px_precision"] == 0 and r["text_px"] == 0 for r in rr])}
        summary.append({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()})
    with open(out.with_name(out.stem + "_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print("  ".join(f"{k} {v}" for k, v in s.items()))
    print(f"-> {out}, {out.with_name(out.stem + '_summary.csv')}")

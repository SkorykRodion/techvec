"""
Conversion of the upstream DeepSketch checkpoints ({"param": training args, "model_state_dict", ...}) to format 2
of techvec.model.checkpoints.

Every network is built twice, by the old loaders (kept below as they were) and from the new model config, and must
have the same structure, the same weights and the same outputs on a random input. The original file is moved to
weights/original/<its path>, the converted one takes its place.

    uv run python tools/convert_checkpoints.py weights/deepsketch [--dry]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from techvec.model.checkpoints import FORMAT, Checkpoint, build, load, save
from techvec.model.config import NDCModelConfig, UDFModelConfig
from techvec.model.ndc_net import CNN_2d_resnet
from techvec.model.udf_net import PyramidalNet

BACKUP = Path("weights/original")


# ---------------------------------------------------------------------------- old loaders (as of commit 4d6b4fa)

def old_udf(param: dict) -> PyramidalNet:
    a = dict(param)
    a.setdefault("hourglass_input_channels", 64)
    a.setdefault("hourglass_channels", 96)
    a.setdefault("downsample_depth", 3)
    a.setdefault("cardinality", False)
    a.setdefault("text_head", False)
    a = SimpleNamespace(**a)
    return PyramidalNet(n_classes=6, up_scale=a.up_scale, hourglass_channels=a.hourglass_channels,
                        hourglass_input_channels=a.hourglass_input_channels, downsample_depth=a.downsample_depth,
                        cardinality=a.cardinality, text_head=a.text_head)


def old_ndc(param: dict) -> CNN_2d_resnet:
    a = dict(param)
    a.setdefault("noisy", False)
    a.setdefault("resnext_f", False)
    a.setdefault("resnext_i", False)
    a = SimpleNamespace(**a)
    return CNN_2d_resnet("cpu", channels=a.dims, layers=a.layers, multi_scale=a.msb, batch_norm=a.bn, drop_out=a.do,
                         coord_conv=a.coord, noisy=a.noisy, resnext_feature=a.resnext_f, resnext_input=a.resnext_i)


# ---------------------------------------------------------------------------- old param -> model config

def udf_model(p: dict) -> UDFModelConfig:
    # the old loader never passed backbone / width: every UDF net was built with the defaults
    return UDFModelConfig(up_scale=bool(p["up_scale"]), hourglass_input_channels=p.get("hourglass_input_channels", 64),
                          hourglass_channels=p.get("hourglass_channels", 96),
                          downsample_depth=p.get("downsample_depth", 3), cardinality=bool(p.get("cardinality", False)),
                          backbone="ResNet", width=8, text_head=bool(p.get("text_head", False)),
                          dist_clip=float(p["dist_clip"]), dist_pt=float(p["dist_pt"]))


def ndc_model(p: dict) -> NDCModelConfig:
    return NDCModelConfig(channels=p["dims"], layers=tuple(p["layers"]), multi_scale=bool(p["msb"]),
                          batch_norm=bool(p["bn"]), drop_out=bool(p["do"]), coord_conv=bool(p["coord"]),
                          noisy=bool(p.get("noisy", False)), resnext_feature=bool(p.get("resnext_f", False)),
                          resnext_input=bool(p.get("resnext_i", False)), dist_clip=float(p["dist_clip"]))


# ---------------------------------------------------------------------------- check

def outputs(net: torch.nn.Module, kind: str) -> list[torch.Tensor]:
    """All output tensors on a fixed random input, called as the predictor calls the network."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        if kind == "udf":
            y = net.forward_with_downscale_outs(torch.rand(1, 1, 64, 64, generator=g))
        else:
            y = net(torch.rand(1, 1, 33, 33, generator=g), [1])
    flat, todo = [], [y]
    while todo:
        v = todo.pop(0)
        if torch.is_tensor(v):
            flat.append(v)
        elif isinstance(v, (list, tuple)):
            todo = list(v) + todo
    return flat


def same_network(a: torch.nn.Module, b: torch.nn.Module, kind: str):
    assert type(a) is type(b) and str(a) == str(b), "structure differs"
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb), "state_dict keys differ"
    assert all(torch.equal(sa[k], sb[k]) for k in sa), "weights differ"
    a.eval()
    b.eval()
    fa, fb = outputs(a, kind), outputs(b, kind)
    assert fa and len(fa) == len(fb) and all(torch.equal(p, q) for p, q in zip(fa, fb)), "outputs differ"


def convert(path: Path, dry: bool) -> str:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        return "skip: not a dict"
    if raw.get("format") == FORMAT:
        return "skip: already format 2"
    if "param" not in raw:
        return "skip: no param (not a UDF / NDC checkpoint)"
    p = raw["param"] if isinstance(raw["param"], dict) else vars(raw["param"])
    kind = "ndc" if "dims" in p else "udf"
    model = ndc_model(p) if kind == "ndc" else udf_model(p)
    old = old_ndc(p) if kind == "ndc" else old_udf(p)
    old.load_state_dict(raw["model_state_dict"])

    known = {"epoch", "model_state_dict", "optimizer_state_dict", "param"}
    ckpt = Checkpoint(kind, model, raw["model_state_dict"], int(raw.get("epoch", 0)), raw.get("optimizer_state_dict"),
                      p, {k: v for k, v in raw.items() if k not in known})
    tmp = path.with_suffix(".pth.v2")
    save(tmp, ckpt)
    back = load(tmp)                                       # weights_only=True
    new = build(back.model)
    new.load_state_dict(back.state_dict)
    same_network(old, new, kind)
    if dry:
        tmp.unlink()
        return f"ok ({kind}, dry run)"
    backup = BACKUP / path
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(path, backup)
    tmp.rename(path)
    return f"converted ({kind}), original -> {backup}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path, help="folders searched for *.pth (relative to the repository)")
    ap.add_argument("--dry", action="store_true", help="check only, change nothing")
    args = ap.parse_args()
    files = sorted(f for r in args.roots for f in r.rglob("*.pth"))
    bad = 0
    for f in files:
        try:
            print(f"{f}: {convert(f, args.dry)}", flush=True)
        except Exception as e:  # noqa: BLE001  report every file, fail at the end
            bad += 1
            print(f"{f}: FAILED {type(e).__name__}: {e}", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()

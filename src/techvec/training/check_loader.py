"""
`techvec check-loader DATASET`: the training loader (training/dataset.py) must not fail on any sample of a dataset.
Every sample is drawn --repeat times (random crops / rotations / styles differ each time).

  uv run techvec check-loader data/abc_ds --repeat 2 --workers 4

Failures go to <ds>/loader_failed.txt (file name + error): remove those images from the dataset or fix the cause.
"""

from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import argparse
import traceback

_DS = None


def _init(root, ps, up_scale, dist_clip, dist_pt):
    global _DS
    from techvec.training.augment import AugmentConfig
    from techvec.training.dataset import SketchyDataset
    # the augmentation used for training (paper background + JPEG); unseeded -> new draws on every repeat
    _DS = SketchyDataset(root, patch_size=ps, is_train=True, dist_pt=dist_pt, dist_clip=dist_clip, up_scale=up_scale,
                         augment=AugmentConfig(background=True, jpeg=True))
    # every image, not only the 90 % training part
    with open(_DS.path_index) as f:
        _DS.img_list = [l.strip() for l in f if l.strip()]


def _check(i):
    try:
        _DS[i % len(_DS.img_list)]
        return None
    except Exception as e:
        return (_DS.img_list[i % len(_DS.img_list)], f"{type(e).__name__}: {e}",
                traceback.format_exc(limit=3).strip().splitlines()[-3:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds", help="dataset folder")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ps", type=int, default=128)
    ap.add_argument("--no_up_scale", action="store_true", help="fields at the input resolution (the light model has up_scale=True)")
    a = ap.parse_args()
    root = str(Path(a.ds).expanduser())
    up = not a.no_up_scale
    args = (root, a.ps, up, 4.5, 6 if up else 3)
    _init(*args)  # creates img_index.txt if missing
    n = len(_DS.img_list)
    print(f"{n} images x {a.repeat} = {n * a.repeat} samples", flush=True)
    from tqdm import tqdm
    fails = []
    with Pool(a.workers, initializer=_init, initargs=args) as pool:
        for r in tqdm(pool.imap_unordered(_check, range(n * a.repeat), chunksize=4), total=n * a.repeat):
            if r:
                fails.append(r)
    if not fails:
        print("OK: no failures")
        return
    out = Path(root) / "loader_failed.txt"
    with open(out, "w") as f:
        for name, err, tb in fails:
            f.write(f"{name}\t{err}\n")
    print(f"failures: {len(fails)} (files: {len({x[0] for x in fails})}) -> {out}")
    for err, c in Counter(x[1].split(':')[0] + ': ' + x[1].split(':', 1)[1][:90] for x in fails).most_common(5):
        print(f"  {c:4d} × {err}")
    print("example traceback:\n  " + "\n  ".join(fails[0][2]))

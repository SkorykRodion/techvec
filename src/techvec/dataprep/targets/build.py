"""
`techvec targets CONFIG`: <split>/svg/ -> keypt/ (key points) -> gt/ (NDC targets), for every split with its own
svg/ (not linked by raster.labels_from).

A stuck drawing is killed after the targets.*_timeout, a worker over targets.mem_gb gets a MemoryError; both are
listed in <split>/make_gt_failed.txt and a rerun computes only what is missing.
"""
from __future__ import annotations

import resource
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures import as_completed
from pathlib import Path

from pebble import ProcessPool
from tqdm import tqdm

from techvec.config import save_config
from techvec.dataprep.config import TargetsConfig, load, workers
from techvec.dataset.layout import DatasetLayout


def _init_worker(mem_gb):
    """Limit the data memory of a worker (RLIMIT_DATA): allocating more raises MemoryError."""
    if mem_gb > 0:
        lim = int(mem_gb * 1024 ** 3)
        try:
            resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
        except (ValueError, OSError):
            pass


def _keypt(svg, out_dir):
    from techvec.dataprep.targets.keypoints import detect_svg
    # arguments as the defaults of upstream junction_detection.py
    detect_svg(svg, 0.0001, 0.00095, 0.007, out_dir, False, True)
    return (Path(out_dir) / (Path(svg).stem + ".npz")).exists()


def _gt(svg, keypt, out_dir):
    from techvec.dataprep.targets.ndc_targets import svg_to_gt_batch
    # (svg, keypt, save, size, re_scale, offset, approx, compute_udf, multi_grid_sizes) as upstream ndc_tools.__main__
    svg_to_gt_batch(svg, keypt, out_dir, None, None, 0, False, False, True)
    return (Path(out_dir) / (Path(svg).stem + ".npz")).exists()


def run_stage(name, fn, jobs, workers, timeout, mem_gb, failed) -> int:
    """Run fn(*job) for every job in a pool with a time limit per job; failures are appended to `failed`."""
    if not jobs:
        return 0
    ok = 0
    with ProcessPool(max_workers=workers, max_tasks=50, initializer=_init_worker, initargs=(mem_gb,)) as pool:
        futs = {pool.schedule(fn, args=job, timeout=timeout): job[0] for job in jobs}
        for fu in tqdm(as_completed(futs), total=len(futs), desc=name):
            svg = futs[fu]
            try:
                if fu.result():
                    ok += 1
                else:
                    failed.append(f"{name}\tno output\t{svg}")
            except FutureTimeout:
                failed.append(f"{name}\ttimeout >{timeout}s\t{svg}")
            except MemoryError:
                failed.append(f"{name}\tout of memory (>{mem_gb} GB)\t{svg}")
            except Exception as e:  # noqa: BLE001  a crashed worker too
                failed.append(f"{name}\t{type(e).__name__}: {e}\t{svg}")
    return ok


def build_targets(ds: DatasetLayout, cfg: TargetsConfig, n_workers: int):
    """keypt/ and gt/ of one split, for the drawings that do not have them yet."""
    names = sorted(p.stem for p in ds.svg_dir.glob("*.svg"))
    ds.keypt_dir.mkdir(exist_ok=True)
    ds.gt_dir.mkdir(exist_ok=True)
    print(f"{len(names)} svg in {ds.svg_dir}", flush=True)

    def keypt(n):
        return ds.keypt_dir / f"{n}.npz"

    def gt(n):
        return ds.gt_dir / f"{n}.npz"

    failed = []
    jobs = [(str(ds.svg(n)), str(ds.keypt_dir)) for n in names if not keypt(n).exists()]
    ok = run_stage("keypt", _keypt, jobs, n_workers, cfg.keypt_timeout, cfg.mem_gb, failed)
    print(f"keypt: {ok}/{len(jobs)} new, {sum(keypt(n).exists() for n in names)} in all", flush=True)

    jobs = [(str(ds.svg(n)), str(keypt(n)), str(ds.gt_dir)) for n in names if keypt(n).exists() and not gt(n).exists()]
    ok = run_stage("gt", _gt, jobs, n_workers, cfg.gt_timeout, cfg.mem_gb, failed)
    print(f"gt: {ok}/{len(jobs)} new, {sum(gt(n).exists() for n in names)} of {len(names)}", flush=True)

    if failed:
        log = ds.root / "make_gt_failed.txt"
        log.write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} drawings skipped -> {log}")


def main():
    cfg, args = load(__doc__, need=("splits",))
    for root in cfg.splits.values():
        ds = DatasetLayout(root)
        if ds.svg_dir.is_symlink():
            print(f"{ds.svg_dir} is a link: targets of the linked dataset", flush=True)
            continue
        save_config(ds.root, cfg, name="targets_config.yaml")
        build_targets(ds, cfg.targets, workers(args))

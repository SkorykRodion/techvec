"""GPU memory really used (torch.cuda.max_memory_allocated / reserved) and seconds per stage: full resolution with tiles
vs downscaling to 1024, one model load per variant, 3 drawings x 2 scales -> runs/tiling_memory.csv
(the memory column of tbl:tiling)."""
import csv
import torch
from techvec.inference.config import InferenceConfig
from techvec.inference.predictor import Vectorizer

V2 = "models/D2026-10-12T17-15-37-abc_v2_resume/best_val_udf.pth"
NAMES = ("00000020_front", "00000020_iso", "00000020_right")
rows = []
for variant, opt in (("down", dict(resize_to=1024)), ("tile512", dict(resize_to=0, tile=512))):
    vec = Vectorizer(InferenceConfig(udf=V2, ndc="weights/deepsketch/ndc_light.pth", device="cuda", **opt))
    for k in (2, 3):
        for n in NAMES:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            r = vec(f"data/abc_ds_test_x{k}/png/1/{n}.png", n)
            rows.append({"variant": variant, "scale": k, "name": n, "h": r.input_size[0], "w": r.input_size[1],
                         "allocated_mb": torch.cuda.max_memory_allocated() // 2**20,
                         "reserved_mb": torch.cuda.max_memory_reserved() // 2**20,
                         **{f"{s}_s": round(t, 1) for s, t in r.timings.items()}})
            print(rows[-1], flush=True)
    del vec
with open("runs/tiling_memory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)

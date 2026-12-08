"""Fixed test sample of ArchCAD: 150 ids drawn at random (seed 1) before any run; not the 50 looked at in check.py.
Kept: 30..1000 primitives left after removing exact duplicates. CPU, reads data/archcad/json.zip."""
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
z = zipfile.ZipFile(ROOT / "data/archcad/json.zip")
looked = set(json.load(open(ROOT / "runs/archcad_check/sample.json")))
ids = sorted(n[5:-5] for n in z.namelist() if n.endswith(".json") and n[5:-5] not in looked)
random.Random(1).shuffle(ids)
keep, few, many = [], 0, 0
for i in ids:
    E = json.loads(z.read(f"json/{i}.json"))["entities"]
    n = len({json.dumps([e["type"]] + [v for k, v in sorted(e.items()) if k in ("start", "end", "center", "radius", "start_angle", "end_angle", "major_axis", "ratio")]) for e in E})
    if n < 30:
        few += 1
    elif n > 1000:
        many += 1
    else:
        keep.append(i)
    if len(keep) == 150:
        break
out = Path(__file__).parent / "test_ids.json"
json.dump(keep, open(out, "w"), indent=0)
print(len(keep), "kept; skipped: fewer than 30:", few, "more than 1000:", many, "->", out)

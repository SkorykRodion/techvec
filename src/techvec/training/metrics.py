"""Per-epoch loss log: <run>/metrics.csv."""

from os.path import exists

import numpy as np


class MetricsCSV:
    """Per-epoch mean losses -> <run>/metrics.csv; write() returns the row as {column: value}."""
    COLS = ["epoch", "split", "n", "topo", "all", "end", "sharp", "junc", "usm"]
    TEXT_COLS = ["text", "text_iou"]           # text head loss; validation IoU of the text mask (train: empty)

    def __init__(self, path, text=False):
        self.path = path
        self.k = 7 if text else 6
        self.text = text
        if not exists(path):
            with open(path, "w") as f:
                f.write(",".join(self.COLS + (self.TEXT_COLS if text else [])) + "\n")
        self.reset()

    def reset(self):
        self.sum = np.zeros(self.k)
        self.n = 0

    def add(self, losses):
        vals = []
        for x in losses[:self.k]:
            try:
                vals.append(float(x.item()))
            except AttributeError:
                vals.append(float(x))
        self.sum += np.array(vals)
        self.n += 1

    def write(self, epoch, split, sums=None, n=None, text_iou=None):
        sums = self.sum if sums is None else np.asarray(sums, dtype=float)
        n = self.n if n is None else n
        if n == 0:
            return None
        m = sums / n
        vals = ["%.6f" % v for v in m]
        if self.text:
            vals.append("" if text_iou is None else "%.6f" % text_iou)
        with open(self.path, "a") as f:
            f.write("%d,%s,%d,%s\n" % (epoch, split, n, ",".join(vals)))
        print("log:\t[%s] epoch %d  topo %.4f  all %.4f  end %.4f  sharp %.4f  junc %.4f  usm %.4f" % ((split, epoch) + tuple(m[:6]))
              + ("  text %.4f  iou %s" % (m[6], "-" if text_iou is None else "%.3f" % text_iou) if self.text else ""))
        out = dict(zip(self.COLS[3:] + self.TEXT_COLS[:1], (float(x) for x in m)))
        if self.text:
            out["text_iou"] = text_iou
        return out

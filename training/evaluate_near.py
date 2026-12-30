"""Score networks against the flight labels. Usage: evaluate_near.py <flight labels> <tag> <model.onnx> ...
whole: labelled rocks with one outline that overlaps them (IoU) above 0.5 / 0.75. pieces: outlines that lie mostly inside one labelled rock and cover 5 % of it or more.
right: outlines of that size that match a labelled rock; those on ground the teacher was unsure about are left out."""
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
W = Path(__file__).parents[1]
sys.path[:0] = [str(W / "output" / "wip_compass") if (W / "output" / "wip_compass").exists() else str(W), str(Path(__file__).parent)]
from edmapper import rocks, segnet
from evaluate import overlap
from targets_near import rocks_from_masks
BINS = ((300, 1500, "medium"), (1500, 6000, "large"), (6000, 1e9, "huge"))

if __name__ == "__main__":
    fs = sorted(Path(sys.argv[1]).glob(sys.argv[2] + "_*.npz"))
    def truth(f):
        im = cv2.imread(str(f.with_suffix(".png")))
        gt, d = rocks_from_masks(im, np.load(f)["m"])
        return im, gt, d
    with ThreadPoolExecutor(4) as ex:
        D = list(ex.map(truth, fs))
    z = np.zeros(1024, bool); z[130:880] = True
    for model in sys.argv[3:]:
        net = segnet.SegNet(model, gpu=False); T = defaultdict(lambda: np.zeros(7))
        for im, gt, doubt in D:
            lab = rocks.instances(*net(im))[0].astype(np.int64)
            g, l, d = gt[:, z].astype(np.int64), lab[:, z], doubt[:, z]
            if not g.max() or not l.max():
                continue
            iou, A, B = overlap(g, l)
            I = iou * (A[:, None] + B[None]) / (1 + iou)                        # shared pixels
            vague = np.bincount(l.ravel(), (d & (g == 0)).ravel(), minlength=l.max() + 1)[1:] > .3 * B
            for lo, hi, n in BINS:
                p, q = (A >= lo) & (A < hi), (B >= lo) & (B < hi) & ~vague
                pc = ((I[p] > .5 * np.maximum(B, 1)) & (B > .05 * A[p][:, None])).sum(1)
                T[n] += (p.sum(), (iou[p].max(1) > .5).sum(), (iou[p].max(1) > .75).sum(), pc.sum(), (pc > 1).sum(), q.sum(), (iou[:, q].max(0) > .5).sum() if q.any() else 0)
        print(Path(model).name, sys.argv[2], len(D), "frames")
        for n, (a, b, c, e, h, u, v) in T.items():
            print(f"   {n:7s} {a:4.0f} rocks: whole {b/max(a,1):4.0%}, close fit {c/max(a,1):4.0%}, pieces {e/max(a,1):.2f}, cut in two or more {h/max(a,1):4.0%} | {u:4.0f} outlines, right {v/max(u,1):4.0%}")

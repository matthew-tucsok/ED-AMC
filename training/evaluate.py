"""Compare the detector with the SAM2 labels on frames kept out of training. Usage: evaluate.py <cache> <labels> [classical|model.onnx] ...
found: share of labelled rocks that the detector outlines with an overlap (IoU) above 0.5. right: share of its rocks that match a label."""
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from targets import rocks_from_masks
HOLD = dict(slow_arc_and_entry=(420, 598), planar_forward=(120, 999), perpendicular_forward=(125, 999), yaw_right=(200, 999), pitch_up=(170, 999), roll_clockwise=(125, 999))
BINS = ((60, 300, "small"), (300, 1500, "medium"), (1500, 1e9, "large"))


def overlap(a, b):
    """IoU matrix of two label images."""
    n, m = a.max() + 1, b.max() + 1
    c = np.bincount((a.astype(np.int64) * m + b).ravel(), minlength=n * m).reshape(n, m).astype(float)
    A, B = c.sum(1, keepdims=True), c.sum(0, keepdims=True)
    return (c / np.maximum(A + B - c, 1))[1:, 1:], A[1:, 0], B[0, 1:]


def one(a):
    root, f, model = a
    cv2.setNumThreads(1)
    from edmapper import rocks, segnet
    global NET
    if "NET" not in globals():
        NET = None if model == "classical" else segnet.SegNet(model, gpu=False)
    c, i = Path(f).stem.rsplit("_", 1)
    im = cv2.imread(f"{root}/{c}/{i}.jpg")
    half = cv2.resize(im, (1024, 576), interpolation=cv2.INTER_AREA)[:416]
    gt = rocks_from_masks(half, np.load(f)["m"])
    det, raw, g, lab = rocks.detect(im, net=NET)
    lab = lab[:416].astype(int)
    keep = np.isin(lab, det["k"][det["full"] | det["clean"] | (det["r"] > 14)])
    lab = np.where(keep, lab, 0)
    x = np.arange(1024)
    zone = (x > 130) & (x < 880)
    lab, gt = lab[:, zone], gt[:, zone]
    if gt.max() == 0 or lab.max() == 0:
        return c, []
    iou, A, B = overlap(gt, lab)
    out = []
    for lo, hi, n in BINS:
        p, q = (A >= lo) & (A < hi), (B >= lo) & (B < hi)
        out.append((n, (iou[p].max(1) > .5).sum(), p.sum(), (iou[:, q].max(0) > .5).sum() if q.any() else 0, q.sum()))
    return c, out


if __name__ == "__main__":
    root, labels = sys.argv[1:3]
    fs = [str(f) for f in sorted(Path(labels).glob("*.npz")) if HOLD.get(f.stem.rsplit("_", 1)[0], (9e9, 0))[0] <= int(f.stem.rsplit("_", 1)[1]) < HOLD.get(f.stem.rsplit("_", 1)[0], (0, 0))[1]]
    for model in sys.argv[3:] or ["classical"]:
        T = defaultdict(lambda: np.zeros(4))
        with ProcessPoolExecutor(6) as ex:
            for c, o in ex.map(one, [(root, f, model) for f in fs], chunksize=4):
                for n, *v in o:
                    T[n] += v; T[c + " large"] += np.array(v) * (n == "large")
        print(Path(model).name, len(fs), "held-out frames")
        for n, v in T.items():
            print(f"   {n:32s} found {v[0]/max(v[1],1):5.0%} of {v[1]:.0f}   right {v[2]/max(v[3],1):5.0%} of {v[3]:.0f}")

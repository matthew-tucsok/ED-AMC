"""Train the student on the SAM2 labels. Usage: train.py <frame cache> <labels> <out.pt> [minutes] [--all | --without <clip>]
Held-out parts are contiguous stretches of each clip, so the test frames show views the network has not seen."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parents[1])); sys.path.insert(0, str(Path(__file__).parent))
from net import Net
from targets import distance, rocks_from_masks
from concurrent.futures import ThreadPoolExecutor

HOLD = dict(slow_arc_and_entry=(420, 598), planar_forward=(120, 999), perpendicular_forward=(125, 999), yaw_right=(200, 999), pitch_up=(170, 999), roll_clockwise=(125, 999), stationary=(0, 0))


def held(stem):
    c, i = stem.rsplit("_", 1)
    a, b = HOLD.get(c, (0, 0))
    return a <= int(i) < b


def load(root, f):
    q = f.with_name("t_" + f.stem + ".npy")
    c, i = f.stem.rsplit("_", 1)
    im = cv2.resize(cv2.imread(f"{root}/{c}/{i}.jpg"), (1024, 576), interpolation=cv2.INTER_AREA)[:416]
    if q.exists():
        return im, np.load(q)
    lab = rocks_from_masks(im, np.load(f)["m"])
    d = distance(lab)
    b = im.astype(np.float32)
    tint = cv2.GaussianBlur(b[..., 1] - b[..., 2], (0, 0), 1.1) > 0.8
    unsure = cv2.morphologyEx(tint.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    # edges shared by two rocks matter most
    g = lab.astype(np.float32); g[lab == 0] = 1e6
    lo = cv2.erode(g, np.ones((3, 3), np.uint8)); hi = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8))
    seam = (lab > 0) & (lo != hi) & (lo < 1e6) & (hi > 0)
    w = np.where(lab > 0, 1.0, np.where(unsure, 0.12, 1.0)) + 3.0 * seam
    t = np.stack([(lab > 0) * 1.0, d, w]).astype(np.float16)
    np.save(q, t)
    return im, t


def batch(D, idx, rng):
    X, Y = [], []
    for i in idx:
        im, t = D[i]
        s = np.exp(rng.uniform(-0.35, 0.45)); a = rng.uniform(-12, 12)
        M = cv2.getRotationMatrix2D((512 + rng.uniform(-250, 250), 208 + rng.uniform(-110, 110)), a, s)
        x = cv2.warpAffine(im, M, (1024, 416), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
        y = cv2.warpAffine(np.moveaxis(t, 0, 2).astype(np.float32), M, (1024, 416), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        if rng.random() < .5:
            x, y = x[:, ::-1], y[:, ::-1]
        x = x * np.exp(rng.normal(0, .22)) * np.exp(rng.normal(0, .05, 3)) + rng.uniform(-.01, .03) * rng.random()
        if rng.random() < .3:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.3, 1.0))
        X.append(np.clip(x + rng.normal(0, .006, x.shape), 0, 1).astype(np.float32)); Y.append(y)
    return torch.from_numpy(np.moveaxis(np.stack(X), 3, 1).copy()), torch.from_numpy(np.moveaxis(np.stack(Y), 3, 1).copy())


def loss(o, y):
    m, d, w = y[:, 0], y[:, 1], y[:, 2]
    a = (F.binary_cross_entropy_with_logits(o[:, 0], m, reduction="none") * w).mean()
    b = (F.smooth_l1_loss(torch.sigmoid(o[:, 1]), d, reduction="none", beta=.1) * w * (1 + 2 * m)).mean()
    return a + 4 * b


if __name__ == "__main__":
    root, labels, out = sys.argv[1:4]
    minutes = float(sys.argv[4]) if len(sys.argv) > 4 else 15
    fs = sorted(Path(labels).glob("*.npz"))
    if "--without" in sys.argv:                       # a whole clip kept out, to test mapping on a flight the network never saw
        fs = [f for f in fs if not f.stem.startswith(sys.argv[sys.argv.index("--without") + 1])]
    else:
        fs = [f for f in fs if "--all" in sys.argv or not held(f.stem)]
    with ThreadPoolExecutor(6) as ex:
        D = list(ex.map(lambda f: load(root, f), fs))
    print(len(D), "training frames", flush=True)
    n = Net().cuda().to(memory_format=torch.channels_last)
    print(sum(p.numel() for p in n.parameters()) / 1e6, "M parameters")
    opt = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=1e-4)
    sc = torch.amp.GradScaler("cuda"); ema = {k: v.clone() for k, v in n.state_dict().items()}
    T, k, L = time.time(), 0, []
    pool, jobs, rng = ThreadPoolExecutor(6), [], np.random.default_rng(0)
    while (p := (time.time() - T) / 60 / minutes) < 1:
        while len(jobs) < 12:
            jobs.append(pool.submit(batch, D, rng.integers(0, len(D), 6), np.random.default_rng(rng.integers(1 << 40))))
        x, y = [q.cuda(non_blocking=True) for q in jobs.pop(0).result()]
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, k / 200) * (0.5 + 0.5 * np.cos(np.pi * p)) + 1e-5
        with torch.autocast("cuda", torch.float16):
            o = n(x.to(memory_format=torch.channels_last))
        l = loss(o.float(), y)
        opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(opt); sc.update()
        for a, v in n.state_dict().items():
            ema[a] = ema[a].lerp(v, .005) if v.dtype.is_floating_point and k > 300 else v.clone()
        L.append(l.item()); k += 1
        if k % 300 == 0:
            print(k, f"{np.mean(L[-300:]):.4f}", f"{time.time()-T:.0f}s", flush=True); torch.save(ema, out)
    torch.save(ema, out); print("steps", k)

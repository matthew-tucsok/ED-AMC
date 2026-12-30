"""Train the student on both label sets: the seven morning clips and the recorded flights among close rocks.
Usage: train_near.py <clip frames> <clip labels> <flight labels> <out.pt> [minutes] [--start <net.pt>] [--without <tag>,...] [--strength 1.0]
Struts, text and smoke are painted over the pictures while the labels stay whole, so the network learns to look past them."""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import train as old
from net import Net
from targets import distance
from targets_near import rocks_from_masks

cv2.setNumThreads(1)


def load(f):
    q = f.with_name("t_" + f.stem + ".npy")
    im = cv2.imread(str(f.with_suffix(".png")))
    if q.exists():
        return im, np.load(q)
    lab, doubt = rocks_from_masks(im, np.load(f)["m"])
    d = distance(lab)
    b = im.astype(np.float32)
    tint = cv2.GaussianBlur(b[..., 1] - b[..., 2], (0, 0), 1.1) > 0.8
    unsure = (cv2.morphologyEx(tint.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0) | doubt
    g = lab.astype(np.float32); g[lab == 0] = 1e6
    lo = cv2.erode(g, np.ones((3, 3), np.uint8)); hi = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8))
    seam = (lab > 0) & (lo != hi) & (lo < 1e6) & (hi > 0)
    w = np.where(lab > 0, 1.0, np.where(unsure, 0.1, 1.0)) + 3.0 * seam
    x = np.arange(1024)
    w[:, (x < 118) | (x > 890)] *= 0.05                     # the teacher's masks are not judged there
    t = np.stack([(lab > 0) * 1.0, d, w]).astype(np.float16)
    np.save(q, t)
    return im, t


def clutter(x, rng):
    """Struts, interface text, brackets and smoke over an H x W x 3 float picture (0..1)."""
    H, W = x.shape[:2]
    if rng.random() < .45:                                  # strut: dark or grey bar with thin bright edges and a kink or two
        y0, n = rng.uniform(40, H - 40), rng.integers(2, 5)
        p = np.c_[np.linspace(-20, W + 20, n + 2), y0 + np.r_[0, rng.normal(0, 22, n), 0] + rng.normal(0, 30) * np.linspace(-1, 1, n + 2)].astype(np.int32)
        if rng.random() < .2:
            p = np.c_[(p[:, 1] - H / 2) * 1.5 + rng.uniform(200, W - 200), np.linspace(-20, H + 20, n + 2)].astype(np.int32)
        t, c = int(rng.integers(5, 14)), rng.uniform(.02, .35)
        if rng.random() < .6:
            cv2.polylines(x, [p], False, (np.array([.5, .55, .1]) * rng.uniform(.3, 1)).tolist(), t + 2, cv2.LINE_AA)
        cv2.polylines(x, [p], False, (c * rng.uniform(.8, 1.1, 3)).tolist(), t, cv2.LINE_AA)
        if rng.random() < .5:
            cv2.polylines(x, [p - [0, t // 3]], False, (min(c * 2, .8) * np.ones(3)).tolist(), 1, cv2.LINE_AA)
    for _ in range(rng.integers(0, 6)):                     # text
        s = "".join(rng.choice(list("ABCDEFGHIKLMNOPRSTUVX 0123456789()>-/"), rng.integers(4, 22)))
        c = [(1, 1, 1), (.05, .5, 1), (.9, .5, .1), (.1, .1, .8), (.9, .9, .2)][rng.integers(0, 5)]
        at = (int(rng.uniform(100, W - 200)), int(rng.uniform(20, H - 10)))
        cv2.putText(x, s, at, cv2.FONT_HERSHEY_SIMPLEX if rng.random() < .7 else cv2.FONT_HERSHEY_DUPLEX, rng.uniform(.25, .55), (np.array(c) * rng.uniform(.4, 1)).tolist(), 1, cv2.LINE_AA)
    for _ in range(rng.integers(0, 4)):                     # brackets, rings, bars
        c = ([(.05, .45, .95), (.9, .6, .1), (.1, .1, .7)][rng.integers(0, 3)] * np.array(rng.uniform(.4, 1))).tolist()
        q = (int(rng.uniform(150, W - 150)), int(rng.uniform(30, H - 30)))
        a = rng.uniform(0, 360)
        cv2.ellipse(x, q, (int(rng.uniform(8, 160)),) * 2, 0, a, a + rng.uniform(20, 330), c, int(rng.integers(1, 3)), cv2.LINE_AA)
    if rng.random() < .15:                                  # smoke of a mining charge
        g = np.zeros((H, W), np.float32)
        q = rng.uniform([200, 60], [W - 200, H - 60])
        for _ in range(25):
            e = rng.normal(q, [45, 30]); cv2.circle(g, (int(e[0]), int(e[1])), int(rng.uniform(6, 26)), float(rng.uniform(.2, .8)), -1)
        g = cv2.GaussianBlur(g, (0, 0), 6)[..., None]
        x[:] = x * (1 - g) + g * rng.uniform(.5, 1)
    return x


def batch(D, idx, rng, strength):
    X, Y = [], []
    for i in idx:
        im, t = D[i]
        s = np.exp(rng.uniform(-0.4, 0.75)); a = rng.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((512 + rng.uniform(-300, 300), 208 + rng.uniform(-120, 120)), a, s)
        x = cv2.warpAffine(im, M, (1024, 416), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
        y = cv2.warpAffine(np.moveaxis(t, 0, 2).astype(np.float32), M, (1024, 416), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        if rng.random() < .5:
            x, y = x[:, ::-1].copy(), y[:, ::-1]
        x *= np.exp(rng.normal(0, .22)) * np.exp(rng.normal(0, .05, 3)).astype(np.float32)
        if rng.random() < .3:                               # a shadow side: unlit rock is nearly black
            v = rng.normal(0, 1, 2); v /= np.linalg.norm(v)
            yy, xx = np.mgrid[:416, :1024].astype(np.float32)
            z = 1 / (1 + np.exp(-((xx - rng.uniform(200, 800)) * v[0] + (yy - 208) * v[1]) / rng.uniform(10, 120)))
            x *= (rng.uniform(.15, .6) + (1 - .15) * z)[..., None].clip(0, 1)
        if rng.random() < .75 * strength:
            x = clutter(np.ascontiguousarray(x, np.float32), rng)
        x += rng.uniform(-.01, .03) * rng.random()
        if rng.random() < .3:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(.3, 1.0))
        X.append(np.clip(x + rng.normal(0, .006, x.shape), 0, 1).astype(np.float32)); Y.append(y)
    return torch.from_numpy(np.moveaxis(np.stack(X), 3, 1).copy()), torch.from_numpy(np.moveaxis(np.stack(Y), 3, 1).copy())


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    P.add_argument("frames"); P.add_argument("labels"); P.add_argument("near"); P.add_argument("out"); P.add_argument("minutes", type=float, nargs="?", default=15)
    P.add_argument("--start"); P.add_argument("--without", default=""); P.add_argument("--strength", type=float, default=1.0)
    a = P.parse_args()
    far = sorted(q for q in Path(a.labels).glob("*.npz") if not old.held(q.stem))
    out = [w for w in a.without.split(",") if w]
    near = [f for f in sorted(Path(a.near).glob("*.npz")) if f.stem.rsplit("_", 1)[0] not in out]
    with ThreadPoolExecutor(6) as ex:
        D = list(ex.map(lambda f: old.load(a.frames, f), far)) + list(ex.map(load, near))
    p = np.r_[np.full(len(far), .4 / len(far)), np.full(len(near), .6 / len(near))]
    print(len(far), "clip frames,", len(near), "flight frames", flush=True)
    n = Net().cuda().to(memory_format=torch.channels_last)
    if a.start:
        n.load_state_dict(torch.load(a.start, map_location="cuda", weights_only=True))
    top = 1e-3 if a.start else 2e-3
    opt = torch.optim.AdamW(n.parameters(), top, weight_decay=1e-4)
    sc = torch.amp.GradScaler("cuda"); ema = {k: v.clone() for k, v in n.state_dict().items()}
    T, k, L = time.time(), 0, []
    pool, jobs, rng = ThreadPoolExecutor(6), [], np.random.default_rng(0)
    while (q := (time.time() - T) / 60 / a.minutes) < 1:
        while len(jobs) < 12:
            jobs.append(pool.submit(batch, D, rng.choice(len(D), 6, p=p), np.random.default_rng(rng.integers(1 << 40)), a.strength))
        x, y = [z.cuda(non_blocking=True) for z in jobs.pop(0).result()]
        for g in opt.param_groups:
            g["lr"] = top * min(1, (k + 1) / 200) * (0.5 + 0.5 * np.cos(np.pi * q)) + 1e-5
        with torch.autocast("cuda", torch.float16):
            o = n(x.to(memory_format=torch.channels_last))
        l = old.loss(o.float(), y)
        opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(opt); sc.update()
        for b, v in n.state_dict().items():
            ema[b] = ema[b].lerp(v, .005) if v.dtype.is_floating_point and k > 300 else v.clone()
        L.append(l.item()); k += 1
        if k % 300 == 0:
            print(k, f"{np.mean(L[-300:]):.4f}", f"{time.time()-T:.0f}s", flush=True); torch.save(ema, a.out)
    pool.shutdown(cancel_futures=True); torch.save(ema, a.out); print("steps", k)

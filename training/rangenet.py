"""Train the small network that reads the distance in the target panel. Needs PyTorch.
Usage: rangenet.py <folder with lab_*.pkl> <out.pt> [recording to hold out]
A row crop of 32 x 116 pixels goes in, characters come out (CTC); rows that are no distance must come out empty."""
import glob, pickle, sys, time
import cv2, numpy as np, torch, torch.nn as nn
A = "0123456789.kmLsM"
H, W = 32, 116


class Reader(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        def b(i, o, s, k=3): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.f = nn.Sequential(b(1, c, 1), b(c, c, (2, 1)), b(c, 2 * c, 1), b(2 * c, 2 * c, (2, 2)), b(2 * c, 3 * c, 1), b(3 * c, 3 * c, (2, 1)), b(3 * c, 4 * c, (2, 1)))
        self.t = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(8 * c, 4 * c, 3, 1, 1), nn.ReLU(True), nn.Conv1d(4 * c, len(A) + 1, 1))
    def forward(self, x):                       # uint8 (n, 32, 116) -> (n, characters + 1, 58)
        x = x.float().unsqueeze(1) / 255
        x = x / (x.amax((2, 3), keepdim=True) + 0.08)
        return self.t(self.f(x).flatten(1, 2))


def decode(y):
    """Greedy reading with the lowest probability of any step that matters."""
    p = y.softmax(1); c, k = p.max(1); out = []
    for ci, ki in zip(c.cpu().numpy(), k.cpu().numpy()):
        s, last = "", len(A)
        for j in ki:
            if j != last and j < len(A): s += A[j]
            last = j
        out.append((s, float(ci.min())))
    return out


def augment(z, lab, bank, rng):
    """Swap digits for others cut from real rows, then move, stretch, dim and blur a little."""
    z = z.astype(np.float32).copy(); txt = lab[0] if lab else ""
    if lab and lab[1] and rng.random() < 0.7:
        s, x, y, sc = lab[1]; new = list(txt)
        for j, c in enumerate(txt):
            if c.isdigit() and rng.random() < 0.8:
                d = str(rng.integers(10)); B = bank.get(d)
                if B is None: continue
                g = B[rng.integers(len(B))]; h, w = g.shape
                X, Y = int(round(x + j * PITCH / sc)), int(round(y))
                if X >= 0 and Y >= 0 and X + w <= W and Y + h <= H:
                    old = z[Y:Y + h, X:X + w]; m = max(old.max(), 40.0); z[Y:Y + h, X:X + w] = g * m; new[j] = d
        txt = "".join(new)
    k = 1 + rng.uniform(-.08, .08); ky = 1 + rng.uniform(-.08, .08); sh = rng.uniform(-.05, .05); sx = rng.uniform(-.12, .12)
    M = np.float32([[k, sx, (1 - k) * W / 2 - sx * H / 2 + rng.uniform(-7, 5)], [sh, ky, (1 - ky) * H / 2 - sh * W / 2 + rng.uniform(-4, 4)]])
    z = cv2.warpAffine(z, M, (W, H), flags=cv2.INTER_LINEAR)
    if rng.random() < .4: z = cv2.GaussianBlur(z, (0, 0), rng.uniform(.3, .9))
    if rng.random() < .3: z = z + rng.uniform(0, 40) * np.linspace(0, 1, W)[None] * (rng.random() < .5) + rng.uniform(0, 25)
    z = z * rng.uniform(.5, 1.25) + rng.normal(0, rng.uniform(0, 5), z.shape)
    return np.clip(z, 0, 255).astype(np.uint8), txt


PITCH = 15.36                                # of characters, at the size the templates were made for


def load(folder):
    D = []
    for f in sorted(glob.glob(folder + "/lab_*.pkl")):
        for t, R, l in pickle.load(open(f, "rb")):
            for j, r in enumerate(R):
                if r.max() < 40: continue
                if l and (l[2] is None or l[2][0] > .66): D.append((f.split("lab_")[1][:6], t, r, (l[1], l[2]) if j == l[0] else ("", None)))
    return D


def cut(D):
    bank = {}
    for _, _, r, (txt, a) in D:
        if not a or a[0] < .8: continue
        s, x, y, sc = a
        for j, c in enumerate(txt):
            X, Y = int(round(x + j * PITCH / sc)), int(round(y)); g = r[Y:Y + 12, X:X + 9].astype(np.float32)
            if g.shape == (12, 9) and c.isdigit() and g.max() > 60: bank.setdefault(c, []).append(g / g.max())
    return bank


def train(D, steps=1200, seed=0, log=False):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); dev = "cuda"; bank = cut(D); n = Reader().to(dev)
    pos, neg = [d for d in D if d[3][0]], [d for d in D if not d[3][0]]
    o = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps); ctc = nn.CTCLoss(len(A), zero_infinity=True)
    P = []                                       # a large pool of altered rows, made once
    for i in range(24000):
        d = pos[rng.integers(len(pos))] if rng.random() < .75 or not neg else neg[rng.integers(len(neg))]
        P.append(augment(d[2], d[3] if d[3][0] else None, bank, rng))
    X = torch.from_numpy(np.stack([p[0] for p in P])).to(dev); T = [[A.index(c) for c in p[1]] for p in P]
    for s in range(steps):
        k = rng.integers(len(P), size=128); y = n(X[torch.from_numpy(k).to(dev)]); t = [T[i] for i in k]
        loss = ctc(y.permute(2, 0, 1).log_softmax(2), torch.tensor(sum(t, []), dtype=torch.long, device=dev), torch.full((128,), y.shape[2]), torch.tensor([len(q) for q in t]))
        o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(n.parameters(), 2); o.step(); sch.step()
        if log and s % 500 == 499: print(s + 1, round(float(loss), 4), flush=True)
    return n.eval()


if __name__ == "__main__":
    D = load(sys.argv[1]); hold = sys.argv[3] if len(sys.argv) > 3 else None
    t0 = time.time(); n = train([d for d in D if d[0] != hold], log=not hold); torch.save(n.state_dict(), sys.argv[2])
    te = [d for d in D if d[0] == hold] if hold else D
    with torch.no_grad(): r = decode(n(torch.from_numpy(np.stack([d[2] for d in te])).cuda()))
    pos = [(d, q) for d, q in zip(te, r) if d[3][0]]; neg = [q for d, q in zip(te, r) if not d[3][0]]
    bad = [(d[3][0], q[0], round(q[1], 2)) for d, q in pos if q[0] != d[3][0]]
    print("held out" if hold else "all", hold, "rows", len(pos), "exact", len(pos) - len(bad), "| not a distance", len(neg), "read as one", sum(q[0].endswith("m") for q in neg), f"| {time.time()-t0:.0f} s", bad[:14])

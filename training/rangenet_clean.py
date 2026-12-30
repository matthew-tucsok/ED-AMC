"""Second round for rangenet.py: correct the marker's labels with models that never saw the recording, and add rows without a marker
on which all models agree. Usage: rangenet_clean.py <folder with lab_*.pkl> <out folder> <held-out model>...   (names: rn_<recording>.pt)"""
import glob, pickle, re, sys
import numpy as np, torch
sys.path.insert(0, __file__.rsplit("rangenet_clean", 1)[0]); import rangenet as r
OK = re.compile(r"^(\d{1,3}m|\d\.\d\dkm|\d\d\.\dkm|\d{3,4}m)$")
val = lambda s: float(s[:-2]) * 1000 if s.endswith("km") else float(s[:-1])
M = {}
for f in sys.argv[3:]:
    n = r.Reader(); n.load_state_dict(torch.load(f, weights_only=True)); M[f[-9:-3]] = n.cuda().eval()
c = dict(kept=0, corrected=0, dropped=0, added=0, empty=0)
for f in sorted(glob.glob(sys.argv[1] + "/lab_*.pkl")):
    tag = f.split("lab_")[1][:6]; D = pickle.load(open(f, "rb")); X = [(i, j) for i, d in enumerate(D) for j in range(len(d[1]))]
    if not X: continue
    x = torch.from_numpy(np.stack([D[i][1][j] for i, j in X])).cuda()
    with torch.no_grad(): P = {k: r.decode(m(x)) for k, m in M.items()}
    got = {}
    for q, (i, j) in enumerate(X):
        a = [P[k][q] for k in P]; s = max({b[0] for b in a}, key=[b[0] for b in a].count); n = sum(b[0] == s for b in a)
        got.setdefault(i, []).append((j, s, n, max(b[1] for b in a if b[0] == s), P[tag][q]))
    out = []
    for i, (t, R, l) in enumerate(D):
        G = got.get(i, []); new = None
        L = [g for g in G if OK.match(g[1]) and g[2] >= 3 and g[3] > .8]
        if l and l[2] and l[2][0] > .66:
            own = [g for g in G if g[0] == l[0]][0]
            if OK.match(own[1]) and own[2] >= 3 and own[1] != l[1]:
                near = abs(val(own[1]) - val(l[1])) <= .03 * val(l[1]) + 3
                new = (l[0], own[1], l[2] if len(own[1]) == len(l[1]) else None); c["corrected" if near else "dropped"] += 1
            elif own[1] == l[1] or own[2] < 3: new = l; c["kept"] += 1
        elif len(L) == 1: new = (L[0][0], L[0][1], None); c["added"] += 1
        elif G and all(g[1] == "" and g[2] >= 3 for g in G): new = (-1, "", None); c["empty"] += 1
        out.append((t, R, new))
    pickle.dump(out, open(sys.argv[2] + "/" + f.replace("\\", "/").split("/")[-1], "wb"))
print(c)

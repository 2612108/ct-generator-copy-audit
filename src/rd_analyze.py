"""A-3 step 2: argv = two result codes 'A3|BS1|digits|times' and 'A3|BS2|...'. Run once both readers have finished."""
import sys, json, numpy as np
sys.path.insert(0, "/data/huong5_maisi/src"); from analyze import auc; from scipy.stats import spearmanr
R = "/data/huong5_maisi"; key = json.load(open(f"{R}/reader/a3/key.json")); cls = np.array([k["cls"] for k in key]); S0 = np.array([k["S0"] for k in key]); od = json.load(open(f"{R}/reader/a3/order.json"))
def wil(x, n, z=1.959964):
    if n == 0: return None
    p = x / n; c = (p + z*z/2/n) / (1 + z*z/n); h = z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n); return [int(x), int(n), round(p, 3), round(c - h, 3), round(c + h, 3)]
def qk(a, b):
    O = np.zeros((5, 5)); [O.__setitem__((x-1, y-1), O[x-1, y-1] + 1) for x, y in zip(a, b)]; W = np.subtract.outer(range(5), range(5)) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum(); return float(1 - (W*O).sum() / (W*E).sum()) if (W*E).sum() else None
D = {}; out = {}
for c in sys.argv[1:3]:
    s, w, d, t = c.strip().split("|"); assert s == "A3" and len(d) == 120 and w in od; f = np.zeros(100, int); rep = []
    for (k, r), v in zip(od[w], map(int, d)):
        if r: rep.append((k, v))
        else: f[k] = v
    D[w] = f; T = [float(x) for x in t.split(".")]; pr = [(f[k], v) for k, v in rep if f[k] and v]; same = lambda m: wil((f[m] >= 4).sum(), (f[m] > 0).sum())
    out[w] = dict(missing=int(d.count("0")), named=same(np.isin(cls, ["R1", "R2"])), R1=same(cls == "R1"), R2=same(cls == "R2"), R3=same(cls == "R3"), sens=same(cls == "P"), spec=wil(((f <= 3) & (f > 0) & (cls == "H")).sum(), ((f > 0) & (cls == "H")).sum()), kappa_repeat=qk(*zip(*pr)) if pr else None, median_seconds=float(np.median([x for x in T if x])))
assert len(D) == 2; a, b = D["BS1"], D["BS2"]; ok = (a > 0) & (b > 0); y = (a >= 4) & (b >= 4); m = ok & np.isin(cls, ["R1", "R2", "R3"])
out["both"] = dict(kappa=qk(a[ok], b[ok]), n_same=int(y[ok].sum()), auc_S=float(auc(S0[ok & y], S0[ok & ~y])) if y[ok].any() and (~y[ok]).any() else None, S_over_015=dict(same=int((S0[ok & y] > .15).sum()), other=int((S0[ok & ~y] > .15).sum())), spearman_released=float(spearmanr(S0[m], (a[m] + b[m]) / 2).statistic))
json.dump(out, open(f"{R}/results/reader_A3.json", "w"), indent=1); print(json.dumps(out, indent=1))

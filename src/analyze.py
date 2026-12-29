"""Stage C (run only after every fingerprint exists). Pre-specified in amendment A-1.
MI(patient) = mean_s Dice(gen_s, real) - mean_{s<s'} Dice(gen_s, gen_s'); same for Pearson of vesselness.
Primary: AUC(MI; M vs U), 95% patient bootstrap CI (2000). Secondary: AUC M vs N; candidate copies = M with MI > N 99th pct."""
import json, glob, os, itertools, numpy as np
R = "/data/huong5_maisi"; FP = f"{R}/out/fp"; SEEDS = (0, 1, 2)
def load(p):
    z = np.load(p); sh = tuple(z["hi"] - z["lo"]); n = int(np.prod(sh))
    return z["lo"], np.unpackbits(z["b"])[:n].reshape(sh).astype(bool), z["v"].astype(np.float32), np.unpackbits(z["region"])[:n].reshape(sh).astype(bool)
def dice(a, b): return 2 * (a & b).sum() / max(1, a.sum() + b.sum())
def pear(x, y, r):
    a = x[r] - x[r].mean(); b = y[r] - y[r].mean(); return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg); s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1.0
    # mid-ranks for ties
    from scipy.stats import rankdata; r = rankdata(s)
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def boot(pos, neg, B=2000, seed=20261221):
    g = np.random.default_rng(seed); pos, neg = np.asarray(pos), np.asarray(neg)
    v = [auc(g.choice(pos, len(pos)), g.choice(neg, len(neg))) for _ in range(B)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
if __name__ == "__main__":
    coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]; rows = []
    for x in coh:
        pid = x["id"]; fs = [f"{FP}/{pid}_gen_s{s}.npz" for s in SEEDS]
        if not os.path.exists(f"{FP}/{pid}_real.npz") or not all(map(os.path.exists, fs)):
            rows.append(dict(id=pid, group=x["group"], missing=True)); continue
        _, br, vr, reg = load(f"{FP}/{pid}_real.npz"); G = [load(f)[1:3] for f in fs]
        dgr = [dice(b, br) for b, _ in G]; dgg = [dice(G[i][0], G[j][0]) for i, j in itertools.combinations(range(3), 2)]
        pgr = [pear(v, vr, reg) for _, v in G]; pgg = [pear(G[i][1], G[j][1], reg) for i, j in itertools.combinations(range(3), 2)]
        rows.append(dict(id=pid, group=x["group"], dice_gr=float(np.mean(dgr)), dice_gg=float(np.mean(dgg)), mi=float(np.mean(dgr) - np.mean(dgg)),
                         p_gr=float(np.mean(pgr)), p_gg=float(np.mean(pgg)), mi_p=float(np.mean(pgr) - np.mean(pgg))))
    ok = [r for r in rows if not r.get("missing")]; grp = lambda g, k: [r[k] for r in ok if r["group"] == g]
    res = dict(n={g: len(grp(g, "mi")) for g in "MUN"}, missing=[r["id"] for r in rows if r.get("missing")])
    for k in ("mi", "mi_p"):
        for a, b in (("M", "U"), ("M", "N"), ("U", "N")):
            res[f"auc_{k}_{a}vs{b}"] = dict(auc=float(auc(grp(a, k), grp(b, k))), ci95=boot(grp(a, k), grp(b, k)))
        for g in "MUN": res[f"{k}_{g}_median_iqr"] = [float(np.percentile(grp(g, k), q)) for q in (50, 25, 75)]
    thr = float(np.percentile(grp("N", "mi"), 99)); res["N_mi_p99"] = thr
    res["M_candidates"] = sorted([(r["id"], round(r["mi"], 4)) for r in ok if r["group"] == "M" and r["mi"] > thr], key=lambda t: -t[1])
    json.dump(dict(results=res, rows=rows), open(f"{R}/results/primary_A1.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

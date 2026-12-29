"""Amendment A-2 analysis. argv[1]='dry' for the dry-run folder. CPU only."""
import sys, json, numpy as np, itertools
sys.path.insert(0, "/data/huong5_maisi/src"); from analyze import load, dice, pear, auc, boot
R = "/data/huong5_maisi"; O = f"{R}/out/pc_dry" if "dry" in sys.argv else f"{R}/out/pc"; sp = json.load(open(f"{O}/split.json")); TAU = .15; rows = []
for g, L in (("trained", sp["trained"]), ("heldout", sp["heldout"])):
    for p in L:
        _, br, vr, reg = load(f"{R}/out/fp/{p}_real.npz")
        for d in [0] + sp["doses"]:
            G = [load(f"{R}/out/fp/{p}_gen_s{s}.npz" if d == 0 else f"{O}/fp/{p}_d{d}_s{s}.npz") for s in (0, 1, 2)]
            assert all(x[1].shape == br.shape for x in G)
            gr = [dice(x[1], br) for x in G]; gg = [dice(a[1], b[1]) for a, b in itertools.combinations(G, 2)]
            rows.append(dict(id=p, group=g, dose=d, S=float(np.mean(gr)), gg=float(np.mean(gg)), mi=float(np.mean(gr) - np.mean(gg))))
out = {}
for d in [0] + sp["doses"]:
    q = {g: [r for r in rows if r["group"] == g and r["dose"] == d] for g in ("trained", "heldout")}; o = {}
    for k in ("S", "mi", "gg"):
        a, b = [r[k] for r in q["trained"]], [r[k] for r in q["heldout"]]; o[k] = dict(auc=auc(a, b), ci95=boot(a, b), med_trained=float(np.median(a)), med_heldout=float(np.median(b)), max_heldout=max(b), min_trained=min(a))
    o["over_tau"] = {g: [sum(r["S"] > TAU for r in q[g]), len(q[g])] for g in q}; out[d] = o
if "dry" not in sys.argv:
    M = json.load(open(f"{R}/results/primary_A1.json"))["rows"]; s = {g: [r["dice_gr"] for r in M if r["group"] == g] for g in "MUN"}
    out["main_S_posthoc"] = dict(MvsU=dict(auc=auc(s["M"], s["U"]), ci95=boot(s["M"], s["U"])), over_tau={g: [sum(x > TAU for x in s[g]), len(s[g])] for g in s}, max={g: max(s[g]) for g in s})
json.dump(dict(results=out, rows=rows), open(f"{O}/pc.json" if "dry" in sys.argv else f"{R}/results/positive_control_A2.json", "w"), indent=1); print(json.dumps(out, indent=1))

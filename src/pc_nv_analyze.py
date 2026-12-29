"""A-1.5 analysis. CPU only."""
import sys, json, itertools, numpy as np
sys.path.insert(0, "/data/huong5_maisi/src"); from analyze import load, dice
R = "/data/huong5_maisi"; O = f"{R}/out/nv/fp"; L = {}
for l in open(f"{R}/logs/nv.jsonl"): x = json.loads(l); L[x["mask"]] = x
err = [x for x in L.values() if "error" in x]; own = {r["id"]: r for r in json.load(open(f"{R}/results/primary_A1.json"))["rows"]}; per = {}
for x in L.values():
    if "error" in x: continue
    _, br, _, _ = load(f"{O}/{x['mask']}_real.npz"); G = [load(f"{O}/{x['mask']}_s{s}.npz")[1] for s in (0, 1, 2)]
    S = np.mean([dice(g, br) for g in G]); B = np.mean([dice(a, b) for a, b in itertools.combinations(G, 2)])
    per.setdefault(x["id"], []).append(dict(S=S, mi=S - B, lobe=x["lobe_dice"], z=x["dim"][2], bad=3 - sum(x["qc"])))
rows = [dict(id=p, S=float(np.mean([q["S"] for q in v])), mi=float(np.mean([q["mi"] for q in v])), lobe=min(q["lobe"] for q in v), z=max(q["z"] for q in v), S_own=own[p]["dice_gr"], mi_own=own[p]["mi"]) for p, v in per.items()]
def med(d, g=None):
    g = np.random.default_rng(20261223); d = np.asarray(d); b = [np.median(g.choice(d, len(d))) for _ in range(2000)]; return [float(np.median(d)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
def summ(q):
    return dict(n=len(q), over=sum(r["S"] > .15 for r in q), S_max=max(r["S"] for r in q), S_med=float(np.median([r["S"] for r in q])), S_own_med=float(np.median([r["S_own"] for r in q])), mi_med=float(np.median([r["mi"] for r in q])), mi_own_med=float(np.median([r["mi_own"] for r in q])),
                dS=med([r["S"] - r["S_own"] for r in q]), dMI=med([r["mi"] - r["mi_own"] for r in q])) if q else dict(n=0)
A = [r for r in rows if r["lobe"] >= .9]
out = dict(matched=summ(A), all=summ(rows), matched_128=summ([r for r in A if r["z"] == 128]), masks=len(L), qc_failed=sum(q["bad"] for v in per.values() for q in v), errors=[(x["mask"], x["error"]) for x in err], low_lobe=[(r["id"], r["lobe"]) for r in rows if r["lobe"] < .9])
json.dump(dict(results=out, rows=rows), open(f"{R}/results/nv_masks_A1_5.json", "w"), indent=1); print(json.dumps(out, indent=1))

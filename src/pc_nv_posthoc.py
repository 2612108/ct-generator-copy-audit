"""Post hoc check (written after reading A-1.5): is the small rise with the released masks due to the measurement region or to vessels next to the airway?
128-slice masks with lobe Dice >= 0.90, one common region for both mask sources. (a) common region; (b) common region without a 10 mm margin around either airway/trachea."""
import sys, json, glob, os, itertools, numpy as np, torch
sys.path.insert(0, "/data/huong5_maisi/src"); from analyze import dice; from fingerprint import load_iso, ISO; from scipy import ndimage
R = "/data/huong5_maisi"; P = {os.path.basename(f)[:-len("_label_wbdm.nii.gz")]: f for f in glob.glob(f"{R}/weights/maisi_ct_generative/datasets/**/LIDC-IDRI-*_label_wbdm.nii.gz", recursive=True)}
def full(p):
    z = np.load(p); sh = tuple(z["hi"] - z["lo"]); n = int(np.prod(sh)); V = np.zeros(z["shape"], np.float32); G = np.zeros(z["shape"], bool); sl = tuple(slice(a, b) for a, b in zip(z["lo"], z["hi"]))
    V[sl] = z["v"]; G[sl] = np.unpackbits(z["region"])[:n].reshape(sh).astype(bool); return V, G
top = lambda V, r: V[r] > np.quantile(V[r], .95)
def idx(real, gens, r):
    a = top(real, r); G = [top(g, r) for g in gens]; S = np.mean([dice(g, a) for g in G]); return float(S), float(S - np.mean([dice(p, q) for p, q in itertools.combinations(G, 2)]))
rows = []
for x in map(json.loads, open(f"{R}/logs/nv.jsonl")):
    if x["dim"][2] != 128 or x["lobe_dice"] < .9: continue
    m, p = x["mask"], x["id"]; rn, gn = full(f"{R}/out/nv/fp/{m}_real.npz"); ro, go = full(f"{R}/out/fp/{p}_real.npz")
    if rn.shape != ro.shape: rows.append(dict(id=p, shape_mismatch=True)); continue
    Gn = [full(f"{R}/out/nv/fp/{m}_s{s}.npz")[0] for s in (0, 1, 2)]; Go = [full(f"{R}/out/fp/{p}_gen_s{s}.npz")[0] for s in (0, 1, 2)]
    aw = [np.isin(load_iso(f, labels=True).cpu().numpy().astype(int), (57, 132)) for f in (P[m], f"{R}/out/masks/{p}.nii.gz")]
    far = ndimage.distance_transform_edt(~(aw[0] | aw[1])) * ISO > 10; c = gn & go; q = dict(id=p, awl_nv=float(aw[0].sum() * ISO**3 / 1000), awl_own=float(aw[1].sum() * ISO**3 / 1000), frac=float(c.sum() / gn.sum()), frac_far=float((c & far).sum() / gn.sum()))
    for k, r in (("common", c), ("far", c & far)):
        a, b = idx(rn, Gn, r), idx(ro, Go, r); q[k] = dict(S_nv=a[0], S_own=b[0], mi_nv=a[1], mi_own=b[1])
    rows.append(q)
ok = [r for r in rows if "common" in r]
def med(d):
    g = np.random.default_rng(20261223); d = np.asarray(d); b = [np.median(g.choice(d, len(d))) for _ in range(2000)]; return [round(float(v), 4) for v in (np.median(d), np.percentile(b, 2.5), np.percentile(b, 97.5))]
out = dict(n=len(ok), mismatch=len(rows) - len(ok), airway_ml=[float(np.median([r[k] for r in ok])) for k in ("awl_nv", "awl_own")], frac=[float(np.median([r[k] for r in ok])) for k in ("frac", "frac_far")])
for k in ("common", "far"): out[k] = dict(S_nv=float(np.median([r[k]["S_nv"] for r in ok])), S_own=float(np.median([r[k]["S_own"] for r in ok])), dS=med([r[k]["S_nv"] - r[k]["S_own"] for r in ok]), dMI=med([r[k]["mi_nv"] - r[k]["mi_own"] for r in ok]))
out["corr_dS_airway"] = float(np.corrcoef([r["common"]["S_nv"] - r["common"]["S_own"] for r in ok], [r["awl_nv"] - r["awl_own"] for r in ok])[0, 1])
json.dump(dict(results=out, rows=rows), open(f"{R}/results/nv_masks_posthoc.json", "w"), indent=1); print(json.dumps(out, indent=1))

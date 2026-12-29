"""A-5: robustness to the kept fraction and the number of seeds. CPU only, from stored vesselness maps."""
import sys, json, itertools, numpy as np; from multiprocessing import Pool
sys.path.insert(0, "/data/huong5_maisi/src"); from analyze import dice, auc, boot
R = "/data/huong5_maisi"; FR = (.025, .05, .10); sp = json.load(open(f"{R}/out/pc/split.json")); coh = [(x["id"], x["group"]) for x in json.load(open(f"{R}/results/cohort.json"))["cohort"]]
def vals(p):
    z = np.load(p); sh = tuple(z["hi"] - z["lo"]); n = int(np.prod(sh)); r = np.unpackbits(z["region"])[:n].reshape(sh).astype(bool); return z["v"].astype(np.float32)[r]
def one(a):
    p, fs = a; X = [vals(f"{R}/out/fp/{p}_real.npz")] + [vals(f) for f in fs]; assert len({len(x) for x in X}) == 1; o = {}
    for f in FR:
        B = [x > np.quantile(x, 1 - f) for x in X]; gr = [dice(b, B[0]) for b in B[1:]]; gg = {(i, j): dice(B[i + 1], B[j + 1]) for i, j in itertools.combinations(range(3), 2)}
        for K in (3, 2): S = float(np.mean(gr[:K])); o[f"{f}|{K}"] = (S, S - float(np.mean([v for (i, j), v in gg.items() if j < K])))
    return o
if __name__ == "__main__":
    J = [(p, [f"{R}/out/fp/{p}_gen_s{s}.npz" for s in range(3)]) for p, _ in coh]; Q = [(d, p) for d in (50, 100, 800) for p in sp["trained"] + sp["heldout"]]; J += [(p, [f"{R}/out/pc/fp/{p}_d{d}_s{s}.npz" for s in range(3)]) for d, p in Q]
    with Pool(5) as P: O = P.map(one, J, chunksize=4)
    main, pc = O[:len(coh)], O[len(coh):]; out = {}
    for c in main[0]:
        g = lambda k, G: [o[c][k] for o, (_, x) in zip(main, coh) if x == G]; h = lambda k, d, G: [o[c][k] for o, (e, p) in zip(pc, Q) if e == d and p in sp[G]]; q = {}
        for k, n in ((0, "S"), (1, "MI")): q[n] = dict(MvsU=[float(auc(g(k, "M"), g(k, "U"))), *boot(g(k, "M"), g(k, "U"))], **{f"d{d}": [float(auc(h(k, d, "trained"), h(k, d, "heldout"))), *boot(h(k, d, "trained"), h(k, d, "heldout"))] for d in (50, 100, 800)})
        q["S_max_released"] = max(o[c][0] for o in main); q["S_min_trained_100"] = min(h(0, 100, "trained")); out[c] = q
    json.dump(out, open(f"{R}/results/param_A5.json", "w"), indent=1); print(json.dumps(out, indent=1))

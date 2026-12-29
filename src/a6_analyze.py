"""Amendment A-6 analysis, CPU. argv: 'that' = once, after the run | 'gia' = simulated losses only (tests coverage and power).
Score of a patient = -(mean over 5 noise levels x 5 seeds of log body loss). A higher score means the model denoises the scan better.
Primary: AUC of the covariate-adjusted score, named vs unnamed LIDC; the covariate part comes from a linear model that also holds the group, refitted in every bootstrap sample (patients)."""
import sys, os, json, numpy as np; from scipy.stats import rankdata
R = "/data/huong5_maisi"; O = f"{R}/out/a6"; NB = 2000; PI = 287 / 875; LAM = (.1, .25, .5, 1.); COV = ("log_sigma", "log_sigma2", "log_thick", "log_dz", "log_pixel", "log_lung", "ge", "contrast")
def auc(a, b): r = rankdata(np.r_[a, b]); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def design(c): s = np.log([q["sigma"] for q in c]); l = lambda k: np.log([q[k] for q in c]); X = np.c_[s, (s - 2.5) ** 2, l("thick"), l("dz"), l("pixel"), l("lung_l"), [q["ge"] for q in c], [q["contrast"] for q in c]].astype(float); return (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
def resid(s, g, X): A = np.c_[np.ones(len(s)), g, X]; b = np.linalg.lstsq(A, s, rcond=None)[0]; return s - X @ b[2:], b[1]
def adj(s, g, X): r, b = resid(s, g, X); return auc(r[g == 1], r[g == 0]), b
def ipw(s, g, X):   # second adjustment, by weighting the unnamed group to the named one
    Z = np.c_[np.ones(len(s)), X]; b = np.zeros(Z.shape[1])
    for _ in range(40): p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30))); b += np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + 1e-2 * np.eye(len(b)), Z.T @ (g - p) - 1e-2 * b)
    p = np.clip(1 / (1 + np.exp(-Z @ b)), .02, .98); a, c = s[g == 1], s[g == 0]; w = (p / (1 - p))[g == 0]; w /= w.sum(); return float((((a[:, None] > c[None]) + .5 * (a[:, None] == c[None])) * w[None]).sum(1).mean())
def boot(f, g, n=NB, seed=20261230): q = np.random.default_rng(seed); i1, i0 = np.where(g == 1)[0], np.where(g == 0)[0]; return np.array([f(np.r_[q.choice(i1, len(i1)), q.choice(i0, len(i0))]) for _ in range(n)])
def ci(v): return [float(x) for x in np.percentile(v, [2.5, 97.5])]
def two(a, b, n=NB): s, g = np.r_[a, b], np.r_[np.ones(len(a)), np.zeros(len(b))]; return dict(auc=auc(a, b), ci=ci(boot(lambda i: auc(s[i][g[i] == 1], s[i][g[i] == 0]), g, n)))
def tpr(a, b, f=.05): return float(np.mean(a > np.quantile(b, 1 - f)))
def verdict(p, pc):
    if pc["ci"][0] <= .5: return "D: test not shown to work"
    return "A: named scans denoised better" if p[0] > .5 else "C: named scans denoised worse" if p[1] < .5 else "B: no evidence"
def main(s, g, X, n=NB):   # s: score; g: 1 named, 0 unnamed
    a, b = adj(s, g, X); V = boot(lambda i: adj(s[i], g[i], X[i]), g, n); W = boot(lambda i: ipw(s[i], g[i], X[i]), g, min(n, 1000)); c = ci(V[:, 0]); r = resid(s, g, X)[0]
    return dict(auc=a, ci=c, loss_diff_pct=float(100 * (np.exp(-b) - 1)), loss_diff_pct_ci=sorted(float(100 * (np.exp(-v) - 1)) for v in np.percentile(V[:, 1], [2.5, 97.5])), auc_if_unnamed_were_clean=float(.5 + (a - .5) / (1 - PI)), upper_if_unnamed_were_clean=float(.5 + (c[1] - .5) / (1 - PI)), tpr_at_5pct_fpr=tpr(r[g == 1], r[g == 0]), raw=two(s[g == 1], s[g == 0], n), ipw=dict(auc=ipw(s, g, X), ci=ci(W)))
if __name__ == "__main__":
    if sys.argv[1] == "gia":
        q = np.random.default_rng(1); rep = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        for nm, eff, conf in (("no effect", 0., 0.), ("no effect, noisier named scans", 0., .5), ("member effect 0.5 SD", .5, 0.), ("member effect 1 SD", 1., .5)):
            H = []; E = []; W = []
            for _ in range(rep):
                g = np.r_[np.ones(135), np.zeros(270)]; mem = np.where(g == 1, 1, q.random(405) < PI); C = [dict(sigma=float(np.exp(2.5 + .35 * q.normal() + conf * .35 * k)), thick=float(q.choice([1.25, 2.5, 3.])), dz=float(q.choice([1.25, 2.5])), pixel=float(q.uniform(.6, .85)), lung_l=float(q.uniform(3, 7)), ge=int(q.random() < .7), contrast=int(q.random() < .5)) for k in g]
                X = design(C); s = -(.10 * X[:, 0] + .03 * X[:, 2] + .02 * X[:, 5]) + .04 * q.normal(size=405) + eff * .04 * mem; a, _ = adj(s, g, X); c = ci(boot(lambda i: adj(s[i], g[i], X[i])[0], g, 300, int(q.integers(1e9)))); E.append(a); H.append(c[0] > .5); W.append((c[1] - c[0]) / 2); last = s, g, X
            print(f"{nm}: mean adjusted AUC {np.mean(E):.3f}, half width {np.mean(W):.3f}, lower limit above 0.5 in {np.mean(H):.2f} of {rep}", flush=True)
        m = main(*last, n=200); print({k: v for k, v in m.items()}); print([verdict(c, p) for c, p in (((.52, .6), dict(ci=[.9, 1])), ((.47, .6), dict(ci=[.9, 1])), ((.4, .48), dict(ci=[.9, 1])), ((.52, .6), dict(ci=[.45, .8])))]); sys.exit()
    assert sys.argv[1] == "that"; F = f"{R}/results/loss_A6.json"; assert not os.path.exists(F), "already run"; assert os.path.exists(f"{R}/LOCK_A6.md5") and os.system(f"cd {R} && md5sum -c --quiet LOCK_A6.md5") == 0
    coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]; ld = lambda m, p: np.load(f"{O}/loss/{m}_{p}.npz"); have = [x for x in coh if os.path.exists(f"{O}/loss/rel_{x['id']}.npz")]; miss = [x["id"] for x in coh if x not in have]; bad = set(l.split()[0] for l in open(f"{O}/loi.txt")) if os.path.exists(f"{O}/loi.txt") else set(); assert set(miss) <= bad, "run not complete"
    D = {x["id"]: ld("rel", x["id"]) for x in have}; cov = {x["id"]: json.loads(str(np.load(f"{O}/lat/{x['id']}.npz")["cov"])) for x in have}; sc = lambda z, r="body", t=slice(None): float(-np.log(z[r][t]).mean()); G = {k: [x["id"] for x in have if x["group"] == k] for k in "MUN"}
    I = G["M"] + G["U"]; g = np.r_[np.ones(len(G["M"])), np.zeros(len(G["U"]))]; X = design([cov[p] for p in I]); s = np.array([sc(D[p]) for p in I]); sp = json.load(open(f"{R}/out/pc/split.json")); res = dict(n={k: len(v) for k, v in G.items()}, missing=miss)
    pc = {}; y0 = {p: sc(D[p]) for p in sp["trained"] + sp["heldout"] if p in D}; TR, HO = [[p for p in sp[k] if p in y0] for k in ("trained", "heldout")]; pc["released"] = two([y0[p] for p in TR], [y0[p] for p in HO])
    for l in LAM: y = {p: sc(ld(f"m{l}", p)) for p in y0}; pc[f"mix_{l}"] = dict(two([y[p] for p in TR], [y[p] for p in HO]), change=two([y[p] - y0[p] for p in TR], [y[p] - y0[p] for p in HO]), median_loss_change_pct={k: float(100 * (np.exp(-np.median([y[p] - y0[p] for p in v])) - 1)) for k, v in (("trained", TR), ("heldout", HO))})
    res["positive_control"] = pc; res["primary"] = main(s, g, X); res["verdict"] = verdict(res["primary"]["ci"], pc["mix_1.0"])
    res["by_region"] = {r: (lambda v: dict(auc=adj(v, g, X)[0], ci=ci(boot(lambda i: adj(v[i], g[i], X[i])[0], g))))(np.array([sc(D[p], r) for p in I])) for r in ("lung", "all")}
    res["by_t"] = {str(t): (lambda v: dict(auc=adj(v, g, X)[0], ci=ci(boot(lambda i: adj(v[i], g[i], X[i])[0], g))))(np.array([sc(D[p], "body", k) for p in I])) for k, t in enumerate((100, 300, 500, 700, 900))}
    v = {k: [sc(D[p]) for p in G[k]] for k in "MUN"}; res["cross_collection_raw"] = dict(MvsN=two(v["M"], v["N"]), UvsN=two(v["U"], v["N"])); res["covariates_median"] = {k: {c: float(np.median([cov[p][c] for p in G[k]])) for c in ("sigma", "thick", "dz", "pixel", "lung_l")} | {c: float(np.mean([cov[p][c] for p in G[k]])) for c in ("ge", "contrast", "thick_missing")} for k in "MUN"}
    json.dump(dict(results=res, rows=[dict(id=x["id"], group=x["group"], score=sc(D[x["id"]]), **cov[x["id"]]) for x in have]), open(F, "w"), indent=1); print(json.dumps(res, indent=1))

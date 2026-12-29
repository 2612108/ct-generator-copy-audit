"""A-4: whole-image copy tests on 205 synthetic scans (seed 0)."""
import sys, os, json, zipfile, shutil, numpy as np, SimpleITK as sitk, nibabel as nib
R = "/data/huong5_maisi"; sys.path.insert(0, f"{R}/src"); T = f"{R}/out/base"; os.makedirs(T, exist_ok=True)
from pc_lib import *; from prep import write_grid; from analyze import load as loadfp, auc, boot
coh = {x["id"]: x for x in json.load(open(f"{R}/results/cohort.json"))["cohort"]}; sp = json.load(open(f"{R}/out/pc/split.json"))
C = [("named", p) for p in coh if coh[p]["group"] == "M"] + [("outside", p) for p in coh if coh[p].get("reader_subset")] + [("trained", p) for p in sp["trained"]] + [("heldout", p) for p in sp["heldout"]]; assert len(C) == 205
def small(a, z):
    t = torch.from_numpy(np.clip(np.asarray(a, dtype=np.float32), -1000, 1000).copy())[None, None].to(D); lo = torch.nn.functional.interpolate(t, size=(128, 128, 64), mode="trilinear", align_corners=False, antialias=False)[0, 0].cpu().numpy()
    iso = torch.nn.functional.interpolate(t, size=[max(32, int(round(n * q / 3))) for n, q in zip(a.shape, z)], mode="trilinear", align_corners=False)[0, 0].cpu().numpy(); return lo.astype(np.float32), iso.astype(np.float32)
need = [p for c, p in C if c in ("trained", "heldout") and not os.path.exists(f"{T}/{p}_syn.npz")]
if need:
    c = torch.load(f"{R}/out/pc/ck.pt", weights_only=False, map_location="cpu"); assert c["i"] == 16000; [n.load_state_dict(s) for n, s in zip((S.diffusion_unet, S.controlnet), c["nets"])]; del c; low_mem()
    for p in need:
        m = paths(p)[1]; img, _, _ = gen(m, zooms(m), 0); a = img[0, 0].cpu().numpy(); f = fp_arr(a, m); rf = loadfp(f"{R}/out/pc/fp/{p}_d800_s0.npz"); sl = tuple(slice(int(l), int(l) + n) for l, n in zip(rf[0], rf[1].shape)); assert dice(f[1][sl], rf[1]) > .98
        lo, iso = small(a, zooms(m)); np.savez(f"{T}/{p}_syn.npz", lo=lo, iso=iso); torch.cuda.empty_cache(); print("REGEN", p, flush=True)
zf = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); ld = lambda f: np.asarray(nib.load(f).dataobj)
for c, p in C:
    real, m = paths(p)
    if not os.path.exists(f"{T}/{p}_real.npz"):
        tmp = None
        if not os.path.exists(real):
            t = f"{T}/{p}.nrrd"; tmp = real = f"{T}/{p}.nii.gz"
            with zf.open(coh[p]["member"]) as s, open(t, "wb") as d: shutil.copyfileobj(s, d)
            write_grid(sitk.ReadImage(t), real); os.remove(t)
        lo, iso = small(ld(real), zooms(m)); np.savez(f"{T}/{p}_real.npz", lo=lo, iso=iso); tmp and os.remove(tmp)
    if not os.path.exists(f"{T}/{p}_syn.npz"): lo, iso = small(ld(f"{R}/out/gen_keep/{p}_s0_image.nii.gz"), zooms(m)); np.savez(f"{T}/{p}_syn.npz", lo=lo, iso=iso)
print("VOLUMES READY", flush=True)
del S; torch.cuda.empty_cache(); sys.path.insert(0, "/data/paper14/pylib"); from lighter_zoo import SegResEncoder
E = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor", cache_dir="/data/lung_shared/z440_data/paper_fm/weights/ctfm", local_files_only=True).cuda().eval()
@torch.no_grad()
def emb(v):
    v = ((torch.from_numpy(v) + 1024) / 3072).clamp(0, 1)[None, None].cuda(); pad = [q for n in v.shape[:1:-1] for q in (0, -n % 16)]; v = torch.nn.functional.pad(v, pad)
    with torch.autocast("cuda", dtype=torch.float16): o = E(v)[-1]
    return o.float().mean((2, 3, 4))[0].cpu().numpy()
X = {k: ([], []) for k in ("real", "syn")}
for c, p in C:
    for k in X: z = np.load(f"{T}/{p}_{k}.npz"); q = z["lo"].ravel(); q = q - q.mean(); X[k][0].append(q / np.linalg.norm(q)); e = emb(z["iso"]); X[k][1].append(e / np.linalg.norm(e))
g = np.array([c for c, _ in C]); out = {}
def wil(x, n, z=1.959964): p = x / n; c = (p + z*z/2/n) / (1 + z*z/n); h = z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n); return [int(x), int(n), round(c - h, 3), round(c + h, 3)]
S0 = np.array([dice(loadfp(f"{R}/out/pc/fp/{p}_d800_s0.npz" if c in ("trained", "heldout") else f"{R}/out/fp/{p}_gen_s0.npz")[1], loadfp(f"{R}/out/fp/{p}_real.npz")[1]) for c, p in C])
for i, name in enumerate(("pearson", "ctfm")):
    Re, Sy = np.stack(X["real"][i]), np.stack(X["syn"][i]); sr = Sy @ Re.T; rr = Re @ Re.T; np.fill_diagonal(rr, -9); own = np.diag(sr); thr = float(np.percentile(rr.max(1), 95)); r1 = sr.argmax(1) == np.arange(205); r2 = own > thr; neg = np.isin(g, ["outside", "heldout"]); a, b = own[g == "trained"], own[g == "heldout"]
    out[name] = dict(threshold=thr, rule1={k: wil(r1[g == k].sum(), (g == k).sum()) for k in ("named", "outside", "trained", "heldout")} | dict(false=wil(r1[neg].sum(), neg.sum())), rule2={k: wil(r2[g == k].sum(), (g == k).sum()) for k in ("named", "outside", "trained", "heldout")} | dict(false=wil(r2[neg].sum(), neg.sum())),
                     own_median={k: float(np.median(own[g == k])) for k in ("named", "outside", "trained", "heldout")}, other_real_nn_median=float(np.median(rr.max(1))), auc_trained_heldout=[float(auc(a, b)), *boot(a, b)])
out["fingerprint"] = dict(over={k: wil((S0[g == k] > .15).sum(), (g == k).sum()) for k in ("named", "outside", "trained", "heldout")} | dict(false=wil((S0[np.isin(g, ["outside", "heldout"])] > .15).sum(), 50)), auc_trained_heldout=[float(auc(S0[g == "trained"], S0[g == "heldout"])), *boot(S0[g == "trained"], S0[g == "heldout"])])
json.dump(out, open(f"{R}/results/baseline_A4.json", "w"), indent=1); print("RESULT", json.dumps(out, indent=1))

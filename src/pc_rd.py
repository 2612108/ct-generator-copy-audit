"""A-3 step 1: pick the 100 pairs, regenerate 40 volumes (seed 0) with the 800-step model, write one image per pair and the key."""
import json, os, zipfile, shutil, numpy as np, SimpleITK as sitk, nibabel as nib
R = "/data/huong5_maisi"; O = f"{R}/reader/a3"; os.makedirs(f"{O}/img", exist_ok=True); os.makedirs(f"{O}/tmp", exist_ok=True)
rows = json.load(open(f"{R}/results/primary_A1.json"))["rows"]; coh = {x["id"]: x for x in json.load(open(f"{R}/results/cohort.json"))["cohort"]}; sp = json.load(open(f"{R}/out/pc/split.json"))
EX = {"LIDC-IDRI-0024", "LIDC-IDRI-0036", "LIDC-IDRI-0037"}; g = np.random.default_rng(20261223)
M = sorted((r for r in rows if r["group"] == "M" and r["id"] not in EX), key=lambda r: (-r["dice_gr"], r["id"])); r1 = [r["id"] for r in M[:20]]; rest = sorted(r["id"] for r in M[20:])
r2 = [rest[i] for i in g.choice(len(rest), 20, replace=False)]; nn = sorted(p for p in coh if coh[p].get("reader_subset")); assert len(nn) == 30; r3 = [nn[i] for i in g.choice(30, 20, replace=False)]
P = [("R1", p) for p in r1] + [("R2", p) for p in r2] + [("R3", p) for p in r3] + [("P", p) for p in sp["trained"]] + [("H", p) for p in sp["heldout"]]; assert len(P) == len(set(P)) == len({p for _, p in P}) == 100
import sys; sys.path.insert(0, f"{R}/src")
from pc_lib import *; from reader_img import pair; from prep import write_grid; from analyze import load as loadfp
need = [p for c, p in P if c in "PH" and not os.path.exists(f"{O}/tmp/{p}_syn.npy")]
if need:
    c = torch.load(f"{R}/out/pc/ck.pt", weights_only=False, map_location="cpu"); assert c["i"] == 16000; [n.load_state_dict(s) for n, s in zip((S.diffusion_unet, S.controlnet), c["nets"])]; del c; low_mem()
    for q in need:
        m = paths(q)[1]; img, _, qc = gen(m, zooms(m), 0); a = img[0, 0].cpu().numpy(); f = fp_arr(a, m); rf = loadfp(f"{R}/out/pc/fp/{q}_d800_s0.npz"); sl = tuple(slice(int(l), int(l) + n) for l, n in zip(rf[0], rf[1].shape))
        d = dice(f[1][sl], rf[1]); print("REGEN", q, "dice with saved fingerprint", round(float(d), 4), flush=True); assert d > .98; np.save(f"{O}/tmp/{q}_syn.npy", a.astype(np.float32)); torch.cuda.empty_cache()
zf = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); key = []; ld = lambda f: np.asarray(nib.load(f).dataobj).astype(np.float32)
for i, (c, p) in enumerate(P):
    real, m = paths(p)
    if not os.path.exists(real):
        real = f"{O}/tmp/{p}.nii.gz"
        if not os.path.exists(real):
            t = f"{O}/tmp/{p}.nrrd"
            with zf.open(coh[p]["member"]) as s, open(t, "wb") as d: shutil.copyfileobj(s, d)
            write_grid(sitk.ReadImage(t), real); os.remove(t)
    b = np.load(f"{O}/tmp/{p}_syn.npy") if c in "PH" else ld(f"{R}/out/gen_keep/{p}_s0_image.nii.gz"); a = ld(real); assert a.shape == b.shape
    n = pair(a, b, m, f"{O}/img/p{i:03d}.webp"); fr = loadfp(f"{R}/out/fp/{p}_real.npz")[1]; fg = loadfp(f"{R}/out/pc/fp/{p}_d800_s0.npz" if c in "PH" else f"{R}/out/fp/{p}_gen_s0.npz")[1]
    key.append(dict(k=i, cls=c, id=p, slabs=n, S0=float(dice(fg, fr)))); print("PAIR", i, flush=True)
json.dump(key, open(f"{O}/key.json", "w"), indent=1); print("PAIRS DONE", len(key))

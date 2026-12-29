"""Stage A: per cohort case -> real CT on 512x512x128 RAS grid, VISTA3D labels, conditioning mask, real fingerprint.
Keeps the real grid only for group M and the N reader subset. Skips cases already done. Logs failures, never drops silently."""
import os, sys, json, glob, time, shutil, subprocess, zipfile, traceback, numpy as np, nibabel as nib, SimpleITK as sitk, torch
sys.path.insert(0, "/data/huong5_maisi/src")
torch.set_num_threads(8)
from lidc_io import to_grid, ROOT
from build_mask import build
from fingerprint import load_iso, region_from_labels, fingerprint
from vista_chunked import Vista
R = "/data/huong5_maisi"; V = f"{R}/weights/vista3d"; TMP = "/data/huong5_maisi/out/tmp"
PY = f"{R}/venv/bin/python"
for d in ("real_grid", "vista", "masks", "fp", "tmp"): os.makedirs(f"{R}/out/{d}", exist_ok=True)
LOG = f"{R}/logs/prep.jsonl"

def lidc_series(pid, prefer_xy=None):
    r = sitk.ImageSeriesReader(); cands = []
    for d in sorted(glob.glob(f"{ROOT}/{pid}/*/*")):
        for sid in r.GetGDCMSeriesIDs(d) or []:
            files = r.GetGDCMSeriesFileNames(d, sid); f0 = sitk.ReadImage(files[0])
            if f0.HasMetaDataKey("0008|0060") and f0.GetMetaData("0008|0060").strip() == "CT":
                cands.append((files, f0.GetSpacing()[0]))
    if not cands: raise RuntimeError("no CT series")
    if prefer_xy is not None:
        m = [c for c in cands if abs(c[1] - prefer_xy) < 1e-3]
        if m: cands = m
    files = max(cands, key=lambda c: len(c[0]))[0]
    r.SetFileNames(files); return r.Execute(), len(cands)

def write_grid(img, out, dims=(512, 512, 128)):
    g = to_grid(img, dims)
    a = sitk.GetArrayFromImage(g).transpose(2, 1, 0)[::-1, ::-1, :]
    sp = np.array(g.GetSpacing()); org = np.array(g.GetOrigin())
    aff = np.diag([sp[0], sp[1], sp[2], 1.0]); aff[:3, 3] = [-(dims[0] / 2 - 1) * sp[0], -(dims[1] / 2 - 1) * sp[1], org[2]]
    nib.save(nib.Nifti1Image(np.clip(a, -1024, 3071).astype(np.int16), aff), out)
    return sp.tolist()

def save_fp(path, v, b, region):
    idx = np.argwhere(region.cpu().numpy()); lo, hi = idx.min(0), idx.max(0) + 1
    sl = tuple(slice(a, c) for a, c in zip(lo, hi))
    np.savez_compressed(path, lo=lo, hi=hi, shape=np.array(region.shape), v=v.cpu().numpy()[sl].astype(np.float16),
                        b=np.packbits(b.cpu().numpy()[sl]), region=np.packbits(region.cpu().numpy()[sl]))

def one(x, z):
    global VISTA
    pid = x["id"]; real = f"{R}/out/real_grid/{pid}.nii.gz"; mask = f"{R}/out/masks/{pid}.nii.gz"; fp = f"{R}/out/fp/{pid}_real.npz"
    if os.path.exists(fp) and os.path.exists(mask): return None
    t0 = time.time(); info = dict(id=pid, group=x["group"])
    if x["source"] == "lidc":
        pref = x["nv_masks"][0]["spacing"][0] if x.get("nv_masks") else None
        img, nser = lidc_series(pid, pref); info["n_ct_series"] = nser
    else:
        tmp = f"{TMP}/{pid}.nrrd"
        with z.open(x["member"]) as s, open(tmp, "wb") as d: shutil.copyfileobj(s, d)
        img = sitk.ReadImage(tmp); os.remove(tmp)
    info["orig_size"] = list(img.GetSize()); info["orig_spacing"] = [round(v, 4) for v in img.GetSpacing()]
    info["grid_spacing"] = write_grid(img, real)
    vo = f"{R}/out/vista/{pid}"; os.makedirs(vo, exist_ok=True)
    vf = [f"{vo}/{pid}_trans.nii.gz"]; VISTA(real, vf[0])  # chunked VISTA3D, amendment A-1.2
    m = build(real, vf[0], mask)
    info["lobe_vox"] = int(np.isin(m, [28, 29, 30, 31, 32]).sum()); info["airway_vox"] = int((m == 132).sum())
    if info["lobe_vox"] == 0: raise RuntimeError("no lung lobes")
    lab = load_iso(mask, labels=True); reg = region_from_labels(lab); img_iso = load_iso(real)
    v, b = fingerprint(img_iso, reg); save_fp(fp, v, b, reg); info["region_vox"] = int(reg.sum())
    shutil.rmtree(vo, ignore_errors=True)
    if not (x["group"] == "M" or x.get("reader_subset")): os.remove(real)
    info["seconds"] = round(time.time() - t0, 1); return info

if __name__ == "__main__":
    VISTA = Vista()
    coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]
    z = zipfile.ZipFile("/data/navarra/LDCT_data.zip")
    for x in coh:
        try:
            info = one(x, z)
        except Exception as e:
            info = dict(id=x["id"], group=x["group"], error=str(e)[-500:], tb=traceback.format_exc()[-800:])
        if info: open(LOG, "a").write(json.dumps(info) + "\n"); print(json.dumps(info)[:200], flush=True)

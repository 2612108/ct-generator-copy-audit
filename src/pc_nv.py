"""A-1.5: sensitivity analysis with the masks released by NVIDIA (128 or 256 slices). argv: 'test' = one 256-slice mask, seed 0, timing only."""
import os, sys, json, time, glob, traceback, numpy as np, nibabel as nib, torch
import gen_batch as gb
from gen_batch import gen, S, R, SEEDS, load_iso, region_from_labels, fingerprint, _resample, save_fp
from prep import lidc_series, write_grid
TEST = "test" in sys.argv; O = f"{R}/out/nv" + ("_test" if TEST else ""); LOG = f"{R}/logs/nv{'_test' if TEST else ''}.jsonl"; os.makedirs(f"{O}/fp", exist_ok=True)
paths = {os.path.basename(f): f for f in glob.glob(f"{R}/weights/maisi_ct_generative/datasets/**/LIDC-IDRI-*_label_wbdm.nii.gz", recursive=True)}
jobs = [(x["id"], m) for x in json.load(open(f"{R}/results/cohort.json"))["cohort"] if x["group"] == "M" for m in x["nv_masks"] if m["dim"][2] in (128, 256)]
assert len(jobs) == 111 and len({p for p, _ in jobs}) == 110
if TEST: jobs = [j for j in jobs if j[1]["dim"][2] == 256][:1]
lobes = lambda a: np.isin(np.asarray(a), range(28, 33))
for pid, m in jobs:
    stem = os.path.basename(m["file"]).replace("_label_wbdm.nii.gz", ""); mask = paths[os.path.basename(m["file"])]
    if all(os.path.exists(f"{O}/fp/{stem}_{k}.npz") for k in ("real", "s0", "s1", "s2")): continue
    try:
        t0 = time.time(); zooms = [float(v) for v in m["spacing"]]; dims = tuple(m["dim"]); hz = [float(v) for v in nib.load(mask).header.get_zooms()[:3]]
        assert np.allclose(hz, zooms, atol=1e-2), (hz, zooms)
        assert nib.aff2axcodes(nib.load(mask).affine) == ("R", "A", "S"), nib.aff2axcodes(nib.load(mask).affine)
        img, nser = lidc_series(pid, zooms[0]); tmp = f"{R}/out/tmp/nv_{stem}.nii.gz"; gsp = write_grid(img, tmp, dims)
        nv = lobes(nib.load(mask).dataobj); own = lobes(nib.load(f"{R}/out/masks/{pid}.nii.gz").dataobj); f = nv.shape[2] // 128; nv128 = nv[:, :, f // 2::f]
        ld = 2 * (nv128 & own).sum() / (nv128.sum() + own.sum())
        reg = region_from_labels(load_iso(mask, labels=True)); ri = load_iso(tmp); os.remove(tmp)
        if ri.shape != reg.shape:  # real spacing differs slightly from the listed one: put it on the mask grid
            ri = torch.nn.functional.interpolate(ri[None, None], size=reg.shape, mode="trilinear", align_corners=False)[0, 0]
        v, b = fingerprint(ri, reg); save_fp(f"{O}/fp/{stem}_real.npz", v, b, reg)
        info = dict(id=pid, mask=stem, dim=m["dim"], spacing=zooms, real_spacing=[round(q, 4) for q in gsp], n_series=nser, lobe_dice=round(float(ld), 4), qc=[], sec=[])
        S.output_size = list(dims); S.latent_shape = [S.latent_shape[0]] + [d // 4 for d in dims]  # the sampler was built for 128 slices
        for s in SEEDS[:1] if TEST else SEEDS:
            torch.cuda.reset_peak_memory_stats(); t1 = time.time(); gimg, _, qc = gen(mask, zooms, s)
            a = (gimg[0, 0] if gimg.ndim == 5 else gimg[0]).cpu().numpy(); del gimg; torch.cuda.empty_cache()
            g = _resample(np.clip(a, -1000, 200), zooms, "trilinear"); assert g.shape == reg.shape, (g.shape, reg.shape)
            v, b = fingerprint(g, reg); save_fp(f"{O}/fp/{stem}_s{s}.npz", v, b, reg); info["qc"].append(qc); info["sec"].append(round(time.time() - t1, 1))
            info["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2); del g, v, b, a
    except Exception as e:
        info = dict(id=pid, mask=stem, error=str(e)[-400:], tb=traceback.format_exc()[-800:])
    open(LOG, "a").write(json.dumps(info) + "\n"); print("NV", json.dumps(info)[:400], flush=True); torch.cuda.empty_cache()

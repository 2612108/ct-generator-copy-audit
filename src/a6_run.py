"""Amendment A-6: denoising loss of real scans under the released MAISI model (and the positive-control models). GPU, resumable, one scan at a time.
argv: 'that' = the single real run (needs LOCK_A6.md5) | 'thu' = shape test on a synthetic phantom, no patient data, runs on CPU when CUDA is hidden.
Per patient: out/a6/lat/<id>.npz (latent of the real scan, region weights, covariates) and out/a6/loss/<model>_<id>.npz (L1 velocity error [t, seed] in 3 regions)."""
import os, sys, json, time, zipfile, shutil, resource, numpy as np, torch, SimpleITK as sitk, nibabel as nib
MODE = sys.argv[1] if len(sys.argv) > 1 else ""; assert MODE in ("that", "thu"), "argv: that | thu"
R = "/data/huong5_maisi"; sys.path.insert(0, f"{R}/src"); O = f"{R}/out/a6" if MODE == "that" else f"{R}/out/a6_test"
if MODE == "that": assert os.path.exists(f"{R}/LOCK_A6.md5") and os.system(f"cd {R} && md5sum -c --quiet LOCK_A6.md5") == 0, "A-6 is not locked"
[os.makedirs(f"{O}/{d}", exist_ok=True) for d in ("lat", "loss", "tmp")]
T = (100., 300., 500., 700., 900.); SEEDS = range(5); LAM = (.1, .25, .5, 1.); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
if MODE == "thu" and dev.type == "cpu":   # flash attention exists only on the GPU; the plain attention has the same formula
    from monai.bundle import ConfigParser as CP; _parse = CP.parse
    def parse(q, reset=True):
        def off(d):
            if isinstance(d, dict): [off(v) if isinstance(v, (dict, list)) else (d.__setitem__(k, False) if k == "use_flash_attention" else None) for k, v in list(d.items())]
            elif isinstance(d, list): [off(v) for v in d]
        off(q.config); return _parse(q, reset)
    CP.parse = parse
    _tl = torch.load; torch.load = lambda *q, **k: _tl(*q, **{**k, "map_location": "cpu"})
import pc_lib as L; from pc_lib import S, cond, zooms, encode, binarize_labels; from prep import write_grid, ROOT; from analyze import load as loadfp, dice
L.D = dev; S.mask_generation_autoencoder = None; S.mask_generation_diffusion_unet = None; torch.cuda.empty_cache(); torch.set_num_threads(4)
nets = (S.diffusion_unet, S.controlnet); [n.eval().requires_grad_(False) for n in (*nets, S.autoencoder)]
def noise(shape, s): return torch.randn(shape, generator=torch.Generator().manual_seed(20261230 + s))   # CPU generator: identical for every patient and model
@torch.no_grad()
def losses(z0, lab, sp, W):
    """z0: scaled latent; W: {region: latent-grid weight}. Returns {region: [t, seed]} mean absolute velocity error, as in MAISI training (L1 on x0 - noise)."""
    z0 = z0.to(dev); mod = torch.ones_like(sp[:, 0]).long() * S.modality_int; c = binarize_labels(lab.as_subclass(torch.Tensor).long()).float(); o = {k: np.zeros((len(T), len(SEEDS))) for k in W}; w = {k: torch.from_numpy(v).to(dev).float() for k, v in W.items()}
    for j, s in enumerate(SEEDS):
        e = noise(z0.shape, s).to(dev)
        for i, q in enumerate(T):
            t = torch.tensor([q], device=dev); zt = S.noise_scheduler.add_noise(z0, e, t)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                d, m = S.controlnet(x=zt, timesteps=t, controlnet_cond=c, class_labels=mod); v = S.diffusion_unet(x=zt, timesteps=t, spacing_tensor=sp, class_labels=mod, down_block_additional_residuals=d, mid_block_additional_residual=m)
            a = (v.float() - (z0 - e)).abs().as_subclass(torch.Tensor).mean((0, 1)); assert torch.isfinite(a).all()
            for k in w: o[k][i, j] = float((a * w[k]).sum() / w[k].sum())
    return o
def regions(m, zsh):   # share of each latent voxel inside the body / the lung lobes, from the conditioning mask
    f = [a // b for a, b in zip(m.shape, zsh)]; p = lambda b: b.reshape(zsh[0], f[0], zsh[1], f[1], zsh[2], f[2]).mean((1, 3, 5)).astype(np.float32); r = dict(body=p(m > 0), lung=p(np.isin(m, [28, 29, 30, 31, 32]))); r["all"] = np.ones(zsh, np.float32); return r
def sigma(a, m):   # in-plane high-pass noise in soft tissue, HU: robust SD of a voxel minus the mean of its 4 neighbours, scaled to white noise
    h = a[1:-1, 1:-1] - (a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2]) / 4; k = (a[1:-1, 1:-1] > -50) & (a[1:-1, 1:-1] < 150) & (m[1:-1, 1:-1] > 0); h = h[k]; return float(1.4826 * np.median(np.abs(h - np.median(h))) / np.sqrt(1.25))
def lidc_files(pid, pref):   # same choice of series as prep.lidc_series, but keeps the file list for the header
    import glob; r = sitk.ImageSeriesReader(); C = []
    for d in sorted(glob.glob(f"{ROOT}/{pid}/*/*")):
        for sid in r.GetGDCMSeriesIDs(d) or []:
            F = r.GetGDCMSeriesFileNames(d, sid); h = sitk.ReadImage(F[0])
            if h.HasMetaDataKey("0008|0060") and h.GetMetaData("0008|0060").strip() == "CT": C.append((F, h.GetSpacing()[0]))
    if pref is not None: C = [c for c in C if abs(c[1] - pref) < 1e-3] or C
    return max(C, key=lambda c: len(c[0]))[0]
def prepare(x, zf, P):
    pid = x["id"]; f = f"{O}/lat/{pid}.npz"; mk = f"{R}/out/masks/{pid}.nii.gz"; g = f"{O}/tmp/{pid}.nii.gz"
    if os.path.exists(f): return
    hd = dict(maker="", thick=0., contrast=0)
    if x["source"] == "lidc":
        import pydicom; F = lidc_files(pid, x["nv_masks"][0]["spacing"][0] if x.get("nv_masks") else None); r = sitk.ImageSeriesReader(); r.SetFileNames(F); im = r.Execute(); h = pydicom.dcmread(F[len(F) // 2], stop_before_pixels=True)
        hd = dict(maker=str(h.get("Manufacturer", "")), thick=float(h.get("SliceThickness") or 0), contrast=int(str(h.get("ContrastBolusAgent") or "").strip().lower() not in ("", "none", "no", "0")))
    else:
        t = f"{O}/tmp/{pid}.nrrd"
        with zf.open(x["member"]) as s, open(t, "wb") as d: shutil.copyfileobj(s, d)
        im = sitk.ReadImage(t); os.remove(t)
    p = P[pid]; assert list(im.GetSize()) == p["orig_size"] and np.allclose(im.GetSpacing(), p["orig_spacing"], atol=1e-3), "not the series of the main run"
    write_grid(im, g); osp = im.GetSpacing(); del im; a = np.asarray(nib.load(g).dataobj, dtype=np.float32); m = np.asarray(nib.load(mk).dataobj).astype(np.uint8)
    rb = loadfp(f"{R}/out/fp/{pid}_real.npz"); q = L.fp_arr(a, mk)[1]; same = dice(q[tuple(slice(int(l), int(l) + n) for l, n in zip(rb[0], rb[1].shape))], rb[1]); assert same > .999, f"fingerprint differs from the main run: {same}"
    torch.cuda.empty_cache(); z = encode(g).as_subclass(torch.Tensor).numpy(); os.remove(g); zm = zooms(mk); W = regions(m, z.shape[2:])
    c = dict(sigma=sigma(a, m), thick=hd["thick"] or float(osp[2]), dz=float(osp[2]), pixel=float(osp[0]), lung_l=float(np.isin(m, [28, 29, 30, 31, 32]).sum() * np.prod(zm) / 1e6), ge=int("GE" in hd["maker"].upper()), contrast=hd["contrast"], thick_missing=int(not hd["thick"]), maker=hd["maker"])
    np.savez(f + ".tmp.npz", z=z, cov=json.dumps(c), **{"w_" + k: v for k, v in W.items()}); os.replace(f + ".tmp.npz", f)
def measure(model, pid):
    f = f"{O}/loss/{model}_{pid}.npz"
    if os.path.exists(f): return False
    q = np.load(f"{O}/lat/{pid}.npz"); lab, sp = cond(f"{R}/out/masks/{pid}.nii.gz"); o = losses(torch.from_numpy(q["z"]), lab, sp, {k: q["w_" + k] for k in ("body", "lung", "all")}); np.savez(f + ".tmp.npz", **o); os.replace(f + ".tmp.npz", f); return True
def say(*a): print(*a, "| RAM peak %.1f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), "GPU peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0), flush=True)
if MODE == "thu":   # phantom: random latent and a box-shaped label map; tests the calls, the regions, the seeds and the noise measure
    g = np.random.default_rng(0); n = (128, 128, 64); m = np.zeros(n, np.uint8); m[16:112, 16:112] = 200; m[30:60, 30:90, 8:56] = 28; m[70:100, 30:90, 8:56] = 30; mf = f"{O}/tmp/phantom.nii.gz"; nib.save(nib.Nifti1Image(m, np.diag([1.5, 1.5, 2.5, 1.])), mf)
    lab, sp = cond(mf); z = torch.from_numpy(g.normal(0, .6, (1, 4, 32, 32, 16)).astype(np.float32)); W = regions(m, z.shape[2:]); T = T[:2]; SEEDS = range(2); t0 = time.time(); o = losses(z, lab, sp, W); p = losses(z, lab, sp, W); a = g.normal(40, 20, n).astype(np.float32)
    say("PHANTOM", {k: v.round(4).tolist() for k, v in o.items()}, "repeat equal", all(np.array_equal(o[k], p[k]) for k in o), "body share", round(float(W["body"].mean()), 3), "true", round(float((m > 0).mean()), 3), "sigma of 20 HU noise", round(sigma(a, m), 2), "s", round(time.time() - t0, 1)); assert all(np.array_equal(o[k], p[k]) for k in o)
    s0 = {k: v.clone() for k, v in nets[1].state_dict().items()}; key = next(k for k, v in s0.items() if v.is_floating_point()); mix = {k: (.9 * s0[k] + .1 * (s0[k] + 1) if s0[k].is_floating_point() else s0[k]) for k in s0}; nets[1].load_state_dict(mix); say("MIX ok", abs(float((nets[1].state_dict()[key] - s0[key]).mean()) - .1) < 1e-4); sys.exit()
C = json.load(open(f"{R}/results/cohort.json"))["cohort"]; P = {}; [P.__setitem__(q["id"], q) for q in map(json.loads, open(f"{R}/logs/prep.jsonl")) if "error" not in q]; zf = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); sp_ = json.load(open(f"{R}/out/pc/split.json")); Q = sp_["trained"] + sp_["heldout"]; t0 = time.time()
for i, x in enumerate(C):
    try: prepare(x, zf, P); measure("rel", x["id"])
    except AssertionError as e: open(f"{O}/loi.txt", "a").write(f"{x['id']} {e}\n"); say("FAIL", x["id"], e); continue
    torch.cuda.empty_cache()
    if i < 3 or i % 25 == 0: say("DONE", i + 1, "of", len(C), "min", round((time.time() - t0) / 60, 1))   # progress only, never a loss
if any(not os.path.exists(f"{O}/loss/m{l}_{p}.npz") for l in LAM for p in Q):
    c = torch.load(f"{R}/out/pc/ck.pt", weights_only=False, map_location="cpu", mmap=True); assert c["i"] == 16000; A = [{k: v.detach().cpu().clone() for k, v in n.state_dict().items()} for n in nets]
    for l in LAM:   # released weights moved a fraction l of the way to the 800-step model; l = 1 is that model
        for n, a, b in zip(nets, A, c["nets"]): n.load_state_dict({k: ((1 - l) * a[k] + l * b[k].float().to(a[k].dtype) if a[k].is_floating_point() else b[k]) for k in a})
        for p in Q: measure(f"m{l}", p)
        say("MODEL", l, "done")
print("A6 RUN DONE", sum(os.path.exists(f"{O}/loss/rel_{x['id']}.npz") for x in C), "of", len(C), flush=True)

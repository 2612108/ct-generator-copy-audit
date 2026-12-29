"""Amendment A-2: positive control. 'python pc_run.py dry' uses N30 patients and tiny doses to test the whole chain."""
from pc_lib import *
import json, zipfile, shutil, SimpleITK as sitk
from gen_batch import save_fp
from fingerprint import _resample
from prep import write_grid
from analyze import load as loadfp
DRY = len(sys.argv) > 1 and sys.argv[1] == "dry"; O = f"{R}/out/pc_dry" if DRY else f"{R}/out/pc"; os.makedirs(f"{O}/lat", exist_ok=True); os.makedirs(f"{O}/fp", exist_ok=True)
coh = {x["id"]: x for x in json.load(open(f"{R}/results/cohort.json"))["cohort"] if x["group"] == "N"}
if DRY: sel = sorted(p for p in coh if coh[p].get("reader_subset"))[-4:]; k = 2; DOSES = [2, 4]
else:
    pool = sorted(p for p in coh if not coh[p].get("reader_subset")); assert len(pool) == 181
    sel = [pool[i] for i in np.random.default_rng(20261222).choice(181, 40, replace=False)]; k = 20; DOSES = [50, 100, 200, 400, 800]
TR, HO = sel[:k], sel[k:]; json.dump(dict(trained=TR, heldout=HO, doses=DOSES), open(f"{O}/split.json", "w"), indent=1)
zf = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); Z = {}; C = {}
for p in TR:
    lf = f"{O}/lat/{p}.pt"; m = paths(p)[1]
    if not os.path.exists(lf):
        t = f"{O}/{p}.nrrd"; g = f"{O}/{p}.nii.gz"
        with zf.open(coh[p]["member"]) as s, open(t, "wb") as d: shutil.copyfileobj(s, d)
        write_grid(sitk.ReadImage(t), g); os.remove(t); z = encode(g); a = np.asarray(nib.load(g).dataobj, dtype=np.float32)
        rb = loadfp(f"{R}/out/fp/{p}_real.npz"); f = fp_arr(a, m); lo = rb[0]; sl = tuple(slice(int(l), int(l) + n) for l, n in zip(lo, rb[1].shape))
        same = dice(f[1][sl], rb[1]); y = fp_arr(decode(z), m); rt = dice(y[1], f[1]); print("LATENT", p, "same as saved real fp", round(same, 4), "roundtrip", round(rt, 3), flush=True); assert same > .999
        torch.save(dict(z=z.as_subclass(torch.Tensor).clone(), roundtrip=float(rt)), lf); os.remove(g)
    Z[p] = torch.load(lf)["z"]; lb, sp = cond(m); C[p] = (lb.as_tensor().to(torch.uint8).cpu(), sp)
from monai.data import MetaTensor
S.autoencoder.requires_grad_(False); nets = (S.diffusion_unet, S.controlnet); params = [q for n in nets for q in n.parameters()]
for q in params: q.requires_grad_(True)
low_mem(); opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-5); sc = torch.amp.GradScaler("cuda")
rng = np.random.default_rng(1); order = [TR[j] for _ in range(max(DOSES)) for j in rng.permutation(k)]; CK = f"{O}/ck.pt"; start = 0
torch.manual_seed(20261222)
if os.path.exists(CK):
    c = torch.load(CK, weights_only=False, map_location="cpu"); [n.load_state_dict(s) for n, s in zip(nets, c["nets"])]; opt.load_state_dict(c["opt"]); sc.load_state_dict(c["sc"]); start = c["i"]; torch.set_rng_state(c["rng"][0]); torch.cuda.set_rng_state(c["rng"][1]); del c; print("RESUME at", start, flush=True)
def evaluate(dose):
    opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); st = torch.get_rng_state(), torch.cuda.get_rng_state()
    for p in sel:
        m = paths(p)[1]; zz = zooms(m); reg = None
        for s in (0, 1, 2):
            f = f"{O}/fp/{p}_d{dose}_s{s}.npz"
            if os.path.exists(f): continue
            if reg is None: reg = region_from_labels(load_iso(m, labels=True))
            img, _, qc = gen(m, zz, s); a = img[0, 0].cpu().numpy(); v, b = fingerprint(_resample(np.clip(a, -1000, 200), zz, "trilinear"), reg); save_fp(f, v, b, reg)
            print("GEN", dose, p, s, "qc", qc, flush=True); torch.cuda.empty_cache()
    torch.set_rng_state(st[0]); torch.cuda.set_rng_state(st[1])
if start and start % k == 0 and start // k in DOSES: evaluate(start // k)
t0 = time.time(); H = []
for i in range(start + 1, len(order) + 1):
    p = order[i - 1]; H.append(step(Z[p], C[p][0].to(D), C[p][1], opt, sc, params))
    if i % 200 == 0 or DRY: print("it", i, "loss", round(float(np.mean(H[-200:])), 4), "s/it", round((time.time() - t0) / (i - start), 2), flush=True)
    if i % k == 0 and i // k in DOSES:
        torch.save(dict(nets=[n.state_dict() for n in nets], opt=opt.state_dict(), sc=sc.state_dict(), i=i, rng=(torch.get_rng_state(), torch.cuda.get_rng_state())), CK + ".tmp"); os.replace(CK + ".tmp", CK); evaluate(i // k)
print("ALL DONE", flush=True)

"""Feasibility on N30 patients only (never used in the positive-control experiment)."""
from pc_lib import *
import json
coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]; ids = [x["id"] for x in coh if x.get("reader_subset")][:4]
print(ids, "unet M", sum(p.numel() for p in S.diffusion_unet.parameters())/1e6, "cn M", sum(p.numel() for p in S.controlnet.parameters())/1e6, "SF", float(SF), flush=True)
Z = {}; REAL = {}
for p in ids:
    t0 = time.time(); r, m = paths(p); Z[p] = encode(r); y = decode(Z[p]); REAL[p] = fp_arr(np.asarray(nib.load(r).dataobj, dtype=np.float32), m); f = fp_arr(y, m)
    print(p, tuple(Z[p].shape), "latent std", float(Z[p].std()), "ROUNDTRIP dice", dice(f[1], REAL[p][1]), "pear", pear(f[0], REAL[p][0], REAL[p][2]), "s", round(time.time()-t0,1), flush=True)
S.diffusion_unet.requires_grad_(False); S.autoencoder.requires_grad_(False); S.controlnet.requires_grad_(True); params = list(S.controlnet.parameters())
low_mem(); opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-5); sc = torch.amp.GradScaler("cuda"); C = {p: cond(paths(p)[1]) for p in ids}
def ev(tag):
    for p in ids[:2]:
        g = [fp_arr(gen(paths(p)[1], zooms(paths(p)[1]), s)[0][0, 0].cpu().numpy(), paths(p)[1]) for s in (0, 1)]; print("EVAL", tag, p, mi(REAL[p], g), flush=True)
torch.manual_seed(0); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); L = []
for i in range(1, 2001):
    p = ids[i % 4]; L.append(step(Z[p], *C[p], opt, sc, params))
    if i in (5, 50) or i % 250 == 0: print("it", i, "loss", np.mean(L[-200:]), "s/it", (time.time()-t0)/i, "peak", torch.cuda.max_memory_allocated()/2**30, flush=True)
    if i in (500, 1000, 2000): st = torch.get_rng_state(); cs = torch.cuda.get_rng_state(); torch.cuda.empty_cache(); ev(i); torch.set_rng_state(st); torch.cuda.set_rng_state(cs); torch.cuda.empty_cache()

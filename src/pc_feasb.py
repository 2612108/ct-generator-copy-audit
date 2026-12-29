"""Feasibility B (N30 patients only): alignment checks, then U-Net + ControlNet fine-tuning on 2 patients."""
from pc_lib import *
import json
from scipy import ndimage
coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]; ids = [x["id"] for x in coh if x.get("reader_subset")][:2]
Z = {}; REAL = {}; C = {p: cond(paths(p)[1]) for p in ids}
mod = torch.ones(1, device=D).long() * S.modality_int
for p in ids:
    r, m = paths(p); Z[p] = encode(r); REAL[p] = fp_arr(np.asarray(nib.load(r).dataobj, dtype=np.float32), m)
S.autoencoder.requires_grad_(False); params = [q for n in (S.diffusion_unet, S.controlnet) for q in n.parameters()]
for q in params: q.requires_grad_(True)
def once():
    p = ids[0]; torch.manual_seed(5); e = torch.randn_like(Z[p]).to(D); t = torch.tensor([600.], device=D); zt = S.noise_scheduler.add_noise(Z[p].to(D), e, t); m1 = torch.ones(1, device=D).long() * S.modality_int
    with torch.no_grad(), torch.amp.autocast("cuda"):
        d, m = S.controlnet(x=zt, timesteps=t, controlnet_cond=binarize_labels(C[p][0].as_tensor().long()).float(), class_labels=m1)
        return S.diffusion_unet(x=zt, timesteps=t, spacing_tensor=C[p][1], class_labels=m1, down_block_additional_residuals=d, mid_block_additional_residual=m).float().as_subclass(torch.Tensor)
v0 = once(); low_mem(); v1 = once(); print("same output after low_mem: max diff", float((v0 - v1).abs().max()), "scale", float(v0.abs().max()), flush=True); del v0, v1; torch.cuda.empty_cache(); opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-5); sc = torch.amp.GradScaler("cuda")
def ev(tag):
    for p in ids:
        g = [fp_arr(gen(paths(p)[1], zooms(paths(p)[1]), s)[0][0, 0].cpu().numpy(), paths(p)[1]) for s in (0, 1)]; print("EVAL", tag, p, mi(REAL[p], g), flush=True)
torch.manual_seed(0); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); H = []
for i in range(1, 4001):
    p = ids[i % 2]; H.append(step(Z[p], *C[p], opt, sc, params))
    if i in (5, 50) or i % 250 == 0: print("it", i, "loss", np.mean(H[-200:]), "s/it", (time.time()-t0)/i, "peak", torch.cuda.max_memory_allocated()/2**30, flush=True)
    if i in (1000, 2000, 4000): st = torch.get_rng_state(); cs = torch.cuda.get_rng_state(); torch.cuda.empty_cache(); ev(i); torch.set_rng_state(st); torch.cuda.set_rng_state(cs); torch.cuda.empty_cache()

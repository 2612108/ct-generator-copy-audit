"""Positive control (amendment A-2): shared code. Fine-tune MAISI's ControlNet (diffusion U-Net and autoencoder frozen) on known patients."""
import os, sys, time, numpy as np, torch, nibabel as nib
B = "/data/huong5_maisi/weights/maisi_ct_generative"; R = "/data/huong5_maisi"
sys.path.insert(0, f"{R}/src")
from gen_batch import S, gen                      # same sampler, settings and determinism as the main run
from fingerprint import load_iso, region_from_labels, fingerprint, _resample
from analyze import dice, pear
from scripts.utils import binarize_labels, dynamic_infer
from monai.inferers import SlidingWindowInferer
D = torch.device("cuda"); SF = S.scale_factor
def paths(pid): return f"{R}/out/real_grid/{pid}.nii.gz", f"{R}/out/masks/{pid}.nii.gz"
class Enc(torch.nn.Module):
    def __init__(s): super().__init__(); s.a = S.autoencoder
    def forward(s, x): return s.a.encode(x)[0]     # posterior mean
def encode(real):
    a = np.asarray(nib.load(real).dataobj, dtype=np.float32); x = torch.from_numpy((np.clip(a, -1000, 1000) + 1000) / 2000)[None, None]
    inf = SlidingWindowInferer(roi_size=(192, 192, 128), sw_batch_size=1, mode="gaussian", overlap=0.33, device=torch.device("cpu"), sw_device=D)
    with torch.no_grad(), torch.amp.autocast("cuda"): return (dynamic_infer(inf, Enc(), x).float().cpu() * float(SF))
def decode(z):
    from scripts.sample import ReconModel
    inf = SlidingWindowInferer(roi_size=(48, 48, 48), sw_batch_size=1, mode="gaussian", overlap=S.autoencoder_sliding_window_infer_overlap, device=torch.device("cpu"), sw_device=D)
    with torch.no_grad(), torch.amp.autocast("cuda"): y = dynamic_infer(inf, ReconModel(S.autoencoder, SF).to(D), z.to(D))
    return torch.clip(y, 0, 1).cpu().float()[0, 0].numpy() * 2000 - 1000
def zooms(mask): return [float(v) for v in nib.load(mask).header.get_zooms()[:3]]
def fp_arr(a, mask):
    reg = region_from_labels(load_iso(mask, labels=True)); v, b = fingerprint(_resample(np.clip(a, -1000, 200), zooms(mask), "trilinear"), reg)
    return v.cpu().numpy(), b.cpu().numpy(), reg.cpu().numpy()
def mi(real, gens):
    n = len(gens); pr = [(i, j) for i in range(n) for j in range(i)]
    gr = [dice(g[1], real[1]) for g in gens]; gg = [dice(gens[i][1], gens[j][1]) for i, j in pr]
    pgr = [pear(g[0], real[0], real[2]) for g in gens]; pgg = [pear(gens[i][0], gens[j][0], real[2]) for i, j in pr]
    return dict(dice_gr=float(np.mean(gr)), dice_gr_max=float(max(gr)), dice_gg=float(np.mean(gg)), mi=float(np.mean(gr) - np.mean(gg)), mi_p=float(np.mean(pgr) - np.mean(pgg)))
def cond(mask):
    lab, sp = S.read_mask_information({"pseudo_label": mask, "spacing": zooms(mask)}); return lab, sp
def step(z0, lab, sp, opt, scaler, params):
    """One rectified-flow training step, MAISI objective (L1 on velocity x0 - noise)."""
    z0 = z0.to(D); eps = torch.randn_like(z0); t = S.noise_scheduler.sample_timesteps(z0); zt = S.noise_scheduler.add_noise(z0, eps, t)
    mod = torch.ones_like(sp[:, 0]).long() * S.modality_int
    with torch.no_grad(): c = binarize_labels(lab.as_subclass(torch.Tensor).long()).float()
    with torch.amp.autocast("cuda"):
        d, m = S.controlnet(x=zt, timesteps=t, controlnet_cond=c, class_labels=mod)
        v = S.diffusion_unet(x=zt, timesteps=t, spacing_tensor=sp, class_labels=mod, down_block_additional_residuals=d, mid_block_additional_residual=m)
    loss = torch.nn.functional.l1_loss(v.float(), z0 - eps)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
    return float(loss.detach())
def low_mem():
    """Same computation, less memory: gradient checkpointing per block; unused mask-generation nets go to the CPU."""
    from torch.utils.checkpoint import checkpoint
    S.mask_generation_autoencoder.cpu(); S.mask_generation_diffusion_unet.cpu(); torch.cuda.empty_cache()
    def wrap(m):
        f = m.forward
        def g(*a, **k): return checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k)
        m.forward = g
    n = 0
    for net in (S.diffusion_unet, S.controlnet):
        for name in ("down_blocks", "up_blocks"):
            for blk in getattr(net, name, []):
                for q in ("resnets", "attentions"):
                    for r in (getattr(blk, q, None) or []): wrap(r); n += 1
                for q in ("downsampler", "upsampler"):
                    if getattr(blk, q, None) is not None: wrap(getattr(blk, q)); n += 1
        wrap(net.middle_block); n += 1
    # MONAI adds ControlNet residuals in place, which autograd rejects. Same arithmetic, out of place.
    # The last skip tensor is the same object as h, so the in-place version also changes h; this is kept.
    U = S.diffusion_unet
    def down(h, emb, context, res):
        sk = [h]
        for blk in U.down_blocks: h, r = blk(hidden_states=h, temb=emb, context=context); sk.extend(r)
        same = sk[-1] is h; sk = [x + y for x, y in zip(sk, res)] if res is not None else sk
        return (sk[-1] if same else h), sk
    U._apply_down_blocks = down; mb = U.middle_block.forward; U.middle_block.forward = lambda *a, **k: mb(*a, **k).clone()
    wrap(S.controlnet.controlnet_cond_embedding); print("checkpointed blocks", n + 1, flush=True)

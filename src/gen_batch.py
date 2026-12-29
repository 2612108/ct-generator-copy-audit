"""Stage B: for each prepared case and seed in (0,1,2): generate from our mask (no augmentation), MAISI quality check,
fingerprint with the region of the same mask, save fingerprint. Keeps full image for M seed 0 and N reader subset seed 0."""
import os, sys, json, time, traceback, numpy as np, torch
B = "/data/huong5_maisi/weights/maisi_ct_generative"; R = "/data/huong5_maisi"
sys.path.insert(0, B); sys.path.insert(0, f"{R}/src"); os.chdir(B)
torch.set_num_threads(8)
from monai.bundle import ConfigParser
from monai.utils import set_determinism
from monai.transforms import SaveImage
from monai.data import MetaTensor
from fingerprint import load_iso, region_from_labels, fingerprint, _resample, ISO
from prep import save_fp
# A-1.3: prep imports VISTA3D, whose 'scripts' package shadows MAISI's; drop it so MAISI's own is used
for _k in [k for k in sys.modules if k == 'scripts' or k.startswith('scripts.')]: del sys.modules[_k]
sys.path[:] = [x for x in sys.path if 'vista3d' not in x]; sys.path.insert(0, B)
SEEDS = (0, 1, 2); LOG = f"{R}/logs/gen.jsonl"
os.makedirs(f"{R}/out/gen_keep", exist_ok=True)
p = ConfigParser(); p.read_config("configs/inference.json")
p["anatomy_list"] = ["left lung upper lobe"]; p["autoencoder_sliding_window_infer_size"] = [48, 48, 48]
p["autoencoder_def"]["num_splits"] = 4; p["output_size_xy"] = 512; p["output_size_z"] = 128
p["spacing_xy"] = 0.8; p["spacing_z"] = 2.5
p.parse(True); S = p.get_parsed_content("ldm_sampler")

def gen(mask, spacing, seed):
    set_determinism(seed=seed)
    lab, sp = S.read_mask_information({"pseudo_label": mask, "spacing": spacing})
    mod = torch.ones_like(sp[:, 0]).long() * S.modality_int
    img, lab2 = S.sample_one_pair(lab, mod, sp)
    qc = bool(S.quality_check(img.cpu().numpy(), lab.cpu().numpy()))
    return img, lab2, qc

if __name__ == "__main__":
    import nibabel as nib
    coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]
    for x in coh:
        pid = x["id"]; mask = f"{R}/out/masks/{pid}.nii.gz"
        if not os.path.exists(f"{R}/out/fp/{pid}_real.npz"): continue
        zooms = [float(v) for v in nib.load(mask).header.get_zooms()[:3]]
        labiso = load_iso(mask, labels=True); reg = region_from_labels(labiso)
        for s in SEEDS:
            fpo = f"{R}/out/fp/{pid}_gen_s{s}.npz"
            if os.path.exists(fpo): continue
            try:
                torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                img, lab2, qc = gen(mask, zooms, s)
                a = img[0, 0].cpu().numpy() if img.ndim == 5 else img[0].cpu().numpy()
                giso = _resample(np.clip(a, -1000, 200), zooms, "trilinear")
                v, b = fingerprint(giso, reg); save_fp(fpo, v, b, reg)
                if s == 0 and (x["group"] == "M" or x.get("reader_subset")):
                    lab2.meta["filename_or_obj"] = f"{pid}_s{s}.nii.gz"
                    SaveImage(output_dir=f"{R}/out/gen_keep", output_postfix="image", separate_folder=False, output_dtype="int16")(MetaTensor(img, meta=lab2.meta)[0])
                info = dict(id=pid, group=x["group"], seed=s, qc=qc, seconds=round(time.time() - t0, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            except Exception as e:
                info = dict(id=pid, group=x["group"], seed=s, error=str(e)[-400:], tb=traceback.format_exc()[-600:])
            open(LOG, "a").write(json.dumps(info) + "\n"); print(json.dumps(info)[:200], flush=True)
            torch.cuda.empty_cache()

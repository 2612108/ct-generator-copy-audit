"""Generate MAISI CT volumes from named candidate masks, no mask augmentation, fixed seeds.
Usage: gen_one.py OUTDIR SEED MASK [MASK ...]   (MASK = path to a *_label_wbdm.nii.gz)"""
import sys, os, json, time, logging, torch
B = "/data/huong5_maisi/weights/maisi_ct_generative"
sys.path.insert(0, B); os.chdir(B)
torch.set_num_threads(8)
from monai.bundle import ConfigParser
from monai.utils import set_determinism
from monai.transforms import SaveImage
from monai.data import MetaTensor
logging.basicConfig(level=logging.WARNING)
out, seed, masks = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(B, "configs/candidate_masks_flexible_size_and_spacing_3000.json")))
meta = {os.path.basename(x["pseudo_label_filename"]): x for x in cfg}
p = ConfigParser(); p.read_config("configs/inference.json")
p["anatomy_list"] = ["left lung upper lobe"]
p["autoencoder_sliding_window_infer_size"] = [48, 48, 48]
p["autoencoder_def"]["num_splits"] = 4
for m in masks:
    info = meta[os.path.basename(m)]
    p["output_size_xy"] = info["dim"][0]; p["output_size_z"] = info["dim"][2]
    p["spacing_xy"] = info["spacing"][0]; p["spacing_z"] = info["spacing"][2]
    p["random_seed"] = seed
    p.parse(True)
    set_determinism(seed=seed)
    s = p.get_parsed_content("ldm_sampler")
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    lab, sp = s.read_mask_information({"pseudo_label": m, "spacing": info["spacing"]})
    mod = torch.ones_like(sp[:, 0]).long() * s.modality_int
    img, lab2 = s.sample_one_pair(lab, mod, sp)
    dt = time.time() - t0; peak = torch.cuda.max_memory_allocated() / 2**30
    qc = bool(s.quality_check(img.cpu().numpy(), lab.cpu().numpy()))
    stem = os.path.basename(m).replace("_label_wbdm.nii.gz", "") + f"_s{seed}"
    lab2.meta["filename_or_obj"] = stem + ".nii.gz"
    SaveImage(output_dir=out, output_postfix="image", separate_folder=False, output_dtype="int16")(MetaTensor(img, meta=lab2.meta)[0])
    rec = dict(mask=os.path.basename(m), seed=seed, dim=info["dim"], spacing=info["spacing"], seconds=round(dt, 1), peak_gpu_gib=round(peak, 2), quality_check=qc)
    print(json.dumps(rec), flush=True)
    open(os.path.join(out, "gen_log.jsonl"), "a").write(json.dumps(rec) + "\n")
    del s; torch.cuda.empty_cache()

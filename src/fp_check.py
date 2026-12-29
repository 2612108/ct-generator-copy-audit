"""A-1.4 item 3: robustness of the vessel fingerprint on real CT only (no generated image is read)."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/data/huong5_maisi/src"); torch.set_num_threads(3)
from fingerprint import *
R = "/data/huong5_maisi"; c = json.load(open(f"{R}/results/cohort.json"))["cohort"]
ids = [x for x in c if x["group"] == "M"][:15] + [x for x in c if x.get("reader_subset")][:15]
out = []
for x in ids:
    p = x["id"]; reg = region_from_labels(load_iso(f"{R}/out/masks/{p}.nii.gz", labels=True)); im = load_iso(f"{R}/out/real_grid/{p}.nii.gz")
    _, b0 = fingerprint(im, reg); g = torch.Generator().manual_seed(0); nz = torch.randn(im.shape, generator=g); r = dict(id=p, group=x["group"])
    for k, v in {"noise20": im + 20 * nz, "noise60": im + 60 * nz, "shift1.5": torch.roll(im, 1, 0), "shift3": torch.roll(im, 2, 0), "shift6": torch.roll(im, 4, 0), "mirror": torch.flip(im, [0])}.items():
        r[k] = dice(b0, fingerprint(v, reg)[1])
    out.append(r); print(r, flush=True)
json.dump(out, open(f"{R}/results/fp_check.json", "w"), indent=1)

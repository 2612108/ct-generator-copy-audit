"""Pre-specified cohort (amendment A-1): M = 135 named LIDC, U = 270 of the 875 unnamed LIDC
(numpy default_rng(20261221).choice over sorted names), N = 211 Navarra LDCT. Interleaved M/U/N order.
N30 = 30 Navarra cases kept as full images for the reader study (default_rng(20261222))."""
import json, os, zipfile, numpy as np
R = "/data/huong5_maisi"
named = json.load(open(f"{R}/results/lidc_ids_in_candidate_masks.json"))["union"]
cand = json.load(open(f"{R}/weights/maisi_ct_generative/configs/candidate_masks_flexible_size_and_spacing_3000.json"))
nv = {}
for x in cand:
    f = os.path.basename(x["pseudo_label_filename"])
    if f.startswith("LIDC-IDRI-"): nv.setdefault(f[:14], []).append(dict(file=f, dim=x["dim"], spacing=x["spacing"]))
allp = sorted(d for d in os.listdir("/data/lung_shared/lidc_idri") if d.startswith("LIDC-IDRI-"))
unnamed = [p for p in allp if p not in set(named)]
U = sorted(np.random.default_rng(20261221).choice(unnamed, 270, replace=False).tolist())
z = zipfile.ZipFile("/data/navarra/LDCT_data.zip")
nav = sorted({(m.split("/")[1], m.split("/")[2]) for m in z.namelist() if m.endswith("/LDCT.nrrd")}, key=lambda t: t[1])
N30 = set(np.random.default_rng(20261222).choice([i for _, i in nav], 30, replace=False).tolist())
M = [dict(id=p, group="M", source="lidc", nv_masks=nv[p]) for p in named]
Uc = [dict(id=p, group="U", source="lidc") for p in U]
Nc = [dict(id="NAV-" + i, group="N", source="navarra", member=f"LDCT_data/{c}/{i}/LDCT.nrrd", nav_class=c, reader_subset=i in N30) for c, i in nav]
# interleave by fractional position so every prefix is balanced across groups
items = [(i / len(g), gi, x) for gi, g in enumerate((M, Uc, Nc)) for i, x in enumerate(g)]
order = [x for _, _, x in sorted(items, key=lambda t: (t[0], t[1]))]
json.dump(dict(n_unnamed=len(unnamed), M=len(M), U=len(Uc), N=len(Nc), cohort=order), open(f"{R}/results/cohort.json", "w"), indent=1)
print(len(unnamed), len(M), len(Uc), len(Nc), len(order), sum(x.get("reader_subset", False) for x in order))

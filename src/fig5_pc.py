"""Fig. 5: fingerprints of the first trained and first held-out patient (fixed by split order), 9 mm coronal slab.
argv: [pc folder] [json] [output stem] [top dose]."""
import sys, json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sys.path.insert(0, "/data/huong5_maisi/src"); from analyze import load
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
R = "/data/huong5_maisi"; a = sys.argv[1:] + [None] * 4; O = a[0] or f"{R}/out/pc"; J = a[1] or f"{R}/results/positive_control_A2.json"; out = a[2] or f"{R}/figures/Fig5"
sp = json.load(open(f"{O}/split.json")); top = int(a[3]) if a[3] else max(sp["doses"]); rows = json.load(open(J))["rows"]
BG, BLUE, ORANGE, WHITE = np.array([.07, .09, .12]), np.array([.16, .47, .84]), np.array([.88, .55, .10]), np.array([1, 1, 1.])
def slab(b, ax_ap, c):  # project a 9 mm slab (6 voxels of 1.5 mm) around the region center along the front-back axis
    return np.take(b, range(max(0, c - 3), min(b.shape[ax_ap], c + 3)), axis=ax_ap).any(axis=ax_ap)
fig, ax = plt.subplots(2, 3, figsize=(3.45, 2.55)); COL = ["Real scan", "Released model", None]
for i, (g, p) in enumerate((("Trained", sp["trained"][0]), ("Held-out", sp["heldout"][0]))):
    _, br, _, reg = load(f"{R}/out/fp/{p}_real.npz"); c = int(np.round(np.mean(np.nonzero(reg)[1])))
    for j, d in enumerate((None, 0, top)):
        A = ax[i, j]; r2 = slab(br, 1, c)
        if d is None: img = np.where(r2[..., None], WHITE, BG); lab = ""
        else:
            bg = load(f"{R}/out/fp/{p}_gen_s0.npz" if d == 0 else f"{O}/fp/{p}_d{d}_s0.npz")[1]; g2 = slab(bg, 1, c)
            img = np.where((r2 & g2)[..., None], WHITE, np.where(r2[..., None], BLUE, np.where(g2[..., None], ORANGE, BG)))
            S = next(x["S"] for x in rows if x["id"] == p and x["dose"] == d); lab = f"S = {S:.2f}"
        A.imshow(np.flipud(img.transpose(1, 0, 2)), interpolation="nearest"); A.set_xticks([]); A.set_yticks([])
        for s in A.spines.values(): s.set_visible(False)
        A.text(.03, .03, lab, transform=A.transAxes, color="white", fontsize=8, va="bottom", bbox=dict(fc="#11161d", ec="none", pad=1.2))
        if i == 0: A.set_title(COL[j] or f"{top} steps", fontsize=8, pad=2)
        if j == 0: A.set_ylabel(g, fontsize=8)
fig.tight_layout(pad=.3, w_pad=.3, h_pad=.5); fig.savefig(out + ".pdf", dpi=400); fig.savefig(out + ".png", dpi=300)

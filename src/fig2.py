import json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
R = "/data/huong5_maisi"; D = json.load(open(f"{R}/results/fp_check.json"))
K = [("noise20", "Noise\n20 HU", "#2a78d6", ""), ("noise60", "Noise\n60 HU", "#2a78d6", ""), ("shift1.5", "Shift\n1.5 mm", "#e0a030", "///"), ("shift3", "Shift\n3 mm", "#e0a030", "///"), ("shift6", "Shift\n6 mm", "#e0a030", "///"), ("mirror", "Mirror", "#9aa5b1", "xx")]
fig, a = plt.subplots(figsize=(3.45, 2.2)); rng = np.random.default_rng(0)
for i, (k, l, c, h) in enumerate(K):
    v = np.array([d[k] for d in D]); a.bar(i, v.mean(), 0.66, color=c, hatch=h, edgecolor="white", lw=0.5, zorder=2); a.scatter(i + rng.uniform(-.2, .2, len(v)), v, s=5, color="#1f2933", lw=0, alpha=.6, zorder=3); a.text(i, max(v.max(), v.mean()) + .03, f"{v.mean():.2f}", ha="center", color="#1f2933")
a.set_xticks(range(len(K)), [k[1] for k in K]); a.set_ylim(0, 1.12); a.set_yticks(np.arange(0, 1.01, .25)); a.set_ylabel("Dice with original"); a.grid(axis="y", color="#e4e7eb", lw=.6, zorder=0)
for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(pad=.4); fig.savefig(f"{R}/figures/Fig2.pdf"); fig.savefig(f"{R}/figures/Fig2.png", dpi=300)
m = {k: (np.mean([d[k] for d in D]), min(d[k] for d in D), max(d[k] for d in D)) for k, *_ in K}; f = lambda k: f"{m[k][0]:.2f} (range, {m[k][1]:.2f}--{m[k][2]:.2f})"
t = (f"The fingerprint was stable under noise and sensitive to position (Fig.~\\ref{{fig:check}}). The mean Dice with the original was {f('noise20')} after adding noise of 20~HU and {f('noise60')} after 60~HU. A shift of 1.5~mm lowered it to {m['shift1.5'][0]:.2f}, a shift of 3~mm to {m['shift3'][0]:.2f}, and a shift of 6~mm to {m['shift6'][0]:.2f}. Mirroring gave {m['mirror'][0]:.2f}, close to the 0.05 expected for two unrelated sets that each fill 5\\% of the region. High agreement therefore requires the same vessels at the same place.")
open(f"{R}/manuscript/fptext.tex", "w").write(t); print(len(D), t)

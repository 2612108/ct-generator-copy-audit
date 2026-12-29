"""Fig. 4: positive control, indices by training dose. argv: [json] [pc_run log] [output stem]."""
import sys, json, re, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
R = "/data/huong5_maisi"; a = sys.argv[1:] + [None] * 3; J = a[0] or f"{R}/results/positive_control_A2.json"; LOG = a[1] or f"{R}/logs/pc_run.out"; out = a[2] or f"{R}/figures/Fig4"
rows = json.load(open(J))["rows"]; doses = sorted({x["dose"] for x in rows}); X = {d: i for i, d in enumerate(doses)}
rt = [float(l.split()[-1]) for l in re.split(r"[\r\n]+", open(LOG, errors="replace").read()) if l.startswith("LATENT")]
G = [("trained", "Trained (n = 20)", "#0f7a5a", "o", "-"), ("heldout", "Held-out (n = 20)", "#c2410c", "s", "--")]
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45))
for A, (k, yl, t) in zip(ax, [("S", "Direct overlap S", "(a)"), ("gg", "Between-seed overlap B", "(b)"), ("mi", "Seed-referenced index MI", "(c)")]):
    for g, n, c, mk, ls in G:
        ids = sorted({x["id"] for x in rows if x["group"] == g}); V = np.array([[next(x[k] for x in rows if x["id"] == p and x["dose"] == d) for d in doses] for p in ids])
        for v in V: A.plot(range(len(doses)), v, color=c, lw=.5, alpha=.35, ls=ls)
        A.plot(range(len(doses)), np.median(V, 0), color=c, lw=2, marker=mk, ms=4.5, ls=ls, mec="white", mew=.6)
    if k == "S":
        A.axhline(.15, color="#1f2933", ls="--", lw=.8); A.text(.03, .15, "0.15", va="bottom", fontsize=8)
        if rt: A.axhspan(min(rt), max(rt), color="#9aa5b1", alpha=.3, lw=0); A.text(.03, min(rt), "autoencoder alone", va="top", fontsize=8, color="#52606d")
    if k == "mi": A.axhline(0, color="#1f2933", ls=":", lw=.8)
    A.set_xticks(range(len(doses)), [str(d) for d in doses]); A.set_xlabel("Training steps per patient"); A.set_ylabel(yl); A.set_title(t, loc="left", fontsize=8)
    for s in ("top", "right"): A.spines[s].set_visible(False)
ax[2].legend(handles=[Line2D([], [], color=c, lw=2, marker=mk, ms=4.5, ls=ls, mec="white", label=n) for g, n, c, mk, ls in G], frameon=False, loc="lower left", fontsize=8)
fig.tight_layout(pad=.5, w_pad=1.2); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)

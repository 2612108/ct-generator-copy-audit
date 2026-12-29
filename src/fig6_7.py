"""Fig. 6: examples of the pairs shown to the physicians (fixed rule: first patient of each source list). Fig. 7: direct overlap vs mean rating (drawing only, locked codes)."""
import json, glob, numpy as np, nibabel as nib, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "pdf.fonttype": 42})
R = "/data/huong5_maisi"; key = json.load(open(f"{R}/reader/a3/key.json")); od = json.load(open(f"{R}/reader/a3/order.json")); D = {}
for w in ("BS1", "BS2"):
    d = open(f"{R}/out/rd_codes/{w}.txt").read().strip().split("|")[2]; f = np.zeros(100, int)
    for (k, r), v in zip(od[w], map(int, d)):
        if not r: f[k] = v
    D[w] = f
C = {"named": "#2a78d6", "outside": "#6b7682", "trained": "#0f7a5a", "held": "#c2410c"}
sel = [(20, "Named patient, released model", C["named"]), (60, "Trained patient, 800 steps", C["trained"]), (80, "Held-out patient, 800 steps", C["held"])]
fig = plt.figure(figsize=(7.1, 3.2)); cw = .157; x0 = .035; info = []
for i, (k, ttl, c) in enumerate(sel):
    p, n = key[k]["id"], key[k]["slabs"]; im = np.asarray(Image.open(f"{R}/reader/a3/img/p{k:03d}.webp").convert("L")); assert im.shape == (720, 360 * n), (im.shape, n)
    m = nib.load(f"{R}/out/masks/{p}.nii.gz"); z = m.header.get_zooms()[:3]; L = np.isin(np.asarray(m.dataobj), range(28, 33)); e = [np.ptp(np.nonzero(L.any(tuple(j for j in range(3) if j != q)))[0]) * z[q] for q in (0, 2)]
    pxmm = min(360 / e[0], 360 / e[1]); info.append((p, n, round(pxmm, 3))); X = x0 + i * (2 * cw + .008)
    for r in (0, 1):
        for j, s in enumerate((round(n * .35), round(n * .6))):
            A = fig.add_axes([X + j * cw, .47 - r * .405, cw - .003, .395]); t = im[r * 360:(r + 1) * 360, s * 360:(s + 1) * 360]; A.imshow(t, cmap="gray", vmin=0, vmax=255); A.set_xticks([]); A.set_yticks([]); [q.set_visible(False) for q in A.spines.values()]; A.set_facecolor("black")
            if r == 1 and j == 1: A.plot([350 - 50 * pxmm, 350], [348, 348], color="white", lw=2, solid_capstyle="butt")
    fig.text(X + cw, .945, ttl, ha="center", weight="bold", color=c); fig.text(X + cw, .888, f"S = {key[k]['S0']:.2f}; ratings {D['BS1'][k]} and {D['BS2'][k]}", ha="center")
for y, s in ((.667, "Real CT"), (.262, "Synthetic CT")): fig.text(.018, y, s, rotation=90, va="center", ha="center")
fig.savefig(f"{R}/figures/Fig6.pdf", dpi=400); fig.savefig(f"{R}/figures/Fig6.png", dpi=300); print(info)
cls = np.array([k["cls"] for k in key]); S = np.array([k["S0"] for k in key]); M = (D["BS1"] + D["BS2"]) / 2; rng = np.random.default_rng(0)
fig, (A, B) = plt.subplots(1, 2, figsize=(5.4, 3.0), sharey=True, gridspec_kw=dict(width_ratios=[2.2, 1]))
for c, n, col, mk, fc in (("R1", "Named, highest S", C["named"], "o", 1), ("R2", "Named, random", C["named"], "o", 0), ("R3", "Outside, random", C["outside"], "^", 1), ("H", "Held-out, 800 steps", C["held"], "s", 1), ("P", "Trained, 800 steps", C["trained"], "D", 1)):
    q = cls == c; y = M[q] + rng.uniform(-.13, .13, q.sum())
    for Z in (A, B): Z.scatter(S[q], y, s=26, marker=mk, facecolor=col if fc else "white", edgecolor="white" if fc else col, lw=.6 if fc else 1.2, label=n)
A.axvline(.15, color="#1f2933", ls="--", lw=.8); A.text(.148, 1.0, "S = 0.15", va="center", ha="right"); A.set_xlim(.06, .16); B.set_xlim(.56, .84); A.set_ylim(.7, 5.4); A.set_yticks(range(1, 6)); A.set_ylabel("Mean rating of the two physicians")
[Z.spines[s].set_visible(False) for Z in (A, B) for s in ("top", "right")]; B.spines["left"].set_visible(False); B.tick_params(left=False)
q = dict(marker=[(-.5, -1), (.5, 1)], ms=8, ls="none", color="k", mew=1, clip_on=False); A.plot([1], [0], transform=A.transAxes, **q); B.plot([0], [0], transform=B.transAxes, **q)
B.legend(frameon=False, loc="center", bbox_to_anchor=(.45, .42), handletextpad=.2); fig.supxlabel("Direct overlap S of the displayed scan", fontsize=8.5); fig.tight_layout(pad=.4, w_pad=.8)
fig.savefig(f"{R}/figures/Fig7.pdf"); fig.savefig(f"{R}/figures/Fig7.png", dpi=300)

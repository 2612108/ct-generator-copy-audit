"""Fig. 1 study design, in colour (user, 23/12); black-and-white version: fig1_bw.py. Real CT, its mask and real fingerprint of LIDC-IDRI-0024; synthetic slice = feasibility output."""
import sys, glob, numpy as np, nibabel as nib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
R = "/data/huong5_maisi"; P = "LIDC-IDRI-0024"; W, Ht = 181, 118; INK, MUT = "#1f2933", "#52606d"
ld = lambda p: np.asarray(nib.load(p).dataobj)
ct, mk, gn = ld(f"{R}/out/real_grid/{P}.nii.gz"), ld(f"{R}/out/masks/{P}.nii.gz"), ld(f"{R}/out/feasibility/{P}_0_s0_image.nii.gz")
k = int(np.argmax(np.isin(mk, range(28, 33)).sum((0, 1)))); ax_ = lambda a: np.rot90(a[..., k]); wn = lambda a: np.clip((ax_(a).astype(float) + 1000) / 1400, 0, 1)
z = np.load(f"{R}/out/fp/{P}_real.npz"); sh = tuple(z["hi"] - z["lo"]); n0 = int(np.prod(sh)); b = np.unpackbits(z["b"])[:n0].reshape(sh)
lab = ax_(mk).astype(int); g_ = np.ones(lab.shape + (3,)); lv = {28: '#2a78d6', 29: '#86b6ef', 30: '#1a8a5f', 31: '#7cc7a6', 32: '#eda100', 57: '#c23b6a', 132: '#c23b6a', 200: '#e3e8ee'}
from matplotlib.colors import to_rgb
COL = {1: '#2a78d6', 2: '#b8610a', 3: '#1a8a5f', 4: '#6b4fc4', 5: '#c23b6a', 6: '#33617d'}; tint = lambda c, a=.07: tuple(1 - a * (1 - v) for v in to_rgb(c))
rng = np.random.default_rng(3)
for l in np.unique(lab):
    if l: g_[lab == l] = to_rgb(lv[l]) if l in lv else .45 + .3 * rng.random(3)
K = "black"; PW, PH, GX, GY = 53, 52, 10, 12; X0 = 1
fig = plt.figure(figsize=(W / 25.4, Ht / 25.4)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, Ht); bg.axis("off")
def t(x, y, s, **q):
    for a, v in dict(color=K, va="center", ha="center", fontsize=8.7, zorder=6, linespacing=1.35).items(): q.setdefault(a, v)
    return bg.text(x, y, s, **q)
line = lambda xs, ys, lw=.35: bg.plot(xs, ys, color=K, lw=lw, zorder=5, solid_capstyle="butt")
def img(a, x, y, w, h, c=K):
    A = fig.add_axes([x / W, y / Ht, w / W, h / Ht]); A.imshow(a, cmap="gray", vmin=0, vmax=1, aspect="auto"); A.set_xticks([]); A.set_yticks([]); [q.set(color=c, lw=.9) for q in A.spines.values()]
def arr(p, q, lw=2): bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=5,head_width=3", mutation_scale=1.25 if lw == 2 else .8, color=K, lw=lw, shrinkA=0, shrinkB=0, zorder=7))
cols = [X0 + i * (PW + GX) for i in range(3)]; yT, yB = 1 + PH + GY, 1
pos = {1: (cols[0], yT), 2: (cols[1], yT), 3: (cols[2], yT), 4: (cols[2], yB), 5: (cols[1], yB), 6: (cols[0], yB)}
ttl = {1: "Patient groups", 2: "Anatomy mask", 3: "Released generator", 4: "Vessel fingerprint", 5: "Two indices", 6: "Comparisons"}
for n, (x, y) in pos.items():
    bg.add_patch(FancyBboxPatch((x, y), PW, PH, boxstyle="round,pad=0,rounding_size=2.2", fc="white", ec=COL[n], lw=1.3, zorder=3)); bg.add_patch(Circle((x + 5.2, y + PH - 5.4), 2.9, fc=COL[n], ec="none", zorder=6))
    t(x + 5.2, y + PH - 5.55, str(n), color="white", weight="bold", fontsize=10); t(x + 10, y + PH - 5.5, ttl[n], ha="left", weight="bold", fontsize=10, color=COL[n]); bg.plot([x, x + PW], [y + PH - 10.5] * 2, color=COL[n], lw=.9, zorder=5)
ym, yn, g = yT + PH / 2, yB + PH / 2, 1.1
arr((cols[0] + PW + g, ym), (cols[1] - g, ym)); arr((cols[1] + PW + g, ym), (cols[2] - g, ym)); arr((cols[2] + PW / 2, yT - g), (cols[2] + PW / 2, yB + PH + g))
arr((cols[2] - g, yn), (cols[1] + PW + g, yn)); arr((cols[1] - g, yn), (cols[0] + PW + g, yn))
x, y = pos[1]
for i, (a, n, d) in enumerate([("Named", "135", "LIDC, listed in model files"), ("Unnamed", "270", "LIDC, status unknown"), ("Outside", "211", "Navarra, released later")]):
    yy = y + 35.5 - i * 13.5; bg.add_patch(Circle((x + 5, yy), 1.3, fc=["#2a78d6", "#eda100", "#8a94a0"][i], ec="none", zorder=6)); t(x + 8, yy, a, ha="left", weight="bold", fontsize=9.5); t(x + PW - 4, yy, n, ha="right", weight="bold", fontsize=9.5); t(x + 8, yy - 5, d, ha="left", fontsize=8.4)
    if i < 2: line([x + 4, x + PW - 4], [yy - 9.2] * 2)
x, y = pos[2]; img(wn(ct), x + 3, y + 16, 20, 22, COL[2]); img(g_, x + 30, y + 16, 20, 22, COL[2]); arr((x + 24, y + 27), (x + 29, y + 27), 1.2); t(x + 13, y + 12.3, "real CT"); t(x + 40, y + 12.3, "mask"); t(x + PW / 2, y + 5, "same steps for all patients")
x, y = pos[3]
for i in (2, 1, 0): img(wn(gn), x + 4 + i * 2.6, y + 14 + i * 2, 19, 20, '#7cd0ad')
t(x + 40.5, y + 28, "weights\nunchanged", weight="bold"); t(x + 40.5, y + 17.5, "3 random\nseeds"); t(x + PW / 2, y + 6, "1848 synthetic volumes", weight="bold")
x, y = pos[4]; vs = np.ones(np.rot90(b.max(2)).shape + (3,)); vs[np.rot90(b.max(2))> 0] = to_rgb(COL[4]); img(vs, x + 3, y + 12, 23, 26, COL[4]); t(x + 39.5, y + 30.5, "vessels inside\nthe lungs", weight="bold"); t(x + 39.5, y + 18.5, "structures\ndrawn in the\nmask removed"); t(x + PW / 2, y + 5.5, "real CT shown as projection")
x, y = pos[5]; c = x + PW / 2; q = np.load(f"{R}/out/fp/{P}_gen_s0.npz"); bg_ = np.unpackbits(q["b"])[:n0].reshape(sh); j = sh[1] // 2 - 6
A_, B_ = (np.rot90(v[:, j:j + 6].max(1)) > 0 for v in (b, bg_)); ov = np.full(A_.shape + (3,), .08); ov[A_] = to_rgb("#4a9bff"); ov[B_] = to_rgb("#ff9d2e"); ov[A_ & B_] = 1
img(ov, x + 3, y + 19, 21, 19, COL[5]); t(x + 38.5, y + 35, "Direct\noverlap S", weight="bold", fontsize=9.5); t(x + 38.5, y + 27, "real CT", color="#1f62b5", weight="bold"); t(x + 38.5, y + 22.5, "synthetic CT", color="#b8610a", weight="bold"); line([x + 4, x + PW - 4], [y + 16] * 2)
t(c, y + 12, "Seed-referenced index MI", weight="bold", fontsize=9.5); t(c, y + 5.5, "S minus overlap between seeds")
x, y = pos[6]; c = x + PW / 2; t(c, y + 35.5, "Main audit", weight="bold", fontsize=9.5); t(c, y + 28.5, "named vs unnamed, AUC"); line([x + 4, x + PW - 4], [y + 23.5] * 2)
t(c, y + 18.5, "Positive control", weight="bold", fontsize=9.5); t(c, y + 9, "steps 3 to 6 repeated after\ntraining on 20 known patients,\n20 others held out")
plt.savefig(f"{R}/figures/Fig1.pdf"); plt.savefig(f"{R}/figures/Fig1.png", dpi=300)

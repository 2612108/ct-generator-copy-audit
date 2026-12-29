"""System architecture figure of bài 27: (a) MAISI generator and the positive-control training path, (b) the audit branch. Sizes are read from the released configuration; U-Net skip connections are not drawn."""
import glob, numpy as np, nibabel as nib, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon; from matplotlib.colors import to_rgb
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
R = "/data/huong5_maisi"; P = "LIDC-IDRI-0024"; W, Ht = 181, 134; K = "#1f2933"; U, C, A, T, F, Z = "#2a78d6", "#1a8a5f", "#6b4fc4", "#d1600a", "#c23b6a", "#8a94a0"; tint = lambda c, a=.16: tuple(1 - a * (1 - v) for v in to_rgb(c))
fig = plt.figure(figsize=(W / 25.4, Ht / 25.4)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, Ht); bg.axis("off")
def t(x, y, s, **q):
    for a, v in dict(color=K, va="center", ha="center", fontsize=8, zorder=8, linespacing=1.25).items(): q.setdefault(a, v)
    return bg.text(x, y, s, **q)
def box(x, y, w, h, c, s="", ls="-", **q): bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=tint(c), ec=c, lw=1.1, ls=ls, zorder=4)); s and t(x + w / 2, y + h / 2, s, **q)
def arr(p, q, c=K, ls="-", lw=1.4): bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=4,head_width=2.4", mutation_scale=1.1, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=7))
def img(a, x, y, w, h, c=K, **q): ax = fig.add_axes([x / W, y / Ht, w / W, h / Ht]); ax.imshow(a, aspect="auto", **q); ax.set_xticks([]); ax.set_yticks([]); [s.set(color=c, lw=1) for s in ax.spines.values()]
def cube(x, y, w, h, c, d=2.2):
    bg.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], fc=tint(c, .35), ec=c, lw=.9, zorder=4)); bg.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], fc=tint(c, .55), ec=c, lw=.9, zorder=4)); bg.add_patch(Rectangle((x, y), w, h, fc=tint(c), ec=c, lw=.9, zorder=5))
ld = lambda p: np.asarray(nib.load(p).dataobj); ct, mk, gn = ld(f"{R}/out/real_grid/{P}.nii.gz"), ld(f"{R}/out/masks/{P}.nii.gz"), ld(f"{R}/out/gen_keep/{P}_s0_image.nii.gz"); k = int(np.argmax(np.isin(mk, range(28, 33)).sum((0, 1)))); wn = lambda a: np.clip((np.rot90(a[..., k]).astype(float) + 1000) / 1400, 0, 1); g = dict(cmap="gray", vmin=0, vmax=1)
lab = np.rot90(mk[..., k]).astype(int); pal = {28: "#2a78d6", 29: "#86b6ef", 30: "#1a8a5f", 31: "#7cc7a6", 32: "#eda100", 57: "#c23b6a", 132: "#c23b6a", 200: "#e3e8ee"}; rgb = np.ones(lab.shape + (3,)); rng = np.random.default_rng(3)
for l in np.unique(lab):
    if l: rgb[lab == l] = to_rgb(pal[l]) if l in pal else .45 + .3 * rng.random(3)
# ---------------- (a)
bg.add_patch(FancyBboxPatch((1, 63), W - 2, 70, boxstyle="round,pad=0,rounding_size=2", fc="white", ec="#aab4be", lw=.9)); t(4, 129.3, "(a) Generator and positive-control training", ha="left", weight="bold", fontsize=9.5)
yb = 101; xs = [38, 46, 53, 59]; hs = [21, 16, 11, 7]; ch = [64, 128, 256, 512]
def bars(x0, y, hh, c, lb=True):
    for x, h, n in zip(x0, hh, ch if len(x0) == 4 and lb is True else lb or [""] * 9): bg.add_patch(Rectangle((x, y + (21 - h) / 2), 4.2, h, fc=tint(c, .3), ec=c, lw=1, zorder=5)); n and t(x + 2.1, y - 2.2, str(n), fontsize=7.5)
cube(6, yb + 4, 13, 13, Z); t(13.5, yb + 10.5, "noise\n$z_1$", fontsize=8.5); t(14, yb - 1.8, "4×128×128×32")
bars(xs, yb, hs, U, [""] * 4); xu = [66, 72, 79, 87]; bars(xu, yb, hs[::-1], U, [""] * 4); t(65, yb + 23.7, "Diffusion U-Net, 180.5 M", weight="bold", color=U, fontsize=8.5); arr((22.5, yb + 10.5), (37, yb + 10.5)); t(29.7, yb + 14, "30 Euler\nsteps", fontsize=8)
arr((92.2, yb + 10.5), (103, yb + 10.5)); cube(104, yb + 4, 12, 13, Z); t(110, yb + 10.5, "latent\n$z_0$", fontsize=8.5); t(111, yb - 1.8, "4×128×128×32")
arr((119, yb + 10.5), (125.5, yb + 10.5)); bg.add_patch(Polygon([(126, yb + 5.5), (126, yb + 15.5), (143, yb + 21), (143, yb)], fc=tint(A, .2), ec=A, lw=1.1, zorder=4)); t(135, yb + 10.5, "decoder", fontsize=8.5); t(135, yb + 23.7, "Autoencoder, 20.9 M", weight="bold", color=A, fontsize=8.5); arr((143.6, yb + 10.5), (152, yb + 10.5)); img(wn(gn), 153, yb, 24, 21, A, **g); t(165, yb + 23.7, "synthetic CT", weight="bold"); t(165, yb - 1.8, "512×512×128")
yc = 70; img(rgb, 5, yc, 22, 21, C); t(16, yc - 2.5, "mask 8×512×512×128"); arr((27.6, yc + 10.5), (37, yc + 10.5)); bars(xs, yc, hs, C); t(66, yc + 12.8, "ControlNet\n72.0 M", weight="bold", color=C, ha="left", fontsize=8.5); t(66, yc + 4.5, "channels\nper level", ha="left", fontsize=7.5); t(50, yc - 5.2, "", fontsize=7.5)
for x, h in zip(xs, hs): arr((x + 2.1, yc + 10.5 + h / 2 + .4), (x + 2.1, yb + 10.5 - h / 2 - .4), C, lw=1)
bg.add_patch(FancyBboxPatch((87, 66), 91.5, 29.3, boxstyle="round,pad=0,rounding_size=1.5", fc="none", ec=T, lw=1.1, ls=(0, (4, 2)), zorder=3)); t(132, 92.6, "Used only to train the positive control", weight="bold", color=T, fontsize=8.5)
img(wn(ct), 154, yc, 22, 17.5, T, **g); t(165, yc - 2, "real CT"); arr((153.4, yc + 8.7), (146.5, yc + 8.7), T); bg.add_patch(Polygon([(129, yc + 4), (129, yc + 13.5), (146, yc + 17.5), (146, yc)], fc=tint(A, .2), ec=A, lw=1.1, zorder=4)); t(138, yc + 8.7, "encoder", fontsize=8.5); arr((128.4, yc + 8.7), (121.5, yc + 8.7), T); box(90, yc + 1, 31, 15.5, T, "L1 loss between\npredicted velocity\nand $z_0 − ε$"); arr((97.5, yb + 9.6), (97.5, yc + 17), T, ls=(0, (3, 1.6)))
# ---------------- (b)
bg.add_patch(FancyBboxPatch((1, 1), W - 2, 59.5, boxstyle="round,pad=0,rounding_size=2", fc="white", ec="#aab4be", lw=.9)); t(4, 56.8, "(b) Audit: vessel fingerprint and indices", ha="left", weight="bold", fontsize=9.5)
def full(p):
    z = np.load(p); sh = tuple(z["hi"] - z["lo"]); n = int(np.prod(sh)); return z["v"].astype(float), np.unpackbits(z["b"])[:n].reshape(sh) > 0, np.unpackbits(z["region"])[:n].reshape(sh) > 0
vr, br, reg = full(f"{R}/out/fp/{P}_real.npz"); vg, bgn, _ = full(f"{R}/out/fp/{P}_gen_s0.npz"); j = br.shape[1] // 2 - 8; cor = lambda a: np.rot90(a[:, j:j + 8].max(1))
yr, ys, h = 35, 9.5, 17.5
for y, a, vv, bb, c, s in ((yr, ct, vr, br, U, "real CT"), (ys, gn, vg, bgn, T, "synthetic CT\n(3 seeds)")):
    img(wn(a), 5, y, 20, h, c, **g); t(15, y - 2.2 if "\n" not in s else y - 4, s, fontsize=8); arr((25.6, y + h / 2), (31.5, y + h / 2)); arr((56.6, y + h / 2), (62.4, y + h / 2)); v = cor(vv); img(v, 63, y, 19, h, c, cmap="gray", vmin=0, vmax=np.quantile(v, .99)); arr((82.6, y + h / 2), (88.4, y + h / 2)); arr((113.6, y + h / 2), (119.4, y + h / 2)); q = np.full(cor(bb).shape + (3,), .07); q[cor(bb)] = to_rgb("#4a9bff" if c == U else "#ff9d2e"); img(q, 120, y, 19, h, c)
box(32, ys, 24.5, yr + h - ys, F, "Resample to\n1.5 mm, clip HU\n\nRegion from\nthe mask: lobes\neroded 3 mm,\nno airway\nor trachea\n\nFrangi filter,\n4 scales, 1–3 mm", fontsize=7.8); t(72.5, 31, "vesselness", fontsize=8); box(89, ys, 24.5, yr + h - ys, F, "Threshold\n\nkeep the 5% of\nregion voxels\nwith the highest\nvesselness\n\nsame fraction\nfor every scan"); t(129.5, 31, "fingerprints", fontsize=8)
arr((139.6, yr + h / 2), (145.4, yr + h / 2)); arr((139.6, ys + h / 2), (145.4, ys + h / 2)); box(146, ys, 32, yr + h - ys, A); t(162, 48.5, "Dice overlaps", weight="bold", color=A, fontsize=8.8); t(162, 41.5, "$S$: synthetic vs real\n$B$: seed vs seed"); t(162, 33.5, "MI = $S$ − $B$", weight="bold"); bg.plot([149, 175], [29, 29], color=A, lw=.8, zorder=6); t(162, 24.8, "Group comparison", weight="bold", color=A, fontsize=8.8); t(162, 16.8, "AUC with 95% CI,\nbootstrap over\npatients")
fig.savefig(f"{R}/figures/FigArch.pdf"); fig.savefig(f"{R}/figures/FigArch.png", dpi=300)

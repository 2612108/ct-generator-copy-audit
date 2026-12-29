"""Fig. 3 from results/primary_A1.json (or a test file given as argv[1], output argv[2])."""
import sys, json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob("/home/smart/.fonts/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42})
R = "/data/huong5_maisi"; src = sys.argv[1] if len(sys.argv) > 1 else f"{R}/results/primary_A1.json"; out = sys.argv[2] if len(sys.argv) > 2 else f"{R}/figures/Fig3"
D = json.load(open(src)); r = D["results"]; rows = [x for x in D["rows"] if not x.get("missing")]
fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 3.9), height_ratios=[1.5, 1]); G = [("M", "Named", "#2a78d6", "o"), ("U", "Unnamed", "#e0a030", "s"), ("N", "Outside", "#9aa5b1", "^")]; rng = np.random.default_rng(0)
for i, (g, n, c, m) in enumerate(G):
    v = np.array([x["mi"] for x in rows if x["group"] == g]); a.scatter(i + rng.uniform(-.28, .28, len(v)), v, s=6, marker=m, color=c, alpha=.65, lw=0)
    a.boxplot(v, positions=[i], widths=.3, showfliers=False, medianprops=dict(color="#1f2933", lw=1.4), boxprops=dict(color="#1f2933"), whiskerprops=dict(color="#1f2933"), capprops=dict(color="#1f2933"))
a.axhline(r["N_mi_p99"], color="#1f2933", ls="--", lw=.8); a.set_ylim(top=.017); a.annotate("99th percentile of outside", (2.4, r["N_mi_p99"]), (2.45, .011), ha="right", fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6, color="#1f2933")); a.set_xticks(range(3), [g[1] for g in G]); a.set_ylabel("Memorization index"); a.set_title("(a)", loc="left", fontsize=8)
for i, (k, l) in enumerate([("MvsU", "Named vs unnamed\n(primary)"), ("MvsN", "Named vs outside"), ("UvsN", "Unnamed vs outside")]):
    q = r[f"auc_mi_{k}"]; lo, hi = q["ci95"]; y = 2 - i; b.plot([lo, hi], [y, y], color="#1f2933", lw=1.4); b.plot(q["auc"], y, "D" if i == 0 else "o", color="#2a78d6" if i == 0 else "#52606d", ms=5); b.text(hi + .02, y, f"{q['auc']:.3f}", va="center")
b.axvline(.5, color="#1f2933", ls=":", lw=.8); b.set_yticks([2, 1, 0], ["Named vs unnamed\n(primary)", "Named vs outside", "Unnamed vs outside"]); b.set_ylim(-.5, 2.5); b.set_xlim(.47, .88); b.set_xlabel("AUC (95% CI)"); b.set_title("(b)", loc="left", fontsize=8)
for x in (a, b):
    for s in ("top", "right"): x.spines[s].set_visible(False)
fig.tight_layout(pad=.5); fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)

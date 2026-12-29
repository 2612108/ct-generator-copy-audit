"""Is the generated volume aligned with the mask / real grid? (a) sliding-window starts, (b) main-run images vs lung mask, (c) round trip."""
from pc_lib import *
import json, glob
from monai.data.utils import dense_patch_slices
from monai.inferers.utils import _get_scan_interval
from scipy import ndimage
for nm, size, roi, ov in (("encode-new", (512,512,128), (192,192,128), 0.33), ("encode-old", (512,512,128), (192,192,128), .4), ("decode-main", (128,128,48), (48,48,48), S.autoencoder_sliding_window_infer_overlap)):
    iv = _get_scan_interval(size, roi, 3, (ov,)*3); print(nm, "overlap", ov, "interval", iv, "x starts", sorted({s[0].start for s in dense_patch_slices(size, roi, iv)}))
def subshift(ref, mov, r=4):
    """displacement of mov relative to ref in voxels, per axis (corr peak with parabola)"""
    o = []; w = tuple(slice(n//5, n-n//5) for n in ref.shape); a = ref[w].ravel()[::5]
    for ax in range(3):
        c = [np.corrcoef(a, np.roll(mov, -s, ax)[w].ravel()[::5])[0, 1] for s in range(-r, r+1)]; k = int(np.argmax(c)); d = 0.
        if 0 < k < 2*r: d = .5*(c[k-1]-c[k+1])/(c[k-1]-2*c[k]+c[k+1])
        o.append(round(k-r+d, 2))
    return o
for f in sorted(glob.glob(f"{R}/out/gen_keep/*.nii.gz"))[:0]:
    pid = os.path.basename(f).split("_s0")[0]; g = nib.load(f); m = nib.load(paths(pid)[1]); G = np.asarray(g.dataobj, dtype=np.float32); L = np.isin(np.asarray(m.dataobj), [28,29,30,31,32])
    A = np.asarray(nib.load(paths(pid)[0]).dataobj, dtype=np.float32); lo = ndimage.binary_fill_holes(G < -500); print(pid, "aff same", np.allclose(np.abs(g.affine), np.abs(m.affine), atol=1e-2), "gen(low HU) vs lobes", subshift(L.astype(np.float32), (G < -500).astype(np.float32)), "real vs lobes", subshift(L.astype(np.float32), (A < -500).astype(np.float32)), "gen vs real", subshift(np.clip(A,-1000,200), np.clip(G,-1000,200)), flush=True)
coh = json.load(open(f"{R}/results/cohort.json"))["cohort"]
for p in [x["id"] for x in coh if x.get("reader_subset")][:4]:
    r, m = paths(p); a = np.clip(np.asarray(nib.load(r).dataobj, dtype=np.float32), -1000, 1000); y = decode(encode(r)); L = np.isin(np.asarray(nib.load(m).dataobj), [28,29,30,31,32]); F, Q = fp_arr(y, m), fp_arr(a, m)
    print("ROUNDTRIP", p, "shift", subshift(a, y), "lung MAE", round(float(np.abs(a-y)[L].mean()), 1), "dice", round(dice(F[1], Q[1]), 3), "pear", round(pear(F[0], Q[0], Q[2]), 3), flush=True)

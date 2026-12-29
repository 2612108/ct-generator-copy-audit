"""Build a MAISI-style conditioning mask from a VISTA3D label map + the CT (same grid), matching the
label content of NVIDIA's shipped LIDC masks: VISTA3D labels 1-107 (minus VISTA super-classes 2,16,18,20,21),
airway 132 from the CT, every other body voxel = 200, outside body = 0."""
import sys, numpy as np, nibabel as nib
from scipy import ndimage
KEEP = [l for l in range(1, 108) if l not in (2, 16, 18, 20, 21)]
LOBES = [28, 29, 30, 31, 32]

def body_mask(ct):
    b = ct > -500
    lab, n = ndimage.label(b)
    if n == 0: return b
    b = lab == (np.argmax(ndimage.sum(b, lab, range(1, n + 1))) + 1)
    for z in range(b.shape[2]): b[:, :, z] = ndimage.binary_fill_holes(b[:, :, z])
    return b

def airway(ct, vis, zooms, thresholds=(-975, -950, -925, -900, -875, -850, -825, -800), min_ml=5, max_ml=40):
    """Grow from the VISTA3D trachea through air-like voxels that are unlabeled or lung lobes; take the
    loosest threshold whose volume stays <= max_ml (stop early once >= min_ml is reached and the next step leaks)."""
    trachea = vis == 57
    if trachea.sum() == 0: return np.zeros_like(trachea)
    allowed = np.isin(vis, [0, 57] + LOBES)
    vox_ml = np.prod(zooms) / 1000; best = np.zeros_like(trachea)
    for t in thresholds:
        cand = (ct < t) & allowed
        lab, _ = ndimage.label(cand)
        ids = np.unique(lab[trachea & cand]); ids = ids[ids > 0]
        aw = np.isin(lab, ids) & ~trachea
        if aw.sum() * vox_ml > max_ml: break
        best = aw
    st = np.zeros((3, 3, 1), bool); st[1, :, 0] = st[:, 1, 0] = True
    return ndimage.binary_dilation(best, st) & ~trachea & np.isin(vis, [0] + LOBES)

def build(ct_path, vista_path, out_path):
    ci = nib.load(ct_path); ct = np.asarray(ci.dataobj).astype(np.float32)
    vis = np.asarray(nib.load(vista_path).dataobj).astype(np.int16)
    out = np.where(np.isin(vis, KEEP), vis, 0).astype(np.uint8)
    body = body_mask(ct) | (out > 0)
    aw = airway(ct, vis, ci.header.get_zooms()[:3])
    out[aw] = 132
    out[(out == 0) & body] = 200
    out[~body] = 0
    nib.save(nib.Nifti1Image(out, ci.affine), out_path)
    return out

if __name__ == "__main__":
    build(*sys.argv[1:4])

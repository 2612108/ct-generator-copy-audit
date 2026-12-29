"""Write a LIDC patient's CT on the 512x512x128 MAISI grid, RAS, same affine convention as the shipped masks (origin centred in x,y)."""
import sys, numpy as np, nibabel as nib, SimpleITK as sitk
sys.path.insert(0, "/data/huong5_maisi/src")
from lidc_io import read_ct, to_grid
def write(pid, out, dims=(512, 512, 128)):
    g = to_grid(read_ct(pid), dims)
    a = sitk.GetArrayFromImage(g).transpose(2, 1, 0)[::-1, ::-1, :]  # LPS -> RAS
    sp = np.array(g.GetSpacing()); org = np.array(g.GetOrigin())
    aff = np.diag([sp[0], sp[1], sp[2], 1.0])
    aff[:3, 3] = [-dims[0] * sp[0] / 2, -dims[1] * sp[1] / 2, org[2]]
    nib.save(nib.Nifti1Image(np.clip(a, -1024, 3071).astype(np.int16), aff), out)
if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2])

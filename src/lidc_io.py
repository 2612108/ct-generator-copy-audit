"""Read the main CT series of a LIDC patient and put it on a MAISI mask grid (same field of view, voxel counts of the mask)."""
import os, glob, numpy as np, SimpleITK as sitk
ROOT = "/data/lung_shared/lidc_idri"
def ct_series(pid):
    best = None
    r = sitk.ImageSeriesReader()
    for d in sorted(glob.glob(f"{ROOT}/{pid}/*/*")):
        for sid in r.GetGDCMSeriesIDs(d) or []:
            files = r.GetGDCMSeriesFileNames(d, sid)
            f0 = sitk.ReadImage(files[0])
            mod = f0.GetMetaData("0008|0060").strip() if f0.HasMetaDataKey("0008|0060") else ""
            if mod == "CT" and (best is None or len(files) > len(best)):
                best = files
    return best
def read_ct(pid):
    r = sitk.ImageSeriesReader(); r.SetFileNames(ct_series(pid)); return r.Execute()
def to_grid(img, dims, interp=sitk.sitkLinear, default=-1000):
    """Resample img (any orientation) to an RAS-like axis-aligned grid with `dims` voxels covering img's physical extent."""
    img = sitk.DICOMOrient(img, "LPS")
    size, sp, org = np.array(img.GetSize()), np.array(img.GetSpacing()), np.array(img.GetOrigin())
    nsp = size * sp / np.array(dims)
    nor = org - sp / 2 + nsp / 2
    return sitk.Resample(img, [int(x) for x in dims], sitk.Transform(), interp, nor.tolist(), nsp.tolist(), img.GetDirection(), default, img.GetPixelID())

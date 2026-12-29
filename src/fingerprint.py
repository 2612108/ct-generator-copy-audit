"""Vessel fingerprint (amendment A-1). All inputs are RAS NIfTI on the same voxel grid.
region  = lung lobes (28-32) eroded 3 mm, minus labels 57,119,132,23 dilated 2 mm
image   -> 1.5 mm isotropic, HU clipped to [-1000, 200]
vessel  = multiscale Frangi vesselness for bright tubes, sigma = 1, 1.5, 2, 3 mm
binary  = top 5 % of vesselness voxels inside the region"""
import numpy as np, nibabel as nib, torch, torch.nn.functional as F
from scipy import ndimage
ISO = 1.5; SIGMAS = (1.0, 1.5, 2.0, 3.0); TOP = 0.05
LOBES = [28, 29, 30, 31, 32]; EXCL = [57, 119, 132, 23]
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def _resample(a, zooms, mode):
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None].to(DEV)
    size = [max(1, int(round(n * z / ISO))) for n, z in zip(a.shape, zooms)]
    if mode == "nearest":
        return F.interpolate(t, size=size, mode="nearest")[0, 0]
    return F.interpolate(t, size=size, mode="trilinear", align_corners=False)[0, 0]

def region_from_labels(lab_iso):
    lab = lab_iso.cpu().numpy().astype(np.int16)
    lung = np.isin(lab, LOBES)
    er = int(round(3 / ISO)); di = int(round(2 / ISO))
    ball = lambda r: ndimage.generate_binary_structure(3, 1) if r <= 1 else ndimage.iterate_structure(ndimage.generate_binary_structure(3, 1), r)
    lung = ndimage.binary_erosion(lung, ball(er))
    ex = ndimage.binary_dilation(np.isin(lab, EXCL), ball(di))
    return torch.from_numpy(lung & ~ex).to(DEV)

def _gauss1d(sig_vox):
    r = int(np.ceil(3 * sig_vox)); x = torch.arange(-r, r + 1, dtype=torch.float32, device=DEV)
    g = torch.exp(-x ** 2 / (2 * sig_vox ** 2)); return g / g.sum()

def _smooth(v, sig_vox):
    g = _gauss1d(sig_vox); k = len(g); x = v[None, None]
    x = F.conv3d(F.pad(x, (0, 0, 0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1, 1))
    x = F.conv3d(F.pad(x, (0, 0, k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k, 1))
    x = F.conv3d(F.pad(x, (k // 2, k // 2, 0, 0, 0, 0), mode="replicate"), g.view(1, 1, 1, 1, k))
    return x[0, 0]

def eig3(A):
    """Closed-form eigenvalues of symmetric 3x3 matrices (N,3,3), ascending."""
    a11, a22, a33 = A[:, 0, 0], A[:, 1, 1], A[:, 2, 2]; a12, a13, a23 = A[:, 0, 1], A[:, 0, 2], A[:, 1, 2]
    p1 = a12 ** 2 + a13 ** 2 + a23 ** 2; q = (a11 + a22 + a33) / 3
    p2 = (a11 - q) ** 2 + (a22 - q) ** 2 + (a33 - q) ** 2 + 2 * p1; p = torch.sqrt(p2 / 6).clamp(min=1e-12)
    b11, b22, b33 = (a11 - q) / p, (a22 - q) / p, (a33 - q) / p; b12, b13, b23 = a12 / p, a13 / p, a23 / p
    r = (b11 * (b22 * b33 - b23 ** 2) - b12 * (b12 * b33 - b23 * b13) + b13 * (b12 * b23 - b22 * b13)) / 2
    phi = torch.acos(r.clamp(-1, 1)) / 3
    e1 = q + 2 * p * torch.cos(phi); e3 = q + 2 * p * torch.cos(phi + 2 * np.pi / 3); e2 = 3 * q - e1 - e3
    return torch.stack([e3, e2, e1], 1)

def vesselness(img, region):
    out = torch.zeros_like(img)
    idx = region.nonzero(as_tuple=True)
    for s in SIGMAS:
        sv = s / ISO; v = _smooth(img, sv)
        g = torch.gradient(v)
        H = torch.empty(len(idx[0]), 3, 3, device=DEV)
        for i in range(3):
            gi = torch.gradient(g[i])
            for j in range(i, 3):
                H[:, i, j] = H[:, j, i] = gi[j][idx] * sv ** 2
        ev = eig3(H)
        o = torch.argsort(ev.abs(), dim=1); ev = torch.gather(ev, 1, o)
        l1, l2, l3 = ev[:, 0], ev[:, 1], ev[:, 2]
        Ra = l2.abs() / (l3.abs() + 1e-6); Rb = l1.abs() / (torch.sqrt((l2 * l3).abs()) + 1e-6)
        S = torch.sqrt(l1 ** 2 + l2 ** 2 + l3 ** 2); c = 0.5 * S.max()
        vv = (1 - torch.exp(-Ra ** 2 / 0.5)) * torch.exp(-Rb ** 2 / 0.5) * (1 - torch.exp(-S ** 2 / (2 * c ** 2 + 1e-6)))
        vv[(l2 > 0) | (l3 > 0)] = 0  # bright tubular structures only
        cur = out[idx]; out[idx] = torch.maximum(cur, vv)
    return out

def load_iso(path, labels=False):
    im = nib.load(path); a = np.asarray(im.dataobj)
    z = im.header.get_zooms()[:3]
    if labels: return _resample(a, z, "nearest")
    return _resample(np.clip(a, -1000, 200), z, "trilinear")

def fingerprint(img_iso, region):
    v = vesselness(img_iso, region)
    vals = v[region]; thr = torch.quantile(vals.float(), 1 - TOP) if vals.numel() < 16_000_000 else vals.float().kthvalue(int((1 - TOP) * vals.numel())).values
    return v, (v > thr) & region

def dice(a, b): return float(2 * (a & b).sum() / (a.sum() + b.sum()).clamp(min=1))
def pearson(v1, v2, region):
    x = v1[region].double(); y = v2[region].double(); x = x - x.mean(); y = y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))

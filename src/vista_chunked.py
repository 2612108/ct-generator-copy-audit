"""VISTA3D 'segment everything' run in class chunks to bound RAM (amendment A-1.2).
Same decision rule as VistaPostTransformd: logits clamped at 0, argmax over all classes, background where all <= 0.
We keep only the running max and its label across chunks, so the result equals the one-pass argmax (ties aside)."""
import os, sys, copy, torch, numpy as np
V = "/data/huong5_maisi/weights/vista3d"
sys.path.insert(0, V)
from monai.bundle import ConfigParser
from monai.transforms import Invertd, SaveImage
from monai.data import MetaTensor
CHUNK = 25
class Vista:
    def __init__(self):
        cwd = os.getcwd(); os.chdir(V)
        p = ConfigParser(); p.read_config(f"{V}/configs/inference.json"); p.parse(True)
        self.dev = p.get_parsed_content("device"); self.net = p.get_parsed_content("network")
        sd = torch.load(f"{V}/models/model.pt", map_location=self.dev, weights_only=False)
        self.net.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd); self.net.eval()
        self.pre = p.get_parsed_content("preprocessing"); self.inferer = p.get_parsed_content("inferer")
        self.labels = sorted(p.get_parsed_content("everything_labels")); self.p = p
        os.chdir(cwd)
    @torch.no_grad()
    def __call__(self, img_path, out_path):
        d = self.pre({"image": img_path}); x = d["image"][None].to(self.dev)
        best = None; lab = None
        for i in range(0, len(self.labels), CHUNK):
            ch = self.labels[i:i + CHUNK]
            cv = torch.tensor(ch, device=self.dev).unsqueeze(-1)
            with torch.amp.autocast("cuda"):
                o = self.inferer(inputs=x, network=self.net, point_coords=None, point_labels=None, class_vector=cv, labels=None, label_set=None)
            o = o[0].float().to(self.dev).clamp(min=0)
            m, k = o.max(0)
            lk = torch.tensor(ch, device=self.dev)[k]
            if best is None: best, lab = m, lk
            else:
                upd = m > best; best = torch.where(upd, m, best); lab = torch.where(upd, lk, lab)
            del o, m, k, lk; torch.cuda.empty_cache()
        lab = torch.where(best > 0, lab, torch.zeros_like(lab)).float().cpu()
        img = d["image"]
        d["pred"] = MetaTensor(lab[None], meta=copy.deepcopy(img.meta), applied_operations=copy.deepcopy(img.applied_operations))
        d = Invertd(keys="pred", transform=self.pre, orig_keys="image", nearest_interp=True, to_tensor=True)(d)
        pred = d["pred"]
        arr = pred[0].numpy().astype(np.int16)
        import nibabel as nib
        ref = nib.load(img_path)
        assert arr.shape == ref.shape, (arr.shape, ref.shape)
        nib.save(nib.Nifti1Image(arr, ref.affine), out_path)
        return arr

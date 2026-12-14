# gate_c2.py
"""Gate 4: does uncertainty-selected region beat random region at small b?
Plot D3-D2 vs. b; the CI of the gap is the C2 evidence."""
import argparse
from pathlib import Path
import torch, yaml
from monai.data import Dataset

from lungseg.data import build_val_transforms, load_split
from lungseg.models import build_from_config
from lungseg.proposed.schedule import CosineSchedule
from lungseg.proposed.refiner import DiffusionRefiner
from lungseg.proposed.adaptive_inference import adaptive_refine


def _dice(p, g):
    p = (p > 0.5).float()
    return (2 * (p * g).sum() / (p.sum() + g.sum() + 1e-6)).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--baseline-ckpt", required=True)
    p.add_argument("--refiner-ckpt", required=True)
    p.add_argument("--n", type=int, default=13)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Dataset(load_split(cfg["data"]["split_file"])["val"][: a.n],
                 transform=build_val_transforms(cfg))
    bb = build_from_config(cfg).to(dev).eval()
    bb.load_state_dict(torch.load(a.baseline_ckpt, map_location=dev))
    sch = CosineSchedule(cfg["diffusion"]["timesteps"]).to(dev)
    ref = DiffusionRefiner(channels=tuple(cfg["model"]["channels"])).to(dev).eval()
    ref.load_state_dict(torch.load(a.refiner_ckpt, map_location=dev))

    for b in (0.10, 0.25):
        d3, d2 = [], []
        with torch.no_grad():
            for s in ds:
                img = s["image"][None].to(dev); gt = s["label"][None].to(dev).float()
                o3 = adaptive_refine(bb, ref, sch, img, budget=b, score="ent_x_bnd", base_seed=0)
                o2 = adaptive_refine(bb, ref, sch, img, budget=b, score="random", base_seed=0)
                d3.append(_dice(o3["prob"], gt)); d2.append(_dice(o2["prob"], gt))
        gap = [x - y for x, y in zip(d3, d2)]
        import numpy as np
        arr = np.array(gap)
        print(f"b={b:.2f}  D3-D2 mean={arr.mean():+.4f}  "
              f"95% CI=[{np.quantile(arr,0.025):+.4f},{np.quantile(arr,0.975):+.4f}]  "
              f"GATE_PASS={arr.mean() > 0}")


if __name__ == "__main__":
    main()
# gate_c1.py
"""Gate 3: does refinement help at all? One seed, 5 val cases, D0 vs. backbone."""
import argparse
from pathlib import Path
import torch, yaml
from monai.data import Dataset

from lungseg.data import build_val_transforms, load_split
from lungseg.models import build_from_config
from lungseg.models.proposed.schedule import CosineSchedule
from lungseg.models.proposed.refiner import DiffusionRefiner
from lungseg.models.proposed.adaptive_inference import adaptive_refine
from lungseg.evaluation.nfe import nfe_budget


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--baseline-ckpt", required=True)
    p.add_argument("--refiner-ckpt", required=True)
    p.add_argument("--n", type=int, default=5)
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

    deltas = []
    with torch.no_grad():
        for s in ds:
            img = s["image"][None].to(dev); gt = s["label"][None].to(dev).float()
            mean_p, _, _ = __import__(
                "lungseg.proposed.uncertainty", fromlist=["backbone_uncertainty"]
            ).backbone_uncertainty(bb, img, M=1)
            d0 = adaptive_refine(bb, ref, sch, img, budget=1.0, score="all",
                                 eps_stop=None, Kmax=cfg["diffusion"]["timesteps"])
            pd0 = (d0["prob"] > 0.5).float()
            dice_d0 = (2 * (pd0 * gt).sum() / (pd0.sum() + gt.sum() + 1e-6)).item()
            pb = (mean_p > 0.5).float()
            dice_b = (2 * (pb * gt).sum() / (pb.sum() + gt.sum() + 1e-6)).item()
            deltas.append(dice_d0 - dice_b)
    md = sum(deltas) / len(deltas)
    print(f"mean Δ Dice (D0 - backbone) = {md:+.4f}  GATE_PASS={md > 0}")


if __name__ == "__main__":
    main()
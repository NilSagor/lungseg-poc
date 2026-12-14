"""Gate 2: DDIM with GT conditioning must reconstruct masks (Dice >= 0.85)."""
import argparse
from pathlib import Path
import torch, yaml
from monai.data import Dataset

from lungseg.data import build_val_transforms, load_split
from lungseg.models import build_from_config
from lungseg.models.proposed.schedule import CosineSchedule
from lungseg.models.proposed.refiner import DiffusionRefiner
from lungseg.evaluation.uncertainty import auroc  
from lungseg.metrics import SegmentationMetrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--refiner-ckpt", required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--K", type=int, default=20)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Dataset(load_split(cfg["data"]["split_file"])["train"][: a.n],
                 transform=build_val_transforms(cfg))
    sch = CosineSchedule(cfg["diffusion"]["timesteps"]).to(dev)
    ref = DiffusionRefiner(channels=tuple(cfg["model"]["channels"])).to(dev).eval()
    ref.load_state_dict(torch.load(a.refiner_ckpt, map_location=dev))
    m = SegmentationMetrics()
    dices = []
    with torch.no_grad():
        for s in ds:
            img = s["image"][None].to(dev); gt = s["label"][None].to(dev).float()
            out = sch.ddim_sample(ref, img, gt, torch.zeros_like(gt), K=a.K, seed=0)
            p = (out["prob"] > 0.5).float()
            inter = (p * gt).sum(); dice = (2 * inter / (p.sum() + gt.sum() + 1e-6)).item()
            dices.append(dice)
    mean = float(sum(dices) / len(dices))
    print(f"mean Dice = {mean:.4f}  GATE_PASS={mean >= 0.85}")


if __name__ == "__main__":
    main()
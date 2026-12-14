"""Two-stage refiner training that prevents conditioning collapse."""
import argparse, json
from pathlib import Path
import torch, yaml
from monai.data import DataLoader, Dataset

from lungseg.data import build_train_transforms, load_split
from lungseg.models import build_from_config
from lungseg.models.proposed.schedule import CosineSchedule
from lungseg.models.proposed.refiner import DiffusionRefiner
from lungseg.training.refiner_trainer import train_stage_warmup, train_stage_finetune


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--baseline-ckpt", required=True)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=20)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = Dataset(load_split(cfg["data"]["split_file"])["train"],
                 transform=build_train_transforms(cfg))
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=2)

    bb = build_from_config(cfg).to(dev).eval()
    bb.load_state_dict(torch.load(a.baseline_ckpt, map_location=dev))
    for p_ in bb.parameters():
        p_.requires_grad_(False)

    sch = CosineSchedule(cfg["diffusion"]["timesteps"]).to(dev)
    ref = DiffusionRefiner(channels=tuple(cfg["model"]["channels"])).to(dev)
    opt = torch.optim.AdamW(ref.parameters(), lr=1e-4, weight_decay=1e-5)

    train_stage_warmup(ref, sch, bb, loader, a.warmup_epochs, opt, dev)
    train_stage_finetune(ref, sch, bb, loader, a.finetune_epochs, opt, dev)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(ref.state_dict(), out / "best.pt")
    (out / "meta.json").write_text(json.dumps({
        "warmup_epochs": a.warmup_epochs, "finetune_epochs": a.finetune_epochs,
        "timesteps": sch.T, "lambda_mask": 0.1,
    }, indent=2))


if __name__ == "__main__":
    main()
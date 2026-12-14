"""Gate 1: is u0 informative? Fail => switch uncertainty source or use boundary-only claim."""
import argparse, json
from pathlib import Path
import torch, yaml
from monai.data import Dataset

from lungseg.data import build_val_transforms, load_split
from lungseg.models import build_from_config
from lungseg.proposed.uncertainty import backbone_uncertainty, auroc, aurc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--mode", default="mc", choices=["mc", "tta"])
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split(cfg["data"]["split_file"])[a.split][: a.n]
    ds = Dataset(split, transform=build_val_transforms(cfg))
    model = build_from_config(cfg).to(dev).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))

    scores, errors = [], []
    with torch.no_grad():
        for s in ds:
            img = s["image"][None].to(dev); gt = s["label"][None].to(dev).float()
            mean_p, u, _ = backbone_uncertainty(model, img, M=a.M, mode=a.mode)
            mis = ((mean_p > 0.5) != (gt > 0))
            scores.append(float(u.mean())); errors.append(float(mis.float().mean()))
    print(json.dumps({
        "n": len(ds), "mode": a.mode,
        "auroc_voxel": float(auroc(u, mis)) if len(ds) == 1 else "run with n=1 for voxel AUROC",
        "aurc_case_level": aurc(scores, errors),
        "unranked_error_case_level": float(sum(errors) / len(errors)),
        "GATE_PASS": aurc(scores, errors) < float(sum(errors) / len(errors)),
    }, indent=2))


if __name__ == "__main__":
    main()
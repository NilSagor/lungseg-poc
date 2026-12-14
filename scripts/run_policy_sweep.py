"""Full policy sweep with per-call NFE and Pareto output."""
import argparse, json
from pathlib import Path
import numpy as np
import torch, yaml
from monai.data import Dataset

from lungseg.data import build_val_transforms, load_split
from lungseg.models import build_from_config
from lungseg.models.proposed.schedule import CosineSchedule
from lungseg.models.proposed.refiner import DiffusionRefiner
from lungseg.models.proposed.adaptive_inference import adaptive_refine
from lungseg.evaluation.nfe import nfe_budget
from monai.metrics import DiceMetric, HausdorffDistanceMetric


def _dice_hd95(p, g):    
    p = (p > 0.5).float(); g = (g > 0).float()
    d = DiceMetric().to(p.device); h = HausdorffDistanceMetric(percentile=95).to(p.device)
    d(y_pred=p, y=g); h(y_pred=p, y=g)
    return float(d.aggregate().item()), float(h.aggregate().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--baseline-ckpt", required=True)
    p.add_argument("--refiner-ckpt", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Dataset(load_split(cfg["data"]["split_file"])["val"],
                 transform=build_val_transforms(cfg))
    bb = build_from_config(cfg).to(dev).eval()
    bb.load_state_dict(torch.load(a.baseline_ckpt, map_location=dev))
    sch = CosineSchedule(cfg["diffusion"]["timesteps"]).to(dev)
    ref = DiffusionRefiner(channels=tuple(cfg["model"]["channels"])).to(dev).eval()
    ref.load_state_dict(torch.load(a.refiner_ckpt, map_location=dev))

    policies = ["all", "fixed_bnd", "random", "entropy", "ent_x_bnd"]
    budgets = [0.10, 0.25, 0.50, 0.75, 1.00]
    T = sch.T
    rows = []
    n_cases = len(ds)
    for policy in policies:
        for b in budgets:
            if policy == "all" and b != 1.0:
                continue
            dice, hd = [], []
            nfe_sum = 0
            with torch.no_grad():
                for s in ds:
                    img = s["image"][None].to(dev); gt = s["label"][None].to(dev).float()
                    out = adaptive_refine(bb, ref, sch, img, budget=b, score=policy,
                                          eps_stop=0.01, q=2, base_seed=a.seed)
                    d, h = _dice_hd95(out["prob"], gt)
                    dice.append(d); hd.append(h)
                    # full-grid denominator: number of windows at w=64, overlap=0.25
                    from lungseg.proposed.selector import window_grid
                    n_grid = sum(1 for _ in window_grid(img.shape[-3:],
                                                         cfg.get("windows", {}).get("w", 64), 0.25))
                    nfe_sum += nfe_budget(out["nfe"], n_grid, T)
            rows.append({
                "policy": policy, "b": b,
                "dice_mean": float(np.mean(dice)), "dice_std": float(np.std(dice)),
                "hd95_mean": float(np.mean(hd)), "hd95_std": float(np.std(hd)),
                "nfe": nfe_sum / n_cases,
                "n_windows_mean": float(np.mean([out["n_windows"]])),
                "achieved_frac_mean": float(np.mean([out["achieved_frac"]])),
                "n_cases": n_cases, "seed": a.seed,
            })
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(rows, indent=2))
    # Pareto frontier (non-dominated in Dice-vs-NFE)
    pts = sorted(rows, key=lambda r: r["nfe"])
    frontier = []
    best = -1
    for r in pts:
        if r["dice_mean"] > best:
            best = r["dice_mean"]; frontier.append(r)
    (out / "pareto.json").write_text(json.dumps(frontier, indent=2))
    print(f"Wrote {out/'sweep.json'} ({len(rows)} rows), {len(frontier)} Pareto points")


if __name__ == "__main__":
    main()
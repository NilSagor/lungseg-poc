"""Algorithm 1 with honest per-call NFE accounting."""
import torch
from .uncertainty import backbone_uncertainty
from .selector import select_windows, step_budget
from .merge import merge, final_prob


@torch.no_grad()
def adaptive_refine(backbone, refiner, schedule, x, M=4, w=64, overlap=0.25,
                    budget=0.25, radius=2, Kmin=4, Kmax=16, eps_stop=0.01,
                    q=2, score="ent_x_bnd", gt=None, base_seed=0, mode_unc="mc"):
    mean_p, u, var = backbone_uncertainty(backbone, x, M=M, mode=mode_unc)
    y_hat = (mean_p > 0.5).float()
    windows, achieved = select_windows(u, y_hat, w, overlap, budget, radius, score, gt)

    outputs, steps_log = [], []
    for i, (sl, norm) in enumerate(windows):
        K = step_budget(norm, Kmin, Kmax, schedule.T)
        out = schedule.ddim_sample(refiner, x[(...,) + sl], mean_p[(...,) + sl],
                                   u[(...,) + sl], K=K, eps_stop=eps_stop, q=q,
                                   seed=base_seed + i)
        outputs.append((sl, out["prob"]))
        steps_log.append(out["steps_run"])

    if not outputs:
        return {"prob": mean_p, "alpha": torch.zeros_like(mean_p), "u0": u,
                "mean_p0": mean_p, "nfe": 0, "n_windows": 0, "achieved_frac": 0.0,
                "steps_per_window": []}
    p_diff, alpha = merge(outputs)
    return {"prob": final_prob(mean_p, p_diff, alpha), "alpha": alpha,
            "u0": u, "mean_p0": mean_p,
            "nfe": int(sum(steps_log)), "n_windows": len(outputs),
            "achieved_frac": achieved, "steps_per_window": steps_log}
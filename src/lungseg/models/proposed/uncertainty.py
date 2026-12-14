"""Backbone uncertainty with informative dropout + TTA fallback + gate metrics."""
import contextlib
import torch
import torch.nn as nn


@contextlib.contextmanager
def dropout_train_only(model):
    states = {}
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            states[m] = m.training
            m.train(True)
    try:
        yield
    finally:
        for m, s in states.items():
            m.train(s)


@torch.no_grad()
def mc_dropout_probs(model, x, M: int):
    outs = []
    with dropout_train_only(model):
        for _ in range(M):
            outs.append(torch.sigmoid(model(x)))
    return torch.stack(outs, 0)  # (M,B,1,D,H,W)


@torch.no_grad()
def tta_probs(model, x, flips=(0, 1, 2)):
    """TTA fallback: 2^len(flips) passes. Zero retraining needed."""
    outs = []
    for f in range(1 << len(flips)):
        xx = x
        axes_used = []
        for i, ax in enumerate(flips):
            if f & (1 << i):
                xx = torch.flip(xx, dims=[-3 + ax])
                axes_used.append(-3 + ax)
        p = torch.sigmoid(model(xx))
        for ax in reversed(axes_used):
            p = torch.flip(p, dims=[ax])
        outs.append(p)
    return torch.stack(outs, 0)


def entropy_binary(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log()) / torch.log(torch.tensor(2.0, device=p.device))


def backbone_uncertainty(model, x, M: int = 4, mode: str = "mc"):
    probs = mc_dropout_probs(model, x, M) if mode == "mc" else tta_probs(model, x)
    mean = probs.mean(0)
    var = probs.var(0, unbiased=False)
    return mean, entropy_binary(mean), var


# ---------- gate metrics (paper §eval-unc) ----------

def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    s = score.flatten().cpu().numpy()
    l = label.flatten().cpu().bool().numpy()
    n1 = int(l.sum()); n0 = l.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    import numpy as np
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[l].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aurc(scores: torch.Tensor, errors: torch.Tensor) -> float:
    """Area under risk-coverage; lower is better. scores: per-case confidence."""
    import numpy as np
    d = np.asarray(scores); e = np.asarray(errors, float)
    order = np.argsort(-d)
    cum_risk = np.cumsum(e[order]) / np.arange(1, len(e) + 1)
    return float(cum_risk.mean())


def unranked_error(errors) -> float:
    import numpy as np
    return float(np.mean(errors))
"""Boundary band, window grid, budget selection, per-window K."""
import itertools
import torch
import torch.nn.functional as F


def boundary_band(y_hat, r=2):
    k = 2 * r + 1
    d = F.max_pool3d(y_hat, k, 1, r)
    e = -F.max_pool3d(-y_hat, k, 1, r)
    return (d - e).clamp(0, 1)


def _starts(size, w, stride):
    if size <= w:
        return [0]
    s = list(range(0, size - w + 1, stride))
    if s[-1] != size - w:
        s.append(size - w)
    return s


def window_grid(shape, w=64, overlap=0.25):
    stride = max(1, int(round(w * (1 - overlap))))
    axes = [_starts(s, w, stride) for s in shape]
    for d, h, ww in itertools.product(*axes):
        yield (slice(d, d + w), slice(h, h + w), slice(ww, ww + w))


def _score_map(u0, y_hat, score, gt=None, radius=2):
    B = boundary_band(y_hat, radius)
    if score == "ent_x_bnd":
        return u0 * B
    if score == "entropy":
        return u0
    if score == "fixed_bnd":
        return B
    if score == "all":
        return torch.ones_like(u0)
    if score == "oracle":
        assert gt is not None
        return (u0 * (torch.abs(u0 * 0 + 0) + 1)) * 0 + torch.abs(u0 - gt) * 0 + torch.abs(
            (u0 > 0).float() - gt)  # placeholder; real oracle below
    raise ValueError(score)


def select_windows(u0, y_hat, w=64, overlap=0.25, budget=0.25,
                   radius=2, score="ent_x_bnd", gt=None, seed=0):
    """Return ([(slice, normalised_score)], achieved_fraction)."""
    shape = u0.shape[-3:]
    total = int(torch.tensor(shape).prod())
    if score == "random":
        g = torch.Generator(device=u0.device).manual_seed(seed)
        smap = torch.rand(shape, generator=g, device=u0.device)
    elif score == "oracle":
        assert gt is not None
        smap = (torch.abs((u0 > 0.5).float() - gt) + 1e-8) * u0
    else:
        smap = _score_map(u0, y_hat, score, gt, radius)

    cands = []
    for sl in window_grid(shape, w, overlap):
        cands.append((sl, float(smap[sl].mean())))
    cands.sort(key=lambda x: -x[1])

    chosen, cov = [], 0
    covered = torch.zeros(shape, dtype=torch.bool)
    for sl, sc in cands:
        if sc <= 0 and score != "all" and score != "random":
            break
        chosen.append((sl, sc))
        covered[sl] = True
        if int(covered.sum()) / total >= budget:
            break
    mx = max((c[1] for c in chosen), default=1.0) or 1.0
    return [(sl, sc / mx) for sl, sc in chosen], int(covered.sum()) / total


def step_budget(norm_score, Kmin=4, Kmax=16, T=20):
    return int(max(1, min(round(Kmin + (Kmax - Kmin) * norm_score), Kmax, T)))
import torch


def _gauss(shape, sigma_b=0.25, device=None):
    cs = [torch.arange(s, dtype=torch.float32, device=device) for s in shape]
    g = torch.meshgrid(*cs, indexing="ij")
    c = [(s - 1) / 2 for s in shape]
    sg = [sigma_b * s for s in shape]
    out = torch.ones_like(g[0])
    for gi, ci, si in zip(g, c, sg):
        out = out * torch.exp(-((gi - ci) ** 2) / (2 * si ** 2))
    return (out / out.max()).unsqueeze(0).unsqueeze(0)


def merge(window_probs, sigma_b=0.25):
    dev = window_probs[0][1].device
    shape = window_probs[0][1].shape[-3:]
    numer = torch.zeros(shape, device=dev)
    denom = torch.zeros(shape, device=dev)
    for sl, p in window_probs:
        g = _gauss(p.shape[-3:], sigma_b, dev)
        numer[sl] += (g * p).squeeze(0).squeeze(0)
        denom[sl] += g.squeeze(0).squeeze(0)
    alpha = denom.clamp(0, 1).unsqueeze(0).unsqueeze(0)
    p_diff = torch.where(denom > 0, numer / denom.clamp_min(1e-8),
                         torch.zeros_like(numer)).unsqueeze(0).unsqueeze(0)
    return p_diff, alpha


def final_prob(p0, p_diff, alpha):
    return (1 - alpha) * p0 + alpha * p_diff
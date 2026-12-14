"""Stage-wise refiner training that prevents conditioning collapse.

Stage W (warm-up): condition on the GT mask, train the refiner to denoise
a noisy GT mask. This teaches pure denoising.
Stage F (fine-tune): condition on backbone mean_prob; freeze the trunk of
the refiner's time path; train only the conditioning path.
Foreground-biased patches for both stages.
"""
import torch
import torch.nn.functional as F
from torch import nn
from lungseg.models.proposed.uncertainty import backbone_uncertainty

class RefinerLoss(nn.Module):
    def __init__(self, lambda_mask=0.1):
        super().__init__()
        self.lam = lambda_mask

    def forward(self, eps_hat, eps, x0_hat, target):
        mse = F.mse_loss(eps_hat, eps)
        p = ((x0_hat + 1) / 2).clamp(0, 1)
        inter = (p * target).sum()
        dice = 1 - (2 * inter + 1e-6) / (p.sum() + target.sum() + 1e-6)
        return mse + self.lam * dice


def foreground_patches(image, label, n=2, patch=64, pos_frac=0.5, rng=None):
    """Sample `n` patches with >= pos_frac positive voxels (if possible)."""
    rng = rng or torch.default_generator
    out = []
    for _ in range(n):
        if label.sum() > 0 and torch.rand(1, generator=rng).item() < pos_frac:
            idx = torch.nonzero(label.flatten(), as_tuple=False).flatten()
            v = idx[torch.randint(0, idx.numel(), (1,), generator=rng).item()]
            # unflatten to 3D; centre a patch
            d = v // (label.shape[1] * label.shape[2])
            h = (v // label.shape[2]) % label.shape[1]
            w = v % label.shape[2]
            cs = [int(x) for x in (d, h, w)]
            sl = tuple(slice(max(0, c - patch // 2),
                             min(sz, c + patch // 2)) for c, sz in zip(cs, label.shape))
        else:
            sl = tuple(slice(0, min(sz, patch)) for sz in label.shape)
        img_p = F.pad(image[sl], [0] * 6).unsqueeze(0) if image[sl].dim() == 3 else image[sl]
        lab_p = label[sl].unsqueeze(0) if label[sl].dim() == 3 else label[sl]
        out.append((img_p, lab_p))
    return out


def train_stage_warmup(refiner, schedule, backbone, loader, epochs, opt, device,
                       lambda_mask=0.1):
    loss_fn = RefinerLoss(lambda_mask)
    refiner.train(); backbone.eval()
    for _ in range(epochs):
        for batch in loader:
            img = batch["image"].to(device); gt = batch["label"].to(device).float()
            gt_signed = 2 * gt - 1
            eps = torch.randn_like(gt_signed)
            t = torch.randint(0, schedule.T, (img.shape[0],), device=device)
            xt = schedule.add_noise(gt_signed, eps, t)
            eps_hat = refiner(img, gt, torch.zeros_like(gt), xt, t)
            x0_hat = ((xt - (1 - schedule.alpha_bars[t]).sqrt().view(-1,1,1,1,1) * eps_hat)
                      / schedule.alpha_bars[t].sqrt().view(-1,1,1,1,1)).clamp(-1, 1)
            loss = loss_fn(eps_hat, eps, x0_hat, gt_signed)
            opt.zero_grad(); loss.backward(); opt.step()


def train_stage_finetune(refiner, schedule, backbone, loader, epochs, opt, device,
                         lambda_mask=0.1):    
    loss_fn = RefinerLoss(lambda_mask)
    refiner.train(); backbone.eval()
    for _ in range(epochs):
        for batch in loader:
            img = batch["image"].to(device); gt = batch["label"].to(device).float()
            with torch.no_grad():
                mean_p, u, _ = backbone_uncertainty(backbone, img, M=2)
            gt_signed = 2 * gt - 1
            eps = torch.randn_like(gt_signed)
            t = torch.randint(0, schedule.T, (img.shape[0],), device=device)
            xt = schedule.add_noise(gt_signed, eps, t)
            eps_hat = refiner(img, mean_p, u, xt, t)
            x0_hat = ((xt - (1 - schedule.alpha_bars[t]).sqrt().view(-1,1,1,1,1) * eps_hat)
                      / schedule.alpha_bars[t].sqrt().view(-1,1,1,1,1)).clamp(-1, 1)
            loss = loss_fn(eps_hat, eps, x0_hat, gt_signed)
            opt.zero_grad(); loss.backward(); opt.step()
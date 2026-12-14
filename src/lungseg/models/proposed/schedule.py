"""Cosine schedule + DDIM with a per-call execution log for honest NFE accounting."""
import math
import torch


def _cosine_abar(T, s, device):
    t = torch.arange(T + 1, dtype=torch.float64, device=device)
    f = torch.cos(((t / T + s) / (1 + s)) * (math.pi / 2)) ** 2
    return (f / f[0])[1:].float()


class CosineSchedule:
    def __init__(self, timesteps: int = 20, s: float = 0.008):
        self.T = timesteps
        self.s = s
        self.device = torch.device("cpu")
        self._build()

    def _build(self):
        abar = _cosine_abar(self.T, self.s, self.device)
        self.alpha_bars = abar
        prev = torch.cat([torch.ones(1, device=self.device), abar[:-1]])
        betas = (1 - abar / prev).clamp(1e-8, 0.999)
        self.betas, self.alphas = betas, 1 - betas
        assert abar[-1] < 1e-3, f"cosine schedule must end near noise, got {abar[-1]:.3e}"

    def to(self, d):
        self.device = torch.device(d)
        for k in ("alpha_bars", "betas", "alphas"):
            setattr(self, k, getattr(self, k).to(self.device))
        return self

    def add_noise(self, x0, eps, t):
        a = self.alpha_bars[t].view(-1, *([1] * (x0.ndim - 1)))
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    @torch.no_grad()
    def ddim_sample(self, refiner, image, mean_prob, uncertainty, K: int,
                    tau_max: int | None = None, eps_stop: float | None = None,
                    q: int = 2, seed: int | None = None):
        """DDIM on an equally-spaced subsequence of K timesteps.

        Returns dict with prob, x0, steps_run (executed), stop_reason.
        """
        if seed is not None:
            torch.manual_seed(seed)
            if image.is_cuda:
                torch.cuda.manual_seed_all(seed)
        top = tau_max or self.T
        taus = torch.linspace(top, 1, K).round().long().clamp(1, self.T).tolist()
        B = image.shape[0]
        x = torch.randn_like(mean_prob)
        prev_prob, calm, reason, steps = None, 0, "budget", 0
        x0_hat = None
        for k, tau in enumerate(taus):
            tau_next = taus[k + 1] if k + 1 < len(taus) else 0
            a = self.alpha_bars[tau - 1]
            a_next = (self.alpha_bars[tau_next - 1]
                      if tau_next >= 1 else torch.tensor(1.0, device=self.device))
            t = torch.full((B,), tau - 1, device=self.device, dtype=torch.long)
            eps = refiner(image, mean_prob, uncertainty, x, t)
            x0_hat = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            eps_tilde = (x - a.sqrt() * x0_hat) / (1 - a).sqrt()
            x = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps_tilde
            prob = ((x0_hat + 1) / 2).clamp(0, 1)
            steps += 1
            if eps_stop is not None and prev_prob is not None:
                delta = (prob - prev_prob).abs().mean().item()
                calm = calm + 1 if delta < eps_stop else 0
                if calm >= q:
                    reason, x0_hat = "early", x0_hat
                    break
            prev_prob = prob
        return {"prob": ((x0_hat + 1) / 2).clamp(0, 1), "x0": x0_hat,
                "steps_run": steps, "stop_reason": reason}
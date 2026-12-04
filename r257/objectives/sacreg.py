"""Image invariance and covariance regularization (sliced SACReg or 3-tap DR-CR)."""

import torch
from torch import nn

from .distributed import gather_rows, reduce_tensors
from .drcr import dual_moments, dual_ridge_loss, oas_shrinkage, within_scatter

TAPS = ("z", "h", "stage3")


def invariance(z):
    global_center = z[:2].mean(0)
    global_error = (z[:2] - global_center).square().mean()
    local_error = (z[2:] - global_center.detach()).square().mean()
    return global_error, local_error


def full_oas_kl(projected, epsilon, *, return_info=False):
    """KL to a standard Gaussian using sample covariance with detached OAS shrinkage."""
    _, n, d = projected.shape
    mean = projected.mean(1)
    centered = projected - mean[:, None]
    covariance = centered.mT @ centered / (n - 1)
    rho = oas_shrinkage(covariance, n)
    eye = torch.eye(d, device=projected.device, dtype=projected.dtype)
    average = covariance.diagonal(dim1=-2, dim2=-1).mean(-1)
    cov = (1 - rho[:, None, None]) * covariance + (rho * average + epsilon)[:, None, None] * eye
    chol, info = torch.linalg.cholesky_ex(cov)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    loss = (cov.diagonal(dim1=-2, dim2=-1).sum(-1) + mean.square().sum(-1) - d - logdet) / (2 * d)
    return (loss, rho, info) if return_info else (loss, rho)


class ImageObjective(nn.Module):
    """Per-stream SACReg or DR-CR with one detached previous batch of view statistics."""

    def __init__(self, plan):
        super().__init__()
        self.plan, self.config = plan, plan["sacreg"]
        self.drcr = plan.get("drcr")
        self.dual_taps = tuple(self.drcr["dual_taps"]) if self.drcr else ()
        unknown = set(self.dual_taps) - set(TAPS)
        if unknown:
            raise ValueError(f"Unknown DR-CR taps: {sorted(unknown)}")
        self.widths = tuple(self.config["tap_widths"][k] for k in TAPS)
        self.register_buffer("previous", torch.zeros(plan["batch_size"], 2, sum(self.widths)))
        self.register_buffer("completed", torch.zeros((), dtype=torch.long))
        for name, width in zip(TAPS, self.widths):
            if name in self.dual_taps:
                self.register_buffer(f"prev_scatter_{name}", torch.zeros(2, width, width))
        self.last_step = 0
        self._image_chol_failures = None

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.last_step = int(self.completed.item())
        return result

    def restore(self, saved, step):
        self.load_state_dict(saved)
        if self.last_step != step:
            raise ValueError("Image queue and optimizer step disagree")

    @torch.no_grad()
    def commit(self, carry, completed):
        if completed != self.last_step + 1:
            raise ValueError("Commit the image queue once per successful update")
        if self.dual_taps:
            live, scatters = carry
            if set(scatters) != set(self.dual_taps):
                raise ValueError("Missing DR-CR scatter updates for commit")
            for name, value in scatters.items():
                getattr(self, f"prev_scatter_{name}").copy_(value)
        else:
            live = carry
        self.previous.copy_(live)
        self.completed.fill_(completed)
        self.last_step = completed

    def image(self, features, step, distributed):
        z = features["z"]
        values = torch.cat([features[key] for key in TAPS], dim=-1).float()
        live = torch.stack((values[:2].mean(0), values[2:].mean(0)), dim=1)
        if distributed:
            live = gather_rows(live.flatten()).reshape(-1, *live.shape[1:])
        if live.shape != self.previous.shape or self.last_step != step:
            raise ValueError("Unexpected FIFO population or step")
        rows = torch.cat((live, self.previous.detach()), 0) if step else live
        groups = rows.transpose(0, 1).split(self.widths, dim=-1)
        scatters = {}
        if self.dual_taps:
            reduced = reduce_tensors(
                [within_scatter(features[tap]) for tap in self.dual_taps], distributed
            )
            scatters = dict(zip(self.dual_taps, reduced))
            previous = self.previous.detach().split(self.widths, dim=-1)
            means = live.split(self.widths, dim=-1)
        rng = torch.Generator(device=z.device).manual_seed(self.config["slice_seed"] + step)
        eg, el = invariance(z)
        weights = self.config["weights"]
        terms = dict(inv_global=eg, inv_local=el)
        total = weights["invariance"] * 0.5 * (eg + el)
        d = self.config["d_slice"]
        chol_infos = []
        scatter_updates = {}
        for i, (name, group) in enumerate(zip(TAPS, groups)):
            # Consume one slice draw per tap so RNG alignment stays identical across recipes.
            draw = torch.randn(2, self.widths[i], d, generator=rng, device=z.device)
            if name in scatters:
                field = f"prev_scatter_{name}"
                prior = (previous[i], getattr(self, field)) if step else None
                if name == "stage3" and self.drcr.get("stage3_dtype") == "float64":
                    current = (means[i].double(), scatters[name].double())
                    prior = tuple(v.double() for v in prior) if prior is not None else None
                else:
                    current = (means[i], scatters[name])
                stats = dual_moments(current, prior)
                eps1 = self.drcr.get("epsilon1", 1e-4)
                if isinstance(eps1, dict):
                    eps1 = eps1[name]
                loss, info, rho, raw_rho = dual_ridge_loss(
                    stats,
                    self.drcr["epsilon2"][name],
                    epsilon1=eps1,
                    rho_max=self.drcr.get("rho_max", 0.50),
                )
                scatter_updates[name] = scatters[name].detach()
                terms[f"{name}_drcr"] = loss.mean()
                terms[f"{name}_chol_failures"] = info.ne(0).sum().float()
                terms[f"{name}_oas_raw_max"] = raw_rho.max()
            else:
                projected = group if name == "z" else group @ torch.linalg.qr(draw, mode="reduced").Q
                loss, rho, info = full_oas_kl(projected, self.config["epsilon"], return_info=True)
                terms[f"{name}_kl"] = loss.mean()
            chol_infos.append(info)
            total = total + weights[name] * loss.mean()
            for j, stream in enumerate(("global", "local")):
                terms[f"{name}_{stream}"] = loss[j]
                terms[f"{name}_oas_{stream}"] = rho[j]
        image_failures = torch.cat(chol_infos).ne(0).sum()
        self._image_chol_failures = image_failures
        total = torch.where(image_failures == 0, total, torch.full_like(total, float("nan")))
        carry = (live.detach(), scatter_updates) if self.dual_taps else live.detach()
        return total, terms, carry

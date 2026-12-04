"""Dual-Ridge Covariance Regularization (DR-CR) with shared capped OAS shrinkage."""

import math

import torch


def oas_shrinkage(covariance, n):
    """Oracle Approximating Shrinkage coefficient from a detached sample covariance."""
    cov = covariance.detach()
    d = cov.size(-1)
    trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1)
    tr2 = cov.square().sum((-2, -1))
    numerator = (1 - 2 / d) * tr2 + trace.square()
    denominator = ((n - 2 / d) * (tr2 - trace.square() / d)).clamp_min(1e-12)
    return (numerator / denominator).clamp(0, 1)


def within_scatter(views):
    """Sum of within-image view residual outer products for global (2) and local (6) streams."""
    pieces = []
    for group in views.float().split((2, 6)):
        residual = (group - group.mean(0)).flatten(0, 1)
        pieces.append(residual.T @ residual)
    return torch.stack(pieces)


def dual_moments(current, prior=None):
    """Combine live and optional detached FIFO view means and within-image scatters."""
    live, scatter = current
    if prior is not None:
        prior_means, prior_scatter = prior
        live = torch.cat((live, prior_means.detach()), dim=0)
        scatter = scatter + prior_scatter.detach()
    n = len(live)
    mean = live.mean(0)
    centered = (live - mean).transpose(0, 1)
    between = (centered.mT @ centered) / (n - 1)
    # Pooled variance of the k-view mean: sum ||x - xbar||^2 / (n * k * (k - 1)).
    scale = scatter.new_tensor([n * k * (k - 1) for k in (2, 6)])[:, None, None]
    noise = scatter / scale
    return mean, between, noise, n


def dual_offset(epsilon1, epsilon2):
    """Constant shift so the loss vanishes at (mean=0, between=I, noise=0)."""
    return 0.5 * (math.log1p(epsilon1) - math.log(epsilon2) - 1.0 / (1.0 + epsilon1))


def dual_ridge_loss(stats, epsilon2, *, epsilon1=1e-4, rho_max=0.50):
    """Gaussian-anchored dual-ridge covariance loss with shared capped OAS shrinkage."""
    mean, between, noise, n = stats
    width = between.size(-1)
    raw_rho = oas_shrinkage(between, n)
    rho = raw_rho.clamp_max(rho_max)
    # Apply the same stream shrinkage to both between-image (A) and within-image (R) covariances.
    shared_rho = rho.repeat(2)
    matrices = torch.cat((between, noise), dim=0)
    ridges = matrices.new_tensor((epsilon1, epsilon1, epsilon2, epsilon2))
    traces = matrices.diagonal(dim1=-2, dim2=-1).sum(-1)
    diagonal = (shared_rho / width) * traces + ridges
    regularized = (1 - shared_rho[:, None, None]) * matrices
    regularized.diagonal(dim1=-2, dim2=-1).add_(diagonal[:, None])
    chol, info = torch.linalg.cholesky_ex(regularized)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    anchor = between.diagonal(dim1=-2, dim2=-1).sum(-1) / (1.0 + epsilon1) + mean.square().sum(-1)
    loss = (anchor - logdet[:2] + logdet[2:]) / (2 * width) + dual_offset(epsilon1, epsilon2)
    return loss, info, rho, raw_rho

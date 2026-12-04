"""Historical six-family metrics. All fit statistics use the designated training rows."""

import numpy as np
import torch
import torch.nn.functional as F


def ridge_predictions(gallery, labels, queries):
    """Fit the challenge ridge probe; use exact LOO predictions for a source cohort."""
    x = gallery.double()
    n = len(x)
    mean = x.mean(0)
    std = x.std(0, correction=0) + 1e-6
    x = (x - mean) / std
    classes, indices = torch.unique(labels, return_inverse=True)
    targets = F.one_hot(indices, num_classes=len(classes)).double()
    intercept = targets.mean(0)
    centered_targets = targets - intercept

    # Diagonalize the smaller feature-space matrix. The penalty scale is
    # the trace divided by the number of images, as in the dual formulation.
    eigenvalues, eigenvectors = torch.linalg.eigh(x.T @ x)
    eigenvalues.clamp_min_(0)
    projected = x @ eigenvectors
    covariance = projected.T @ centered_targets
    squared = projected.square()
    scale = x.square().sum() / n
    if not (scale > 0).item():
        raise ValueError("The ridge probe needs variation among training embeddings")

    best_sse = float("inf")
    for relative in np.logspace(-4, 2, 13):
        penalty = scale * float(relative)
        inverse = (eigenvalues + penalty).reciprocal()
        fitted = projected @ (inverse[:, None] * covariance)
        leverage = squared @ inverse + 1.0 / n
        denominator = 1.0 - leverage
        if (denominator <= 0).any().item():
            raise FloatingPointError("Nonpositive ridge leave-one-out denominator")
        residual = (centered_targets - fitted) / denominator[:, None]
        sse = residual.square().sum().item()
        if sse < best_sse:
            best_sse = sse
            best_penalty = penalty.item()
            best_inverse = inverse
            loo_classes = (centered_targets - residual + intercept).argmax(1)

    if not np.isfinite(best_sse):
        raise FloatingPointError("Nonfinite ridge leave-one-out score")
    if queries is None:
        return classes[loo_classes], best_penalty
    weights = eigenvectors @ (best_inverse[:, None] * covariance)
    test_scores = ((queries.double() - mean) / std) @ weights + intercept
    return classes[test_scores.argmax(1)], best_penalty


def unit_rows(x):
    norms = x.norm(dim=1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all().item():
        raise ValueError("Cosine retrieval needs finite, nonzero feature vectors")
    return x / norms


def cosine_precision(gallery, fit_labels, queries, query_labels):
    """Exhaustive raw-cosine P@10 with ascending gallery index as the tie-break."""
    same_cohort = queries is None
    gallery = unit_rows(gallery)
    queries = gallery if same_cohort else unit_rows(queries)
    hits = torch.zeros((), dtype=torch.long, device=gallery.device)
    if len(gallery) - int(same_cohort) < 10:
        raise ValueError("Historical P@10 requires ten eligible gallery neighbors")
    for start in range(0, len(queries), 256):
        batch = queries[start : start + 256]
        rows = torch.arange(len(batch), device=gallery.device)
        best = gallery.new_empty((len(batch), 0))
        neighbors = best.long()
        for offset in range(0, len(gallery), 8192):
            chunk = gallery[offset : offset + 8192]
            scores = batch @ chunk.T
            if same_cohort:
                self_index = rows + start - offset
                overlap = (self_index >= 0) & (self_index < len(chunk))
                scores[rows[overlap], self_index[overlap]] = -torch.inf
            order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :10]
            # Earlier chunks precede later ones, preserving the gallery-index tie break.
            candidates = torch.cat((best, scores.gather(1, order)), dim=1)
            indices = torch.cat((neighbors, offset + order), dim=1)
            keep = torch.argsort(candidates, dim=1, descending=True, stable=True)[:, :10]
            best = candidates.gather(1, keep)
            neighbors = indices.gather(1, keep)
        hits += (fit_labels[neighbors] == query_labels[start : start + len(batch), None]).sum()
    return 100.0 * hits.item() / (len(queries) * 10)


@torch.inference_mode()
def score_features(fit, fit_labels, test, test_labels, device):
    """Score one readout. Pass test=None for within-cohort leave-one-out."""
    gallery = torch.as_tensor(fit, device=device, dtype=torch.float32)
    fit_labels = torch.as_tensor(fit_labels, device=device, dtype=torch.long)
    queries = None if test is None else torch.as_tensor(test, device=device, dtype=torch.float32)
    labels = (
        fit_labels
        if test is None
        else torch.as_tensor(test_labels, device=device, dtype=torch.long)
    )
    predictions, penalty = ridge_predictions(gallery, fit_labels, queries)
    return {
        "fit_rows": len(gallery),
        "query_rows": len(labels),
        "ridge_lambda": penalty,
        "accuracy_percent": 100.0 * (predictions == labels).sum().item() / len(labels),
        "micro_p10_percent": cosine_precision(gallery, fit_labels, queries, labels),
    }

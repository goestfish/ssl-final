"""Collectives for rank-local patch pairs and globally shared covariance estimates."""

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_fn


def world_size(distributed):
    return dist.get_world_size() if distributed and dist.is_initialized() else 1


def sum_ranks(x, distributed):
    if world_size(distributed) > 1:
        dist.all_reduce(x)
    return x


def gather_rows(local):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return local
    # Each rank evaluates the same global covariance. The adjoint of this all-gather
    # sums both replicas' derivatives; DDP then averages the parameter gradients.
    return torch.cat(dist_fn.all_gather(local), dim=0)


def reduce_tensors(tensors, distributed):
    """Differentiable all-reduce over a list of tensors in one collective."""
    if not tensors or world_size(distributed) == 1:
        return list(tensors)
    packed = dist_fn.all_reduce(torch.cat([t.flatten() for t in tensors]))
    parts = packed.split([t.numel() for t in tensors])
    return [part.view_as(t) for part, t in zip(parts, tensors)]

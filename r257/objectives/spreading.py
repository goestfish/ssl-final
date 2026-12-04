"""Centered angular spreading with detached keys and same-image exclusion."""

import math

import torch
from torch.nn import functional as F


def image_spread(query_rows, bank_rows, first_image, tau):
    """Compare live view means to the live and previous batches, stream by stream."""
    bank = bank_rows.detach().float()
    center = bank.mean(0, keepdim=True)
    queries = F.normalize(query_rows.float() - center, dim=-1, eps=1e-6).transpose(0, 1)
    keys = F.normalize(bank - center, dim=-1, eps=1e-6).transpose(0, 1)
    scores = queries @ keys.mT
    bank_ids = torch.arange(bank.shape[0], device=bank.device)
    query_ids = bank_ids[first_image : first_image + query_rows.shape[0]]
    scores = scores.masked_fill(query_ids[:, None] == bank_ids[None, :], -torch.inf)
    energy = tau * ((scores / tau).logsumexp(-1) - math.log(len(bank) - 1))
    global_energy, local_energy = energy.mean(-1)
    return (
        0.5 * (global_energy + local_energy),
        global_energy,
        local_energy,
        scores[0].detach().amax(-1).mean(),
    )


def patch_group_spread(query_rows, bank_rows, first_image, tau):
    """Queries have shape [local images, patches, width]. Exclude all keys of the same image."""
    batch, patches, width = query_rows.shape
    images = bank_rows.shape[0]
    if (
        images < 2
        or bank_rows.shape[1:] != (patches, width)
        or not 0 <= first_image <= images - batch
    ):
        raise ValueError("Invalid local patch shard or reference population")
    bank = bank_rows.detach().float().reshape(images * patches, width)
    center = bank.mean(0)
    keys = F.normalize(bank - center, dim=-1, eps=1e-6)
    queries = F.normalize(query_rows.float().reshape(-1, width) - center, dim=-1, eps=1e-6)
    scores = (queries @ keys.T).reshape(batch, patches, images, patches)
    image_ids = torch.arange(images, device=bank.device)
    same_image = image_ids[first_image : first_image + batch, None] == image_ids[None, :]
    scores = scores.masked_fill(same_image[:, None, :, None], -torch.inf).flatten(2)
    neighbors = (images - 1) * patches
    energy = tau * (torch.logsumexp(scores / tau, dim=-1) - math.log(neighbors))
    return energy.mean()


def grouped_patch_spread(rows, population, first_image, tau, weights):
    """Use the two global four-patch groups and one six-patch local group sampled for KL."""
    channels = rows.size(-1)
    groups = rows.reshape(-1, 14, channels).split((4, 4, 6), dim=1)
    banks = population.detach().reshape(-1, 14, channels).split((4, 4, 6), dim=1)
    spreads = {
        name: patch_group_spread(query, bank, first_image, tau)
        for name, query, bank in zip(("g0", "g1", "loc"), groups, banks)
    }
    return sum(weights[name] * spread for name, spread in spreads.items()), spreads

"""Draw all geometry and photometry at logical-batch scope before rank slicing."""

import math

import torch


def _primary_group(count, scales, config, seed, device):
    """Try ten crop areas and aspect ratios. Fall back to the full image."""
    aug = config["augmentation"]
    rng = torch.Generator(device=device).manual_seed(seed)
    rows = count * len(scales)

    def random(*shape):
        return torch.rand(shape, generator=rng, device=device)

    proposals = random(rows, 10, 4)
    bounds = torch.tensor(scales, device=device).repeat(count, 1)
    area = (
        (bounds[:, 0, None] + proposals[:, :, 0] * (bounds[:, 1] - bounds[:, 0])[:, None]) * 96 * 96
    )
    aspect = (math.log(0.75) + proposals[:, :, 1] * (math.log(4 / 3) - math.log(0.75))).exp()
    widths = (area * aspect).sqrt().round().long()
    heights = (area / aspect).sqrt().round().long()
    fits = (widths >= 1) & (widths <= 96) & (heights >= 1) & (heights <= 96)
    rows_index = torch.arange(rows, device=device)
    first = fits.int().argmax(1)
    fallback = ~fits.any(1)
    width = torch.where(fallback, 96, widths[rows_index, first])
    height = torch.where(fallback, 96, heights[rows_index, first])
    top = (proposals[rows_index, first, 2] * (97 - height)).floor().long()
    left = (proposals[rows_index, first, 3] * (97 - width)).floor().long()
    flip = random(rows) < aug["horizontal_flip"]
    crop = torch.stack((top, left, height, width, flip.long()), 1).int()
    settings = _photo_parameters((rows,), aug, random, aug["gaussian_blur_sigma"], device)
    return crop.reshape(count, -1, 5), settings.reshape(count, -1, 12)


def _photo_parameters(shape, aug, random, sigma, device):
    """Store jitter permutation/factors, grayscale, blur, sigma and solarization."""
    params = torch.zeros(*shape, 12, device=device)
    enabled = random(*shape) < aug["color_jitter_probability"]
    order = random(*shape, 4).argsort(-1)
    params[..., :4] = torch.where(enabled[..., None], order, -1)
    factors = (2 * random(*shape, 4) - 1) * params.new_tensor(aug["color_jitter"])
    factors[..., :3] += 1
    params[..., 4:8] = factors
    params[..., 8] = random(*shape) < aug["grayscale"]
    params[..., 9] = random(*shape) < aug["gaussian_blur_probability"]
    params[..., 10] = sigma[0] + (sigma[1] - sigma[0]) * random(*shape)
    params[..., 11] = random(*shape) < aug["solarize_probability"]
    return params


def primary_parameters(config, step, device):
    count, scales, aug = config["batch_size"], config["view_scales"], config["augmentation"]
    # Historical view additions retained independent random streams for the final pairs.
    groups = [
        _primary_group(count, group, config, 84042 + step + i * 1_000_000_000, device)
        for i, group in enumerate((scales[:4], scales[4:6], scales[6:8]))
    ]
    boxes, settings = (torch.cat(parts, dim=1) for parts in zip(*groups))
    rng = torch.Generator(device=device).manual_seed(aug["d4_seed"] + step)
    shape = (count, config["views"], 1)
    enabled = torch.rand(shape, device=device, generator=rng) < aug["p_d4"]
    turns = torch.randint(4, shape, device=device, dtype=boxes.dtype, generator=rng)
    vertical_flip = torch.randint(2, shape, device=device, dtype=boxes.dtype, generator=rng)
    boxes = torch.cat((boxes, turns * enabled, vertical_flip * enabled), dim=-1)
    low, high = aug["gaussian_blur_sigma"]
    local_low, local_high = aug["local_blur_sigma"]
    settings[:, 2:, 10].sub_(low).mul_((local_high - local_low) / (high - low)).add_(local_low)
    return boxes, settings


def secondary_parameters(config, step, device, local):
    """Secondary color transform and the two smooth mixing fields for each view."""
    aug = config["augmentation"]
    offset = 1_000_000_000 if local else 0
    rng = torch.Generator(device=device).manual_seed(aug["sub_photo_seed"] + offset + step)

    def random(*shape):
        return torch.rand(shape, generator=rng, device=device)

    shape = (config["batch_size"], 6 if local else 2)
    prefix = "local_" if local else ""
    enabled = random(*shape) < aug[prefix + "sub_photo_probability"]
    sigma = aug["local_blur_sigma" if local else "gaussian_blur_sigma"]
    settings = _photo_parameters(shape, aug, random, sigma, device)
    side = 2 if local else 3
    logits = torch.randn(*shape, 2, side, side, device=device, generator=rng)
    return enabled, settings, logits

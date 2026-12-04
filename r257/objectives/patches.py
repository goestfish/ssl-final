"""Dense correspondence, visible-only covariance sampling, and patch diagnostics."""

import torch
import torch.distributed as dist

from ..geometry import sample_target, sample_visible, source_centers
from .distributed import sum_ranks, world_size
from .sacreg import full_oas_kl


def error_sum(source, aligned, valid):
    mse = (source.float() - aligned).square().mean(dim=2)
    return (mse * valid).sum(), valid.sum()


def agreement_sums(glob, loc, boxes, mask, *, distributed=False, log_step=False):
    """Visible globals agree. Masked sites predict their cutout and the other visible global."""
    global_points = source_centers(boxes[:2], *glob.shape[-2:])
    local_points = source_centers(boxes[2:], *loc.shape[-2:])
    visible, masked, local, coverage = [], [], [], []
    for src, tgt in ((0, 1), (1, 0)):
        view = slice(src, src + 1)
        points = tuple(coord[view] for coord in global_points)
        other, other_valid = sample_visible(glob[tgt], mask[tgt], boxes[tgt], points)
        visible.append(error_sum(glob[view], other, other_valid & ~mask[view]))

        # Each masked cell uses whichever of its two teachers can observe its position.
        cutout, cutout_valid = sample_target(loc[src].detach(), boxes[2 + src], points)
        n_teachers = other_valid.float() + cutout_valid
        target = other.detach() * other_valid[:, :, None] + cutout * cutout_valid[:, :, None]
        target = target / n_teachers.clamp_min(1)[:, :, None]
        keep = (other_valid | cutout_valid) & mask[view]
        masked.append(error_sum(glob[view], target, keep))
        if log_step:
            coverage.append(
                torch.stack(
                    (
                        (cutout_valid & mask[view]).sum(),
                        (other_valid & mask[view]).sum(),
                        keep.sum(),
                        mask[view].sum(),
                    )
                )
            )

    for tgt in (0, 1):
        target, keep = sample_visible(glob[tgt].detach(), mask[tgt], boxes[tgt], local_points)
        local.append(error_sum(loc, target, keep))

    metrics = {}
    if log_step:
        observed = sum_ranks(torch.stack(coverage).sum(0).float(), distributed)
        ratios = observed[:3] / observed[3].clamp_min(1)
        metrics.update(
            zip(
                (
                    "mask_local_coverage_fraction",
                    "mask_other_global_coverage_fraction",
                    "mask_fused_coverage_fraction",
                ),
                ratios,
            )
        )
        mapped, inside = sample_target(
            mask[0, :, None], boxes[0], tuple(p[1:] for p in global_points)
        )
        overlap = ((mapped[:, :, 0] > 0) & inside & mask[1:]).sum()
        counts = sum_ranks(torch.stack((overlap, mask[1].sum())).float(), distributed)
        metrics["g0_g1_mask_overlap_fraction"] = counts[0] / counts[1].clamp_min(1)

    sums, counts = [], []
    for first, second in (visible, masked, local):
        sums.append(first[0] + second[0])
        counts.append(first[1] + second[1])
    return torch.stack(sums), torch.stack(counts), metrics


def sampled_visible_rows(glob, loc, mask, seed, world=1, rank=0):
    """Draw four distinct visible cells from each global and one cell from each local."""
    views, batch, channels, height, width = glob.shape
    local_views, local_batch, local_channels, local_h, local_w = loc.shape
    if world < 1 or not 0 <= rank < world:
        raise ValueError("Invalid sampling rank/world")
    if (
        views != 2
        or local_views != 6
        or (local_batch, local_channels) != (batch, channels)
        or mask.shape != (views, batch, height, width)
        or mask.dtype != torch.bool
        or height * width < 4
    ):
        raise ValueError("Invalid patch maps or global visibility mask")
    rng = torch.Generator(device=glob.device).manual_seed(seed)
    shard = slice(rank * batch, (rank + 1) * batch)
    # Draw for the full logical batch on each rank to keep sampling independent of sharding.
    keys = torch.rand(views, batch * world, height * width, device=glob.device, generator=rng)
    top = keys[:, shard].masked_fill(mask.flatten(-2), -1.0).topk(4, dim=-1)
    torch._assert_async(
        (top.values[..., -1] >= 0).all(), "Each global needs at least four visible cells"
    )
    global_indices = top.indices[:, :, None].expand(-1, -1, channels, -1)
    global_cells = glob.flatten(-2).gather(-1, global_indices)
    global_cells = global_cells.permute(1, 0, 3, 2).reshape(batch, views * 4, channels)

    indices = torch.randint(
        local_h * local_w, (local_views, batch * world, 1), device=loc.device, generator=rng
    )
    local_indices = indices[:, shard, None].expand(-1, -1, channels, -1)
    local_cells = loc.flatten(-2).gather(-1, local_indices)
    local_cells = local_cells.permute(1, 0, 3, 2).reshape(batch, local_views, channels)
    return torch.cat((global_cells, local_cells), dim=1).reshape(-1, channels).float()


def dense_kl_groups(rows, epsilon, *, return_info=False):
    """Gathered image-major rows retain group identity across all ranks."""
    packed = rows.reshape(-1, 14, rows.shape[-1])
    g0 = packed[:, :4].reshape(-1, rows.shape[-1])
    g1 = packed[:, 4:8].reshape(-1, rows.shape[-1])
    loc = packed[:, 8:].reshape(-1, rows.shape[-1])
    globals_kl, globals_rho, globals_info = full_oas_kl(
        torch.stack((g0, g1)), epsilon, return_info=True
    )
    locals_kl, locals_rho, locals_info = full_oas_kl(loc[None], epsilon, return_info=True)
    kl = 0.25 * globals_kl.sum() + 0.50 * locals_kl[0]
    rho = 0.25 * globals_rho.sum() + 0.50 * locals_rho[0]
    details = dict(
        dense_kl_g0=globals_kl[0],
        dense_kl_g1=globals_kl[1],
        dense_kl_loc=locals_kl[0],
        dense_oas_g0=globals_rho[0],
        dense_oas_g1=globals_rho[1],
        dense_oas_loc=locals_rho[0],
        dense_oas=rho,
    )
    if return_info:
        return kl, details, torch.cat((globals_info, locals_info))
    return kl, details


@torch.no_grad()
def overlap_metrics(glob, loc, mask, counts, distributed):
    world = world_size(distributed)
    global_candidates = mask.numel() * world
    local_candidates = 2 * loc.shape[0] * loc.shape[1] * loc.shape[-2] * loc.shape[-1] * world
    power = glob.detach().float().square().mean((2, 3, 4))
    avg = sum_ranks(power.mean(), distributed) / world
    peak = power.max()
    if world > 1:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return dict(
        global_vis_overlap_fraction=counts[0] / global_candidates,
        local_vis_overlap_fraction=counts[1] / local_candidates,
        patch_global_rms=avg.sqrt(),
        max_image_patch_global_rms=peak.sqrt(),
    )


@torch.no_grad()
def split_patch_rms(glob, mask, distributed):
    # Include every cell from both global views. Sum energy and counts across
    # ranks before dividing because each shard has a different masked area.
    energy = glob.detach().float().square().mean(dim=2)
    totals = torch.stack(
        (
            energy.masked_fill(mask, 0).sum(),
            energy.masked_fill(~mask, 0).sum(),
            (~mask).sum(),
            mask.sum(),
        )
    )
    vis_energy, mask_energy, n_vis, n_mask = sum_ranks(totals, distributed)
    return dict(
        patch_global_vis_rms=(vis_energy / n_vis.clamp_min(1)).sqrt(),
        patch_global_mask_rms=(mask_energy / n_mask.clamp_min(1)).sqrt(),
        patch_global_mask_fraction=n_mask / (n_vis + n_mask),
    )

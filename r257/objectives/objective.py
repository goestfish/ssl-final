"""Image and patch agreement with SACReg or 3-tap DR-CR and two-scale projector spreading."""

import torch
import torch.distributed as dist

from .distributed import gather_rows, sum_ranks, world_size
from .patches import (
    agreement_sums,
    dense_kl_groups,
    overlap_metrics,
    sampled_visible_rows,
    split_patch_rms,
)
from .sacreg import ImageObjective
from .spreading import grouped_patch_spread, image_spread


class Objective(ImageObjective):
    def __init__(self, plan):
        super().__init__(plan)
        self.spread = plan["two_scale"]

    def image(self, features, step, distributed):
        total, terms, carry = super().image(features, step, distributed)
        live = carry[0] if self.dual_taps else carry
        z = features["z"]
        query = torch.stack((z[:2].mean(0), z[2:].mean(0)), dim=1)
        bank = live[:, :, : z.shape[-1]]
        if step:
            bank = torch.cat((bank, self.previous[:, :, : z.shape[-1]].detach()), dim=0)
        first_image = dist.get_rank() * query.size(0) if world_size(distributed) > 1 else 0
        spread, global_spread, local_spread, nearest = image_spread(
            query, bank, first_image, self.spread["tau"]
        )
        weighted = self.spread["weights"]["z"] * spread
        terms.update(
            z_local_spread=spread,
            z_local_spread_global=global_spread,
            z_local_spread_local=local_spread,
            z_nn1_cos_global=nearest,
            weighted_z_spread=weighted,
        )
        return total + weighted, terms, carry

    def forward(self, features, boxes, mask, step, *, distributed=True, log_step=False):
        image, terms, carry = self.image(features, step, distributed)
        terms["image_loss"] = image
        glob, loc = features["patch_global"], features["patch_local"]
        world = world_size(distributed)
        rank = dist.get_rank() if world > 1 else 0
        sums, counts, coverage = agreement_sums(
            glob, loc, boxes, mask, distributed=distributed, log_step=log_step
        )
        terms.update(coverage)
        if log_step:
            view_applications = mask.flatten(-2).any(-1).sum(1)
            counts = torch.cat(
                (counts, mask.sum().reshape(1), view_applications, mask.sum(dim=(1, 2, 3)))
            )
        counts = sum_ranks(counts, distributed)
        visible_mse, masked_mse, local_mse = sums * world / counts[:3].clamp_min(1)
        dense = self.plan["dense"]
        share = dense["agreement_weights"]
        agreement = (
            share["visible"] * visible_mse
            + share["masked"] * masked_mse
            + share["local"] * local_mse
        )

        # Both patch losses use the same sampled sites and differentiable all-gather.
        rows = sampled_visible_rows(glob, loc, mask, dense["sample_seed"] + step, world, rank)
        population = gather_rows(rows.flatten()).reshape(-1, rows.size(-1)) if distributed else rows
        kl, details, dense_info = dense_kl_groups(
            population, self.config["epsilon"], return_info=True
        )
        batch = glob.shape[1]
        patch_spread, spreads = grouped_patch_spread(
            rows, population, rank * batch, self.spread["tau"], dense["group_weights"]
        )
        weights = self.config["weights"]
        dense_loss = (
            weights["invariance"] * agreement
            + weights["z"] * kl
            + self.spread["weights"]["patch_z"] * patch_spread
        )
        weighted_dense = dense["weight"] * dense_loss
        dense_failures = dense_info.ne(0).sum()
        total = torch.where(
            dense_failures == 0, image + weighted_dense, torch.full_like(image, float("nan"))
        )
        if log_step:
            patch_weight = dense["weight"] * self.spread["weights"]["patch_z"]
            terms.update(
                details,
                dense_mse=agreement,
                dense_vis_mse=visible_mse,
                dense_mask_mse=masked_mse,
                dense_global_mse=0.5 * (visible_mse + masked_mse),
                dense_loc_mse=local_mse,
                mask_vis_overlap_fraction=counts[1] / counts[3].clamp_min(1),
                dense_kl=kl,
                dense_loss=dense_loss,
                weighted_dense_loss=weighted_dense,
                patch_z_local_spread=patch_spread,
                patch_z_spread_g0=spreads["g0"],
                patch_z_spread_g1=spreads["g1"],
                patch_z_spread_local=spreads["loc"],
                weighted_patch_z_spread=patch_weight * patch_spread,
                cholesky_failures=(self._image_chol_failures + dense_failures).float(),
            )
            n_images = batch * world
            for view in (0, 1):
                terms[f"g{view}_mask_rate"] = counts[4 + view] / n_images
                terms[f"g{view}_masked_cell_fraction"] = counts[6 + view] / (
                    n_images * mask.size(-2) * mask.size(-1)
                )
            terms.update(overlap_metrics(glob, loc, mask, counts[:3:2], distributed))
            terms.update(split_patch_rms(glob, mask, distributed))
        return total, terms, carry

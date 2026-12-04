"""The four-stage r257 backbone and its training-only heads."""

import torch
from torch import nn

from .attention import Attention, PositionalPool
from .blocks import PolyphaseDownsampler, ProjectedConv, ResidualBlock, Stage
from .prelu import RMSPReLU
from .primitives import (
    MPConv2d,
    MPLeakyReLU,
    MPLinear,
    MPWeight,
    ScaledLinear,
    reuse_projections,
    rms_unit,
)


class Backbone(nn.Module):
    def __init__(self, plan):
        super().__init__()
        width = plan["width"]
        self.out_dim = 688
        self.stem = nn.Sequential(
            MPConv2d(3, width, 3, stride=1, padding=1, centered=False), MPLeakyReLU()
        )
        all_blocks = []
        for stage, count in enumerate(plan["layers"], 1):
            channels = width * 2 ** (stage - 1)
            blocks = []
            for index in range(count):
                if index and stage >= 3:
                    blocks.append(Attention(channels))
                blocks.append(ResidualBlock(channels))
            setattr(self, f"layer{stage}", Stage(blocks))
            all_blocks.extend(blocks)
            if stage < 4:
                setattr(self, f"down{stage}{stage + 1}", PolyphaseDownsampler(channels))
        schedule = plan["drop_path"]
        for block, p in zip(
            all_blocks,
            torch.linspace(schedule["start"], schedule["end"], schedule["sublayers"]).tolist(),
            strict=True,
        ):
            block.drop_probability = p
        for block in self.modules():
            if isinstance(block, RMSPReLU):
                block.use_fused = plan.get("speed", {}).get("triton_prelu", True)
        self.pool = PositionalPool(8 * width, plan["attention_pool"])

    def stages(self, x, *, allow_drop_path: bool = True):
        x = self.layer1(x, allow_drop_path=allow_drop_path)
        x = self.layer2(self.down12(x), allow_drop_path=allow_drop_path)
        s3 = self.layer3(self.down23(x), allow_drop_path=allow_drop_path)
        s4 = self.layer4(self.down34(s3), allow_drop_path=allow_drop_path)
        return s3, s4

    def maps(self, images, *, allow_drop_path: bool = True):
        x = self.stem(images.contiguous(memory_format=torch.channels_last))
        return self.stages(x, allow_drop_path=allow_drop_path)

    def forward(self, images):
        _, s4 = self.maps(images)
        return self.pool(s4)


def normalization_operations(model):
    """Build the post-step projections in the recorded parameter order."""
    operations = []
    residual_projections = []
    for module in model.modules():
        if isinstance(module, (MPWeight, PositionalPool)):
            operations.append(module.normalize_weight_)
        elif isinstance(module, Attention):
            operations.append(module.normalize_tokens_)
        elif isinstance(module, ResidualBlock):
            residual_projections.append(module.normalize_following_weights_)
    return tuple(operations + residual_projections)


def visible_mean(features, visible):
    count = visible.sum((1, 2)).clamp_min(1)
    return (features.float() * visible[:, None]).sum((2, 3)) / count[:, None]


class Encoder(nn.Module):
    """Live multi-view encoder with shared image and patch projectors."""

    def __init__(self, config):
        super().__init__()
        self.backbone = Backbone(config)
        self.projector = nn.Sequential(
            MPLinear(688, 2048, bias=False),
            MPLeakyReLU(),
            MPLinear(2048, 2048, bias=False),
            MPLeakyReLU(),
            ScaledLinear(2048, 128),
        )
        self.patch_projector = nn.Sequential(
            MPLinear(416, 512, bias=False),
            MPLeakyReLU(),
            ScaledLinear(512, 128),
        )
        # Match the recorded initialization stream before drawing the learned mask token.
        # The reference consumed these two normal draws at this point.
        torch.randn(192, 128)
        torch.randn(256, 128)
        self.to(memory_format=torch.channels_last)
        self._normalizations = normalization_operations(self)
        self.mask_token = nn.Parameter(torch.randn(config["width"]))
        self.normalize_weights_()
        self.weight_cache = config.get("speed", {}).get("weight_cache", True)
        # The mean-projection on flattened pointwise filters produces contiguous gradients.
        with torch.no_grad():
            for layer in self.modules():
                if isinstance(layer, ProjectedConv) and layer.weight.shape[-2:] == (1, 1):
                    parameter = layer.weight
                    dense = torch.empty_like(parameter, memory_format=torch.contiguous_format)
                    parameter.set_(dense.copy_(parameter))

    @torch.no_grad()
    def normalize_weights_(self):
        for normalize in self._normalizations:
            normalize()
        self.mask_token.copy_(rms_unit(self.mask_token.float(), fp32_norm=True))

    def masked_maps(self, images, spatial_mask):
        """Replace selected pixels before the stem and their stem outputs afterwards."""
        mask = spatial_mask.flatten(0, 1)[:, None].repeat_interleave(8, -2).repeat_interleave(8, -1)
        images = images.masked_fill(mask, 0.0).contiguous(memory_format=torch.channels_last)
        stem = self.backbone.stem(images)
        token = (
            rms_unit(self.mask_token.float(), fp32_norm=True).reshape(1, -1, 1, 1).to(stem.dtype)
        )
        hidden = torch.where(mask, token, stem).contiguous(memory_format=torch.channels_last)
        return self.backbone.stages(hidden)

    def patches(self, stage4):
        return self.patch_projector(stage4.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, globals_, locals_, mask):
        """Encode views [V,B,3,H,W] and a Boolean global mask [2,B,12,12]."""
        with reuse_projections(self.weight_cache):
            groups = []
            features = {}
            for name, views in (("global", globals_), ("local", locals_)):
                flat = views.flatten(0, 1)
                if name == "global":
                    stage3, stage4 = self.masked_maps(flat, mask)
                    hidden = mask.flatten(0, 1)
                    visible = ~hidden
                    visible3 = visible.repeat_interleave(2, -2).repeat_interleave(2, -1)
                    taps = (
                        self.backbone.pool(stage4, mask=hidden),
                        visible_mean(stage3, visible3),
                        visible_mean(stage4, visible),
                    )
                else:
                    stage3, stage4 = self.backbone.maps(flat)
                    taps = (
                        self.backbone.pool(stage4),
                        stage3.float().mean((2, 3)),
                        stage4.float().mean((2, 3)),
                    )
                shape = views.shape[:2]
                groups.append(tuple(value.unflatten(0, shape) for value in taps))
                features["patch_" + name] = self.patches(stage4).unflatten(0, shape)

            pooled, stage3, stage4 = (torch.cat(parts) for parts in zip(*groups))
            z = self.projector(pooled.flatten(0, 1)).float().unflatten(0, pooled.shape[:2])
            return dict(
                features,
                h=pooled.float(),
                stage3=stage3,
                stage4=stage4,
                z=z,
            )

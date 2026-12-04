"""Linear DC gain of the gated residual filters, measured on constant spatial input."""

import math

import torch


@torch.no_grad()
def dc_gains(backbone):
    gains = {}
    for stage, index in ((2, 1), (3, 4), (4, 2), (4, 4)):
        block = getattr(backbone, f"layer{stage}").blocks[index]
        expand = block.conv1.weight.detach().float().cpu().flatten(1)
        expand = expand - expand.mean(1, keepdim=True)
        scale = math.sqrt(expand.shape[1])
        expand = expand / (1e-4 + expand.norm(dim=1, keepdim=True) / scale) / scale
        spatial = block.conv2.weight.detach().float().cpu()
        hidden, group = spatial.shape[:2]
        dc = spatial.reshape(hidden // group, group, group, 9).sum(-1) / math.sqrt(9 * group)
        project = block.conv3.weight.detach().float().cpu().flatten(1) / math.sqrt(hidden)
        gate = (block.gate.Value.detach().float().cpu() / math.sqrt(hidden)).tanh()
        operator = (gate[:, None] * project) @ torch.block_diag(*dc.unbind()) @ expand
        gains[f"L{stage}.b{index}"] = torch.linalg.svdvals(operator)[0].item()
    return gains

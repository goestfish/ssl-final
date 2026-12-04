"""One r257 update, in the order used by the archived training run."""

import math

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import checkpoints
from .config import ema_decay, learning_rate
from .data import Views
from .model import EMABackbone, Encoder
from .objectives import Objective


class Trainer:
    def __init__(self, config, pixels, device):
        self.config = config
        self.device = device
        self.distributed = dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world = dist.get_world_size() if self.distributed else 1
        self.model = Encoder(config).to(device)
        self.views = Views(config, pixels, device)
        self.network = self.model
        if self.distributed:
            self.network = DistributedDataParallel(
                self.model,
                device_ids=[device.index] if device.type == "cuda" else None,
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
                static_graph=True,
                bucket_cap_mb=config["speed"]["bucket_cap_mb"],
            )
        self.objective = Objective(config).to(device)
        self.ema = EMABackbone.from_live(self.model.backbone)
        if device.type == "cuda":
            torch.cuda.manual_seed(config["seed"] + 1009 * self.rank)
        elif self.distributed:
            # Keep the model initialization identical and stochastic-depth draws rank-specific.
            torch.manual_seed(config["seed"] + 1009 * self.rank)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config["lr"],
            betas=tuple(config["optimizer"]["betas"]),
            eps=config["optimizer"]["eps"],
            weight_decay=config["weight_decay"],
            fused=device.type == "cuda",
        )
        self.step = 0

    def update(self, ids, *, log):
        batch = self.config["batch_size"] // self.world
        start = batch * self.rank
        glob, loc, boxes, mask = self.views(ids[start : start + batch], self.step, start)
        lr = learning_rate(self.config, self.step)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            features = self.network(glob, loc, mask)
        loss, terms, live = self.objective(
            features, boxes, mask, self.step, distributed=self.distributed, log_step=log
        )
        loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        norm = torch.nn.utils.get_total_norm(grads, foreach=True)
        finite = torch.stack((loss.detach(), norm)).isfinite().all().int()
        if self.distributed:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError(f"Nonfinite loss or gradient at update {self.step + 1}")

        self.optimizer.step()
        self.model.normalize_weights_()
        self.step += 1
        tau = ema_decay(self.config, self.step)
        self.ema.update(self.model.backbone, tau)
        self.objective.commit(live, self.step)
        if log:
            terms = {"loss": loss, "gradient_norm": norm, **terms}
            values = torch.stack([v.detach() for v in terms.values()])
            if self.distributed:
                dist.all_reduce(values)
                values /= self.world
            scalars = dict(zip(terms, values.tolist()))
            if not all(math.isfinite(value) for value in scalars.values()):
                raise FloatingPointError(f"Nonfinite logged training metric at step {self.step}")
            return {
                "step": self.step,
                "lr": lr,
                "ema_tau": tau,
                **scalars,
            }

    def save(self, directory, archive):
        checkpoints.save(
            directory,
            self.step,
            self.config,
            self.model,
            self.ema,
            self.objective,
            self.optimizer,
            self.device,
            archive=archive,
        )

    def restore(self, state):
        self.step = checkpoints.restore(
            state, self.model, self.ema, self.objective, self.optimizer, self.device
        )

from __future__ import annotations

import bisect
import math


class IterationLRScheduler:
    """ALTER-dualtrack scheduler, updated before every optimizer step."""

    def __init__(self, optimizer, total_steps, mode="cos", base_lr=1e-4,
                 target_lr=1e-5, warmup_steps=0, warmup_from=0.,
                 decay_factor=.1, milestones=(.3, .6, .9),
                 poly_power=2., lr_decay=.98, steps_per_epoch=1):
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.mode = mode
        self.base_lr, self.target_lr = float(base_lr), float(target_lr)
        self.warmup_steps, self.warmup_from = int(warmup_steps), float(warmup_from)
        self.decay_factor, self.milestones = float(decay_factor), tuple(milestones)
        self.poly_power, self.lr_decay = float(poly_power), float(lr_decay)
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.current_step, self.lr = 0, self.base_lr
        self.lr_scale = 1.

    def set_scale(self, scale):
        if scale <= 0 or not math.isfinite(scale):
            raise ValueError("learning-rate scale must be finite and positive")
        self.lr_scale = float(scale)

    def step(self):
        self.current_step += 1
        step = min(self.current_step, self.total_steps)
        if self.warmup_steps > 0 and step < self.warmup_steps:
            ratio = step / self.warmup_steps
            lr = self.warmup_from + (self.base_lr - self.warmup_from) * ratio
        else:
            denominator = max(1, self.total_steps - self.warmup_steps)
            progress = min(1., max(0., (step - self.warmup_steps) / denominator))
            if self.mode == "cos":
                lr = self.target_lr + (self.base_lr - self.target_lr) * (
                    1 + math.cos(math.pi * progress)) / 2
            elif self.mode == "step":
                count = bisect.bisect_left(self.milestones, progress)
                lr = self.base_lr * self.decay_factor ** count
            elif self.mode == "poly":
                lr = self.target_lr + (self.base_lr - self.target_lr) * (
                    1 - progress) ** self.poly_power
            elif self.mode == "linear":
                lr = self.target_lr + (self.base_lr - self.target_lr) * (1-progress)
            elif self.mode == "decay":
                epoch = step // self.steps_per_epoch
                lr = self.base_lr * self.lr_decay ** epoch
            elif self.mode == "constant":
                lr = self.base_lr
            else:
                raise ValueError(f"未知学习率调度: {self.mode}")
        lr *= self.lr_scale
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.lr = lr
        return lr

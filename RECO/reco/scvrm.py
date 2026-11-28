from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def scvrm_vicinal_connectome(fc, target, eta=1., zeta=1., generator=None):
    """Sample SCVRM neighbours while preserving FC symmetry and diagonal."""
    if eta <= 0 or zeta < 0:
        raise ValueError("SCVRM requires eta > 0 and zeta >= 0.")
    batch, nodes, other_nodes = fc.shape
    if nodes != other_nodes:
        raise ValueError("SCVRM connectome input must be square.")
    random_direction = torch.rand(fc.shape, dtype=fc.dtype, device=fc.device,
                                  generator=generator)
    random_direction = (random_direction + random_direction.transpose(1, 2)) / 2
    eye = torch.eye(nodes, dtype=torch.bool, device=fc.device).unsqueeze(0)
    random_direction = random_direction.masked_fill(eye, 0.)
    direction_norm = random_direction.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
    radius_ratio = 1. + zeta * torch.rand(
        batch, dtype=fc.dtype, device=fc.device, generator=generator)
    radius = radius_ratio * math.sqrt(fc[0].numel())
    noise = random_direction * (radius / direction_norm)[:, None, None]
    vicinal_fc = fc.detach() + noise

    # Equations (8), (9), and (13) from the public SCVRM implementation.
    smoothing = 1. - torch.exp(-(radius_ratio / eta).pow(2))
    one_hot = F.one_hot(target, num_classes=2).to(dtype=fc.dtype)
    soft_target = ((1. - smoothing[:, None]) * one_hot +
                   smoothing[:, None] / one_hot.shape[1])
    return vicinal_fc, soft_target, smoothing

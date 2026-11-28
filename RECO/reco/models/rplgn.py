from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel


class MeanSAGEConv(nn.Module):
    """GraphSAGE mean aggregation implemented with native PyTorch."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(2 * in_features, out_features)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        source, target = edge_index
        aggregate = torch.zeros_like(x)
        aggregate.index_add_(0, target, x[source])
        degree = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        degree.index_add_(0, target, torch.ones_like(target, dtype=x.dtype))
        aggregate = aggregate / degree.clamp_min(1).unsqueeze(1)
        return self.linear(torch.cat((x, aggregate), dim=1))


class ResidualSAGEBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float):
        super().__init__()
        self.conv = MeanSAGEConv(in_features, out_features)
        self.skip = (nn.Identity() if in_features == out_features else
                     nn.Linear(in_features, out_features))
        self.linear = nn.Linear(out_features, out_features)
        self.norm = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        update = self.linear(self.conv(x, edge_index))
        return self.dropout(self.norm(F.leaky_relu(
            update + self.skip(x), negative_slope=.2)))


class VariationalLastLayer(nn.Module):
    """Deterministic moment approximation to a diagonal Bayesian last layer."""

    def __init__(self, in_features=32, out_features=2, prior_scale=1.):
        super().__init__()
        self.weight_mean = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -3.))
        self.bias_mean = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), -3.))
        self.prior_scale = float(prior_scale)
        nn.init.xavier_normal_(self.weight_mean)

    def _scale(self):
        return F.softplus(self.weight_rho), F.softplus(self.bias_rho)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_scale, bias_scale = self._scale()
        mean = F.linear(x, self.weight_mean, self.bias_mean)
        variance = F.linear(x.square(), weight_scale.square(),
                            bias_scale.square()).clamp_min(1e-8)
        return mean / torch.sqrt(1. + math.pi * variance / 8.)

    def kl_divergence(self) -> torch.Tensor:
        weight_scale, bias_scale = self._scale()
        prior_var = self.prior_scale ** 2

        def diagonal_kl(mean, scale):
            return .5 * torch.sum(
                (mean.square() + scale.square()) / prior_var - 1.
                + math.log(prior_var) - 2. * torch.log(scale)
            )

        return diagonal_kl(self.weight_mean, weight_scale) + diagonal_kl(
            self.bias_mean, bias_scale)


class RPLGN(BaseModel):
    """RP-LGN adapted to RECO's dense-connectome model interface."""

    def __init__(self, node_count: int, dropout=.5,
                 posterior_weight=1. / 1035):
        super().__init__()
        if node_count != 200:
            raise ValueError("RP-LGN默认基底仅支持与Com-BrainTF相同的CC200数据。")
        self.node_count = node_count
        self.posterior_weight = float(posterior_weight)
        self.line_conv1 = ResidualSAGEBlock(node_count + 1, 256, dropout)
        self.line_conv2 = ResidualSAGEBlock(256, 64, dropout)
        self.projector = nn.Sequential(
            nn.Linear(node_count * 64, 256),
            nn.LeakyReLU(.2),
            nn.Dropout(dropout),
            nn.Linear(256, 32),
            nn.LeakyReLU(.2),
        )
        self.posterior = VariationalLastLayer(32, 2)

    def _line_graph(self, connectivity: torch.Tensor):
        batch_size, node_count, _ = connectivity.shape
        distance = torch.cdist(connectivity, connectivity)
        eye = torch.eye(node_count, dtype=torch.bool,
                        device=connectivity.device).unsqueeze(0)
        neighbor = distance.masked_fill(eye, float("inf")).argmin(dim=-1)
        source = torch.arange(node_count, device=connectivity.device).expand(
            batch_size, node_count)
        batch_index = torch.arange(batch_size, device=connectivity.device)[:, None]
        endpoint_sum = connectivity + connectivity[batch_index, neighbor]
        edge_weight = connectivity[batch_index, source, neighbor].abs().unsqueeze(-1)
        line_features = torch.cat((endpoint_sum, edge_weight), dim=-1).reshape(
            batch_size * node_count, node_count + 1)

        si, sj = source.unsqueeze(2), source.unsqueeze(1)
        ti, tj = neighbor.unsqueeze(2), neighbor.unsqueeze(1)
        shared = (si == sj) | (si == tj) | (ti == sj) | (ti == tj)
        shared &= ~eye
        graph, line_i, line_j = shared.nonzero(as_tuple=True)
        line_edges = torch.stack((graph * node_count + line_i,
                                  graph * node_count + line_j), dim=0)
        return line_features, line_edges

    def forward(self, time_seires: torch.Tensor,
                node_feature: torch.Tensor):
        del time_seires
        line_features, line_edges = self._line_graph(node_feature)
        line_features = self.line_conv1(line_features, line_edges)
        line_features = self.line_conv2(line_features, line_edges)
        embedding = self.projector(line_features.reshape(len(node_feature), -1))
        return self.posterior(embedding), None

    def regularization_loss(self):
        return self.posterior_weight * self.posterior.kl_divergence()

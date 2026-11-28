import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer
from omegaconf import DictConfig
from .base import BaseModel


class GraphTransformer(BaseModel):

    def __init__(self, cfg: DictConfig):

        super().__init__()

        self.attention_list = nn.ModuleList()
        self.readout = cfg.model.readout
        self.node_num = cfg.dataset.node_sz

        for _ in range(cfg.model.self_attention_layer):
            self.attention_list.append(
                TransformerEncoderLayer(d_model=cfg.dataset.node_feature_sz, nhead=4, dim_feedforward=1024,
                                        batch_first=True)
            )

        final_dim = cfg.dataset.node_feature_sz

        if self.readout == "concat":
            self.dim_reduction = nn.Sequential(
                nn.Linear(cfg.dataset.node_feature_sz, 8),
                nn.LeakyReLU()
            )
            final_dim = 8 * self.node_num

        elif self.readout == "sum":
            self.norm = nn.BatchNorm1d(cfg.dataset.node_feature_sz)

        # ASD diagnosis uses two classes by default.  Auxiliary tasks such as
        # site prediction can override this without maintaining a second copy
        # of the GraphTransformer backbone.
        num_classes = int(cfg.model.get("num_classes", 2))
        self.fc = nn.Sequential(
            nn.Linear(final_dim, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 32),
            nn.LeakyReLU(),
            nn.Linear(32, num_classes)
        )

    def forward_features(self, time_seires, node_feature):
        """Return the 32-D graph representation before the final classifier."""
        bz, _, _, = node_feature.shape

        for atten in self.attention_list:
            node_feature = atten(node_feature)

        if self.readout == "concat":
            node_feature = self.dim_reduction(node_feature)
            node_feature = node_feature.reshape((bz, -1))

        elif self.readout == "mean":
            node_feature = torch.mean(node_feature, dim=1)
        elif self.readout == "max":
            node_feature, _ = torch.max(node_feature, dim=1)
        elif self.readout == "sum":
            node_feature = torch.sum(node_feature, dim=1)
            node_feature = self.norm(node_feature)

        for layer in list(self.fc.children())[:-1]:
            node_feature = layer(node_feature)
        return node_feature

    def classify_features(self, graph_feature):
        return self.fc[-1](graph_feature)

    def forward(self, time_seires, node_feature):
        return self.classify_features(
            self.forward_features(time_seires, node_feature))

    def get_attention_weights(self):
        return [atten.get_attention_weights() for atten in self.attention_list]

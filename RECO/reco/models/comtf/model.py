import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer
from .ptdec import DEC
from typing import List
from .components import InterpretableTransformerEncoder
from omegaconf import DictConfig
from ..base import BaseModel
from ..hmagpc import AAL_NODE_LIST_116, CC200_8COMM_NODE_LIST


class TransPoolingEncoder(nn.Module):
    """
    Transformer encoder with Pooling mechanism.
    Input size: (batch_size, input_node_num, input_feature_size)
    Output size: (batch_size, output_node_num, input_feature_size)
    """

    def __init__(self, input_feature_size, input_node_num, hidden_size, output_node_num,
                 pooling=True, orthogonal=True, freeze_center=False,
                 project_assignment=True, nHead=4, local_transformer=False,
                 community_count=8):
        super().__init__()
        self.transformer = InterpretableTransformerEncoder(d_model=input_feature_size, nhead=nHead,
                                                           dim_feedforward=hidden_size,
                                                           batch_first=True)

        self.local_transformer = local_transformer
        if local_transformer:
            self.pooling = False
        else:
            self.pooling = pooling
        if self.pooling:
            encoder_hidden_size = 32
            self.encoder = nn.Sequential(
                nn.Linear(input_feature_size *
                          input_node_num, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size,
                          input_feature_size * input_node_num),
            )
            self.dec = DEC(cluster_number=output_node_num, hidden_dimension=input_feature_size, encoder=self.encoder,
                           orthogonal=orthogonal, freeze_center=freeze_center, project_assignment=project_assignment)

        if local_transformer:
            self.class_token = nn.ParameterList()
            for _ in range(community_count):
                self.class_token.append(nn.Parameter(
                    torch.empty(1, input_feature_size), requires_grad=True))
        self.reset_parameters(local_transformer)

        self.mlp = nn.Sequential(
            nn.Linear(community_count*input_feature_size, 1024),
            nn.Linear(1024, input_feature_size),
            nn.ReLU()
        )       

    def reset_parameters(self, local_transformer=False):
        if local_transformer:
            for i in range(len(self.class_token)):
                nn.init.xavier_normal_(self.class_token[i])
        

    def is_pooling_enabled(self):
        return self.pooling

    def forward(self, 
            x: torch.tensor, cluster_num=-1):
        bz, node_num, dim = x.shape
        if self.local_transformer:
            class_token = self.class_token[cluster_num]
            class_token = class_token.repeat(bz,1,1)
            x = torch.cat((class_token, x), dim=1)
        x = self.transformer(x)
        if self.local_transformer:
            cls_token = x[:, 0, :]
            x = x[:, 1:, :]
            return x, None, cls_token.reshape(x.shape[0], 1, -1)
        else:
            cls_token = x[:, 0, :]
            x = x[:, 1:, :]
            if self.pooling:
                x, assignment = self.dec(x)
                return x, assignment, cls_token.reshape(x.shape[0], 1, -1)
            else:
                return x, None, cls_token.reshape(x.shape[0], 1, -1)

    def get_attention_weights(self):
        return self.transformer.get_attention_weights()

    def loss(self, assignment):
        return self.dec.loss(assignment)


class ComBrainTF(BaseModel):

    def __init__(self, config: DictConfig):

        super().__init__()

        self.attention_list = nn.ModuleList()
        forward_dim = config.dataset.node_sz

        self.pos_encoding = config.model.pos_encoding
        if self.pos_encoding == 'identity':
            self.node_identity = nn.Parameter(torch.zeros(
                config.dataset.node_sz, config.model.pos_embed_dim), requires_grad=True)
            forward_dim = config.dataset.node_sz + config.model.pos_embed_dim
            nn.init.kaiming_normal_(self.node_identity)

        self.num_MHSA = config.model.num_MHSA
        node_count = int(config.dataset.node_sz)
        if node_count == len(AAL_NODE_LIST_116):
            community_labels = AAL_NODE_LIST_116
        elif node_count == len(CC200_8COMM_NODE_LIST):
            community_labels = CC200_8COMM_NODE_LIST
        else:
            raise ValueError("Com-BrainTF目前支持AAL116和CC200模板。")

        community_ids = sorted(set(community_labels))
        rearranged_indices = sorted(
            range(node_count), key=lambda index: (community_labels[index], index))
        community_sizes = [
            sum(label == community_id for label in community_labels)
            for community_id in community_ids
        ]
        boundaries = []
        start = 0
        for size in community_sizes:
            boundaries.append((start, start + size))
            start += size
        self.community_count = len(community_ids)
        self.community_slices = boundaries
        self.register_buffer(
            "rearranged_indices",
            torch.tensor(rearranged_indices, dtype=torch.long),
            persistent=False,
        )

        sizes = list(config.model.sizes)          # 复制，避免原地改写共享配置
        sizes[0] = node_count
        sizes[-1] = self.community_count
        in_sizes = [node_count] + sizes[:-1]
        do_pooling = config.model.pooling
        self.do_pooling = do_pooling 

        self.local_transformer = TransPoolingEncoder(input_feature_size=forward_dim,
                                                     input_node_num=in_sizes[1],
                                                     hidden_size=1024,
                                                     output_node_num=sizes[1],
                                                     pooling=False,
                                                     orthogonal=config.model.orthogonal,
                                                     freeze_center=config.model.freeze_center,
                                                     project_assignment=config.model.project_assignment,
                                                     nHead=config.model.nhead,
                                                     local_transformer=True,
                                                     community_count=self.community_count)

        if config.model.num_MHSA == 1:
                self.attention_list.append(
                    TransPoolingEncoder(input_feature_size=forward_dim,
                                        input_node_num=in_sizes[1],
                                        hidden_size=1024,
                                        output_node_num=sizes[1],
                                        pooling=do_pooling[1],
                                        orthogonal=config.model.orthogonal,
                                        freeze_center=config.model.freeze_center,
                                        project_assignment=config.model.project_assignment,
                                        nHead=config.model.nhead,
                                        local_transformer=False,
                                        community_count=self.community_count))
        else:
            for index, size in enumerate(sizes):
                self.attention_list.append(
                    TransPoolingEncoder(input_feature_size=forward_dim,
                                        input_node_num=in_sizes[index],
                                        hidden_size=1024,
                                        output_node_num=size,
                                        pooling=do_pooling[index],
                                        orthogonal=config.model.orthogonal,
                                        freeze_center=config.model.freeze_center,
                                        project_assignment=config.model.project_assignment,
                                        nHead=config.model.nhead,
                                        local_transformer=False,
                                        community_count=self.community_count))

        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, 8),
            nn.LeakyReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(8 * sizes[-1], 256),
            nn.LeakyReLU(),
            nn.Linear(256, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 2)
        )

        self.assignMat = None
        self.mlp = nn.Sequential(
            nn.Linear(self.community_count * forward_dim, 512),
            nn.LeakyReLU(),
            nn.Linear(512, forward_dim),
            nn.LeakyReLU()
        )

    def forward(self,
                time_seires: torch.tensor,
                node_feature: torch.tensor):

        bz, _, _, = node_feature.shape

        if self.pos_encoding == 'identity':
            pos_emb = self.node_identity.expand(bz, *self.node_identity.shape)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        assignments = []
        attn_weights = []

        indices = self.rearranged_indices.to(node_feature.device)
        node_feature_rearranged = node_feature.index_select(1, indices)
        node_feature_rearranged = node_feature_rearranged.index_select(2, indices)

        local_features = []
        local_class_tokens = []
        for community_index, (start, end) in enumerate(self.community_slices):
            features, _, class_token = self.local_transformer(
                node_feature_rearranged[:, start:end, :],
                cluster_num=community_index,
            )
            local_features.append(features)
            local_class_tokens.append(class_token)

        node_feature = torch.cat(local_features, dim=1)
        class_token = torch.cat(local_class_tokens, dim=1)
        class_token = class_token.reshape((bz, -1))
        class_token = self.mlp(class_token)
        class_token = class_token.reshape((bz, 1, -1))
        node_feature = torch.cat((class_token, node_feature), dim=1)   
        
        if self.num_MHSA == 1:
            node_feature, assign_mat, cls_token = self.attention_list[0](node_feature)
            assignments.append(assign_mat)
            attn_weights.append(self.attention_list[0].get_attention_weights())
        else:
            for atten in self.attention_list:
                node_feature, _, cls_token = atten(node_feature)
                attn_weights.append(atten.get_attention_weights())

        self.assignMat = assignments[0] if assignments else None

        node_feature = self.dim_reduction(node_feature)

        node_feature = node_feature.reshape((bz, -1))

        return self.fc(node_feature), None

    def get_assign_mat(self):
        return self.assignMat

    def get_attention_weights(self):
        return [atten.get_attention_weights() for atten in self.attention_list]

    def get_local_attention_weights(self):
        return self.local_transformer.get_attention_weights()

    def get_cluster_centers(self) -> torch.Tensor:
        """
        Get the cluster centers, as computed by the encoder.

        :return: [number of clusters, hidden dimension] Tensor of dtype float
        """
        return self.dec.get_cluster_centers()

    def loss(self, assignments):
        """
        Compute KL loss for the given assignments. Note that not all encoders contain a pooling layer.
        Inputs: assignments: [batch size, number of clusters]
        Output: KL loss
        """
        decs = list(
            filter(lambda x: x.is_pooling_enabled(), self.attention_list))
        assignments = list(filter(lambda x: x is not None, assignments))
        loss_all = None

        for index, assignment in enumerate(assignments):
            if loss_all is None:
                loss_all = decs[index].loss(assignment)
            else:
                loss_all += decs[index].loss(assignment)
        return loss_all

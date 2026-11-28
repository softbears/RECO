# -*- coding: utf-8 -*-
"""
HM-AGPC（MICCAI 2025：Heterogeneous Masked Attention-Guided Path Convolution）
从 HM-AGPC 上游 model.py 移植，并做以下适配：
    1) 去掉对 config.py 的依赖：lamda / SE / node / node_list / 同异构位置数
       全部改为由 Hydra 配置驱动（有 AAL-116 默认值）；
    2) fc_1_d / fc_2_d（同构/异构位置数）由 node_list 自动计算，不再硬编码 2960/10496；
    3) 封装为 ALTER 的 BaseModel 接口：forward(time_series, node_feature)，
       node_feature (B,N,N) -> (B,1,N,N) 后送入 HM_AGPC。

【兼容性】
    HM-AGPC 原版按 AAL-116 设计，本项目也默认使用 1035 例的 AAL-116 数据。
    分区先验按节点数自动选择：116 节点 -> AAL；为兼容旧实验，200 节点仍可使用
    CC200 的 8 社区划分。
    其余节点数需在 model 配置里显式提供 node_list。也可随时用
    model.node_list=[...] 覆盖为 Yeo 等任何分区先验。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from .base import BaseModel

# AAL-116 解剖大区分区先验（frontal0 temporal1 parietal2 occipital3 insula4 limbic5）
AAL_NODE_LIST_116 = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 4, 4, 0,
    0, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
]

# CC200（Craddock 200）的 8 社区划分先验（来自项目 node_clus_map.pickle，
# 用户选定先用它作为分区先验；每个节点 0-199 映射到社区 0-7）
CC200_8COMM_NODE_LIST = [
    1, 7, 1, 0, 7, 4, 6, 2, 0, 0, 7, 6, 4, 7, 0, 3, 3, 0, 7, 4,
    2, 7, 6, 2, 6, 1, 5, 2, 7, 0, 3, 5, 4, 6, 2, 0, 0, 6, 6, 6,
    0, 6, 5, 1, 0, 7, 0, 0, 7, 3, 7, 0, 7, 1, 4, 7, 5, 7, 4, 2,
    7, 1, 3, 3, 2, 2, 0, 0, 4, 1, 7, 7, 3, 7, 6, 4, 0, 5, 4, 0,
    1, 7, 4, 0, 1, 0, 5, 2, 1, 2, 7, 0, 3, 0, 6, 2, 1, 2, 6, 3,
    7, 1, 0, 7, 1, 7, 7, 1, 7, 0, 2, 0, 6, 3, 6, 3, 7, 0, 4, 0,
    2, 1, 2, 6, 4, 0, 6, 4, 7, 0, 1, 3, 7, 2, 0, 3, 4, 1, 7, 7,
    7, 1, 3, 7, 0, 2, 1, 0, 6, 1, 6, 0, 7, 2, 0, 3, 2, 1, 1, 0,
    4, 0, 3, 6, 4, 7, 7, 4, 6, 1, 3, 1, 7, 7, 1, 0, 1, 0, 1, 4,
    7, 4, 6, 4, 2, 7, 7, 3, 1, 0, 7, 0, 7, 0, 1, 7, 3, 5, 0, 2,
]


def _default_node_list(node_sz):
    """按节点数选择默认分区先验：200 -> CC200 8 社区；116 -> AAL；其余需显式提供。"""
    if node_sz == len(CC200_8COMM_NODE_LIST):
        return CC200_8COMM_NODE_LIST
    if node_sz == len(AAL_NODE_LIST_116):
        return AAL_NODE_LIST_116
    return AAL_NODE_LIST_116  # 兜底（随后一致性校验会报错提示）


def _homo_hetero_dims(node_list):
    """由 node_list 计算同构/异构位置数（fc_1_d / fc_2_d）。"""
    nl = torch.LongTensor(node_list)
    homo = nl.view(-1, 1) == nl.view(1, -1)
    return int(homo.sum().item()), int((~homo).sum().item())


class HM_AG_GPC_SE(nn.Module):
    """同构/异构掩码注意力 + 注意力引导路径卷积（含 SE 通道注意力 + 残差）。"""

    def __init__(self, in_dim, out_dim, node_list, lamda=0.5, SE=4, atlas='aal'):
        super().__init__()
        self.node_list = node_list
        self.node = len(node_list)
        self.out_dim = out_dim
        node = self.node

        self.conv_1 = nn.Conv2d(in_dim, out_dim, (1, node))
        nn.init.normal_(self.conv_1.weight,
                        std=math.sqrt(2 * (1 - lamda) / (node * in_dim + node * out_dim)))
        self.conv_2 = nn.Conv2d(in_dim, out_dim, (1, node))
        nn.init.normal_(self.conv_2.weight,
                        std=math.sqrt(2 * (1 - lamda) / (node * in_dim + node * out_dim)))
        self.convres = nn.Conv2d(in_dim, out_dim, 1)
        nn.init.normal_(self.convres.weight,
                        std=math.sqrt(4 * lamda / (in_dim + out_dim)))
        self.trans_1 = nn.Conv2d(out_dim, out_dim // 2, 1)
        nn.init.normal_(self.trans_1.weight,
                        std=math.sqrt(4 / (out_dim + out_dim // 2)))
        self.trans_2 = nn.Conv2d(out_dim + 4, out_dim // 2, 1)
        nn.init.normal_(self.trans_2.weight,
                        std=math.sqrt(4 / (out_dim + out_dim // 2)))

        # 同构/异构位置数由 node_list 自动计算（原硬编码 2960/10496 仅 AAL-116）
        fc_1_d, fc_2_d = _homo_hetero_dims(node_list)
        self.fc_1 = nn.Linear(fc_1_d, 1, bias=False)
        self.fc_2 = nn.Linear(fc_2_d, 1, bias=False)
        # 同构/异构的【固定位置索引】（只依赖 node_list，构建期确定）。
        # 不再在 forward 里用数据相关的 torch.nonzero 动态选位置：
        # 避免注意力值为 0/NaN 时位置数偏离 fc_1_d/fc_2_d 导致形状报错。
        nl = torch.LongTensor(node_list)
        homo_mask = nl.view(-1, 1) == nl.view(1, -1)
        self.register_buffer('homo_idx', homo_mask.reshape(-1).nonzero().squeeze())
        self.register_buffer('hetero_idx', (~homo_mask).reshape(-1).nonzero().squeeze())
        self.sed = nn.Linear(out_dim, int(out_dim / SE), bias=False)
        self.seu = nn.Linear(int(out_dim / SE), out_dim, bias=False)

    def forward(self, x, x_c0, embedding):
        # x: (B, D, N, N)；x_c0: (B, D, N, 1)
        batchsize = x.shape[0]
        node = self.node
        device = x.device

        res = self.convres(x)                        # (B, D_out, N, N)

        # 解剖分区先验特征（Hetero 分支的宏观大区 embedding）
        hembed = embedding(torch.tensor(self.node_list, device=device))
        hembed = hembed.unsqueeze(2).unsqueeze(3)    # (N, 4, 1, 1)
        hembed = hembed.expand(node, 4, batchsize, 1)  # (N, 4, B, 1)
        hembed = hembed.permute(2, 1, 0, 3)          # (B, 4, N, 1)

        # 同构注意力（大区内部）
        q_x_cl = self.trans_1(x_c0).permute(0, 3, 2, 1)   # (B, 1, N, D//2)
        k_x_cl = q_x_cl.permute(0, 1, 3, 2)
        qk_x_cl = q_x_cl @ k_x_cl / math.sqrt(self.out_dim // 2)  # (B,1,N,N)

        # 异构注意力（跨大区，融合分区先验）
        x_c0 = torch.cat((hembed, x_c0), dim=1)      # (B, D+4, N, 1)
        q_x = self.trans_2(x_c0).permute(0, 3, 2, 1)
        k_x = q_x.permute(0, 1, 3, 2)
        qk_x = q_x @ k_x / math.sqrt(self.out_dim // 2)   # (B,1,N,N)

        # 同构/异构 mask
        node_l = torch.tensor(self.node_list, device=device)
        node_l_ex = node_l.view(1, node, 1).expand(batchsize, node, node)
        mask_homo = (node_l_ex == node_l_ex.transpose(1, 2))    # (B,N,N)
        mask_hetero = ~mask_homo

        qk_x_cl_flat = qk_x_cl.squeeze(1)
        qk_x_flat = qk_x.squeeze(1)
        A = (qk_x_cl_flat * mask_homo.float()).view(batchsize, -1)
        B = (qk_x_flat * mask_hetero.float()).view(batchsize, -1)
        # 固定位置索引（构建期由 node_list 确定），与 fc_1/fc_2 维度严格一致
        homo = torch.index_select(A, dim=1, index=self.homo_idx)       # (B, fc_1_d)
        hetero = torch.index_select(B, dim=1, index=self.hetero_idx)   # (B, fc_2_d)

        base_homo = self.fc_1(homo)                             # (B,1)
        base_hetero = self.fc_2(hetero)

        base_homo_ex = base_homo.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, node, node)
        base_hetero_ex = base_hetero.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, node, node)
        mask_homo_ex = mask_homo.unsqueeze(-1).permute(0, 3, 1, 2)
        mask_hetero_ex = mask_hetero.unsqueeze(-1).permute(0, 3, 1, 2)
        total_base = mask_homo_ex * base_homo_ex + mask_hetero_ex * base_hetero_ex  # (B,1,N,N)

        qk_x = qk_x.expand(batchsize, self.out_dim, node, node)
        qk_x_cl = qk_x_cl.expand(batchsize, self.out_dim, node, node)
        total_qk_x = mask_homo_ex * qk_x_cl + mask_hetero_ex * qk_x
        mask = (total_qk_x <= total_base)
        qk_xm = total_qk_x.masked_fill(mask, value=torch.tensor(1e-9, device=device))

        # 注意力引导的路径卷积
        x_a = qk_xm * x
        x_c = self.conv_1(x) + self.conv_2(x_a)     # (B, D_out, N, 1)
        x_C = x_c.expand(batchsize, self.out_dim, node, node)
        x_R = x_C.permute(0, 1, 3, 2)
        x = x_C + x_R

        # SE 通道注意力 + 残差
        se = torch.mean(x, (2, 3))
        se = self.sed(se)
        se = F.relu(se)
        se = self.seu(se)
        se = torch.sigmoid(se)
        se = se.unsqueeze(2).unsqueeze(3)
        x = x.mul(se) + res
        return x, x_c


class GPC_SE_C(nn.Module):
    """初始层：FC 矩阵 -> 高维特征 + 节点特征 + 2-hop 路径卷积 + SE。"""

    def __init__(self, in_dim, out_dim, node=116, lamda=0.5, SE=4):
        super().__init__()
        self.out_dim = out_dim
        self.node = node
        self.conv = nn.Conv2d(in_dim, out_dim, (1, node))
        nn.init.normal_(self.conv.weight,
                        std=math.sqrt(2 * (1 - lamda) / (node * in_dim + node * out_dim)))
        self.convres = nn.Conv2d(in_dim, out_dim, 1)
        nn.init.normal_(self.convres.weight,
                        std=math.sqrt(4 * lamda / (in_dim + out_dim)))
        self.sed = nn.Linear(out_dim, int(out_dim / SE), bias=False)
        self.seu = nn.Linear(int(out_dim / SE), out_dim, bias=False)

    def forward(self, x):
        batchsize = x.shape[0]
        node = self.node
        res = self.convres(x)
        x_c = self.conv(x)                             # (B, out_dim, N, 1)
        x_C = x_c.expand(batchsize, self.out_dim, node, node)
        x_R = x_C.permute(0, 1, 3, 2)
        x = x_C + x_R
        se = torch.mean(x, (2, 3))
        se = self.sed(se)
        se = F.relu(se)
        se = self.seu(se)
        se = torch.sigmoid(se)
        se = se.unsqueeze(2).unsqueeze(3)
        x = x.mul(se) + res
        return x, x_c


class EP(nn.Module):
    """边池化：沿列方向聚合边特征。"""

    def __init__(self, in_dim, out_dim, node=116):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, (1, node))
        nn.init.normal_(self.conv.weight, std=math.sqrt(4 / (node * in_dim + out_dim)))

    def forward(self, x):
        return self.conv(x)


class NP(nn.Module):
    """节点池化：沿行方向聚合节点特征。"""

    def __init__(self, in_dim, out_dim, node=116):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, (node, 1))
        nn.init.normal_(self.conv.weight, std=math.sqrt(4 / (node * in_dim + out_dim)))

    def forward(self, x):
        return self.conv(x)


class HM_AGPC(nn.Module):
    """HM-AGPC 主模型：GPC_SE_C -> HM_AG_GPC_SE x2 -> EP -> NP -> fc。"""

    def __init__(self, GPC_dim_1, GPC_dim_2, GPC_dim_3, EP_dim, NP_dim,
                 node_list=AAL_NODE_LIST_116, lamda=0.5, SE=4):
        super().__init__()
        self.node_list = node_list
        node = len(node_list)
        n_clusters = max(node_list) + 1

        self.GPC_1 = GPC_SE_C(1, GPC_dim_1, node=node, lamda=lamda, SE=SE)
        self.GPC_2 = HM_AG_GPC_SE(GPC_dim_1, GPC_dim_2, node_list, lamda=lamda, SE=SE)
        self.GPC_3 = HM_AG_GPC_SE(GPC_dim_2, GPC_dim_3, node_list, lamda=lamda, SE=SE)
        self.EP = EP(GPC_dim_3, EP_dim, node=node)
        self.NP = NP(EP_dim, NP_dim, node=node)
        self.embedding = nn.Embedding(n_clusters, 4)

        self.fc = nn.Linear(NP_dim, 2)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        x, x_c = self.GPC_1(x)
        x = F.relu(x)
        x, x_c = self.GPC_2(x, x_c, self.embedding)
        x = F.relu(x)
        x, x_c = self.GPC_3(x, x_c, self.embedding)
        x = F.relu(x)
        x = self.EP(x)
        x = F.relu(x)
        x = self.NP(x)
        x = F.relu(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class HMAGPC(BaseModel):
    """ALTER 封装：forward(time_series, node_feature)，node_feature (B,N,N) -> (B,1,N,N)。"""

    def __init__(self, config: DictConfig):
        super().__init__()
        # 默认分区先验按节点数自动选择：200 -> CC200 8 社区；116 -> AAL；可在配置覆盖
        default_node_list = _default_node_list(int(config.dataset.node_sz))
        node_list = list(config.model.get('node_list', default_node_list))
        # 节点数一致性校验（避免卷积核尺寸不匹配的晦涩报错）
        if int(config.dataset.node_sz) != len(node_list):
            raise ValueError(
                f"HMAGPC 节点数不匹配：数据集 node_sz={config.dataset.node_sz}，"
                f"node_list 长度={len(node_list)}。请提供与节点数一致的 node_list。")
        self.model = HM_AGPC(
            GPC_dim_1=int(config.model.get('gpc_dim_1', 16)),
            GPC_dim_2=int(config.model.get('gpc_dim_2', 16)),
            GPC_dim_3=int(config.model.get('gpc_dim_3', 16)),
            EP_dim=int(config.model.get('ep_dim', 64)),
            NP_dim=int(config.model.get('np_dim', 256)),
            node_list=node_list,
            lamda=float(config.model.get('lamda', 0.5)),
            SE=int(config.model.get('se', 4)),
        )

    def forward(self, time_series, node_feature):
        x = node_feature.unsqueeze(1)      # (B, 1, N, N)
        return self.model(x)

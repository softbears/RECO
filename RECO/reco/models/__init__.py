from omegaconf import OmegaConf

from .brainnetcnn import BrainNetCNN
from .graphtf import GraphTransformer
from .hmagpc import HMAGPC
from .comtf.model import ComBrainTF
from .rplgn import RPLGN


MODEL_NAMES = ("graphtf", "brainnetcnn", "comtf", "hmagpc", "rplgn")


def build_model(name: str, node_count: int, project_root=None):
    """Build one of the five backbones with the original default settings."""
    canonical = name.lower()
    common = {"dataset": {"node_sz": node_count,
                           "node_feature_sz": node_count}}
    if canonical == "graphtf":
        cfg = OmegaConf.create(common | {"model": {
            "name": "GraphTransformer", "self_attention_layer": 2,
            "readout": "concat", "num_classes": 2}})
        return GraphTransformer(cfg)
    if canonical == "brainnetcnn":
        cfg = OmegaConf.create(common | {"model": {"name": "BrainNetCNN"}})
        return BrainNetCNN(cfg)
    if canonical == "hmagpc":
        cfg = OmegaConf.create(common | {"model": {
            "name": "HMAGPC", "gpc_dim_1": 16, "gpc_dim_2": 16,
            "gpc_dim_3": 16, "ep_dim": 64, "np_dim": 256,
            "lamda": .5, "se": 4}})
        return HMAGPC(cfg)
    if canonical == "comtf":
        if node_count not in (116, 200):
            raise ValueError("Com-BrainTF目前支持AAL116和CC200模板。")
        community_count = 6 if node_count == 116 else 8
        attention_heads = 4 if node_count == 116 else 8
        cfg = OmegaConf.create(common | {"model": {
            "name": "ComBrainTF", "sizes": [node_count, community_count],
            "pooling": [False, True], "pos_encoding": "none",
            "orthogonal": True, "freeze_center": True,
            "project_assignment": True, "pos_embed_dim": node_count,
            "nhead": attention_heads, "num_MHSA": 1,
            "project_root": str(project_root) if project_root else "."}})
        return ComBrainTF(cfg)
    if canonical == "rplgn":
        return RPLGN(node_count=node_count, dropout=.5,
                     posterior_weight=1. / 1035)
    raise ValueError(f"未知模型: {name}; 可选: {', '.join(MODEL_NAMES)}")

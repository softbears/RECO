from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset


def load_connectome(path: str | Path):
    """Load ALTER-style npy: corr, label, optional timeseires/site."""
    path = Path(path)
    obj = np.load(path, allow_pickle=True)
    if not (isinstance(obj, np.ndarray) and obj.shape == () and
            isinstance(obj.item(), dict)):
        raise ValueError("数据必须是np.save保存的字典，至少包含corr和label。")
    data = obj.item()
    missing = {'corr', 'label'} - data.keys()
    if missing:
        raise ValueError(f"Missing dataset fields: {sorted(missing)}")
    fc = np.asarray(data["corr"], dtype=np.float32)
    if fc.ndim != 3 or fc.shape[0] < 2 or fc.shape[1] != fc.shape[2]:
        raise ValueError(f"corr must have shape [N>=2, ROI, ROI]; got {fc.shape}.")
    if not np.isfinite(fc).all():
        raise ValueError("corr contains NaN/Inf; rebuild the dataset with the preparation scripts.")
    if not np.allclose(fc, fc.transpose(0, 2, 1), atol=1e-5):
        raise ValueError("corr must contain symmetric connectivity matrices.")
    raw_label = np.asarray(data["label"])
    label = (raw_label.argmax(1) if raw_label.ndim == 2 else
             raw_label.reshape(-1)).astype(np.int64)
    unique = sorted(np.unique(label).tolist())
    if unique != [0, 1]:
        if len(unique) != 2:
            raise ValueError(f"当前训练器仅支持二分类，检测到标签: {unique}")
        label = (label == unique[-1]).astype(np.int64)
    ts = data.get("timeseires")
    if ts is None:
        ts = np.zeros((len(fc), fc.shape[1], 1), dtype=np.float32)
    else:
        ts = np.asarray(ts, dtype=np.float32)
        if ts.ndim != 3 or ts.shape[:2] != fc.shape[:2] or not np.isfinite(ts).all():
            raise ValueError("timeseires must be finite and have shape [N, ROI, T].")
        std = float(ts.std())
        if std > 0:
            ts = (ts - float(ts.mean())) / std
    site = np.asarray(data.get("site", np.zeros(len(fc))), dtype=np.int64)
    if site.ndim != 1 or len(fc) != len(label) or len(site) != len(label):
        raise ValueError("corr、label和site的样本数不一致。")
    return torch.from_numpy(ts), torch.from_numpy(fc), label, site


def validate_model_atlas(model, node_count, atlas='auto'):
    """Catch incompatible ROI counts before creating an experiment directory."""
    expected = {'aal116': 116, 'cc200': 200}
    if atlas != 'auto' and node_count != expected[atlas]:
        raise ValueError(f'--atlas {atlas} expects {expected[atlas]} ROIs; data has {node_count}.')
    if model == 'rplgn' and node_count != 200:
        raise ValueError('RP-LGN requires CC200 data (200 ROIs).')
    if model in ('comtf', 'hmagpc') and node_count not in (116, 200):
        raise ValueError(f'{model} requires AAL116 or CC200 data in standard ROI order.')
    if model == 'graphtf' and node_count % 4:
        raise ValueError('GraphTF requires a node count divisible by its four attention heads.')


def _safe_strata(label, site, strategy):
    if strategy == "label":
        return label
    _, site_code = np.unique(site, return_inverse=True)
    joint = site_code * 2 + label
    counts = np.bincount(joint)
    if np.any((counts > 0) & (counts < 3)):
        warnings.warn("部分site×label层样本少于3，自动退回label分层。")
        return label
    return joint


def stratified_split(label, site, seed=42, strategy="joint",
                     train_ratio=.7, val_ratio=.1):
    """Return disjoint 70/10/20 indices using repeated stratified holdout."""
    label, site = np.asarray(label), np.asarray(site)
    strata = _safe_strata(label, site, strategy)
    n = len(label)
    train_n, val_n = int(n * train_ratio), int(n * val_ratio)
    outer = StratifiedShuffleSplit(
        n_splits=1, train_size=train_n, test_size=n - train_n,
        random_state=seed)
    train, remain = next(outer.split(np.zeros(n), strata))
    inner_strata = strata[remain]
    inner = StratifiedShuffleSplit(
        n_splits=1, train_size=val_n, test_size=len(remain) - val_n,
        random_state=seed)
    val_rel, test_rel = next(inner.split(np.zeros(len(remain)), inner_strata))
    val, test = remain[val_rel], remain[test_rel]
    assert not (set(train) & set(val) or set(train) & set(test) or
                set(val) & set(test))
    return train, val, test


def make_loader(ts, fc, label, indices, batch_size, shuffle, seed,
                drop_last=False):
    y = torch.as_tensor(label[indices], dtype=torch.long)
    dataset = TensorDataset(ts[indices], fc[indices], y)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, generator=generator,
                      num_workers=0, pin_memory=torch.cuda.is_available())

# RECO

脑连接二分类论文，保留完整 RECO、论文采用的五个基底模型和校准对比方法。模型与完整方法的损失计算沿用原项目实现。

本目录提供预处理成品数据集下载链接，以及 ABIDE-I 下载、REST-meta-MDD 获取说明与两者的预处理代码。

## 保留内容

| 类别 | 实现或入口 |
|---|---|
| 核心方法 | `reco`：共享上一批次 B 锚点、插值监督、双端恢复 KL、恢复熵约束及类别监督量平衡 |
| 基底模型 | `graphtf`、`brainnetcnn`、`hmagpc`、`rplgn`、`comtf` |
| 基础对照与校准 | `ce`、`mbls`、`acls`、`scvrm`、`bsce_gra` |
| 实验协议 | `train.py` 重复分层划分；`train_loso.py` 跨站点留一评估 |

RECO 使用共享 B 锚点，同时计算 A/B 双端恢复损失与类别平衡监督。熵系数和插值区间保留为完整方法的超参数。

## 安装

使用 Python 3.11，在项目根目录创建独立环境。

```powershell
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS 使用：source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

已在 Python 3.11.5、PyTorch 2.0.0、NumPy 1.26.4 环境验证。依赖文件固定 PyTorch 2.0.0，以保留原 Com-BrainTF 的 Transformer 接口；使用 CUDA 时需安装与该版本匹配的 PyTorch 构建。

## 数据集下载（预处理成品）

已整理好论文使用的两个预处理脑功能连接数据集（可直接用于复现训练，免去原始下载与预处理步骤）：

- **百度网盘**：<https://pan.baidu.com/s/14iM2cQHDY4RNPx8mjpSOtA?pwd=j6g7>（提取码：`j6g7`）

| 压缩包 | 包含文件 | 脑模板 | 有效样本数 | 适用基底模型 |
|---|---|---|---|---|
| `ABIDE-I_FC_RECO.zip` | `ABIDE-I/abide1_aal116.npy` | AAL116 | 1,035（505 ASD / 530 NC） | `graphtf`、`brainnetcnn`、`hmagpc` |
| `ABIDE-I_FC_RECO.zip` | `ABIDE-I/abide.npy` | CC200 | 1,035（505 ASD / 530 NC） | `comtf`、`rplgn` |
| `REST-meta-MDD_FC_RECO.zip` | `MDD/mdd_gsr_aal116.npy` | AAL116 | 2,244（1,199 MDD / 1,045 NC） | `graphtf`、`brainnetcnn`、`hmagpc` |
| `REST-meta-MDD_FC_RECO.zip` | `MDD/mdd_gsr_cc200.npy` | CC200 | 2,280（1,215 MDD / 1,065 NC） | `comtf`、`rplgn` |

将两个压缩包解压至 `data/` 目录后即可直接验证并训练：

```powershell
# 验证数据
python validate_data.py --data data/ABIDE-I/abide1_aal116.npy --check-model
python validate_data.py --data data/MDD/mdd_gsr_aal116.npy --check-model

# 直接运行 RECO 训练（有 GPU 时可将 --device cpu 改为 --device cuda）
python train.py --data data/ABIDE-I/abide1_aal116.npy --dataset abide --model graphtf --method reco --device cpu
python train.py --data data/ABIDE-I/abide.npy --dataset abide --model comtf --atlas cc200 --method reco --device cpu
python train.py --data data/MDD/mdd_gsr_aal116.npy --dataset mdd --model graphtf --method reco --device cpu
python train.py --data data/MDD/mdd_gsr_cc200.npy --dataset mdd --model comtf --atlas cc200 --method reco --device cpu
```

> 如需从官方渠道自行获取并预处理原始数据（ABIDE-I 来自 Preprocessed Connectomes Project；REST-meta-MDD 来自 Psychological Science Data Bank），请参考下方步骤及 [数据获取与运行说明](docs/DATA.md)。

## 从官方原始数据预处理到首次运行

ABIDE-I 可以通过 PCP 官方公开存储库直接下载。以下命令选择一个含两类标签的小样本子集，过滤无法计算 Pearson 相关的 ROI，并用 CPU 跑 2 epoch。小样本只用于检查流程，正式实验需要完整队列。

```powershell
python prepare_abide.py --atlas aal116 --limit 40 --allow-invalid --output-dir data/abide_smoke
python validate_data.py --data data/abide_smoke/abide_aal116.npy --stratify label --batch-size 8 --no-drop-last --check-model
python train.py --data data/abide_smoke/abide_aal116.npy --dataset abide --model graphtf --method reco --device cpu --smoke --stratify label --batch-size 8 --no-drop-last
```

完整 ABIDE-I 的两个模板：

```powershell
python prepare_abide.py --atlas both --allow-invalid --output-dir data/abide
python validate_data.py --data data/abide/abide_aal116.npy --check-model
python train.py --data data/abide/abide_aal116.npy --dataset abide --model graphtf --method reco --device cpu
python train.py --data data/abide/abide_cc200.npy --dataset abide --model comtf --atlas cc200 --method reco --device cpu
```

REST-meta-MDD 需要使用者按[官方说明](https://rfmri.org/REST-meta-MDD)签署数据使用协议，自行获取解压密码和表型。脚本提供官方获取入口；获得下载直链后也可以辅助下载归档文件。完成解压后执行转换：

```powershell
python prepare_mdd.py --show-download-info
python prepare_mdd.py --signal-dir "data/raw/mdd/Results/ROISignals_FunImgARglobalCWF" --phenotype "data/raw/mdd/phenotypes.xlsx" --atlas both --output-dir data/mdd
python validate_data.py --data data/mdd/mdd_gsr_aal116.npy --check-model
python train.py --data data/mdd/mdd_gsr_aal116.npy --dataset mdd --model graphtf --method reco --device cpu --smoke --batch-size 8 --no-drop-last
```

将示例路径替换为实际解压目录和获授的表型工作簿；不要求文件名必须是 `phenotypes.xlsx`。详细的下载直链用法、CSV 替代格式、过滤规则、模板选择、常见错误和正式训练命令见 [数据获取与运行说明](docs/DATA.md)。

## 输入格式

每次运行必须用 `--data` 指定外部 `.npy` 文件。脚本不会寻找原项目或其他项目的数据目录。`--dataset abide|mdd` 仅标记实验数据集。

输入沿用原项目的 NumPy 字典格式：

| 字段 | 含义 |
|---|---|
| `corr` | 必填，形状 `[样本数, ROI数, ROI数]` 的连接矩阵 |
| `label` | 必填，二分类标签，建议使用 0/1 |
| `timeseires` | 可选，保留原格式的字段拼写；缺失时创建占位张量 |
| `site` | 站点整数编号；联合分层和 LOSO 需要正确的逐样本站点信息 |
| `site_name` | 使用 LOSO 的 `--merge-sites` 时必填，逐样本站点名称 |

GraphTF、BrainNetCNN、HM-AGPC 的原默认模板为 AAL116；Com-BrainTF 支持 AAL116 和 CC200；RP-LGN 仅支持 CC200。`--atlas` 是模板声明，不会转换输入数据，实际模板按连接矩阵的节点数记录。输入文件和模型必须匹配。

## 运行

以下路径与上面的数据准备命令对应。正式训练可以根据硬件使用 `--device cuda`；无 CUDA 时应显式使用 `--device cpu`。

```powershell
# RECO，GraphTF + AAL116
python train.py --data data/abide/abide_aal116.npy --dataset abide --model graphtf --method reco --device cpu

# 五个基底均可配合 CE、RECO 和保留的校准方法
python train.py --data data/mdd/mdd_gsr_cc200.npy --dataset mdd --model comtf --atlas cc200 --method ce --device cpu
python train.py --data data/mdd/mdd_gsr_aal116.npy --dataset mdd --model graphtf --method bsce_gra --device cpu
python train.py --data data/mdd/mdd_gsr_aal116.npy --dataset mdd --model graphtf --method acls --device cpu
python train.py --data data/mdd/mdd_gsr_aal116.npy --dataset mdd --model graphtf --method mbls --device cpu
python train.py --data data/mdd/mdd_gsr_aal116.npy --dataset mdd --model graphtf --method scvrm --device cpu

# ABIDE 跨站点留一；合并同名站点的编号后缀
python train_loso.py --data data/abide/abide_aal116.npy --dataset abide --method reco --merge-sites --device cpu

# REST-meta-MDD 跨站点留一
python train_loso.py --data data/mdd/mdd_gsr_aal116.npy --dataset mdd --method bsce_gra --device cpu
```

普通训练默认进行 5 次 70%/10%/20% 分层划分，优先按 `site × label` 联合分层，每次训练 200 epoch。沿用原实现的处理：任一非空联合层少于 3 人时，会发出警告并自动退回标签分层；请记录此情况，不能将其报告为联合分层。划分种子为 `seed + repeat`，训练种子为 `seed + 1000 × repeat`。训练前 1/3 结束后，按验证集 ACC 选优，AUC 用于并列决胜。测试集仅在模型选定后评估。

优化器为 Adam，默认学习率与权重衰减均为 `1e-4`，逐 step 余弦调度至 `1e-5`。RECO 默认使用上一批次的共享 B 锚点、类别平衡、`entropy-a=entropy-b=1`，插值系数沿用原实现的均匀采样区间 `[0.5, 0.9]`，两个 KL 系数固定为 1。

LOSO 默认固定训练 120 epoch，其他站点全部用于训练，采用最终模型，不设置验证集。`--merge-sites` 合并 LEUVEN、UCLA、UM 等站点的编号后缀。LOSO 的 `--smoke` 只运行首个站点、2 epoch；`--repeats`、分层方式和训练/验证比例不参与 LOSO。

运行时只打印简短进度，结果默认写入新建的 `result/` 子目录，也可用 `--result-dir` 指定其他位置。普通训练仅保存配置、最佳模型、最佳指标及重复实验汇总；LOSO 保存配置、各站最终模型和指标、站点汇总。不会生成训练日志文件、逐 epoch 历史或图表。交付目录不包含这些运行产物。

## 文件结构

```text
RECO/
├── train.py
├── train_loso.py
├── prepare_abide.py
├── prepare_mdd.py
├── validate_data.py
├── requirements.txt
├── README.md
├── docs/DATA.md
├── tests/
├── licenses/ACLS-LICENSE
└── reco/
    ├── objectives.py
    ├── data.py
    ├── metrics.py
    ├── scheduler.py
    ├── scvrm.py
    ├── preprocessing.py
    └── models/
```

模型所需的 AAL/CC200 社区映射保留在模型源码中；ACLS 的上游 GPL-3.0 许可证保留于 `licenses/ACLS-LICENSE`。

## 验证与发布

```powershell
python -m unittest discover -s tests -v
```

# 数据获取与运行说明

两种数据最终都转换为训练器读取的 `.npy` 字典。全部命令从项目根目录运行，路径可以替换为其他磁盘；仓库不存放真实数据或访问凭据。

## ABIDE-I

来源为 [ABIDE Preprocessed Connectomes Project](https://preprocessed-connectomes-project.org/abide/download.html)。脚本使用 PCP 官方 S3 的表型 CSV 和 `.1D` ROI 时间序列，不下载体积较大的原始 NIfTI，也不依赖 Nilearn。

```powershell
python prepare_abide.py --atlas both --pipeline cpac --strategy filt_noglobal --qc none --allow-invalid --output-dir data/abide
```

成功后得到：

```text
data/abide/
    abide_aal116.npy
    abide_cc200.npy
    abide_preparation.json
    abide_subjects.txt
```

原始下载缓存在 `data/raw/abide/`。再次运行会复用完整缓存；下载失败的临时文件不会作为有效缓存。网络失败会返回非零退出码，修复网络后可以重跑。HTTP 404 默认也报错；确认接受缺失样本时才传入 `--allow-missing`。HTTP 403、超时等问题不会被当作缺失受试者静默忽略。

默认设置与筛选规则：

- `cpac / filt_noglobal`：C-PAC、带通滤波、无全局信号回归。可显式改为 PCP 的其他策略；默认值不是对论文历史配置的完整重建。
- `--qc none`：不额外套用人工评分或头动阈值；只选择有预处理文件名且诊断和站点信息有效的记录。`--qc nilearn` 使用脚本中列明的五列评分规则；`--max-mean-fd` 可指定头动上限。这些选择会改变队列。
- `DX_GROUP=1` 映射为 ASD 标签 1，`DX_GROUP=2` 映射为对照标签 0。
- AAL 需要 116 列，CC200 需要 200 列，按官方文件原顺序读取。使用完整时间长度计算 Pearson 相关，对角线设为 1，不做 Fisher z 变换。
- 默认遇到常量、NaN/Inf 或格式错误会停止。上面命令显式使用 `--allow-invalid`，将这类样本排除并写入审计；如怀疑文件下载损坏，应检查并删除相应缓存后重新下载。
- `--atlas both` 对两个模板使用共同有效的受试者集合。分别运行两个单模板命令时，应分别指定输出目录，避免混淆审计文件和队列。

快速检查使用 `--limit 40 --atlas aal116`。未给定受试者列表时，限量选择会尽量平衡两类，再保留 CSV 原始顺序；剔除无效 ROI 后实际人数可能少于 40。它不是用于报告结果的随机抽样队列。

要复用上次选择，可传入生成的 `abide_subjects.txt`；每行也可以使用数字 SUB_ID。脚本拒绝重复、未知或被本次 QC 规则排除的 ID。

```powershell
python prepare_abide.py --atlas both --subject-list data/abide/abide_subjects.txt --output-dir data/abide_repeat
```

审计 JSON 保存表型文件 SHA-256、来源、策略、QC、实际名单及排除原因。不要把下载的 CSV、ROI 文件和生成的数据集提交到 GitHub。

## REST-meta-MDD

按 [REST-meta-MDD 官方共享页面](https://rfmri.org/REST-meta-MDD)的流程，在 [Science Data Bank 数据页面](https://doi.org/10.57760/sciencedb.o00115.00013)获取归档文件。使用者需阅读并签署[数据使用协议](https://rfmri.org/sites/default/files/REST-meta-MDD_Data_Use_Agreement.pdf)，自行把签署扫描件发给官方联系人，以获取解压密码及表型。联系人和最新流程以官方页面为准。脚本不提交协议，也不包含密码或受试者信息。

```powershell
python prepare_mdd.py --show-download-info
```

如果平台提供了可直接下载的 HTTPS 文件链接，可使用下载辅助功能；DOI 页面、登录页面和数据集详情页面不是文件直链。

```powershell
python prepare_mdd.py --download-url "https://provider.example/authorized-archive.zip" --archive-path data/raw/mdd/roi.zip
```

上述 URL 只是占位符，必须替换成平台实际提供的链接。下载完成后，使用提供方给出的密码在本地解压。归档下载不能替代获取密码和表型的步骤。也可直接使用浏览器下载，再执行下面的准备命令。

如果直链带有临时访问令牌，可以在本机设置环境变量 `MDD_ARCHIVE_URL`，再使用 `--download-url-env MDD_ARCHIVE_URL` 替代 `--download-url`。不要把实际链接或令牌写进仓库；脚本不会将链接保存到数据元信息。

### 原始目录与表型

传入实际包含 MAT 的目录，而不是全部归档的根目录。用于原项目 GSR 配置的目录结构通常如下：

```text
data/raw/mdd/
    phenotypes.xlsx
    Results/
        ROISignals_FunImgARglobalCWF/
            ROISignals_S1-....mat
            ROISignals_S2-....mat
```

脚本识别 `ROISignals_FunImgARglobalCWF`（GSR）或 `ROISignals_FunImgARCWF`（无 GSR）。保留原目录名称，避免把两种预处理结果混在一起。官方目录后缀和 ROI 顺序见 [R-fMRI Maps 数据结构](https://rfmri.org/RfMRIMapsDataSharingStructure)。

表型输入支持：

1. `.xlsx`：包含 `MDD` 和 `Controls` 工作表，表头含 `ID` 或 `subject_id`。患者表赋值 1，对照表赋值 0。文件名不限；表头不是第 1 行时可用 `--phenotype-header-row`。
2. UTF-8 `.csv`：包含 `subject_id,label,site_name`。`label=1` 为 MDD，`label=0` 为对照，`site_name` 形如 `S1`，须与官方 ID 的站点前缀一致。

未知工作簿布局会报错，不会猜测诊断编码。请依据提供方的表型说明转换为上述 CSV。CSV 表头为：

```text
subject_id,label,site_name
```

### 生成可训练输入

```powershell
python prepare_mdd.py --signal-dir data/raw/mdd/Results/ROISignals_FunImgARglobalCWF --phenotype data/raw/mdd/phenotypes.xlsx --atlas both --output-dir data/mdd
```

输出为 `mdd_gsr_aal116.npy`、`mdd_gsr_cc200.npy` 和 `mdd_gsr_audit.json`；无 GSR 目录对应文件名中的 `nogsr`。

处理规则：

- 使用 MAT 的 `ROISignals` 字段，形状为 `[时间点, ROI列]`；接受官方 1833 或 2233 列布局。AAL 使用 Python 列区间 `[0:116]`，CC200 使用 `[228:428]`。未知布局会停止，避免把相同节点数的其他模板误当成 AAL/CC200。
- 根据[提供方关于 S4 的更正](https://rfmri.org/content/rest-meta-mdd-excluded-subjects)，默认排除 S4。实际排除情况写入审计。
- 每种模板独立排除非有限或常量 ROI 样本，因此两个模板的最终人数可能不同。
- Pearson 相关来自原始长度的 ROI 序列，不重采样、不做 Fisher z 变换。当前五个基底均使用 FC，生成文件无需额外保存时间序列。
- 重复 ID、缺少 MAT、未知结构或诊断编码会报错。只在有意处理本地子集时使用 `--allow-missing`。原始 MAT 和表型文件不会被修改。

不同授权批次、预处理策略、质量控制、模板及样本顺序会影响队列和训练结果。这里提供可检查的准备流程，不宣称它自动重建论文全部受试者名单或数值。

## 检查数据并选择模型

| 模型参数 | 推荐输入 |
|---|---|
| `graphtf`、`brainnetcnn`、`hmagpc` | AAL116 |
| `comtf` | CC200，也支持标准 AAL116 |
| `rplgn` | 仅 CC200 |

```powershell
python validate_data.py --data data/mdd/mdd_gsr_aal116.npy --model graphtf --check-model
python validate_data.py --data data/mdd/mdd_gsr_cc200.npy --model rplgn --atlas cc200 --check-model
```

验证器检查矩阵形状、有限值、对称性、标签、站点、五次训练/验证/测试划分，以及所选模型的可选 CPU 前向计算。`--atlas` 不转换矩阵；提供的数据应已按对应官方模板生成。

小样本应在验证和训练命令中同时使用 `--stratify label --batch-size 8 --no-drop-last`。如果仍无法同时形成两类的训练、验证、测试集，应扩大下载子集。完整数据默认优先使用联合分层；沿用原实现，任一非空 `site × label` 层少于 3 人时，会警告并自动退回标签分层。验证和训练共用此规则，验证通过不代表一定采用联合分层。请记录实际分层方式；验证失败时先检查审计与样本量，不要把更改分层后的实验和原协议混在一起。

LOSO 可预先检查：

```powershell
python validate_data.py --data data/abide/abide_aal116.npy --protocol loso --merge-sites
python train_loso.py --data data/abide/abide_aal116.npy --dataset abide --model graphtf --method reco --merge-sites --device cpu
```

LOSO 的默认训练预算沿用本代码的 120 epoch；可通过 `--epochs` 明确指定预算。正式报告结果时应记录实际预算与队列。单类别测试站点的 AUC 没有定义。

## 常见问题

| 情况 | 处理 |
|---|---|
| 没有 CUDA | 使用 `--device cpu`；快速检查加 `--smoke` |
| 安装不到 PyTorch 2.0.0 | 使用 Python 3.11；不要直接升级模型依赖而跳过验证 |
| 下载中断 | 确认网络可访问官方地址后重跑，已下载完整文件会复用 |
| ROI 缓存无效 | 查审计定位文件；确认损坏后删除对应缓存并重跑 |
| 准备完成但人数低于论文 | 查看 QC、无效 ROI、模板及缺失记录，不以补零方式凑样本数 |
| MDD ZIP 无法解压 | 向提供方确认授权密码与分卷是否完整 |
| MDD 工作簿格式不匹配 | 按提供方编码说明转换为规范 CSV |
| 训练批次为空 | 减小批大小，或使用 `--no-drop-last` |
| 分层划分失败 | 扩大数据量；快速检查可在两处使用 `--stratify label` |

审计文件属于本地数据准备产物，包含样本选择信息，应与数据一起保留在被 Git 忽略的目录内。
